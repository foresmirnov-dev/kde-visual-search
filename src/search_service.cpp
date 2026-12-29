/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "search_service.h"

#include <kde_inference/engine.h>

#include <QCoreApplication>
#include <QDateTime>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLoggingCategory>
#include <QMetaObject>

Q_LOGGING_CATEGORY(KDE_VISUAL_SEARCH, "org.kde.visualsearch", QtInfoMsg)

namespace KdeVisualSearch
{

SearchService::SearchService(QObject *parent)
    : QObject(parent)
{
    m_idleTimer.setSingleShot(true);
    m_idleTimer.setInterval(45'000);
    connect(&m_idleTimer, &QTimer::timeout, this, [this]() {
        if (!m_indexing.load()) {
            m_engine.releaseVisionSession();
        }
    });

    if (auto *app = QCoreApplication::instance()) {
        connect(app, &QCoreApplication::aboutToQuit, this, [this]() {
            stopBackgroundIndexing();
            m_engine.releaseAllSessions();
        });
    }
}

SearchService::~SearchService()
{
    stopBackgroundIndexing();
    m_engine.releaseAllSessions();
}

bool SearchService::initialize(std::string *errorOut)
{
    if (!m_store.open(VectorStore::defaultDbPath(), errorOut)) {
        return false;
    }
    // Pre-warm BPE tokenizer (uses fast binary cache after first run).
    std::string tokErr;
    if (!m_engine.ensureTokenizerLoaded(&tokErr)) {
        qCWarning(KDE_VISUAL_SEARCH) << "Tokenizer pre-load warning:" << QString::fromStdString(tokErr);
    }
    return true;
}

void SearchService::startBackgroundIndexing(const QStringList &overrideFolders)
{
    if (m_indexing.exchange(true)) {
        return;
    }
    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }
    m_stop.store(false);

    ScanSettings settings = loadDefaultScanSettings();
    if (!overrideFolders.isEmpty()) {
        settings.includeFolders = overrideFolders;
    }

    m_workerThread = std::thread([this, settings = std::move(settings)]() {
        indexingLoop(settings);
    });
}

void SearchService::stopBackgroundIndexing()
{
    m_stop.store(true);
    if (m_workerThread.joinable()) {
        m_workerThread.join();
    }
    m_indexing.store(false);
    m_queueRemaining.store(0);
}

void SearchService::indexingLoop(ScanSettings settings)
{
    try {
        m_store.pruneMissing();
        const auto files = collectImageFiles(settings);

        std::vector<QString> pending;
        pending.reserve(files.size());
        for (const QString &path : files) {
            if (m_stop.load()) break;
            const QFileInfo fi(path);
            if (!fi.exists() || !fi.isFile() || !fi.isReadable()) continue;
            const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
            const int64_t size = fi.size();
            if (m_store.isUpToDate(path, mtime, size)) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(m_skipMutex);
                auto it = m_skippedFiles.find(path.toUtf8().toStdString());
                if (it != m_skippedFiles.end() && it->second.first == mtime && it->second.second == size) {
                    continue;
                }
            }
            pending.push_back(path);
        }

        m_queueRemaining.store(static_cast<int>(pending.size()));
        qCInfo(KDE_VISUAL_SEARCH) << "Visual search scan:" << files.size() << "images found,"
                                  << pending.size() << "to index," << m_store.count() << "already cached";

        std::size_t done = 0;
        for (const QString &path : pending) {
            if (m_stop.load()) break;

            const QFileInfo fi(path);
            const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
            const int64_t fsize = fi.size();
            auto markSkipped = [&]() {
                std::lock_guard<std::mutex> lock(m_skipMutex);
                m_skippedFiles[path.toUtf8().toStdString()] = {mtime, fsize};
            };

            QImageReader reader(path);
            reader.setAutoTransform(true);
            const QSize sz = reader.size();
            int origW = 0, origH = 0;
            if (sz.isValid()) {
                origW = sz.width();
                origH = sz.height();
                if (origW < settings.minSidePx || origH < settings.minSidePx
                    || static_cast<qint64>(origW) * static_cast<qint64>(origH) > 60'000'000LL) {
                    markSkipped();
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
                // Fast pre-scaled decode (e.g. libjpeg DCT 1/8 scaling): 5-8x faster and < 1 MiB RAM.
                if (origW > 384 || origH > 384) {
                    reader.setScaledSize(sz.scaled(320, 320, Qt::KeepAspectRatio));
                }
            }

            const QImage img = reader.read();
            if (img.isNull()) {
                markSkipped();
                ++done;
                m_queueRemaining.store(static_cast<int>(pending.size() - done));
                continue;
            }
            if (origW == 0) {
                origW = img.width();
                origH = img.height();
                if (origW < settings.minSidePx || origH < settings.minSidePx) {
                    markSkipped();
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
            }

            // Cooperative background-priority lease (only invoke if not stopping; check return status).
            if (m_stop.load()) break;
            KdeInference::AcceleratorLease lease;
            if (!lease.acquire(QStringLiteral("kde-visual-searchd"), QStringLiteral("background"), 320)) {
                if (m_stop.load()) break;
                ++done;
                m_queueRemaining.store(static_cast<int>(pending.size() - done));
                continue;
            }
            if (m_stop.load()) {
                lease.release();
                break;
            }

            std::string err;
            const auto emb = m_engine.encodeImage(img, &err);
            lease.release();

            if (emb.has_value()) {
                PhotoMeta meta;
                meta.path = path;
                meta.mtime = mtime;
                meta.size = fsize;
                meta.width = origW;
                meta.height = origH;
                m_store.upsert(meta, *emb, m_engine.modelName());
            } else {
                markSkipped();
                if (!err.empty()) {
                    qCWarning(KDE_VISUAL_SEARCH) << "Failed encoding" << path << ":" << QString::fromStdString(err);
                }
            }

            ++done;
            m_queueRemaining.store(static_cast<int>(pending.size() - done));
        }

        qCInfo(KDE_VISUAL_SEARCH) << "Background indexing finished. Total indexed photos:" << m_store.count();
    } catch (const std::exception &ex) {
        qCWarning(KDE_VISUAL_SEARCH) << "Indexing loop exception:" << ex.what();
    } catch (...) {
        qCWarning(KDE_VISUAL_SEARCH) << "Unknown exception in indexing loop";
    }

    m_indexing.store(false);
    m_queueRemaining.store(0);
    QMetaObject::invokeMethod(&m_idleTimer, qOverload<>(&QTimer::start), Qt::QueuedConnection);
}

std::vector<SearchHit> SearchService::searchSync(const QString &query, int limit, float minScore)
{
    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty()) {
        return {};
    }
    std::string err;
    const auto qEmb = m_engine.encodeText(trimmed, &err);
    if (!qEmb.has_value()) {
        qCWarning(KDE_VISUAL_SEARCH) << "Text encode failed:" << QString::fromStdString(err);
        return {};
    }
    return m_store.search(*qEmb, std::clamp(limit, 1, 200), minScore);
}

std::vector<PhotoMeta> SearchService::recentPhotos(int limit) const
{
    return m_store.recentPhotos(std::clamp(limit, 1, 200));
}

QString SearchService::SearchJson(const QString &query, int limit, double minScore)
{
    QJsonArray arr;
    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty()) {
        const auto rec = recentPhotos(limit > 0 ? limit : 60);
        for (const auto &m : rec) {
            QJsonObject o;
            o.insert(QStringLiteral("path"), m.path);
            o.insert(QStringLiteral("score"), 1.0);
            o.insert(QStringLiteral("width"), m.width);
            o.insert(QStringLiteral("height"), m.height);
            o.insert(QStringLiteral("mtime"), static_cast<qint64>(m.mtime));
            o.insert(QStringLiteral("size"), static_cast<qint64>(m.size));
            arr.append(o);
        }
    } else {
        const auto hits = searchSync(trimmed, limit > 0 ? limit : 60, static_cast<float>(minScore));
        for (const auto &h : hits) {
            QJsonObject o;
            o.insert(QStringLiteral("path"), h.meta.path);
            o.insert(QStringLiteral("score"), static_cast<double>(h.score));
            o.insert(QStringLiteral("width"), h.meta.width);
            o.insert(QStringLiteral("height"), h.meta.height);
            o.insert(QStringLiteral("mtime"), static_cast<qint64>(h.meta.mtime));
            o.insert(QStringLiteral("size"), static_cast<qint64>(h.meta.size));
            arr.append(o);
        }
    }
    return QString::fromUtf8(QJsonDocument(arr).toJson(QJsonDocument::Compact));
}

QString SearchService::StatusJson()
{
    QJsonObject obj;
    obj.insert(QStringLiteral("indexedCount"), static_cast<qint64>(m_store.count()));
    obj.insert(QStringLiteral("indexing"), m_indexing.load());
    obj.insert(QStringLiteral("queueRemaining"), m_queueRemaining.load());
    obj.insert(QStringLiteral("visionDevice"), QString::fromStdString(m_engine.visionDevice()));
    obj.insert(QStringLiteral("textDevice"), QString::fromStdString(m_engine.textDevice()));
    obj.insert(QStringLiteral("model"), QString::fromStdString(m_engine.modelName()));
    return QString::fromUtf8(QJsonDocument(obj).toJson(QJsonDocument::Compact));
}

void SearchService::Reindex()
{
    startBackgroundIndexing();
}

} // namespace KdeVisualSearch
