/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "search_service.h"

#include <kde_inference/engine.h>

#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusReply>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLoggingCategory>
#include <QMetaObject>

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#ifdef __GLIBC__
#include <malloc.h>
#endif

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
            m_engine.releaseAllSessions();
#ifdef __GLIBC__
            ::malloc_trim(0);
#endif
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
    std::string tokErr;
    if (!m_engine.ensureTokenizerLoaded(&tokErr)) {
        qCWarning(KDE_VISUAL_SEARCH) << "Tokenizer pre-load warning:" << QString::fromStdString(tokErr);
    }
    setupBatteryMonitor();
    return true;
}

void SearchService::setupBatteryMonitor()
{
    QDBusConnection sysBus = QDBusConnection::systemBus();
    if (!sysBus.isConnected()) {
        return;
    }
    QDBusInterface upower(QStringLiteral("org.freedesktop.UPower"),
                          QStringLiteral("/org/freedesktop/UPower"),
                          QStringLiteral("org.freedesktop.DBus.Properties"),
                          sysBus);
    if (upower.isValid()) {
        QDBusReply<QVariant> rep = upower.call(QStringLiteral("Get"),
                                               QStringLiteral("org.freedesktop.UPower"),
                                               QStringLiteral("OnBattery"));
        if (rep.isValid() && rep.value().toBool()) {
            m_onBattery.store(true);
            qCInfo(KDE_VISUAL_SEARCH) << "Running on battery: background visual indexing paused until AC power or Resume()";
        }
    }
    sysBus.connect(QStringLiteral("org.freedesktop.UPower"),
                   QStringLiteral("/org/freedesktop/UPower"),
                   QStringLiteral("org.freedesktop.DBus.Properties"),
                   QStringLiteral("PropertiesChanged"),
                   this,
                   SLOT(onUPowerPropertiesChanged(QString, QVariantMap, QStringList)));
}

void SearchService::onUPowerPropertiesChanged(const QString &interfaceName,
                                              const QVariantMap &changedProperties,
                                              const QStringList & /*invalidatedProperties*/)
{
    if (interfaceName != QLatin1String("org.freedesktop.UPower")) {
        return;
    }
    if (!changedProperties.contains(QStringLiteral("OnBattery"))) {
        return;
    }
    const bool onBatt = changedProperties.value(QStringLiteral("OnBattery")).toBool();
    m_onBattery.store(onBatt);
    if (!onBatt) {
        m_batteryOverride.store(false);
        if (!m_userPaused.load()) {
            startBackgroundIndexing();
        }
    }
}

bool SearchService::isPaused() const
{
    if (m_userPaused.load()) return true;
    if (m_onBattery.load() && !m_batteryOverride.load()) return true;
    return false;
}

void SearchService::Pause()
{
    m_userPaused.store(true);
    m_stop.store(true);
    qCInfo(KDE_VISUAL_SEARCH) << "Background visual indexing paused by user";
}

void SearchService::Resume()
{
    m_userPaused.store(false);
    if (m_onBattery.load()) {
        m_batteryOverride.store(true);
    }
    qCInfo(KDE_VISUAL_SEARCH) << "Background visual indexing resumed";
    startBackgroundIndexing();
}

void SearchService::startBackgroundIndexing(const QStringList &overrideFolders)
{
    if (isPaused()) {
        return;
    }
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
        // 1. Prune deleted files under mounted roots (protects unmounted volumes & external roots).
        m_store.pruneMissing(settings.includeFolders);

        // 2. Smart directory advisor scan.
        const AdvisorReport advice = scanAndAdvise(settings);
        const auto &files = advice.candidateImages;

        // 3. Remove legacy v1 rows now excluded by Smart Folder Advisor (QA sheets, *_tex, raw/webp dups).
        std::unordered_set<std::string> allowedSet;
        allowedSet.reserve(files.size());
        for (const QString &f : files) {
            allowedSet.insert(f.toUtf8().toStdString());
        }
        const std::size_t prunedExcluded = m_store.pruneExcluded(allowedSet, settings.includeFolders);
        if (prunedExcluded > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Pruned" << prunedExcluded << "previously indexed noise/excluded files";
        }

        // 4. Compress legacy float32 rows to 4x smaller int8 blobs once + VACUUM (no re-inference!).
        const std::size_t compacted = m_store.compactLegacyFloatRows();
        if (compacted > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Compacted" << compacted << "legacy float32 embeddings to int8 (4x smaller)";
        }

        // 5. Retroactively classify any existing entries with kind == Unknown (0 vision inference!).
        const std::size_t classified = m_store.backfillUnknownKinds([this](const QuantizedEmbedding &q) {
            return m_engine.classifyQuantized(q);
        });
        if (classified > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Classified visual kind for" << classified << "cached images";
        }

        std::unordered_set<std::string> topLevelDirs;
        for (const QString &root : settings.includeFolders) {
            topLevelDirs.insert(QDir::cleanPath(root).toUtf8().toStdString());
        }

        std::vector<QString> pending;
        pending.reserve(files.size());
        for (const QString &path : files) {
            if (m_stop.load()) break;
            const QFileInfo fi(path);
            if (!fi.exists() || !fi.isFile() || !fi.isReadable()) continue;
            const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
            const int64_t size = fi.size();
            if (!m_store.isUpToDate(path, mtime, size)) {
                pending.push_back(path);
            }
        }

        m_totalCandidates.store(static_cast<int>(files.size()));
        m_skippedDirsCount.store(static_cast<int>(advice.skippedDirs.size()));
        m_queueRemaining.store(static_cast<int>(pending.size()));
        qCInfo(KDE_VISUAL_SEARCH) << "Smart scan:" << files.size() << "candidates,"
                                  << advice.skippedDirs.size() << "dirs skipped,"
                                  << advice.skippedQaFiles << "QA sheets skipped,"
                                  << advice.skippedRawDuplicates << "RAW/webp dups skipped,"
                                  << pending.size() << "to index," << m_store.count() << "cached";

        // Per-folder adaptive probe (soft, in-memory only — NEVER writes permanent markSkipped to SQLite!):
        // if an unknown non-root subfolder has no already-indexed real images and its first 5/5
        // newly encoded images are TextureNoise, skip the rest of that directory for this pass.
        struct FolderProbe {
            int total = 0;
            int noise = 0;
            bool skipRest = false;
            bool disabled = false;
            bool initialized = false;
        };
        std::unordered_map<std::string, FolderProbe> dirProbes;

        std::size_t done = 0;
        for (const QString &path : pending) {
            if (m_stop.load() || isPaused()) break;

            const QFileInfo fi(path);
            const QString parentDir = fi.absolutePath();
            const std::string dirKey = parentDir.toUtf8().toStdString();
            auto &probe = dirProbes[dirKey];
            if (!probe.initialized) {
                probe.initialized = true;
                if (topLevelDirs.count(dirKey) > 0 || m_store.hasNonNoiseInDir(parentDir)) {
                    probe.disabled = true;
                }
            }

            const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
            const int64_t fsize = fi.size();

            if (probe.skipRest) {
                ++done;
                m_queueRemaining.store(static_cast<int>(pending.size() - done));
                continue;
            }

            // Header-only size check BEFORE computing 1 MiB SHA-256 pre-hash (avoids wasted I/O).
            QImageReader reader(path);
            reader.setAutoTransform(true);
            const QSize sz = reader.size();
            int origW = 0, origH = 0;
            if (sz.isValid()) {
                origW = sz.width();
                origH = sz.height();
                if (origW < settings.minSidePx || origH < settings.minSidePx
                    || static_cast<qint64>(origW) * static_cast<qint64>(origH) > 60'000'000LL) {
                    m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
                if (origW > 384 || origH > 384) {
                    reader.setScaledSize(sz.scaled(320, 320, Qt::KeepAspectRatio));
                }
            }

            // Fast head+tail SHA-256 lookup (rclip pattern): reuses embedding on rename/copy with 0 inference!
            const QString fastHash = computeFastFileHash(path, fsize);
            if (!fastHash.isEmpty()) {
                if (const auto reused = m_store.lookupByHash(fastHash, fsize)) {
                    PhotoMeta meta{path, mtime, fsize, origW, origH, reused->second, fastHash};
                    m_store.upsert(meta, reused->first, m_engine.modelName());
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
            }

            const QImage img = reader.read();
            if (img.isNull()) {
                m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                ++done;
                m_queueRemaining.store(static_cast<int>(pending.size() - done));
                continue;
            }
            if (origW == 0) {
                origW = img.width();
                origH = img.height();
                if (origW < settings.minSidePx || origH < settings.minSidePx) {
                    m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
            }

            if (m_stop.load() || isPaused()) break;
            // Only acquire an NPU broker lease if vision inference actually targets the NPU
            // (SigLIP2 defaults to GPU FP32, so acquiring an NPU lease for GPU work would waste NPU budget).
            KdeInference::AcceleratorLease lease;
            const bool needNpuLease = (m_engine.config().devicePreference == KdeInference::DeviceKind::Npu);
            if (needNpuLease) {
                if (!lease.acquire(QStringLiteral("kde-visual-searchd"), QStringLiteral("background"), 320)) {
                    if (m_stop.load() || isPaused()) break;
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
                if (m_stop.load() || isPaused()) {
                    lease.release();
                    break;
                }
            }

            std::string err;
            const auto emb = m_engine.encodeImage(img, &err);
            if (needNpuLease) {
                lease.release();
            }

            if (emb.has_value()) {
                const PhotoKind kind = m_engine.classifyEmbedding(*emb);
                PhotoMeta meta{path, mtime, fsize, origW, origH, kind, fastHash};
                m_store.upsertFloat(meta, *emb, m_engine.modelName());

                if (!probe.disabled) {
                    ++probe.total;
                    if (kind == PhotoKind::TextureNoise) {
                        ++probe.noise;
                        if (probe.total >= 5 && probe.noise == probe.total) {
                            probe.skipRest = true;
                            qCInfo(KDE_VISUAL_SEARCH) << "Auto-skipping texture/noise directory (pass-only) after 5/5 probe:" << parentDir;
                        }
                    } else {
                        probe.disabled = true;
                    }
                }
            } else {
                m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                if (!err.empty()) {
                    qCWarning(KDE_VISUAL_SEARCH) << "Failed encoding" << path << ":" << QString::fromStdString(err);
                }
            }

            ++done;
            m_queueRemaining.store(static_cast<int>(pending.size() - done));
        }

        qCInfo(KDE_VISUAL_SEARCH) << "Background indexing finished. Total indexed:" << m_store.count();
    } catch (const std::exception &ex) {
        qCWarning(KDE_VISUAL_SEARCH) << "Indexing loop exception:" << ex.what();
    } catch (...) {
        qCWarning(KDE_VISUAL_SEARCH) << "Unknown exception in indexing loop";
    }

    m_indexing.store(false);
    m_queueRemaining.store(0);
    QMetaObject::invokeMethod(&m_idleTimer, qOverload<>(&QTimer::start), Qt::QueuedConnection);
}

std::vector<SearchHit> SearchService::searchSync(const QString &query,
                                                 int limit,
                                                 float floorScore,
                                                 const QString &folderPrefix)
{
    std::string err;
    auto hits = runVisualSearch(m_engine, m_store, query, limit, floorScore, &err, folderPrefix);
    if (!err.empty()) {
        qCWarning(KDE_VISUAL_SEARCH) << "Text encode failed:" << QString::fromStdString(err);
    }
    return hits;
}

std::vector<PhotoMeta> SearchService::recentPhotos(int limit,
                                                   bool includeNoise,
                                                   const QString &folderPrefix) const
{
    return m_store.recentPhotos(std::clamp(limit, 1, 200), includeNoise, std::nullopt, folderPrefix);
}

QString SearchService::SearchJson(const QString &query, int limit, double minScore)
{
    return SearchInFolderJson(query, QString(), limit, minScore);
}

QString SearchService::SearchInFolderJson(const QString &query,
                                          const QString &folderPrefix,
                                          int limit,
                                          double minScore)
{
    QJsonArray arr;
    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty()) {
        const auto rec = recentPhotos(limit > 0 ? limit : 60, false, folderPrefix);
        for (const auto &m : rec) {
            QJsonObject o;
            o.insert(QStringLiteral("path"), m.path);
            o.insert(QStringLiteral("score"), 1.0);
            o.insert(QStringLiteral("kind"), QString::fromLatin1(photoKindName(m.kind)));
            o.insert(QStringLiteral("width"), m.width);
            o.insert(QStringLiteral("height"), m.height);
            o.insert(QStringLiteral("mtime"), static_cast<qint64>(m.mtime));
            o.insert(QStringLiteral("size"), static_cast<qint64>(m.size));
            arr.append(o);
        }
    } else {
        const auto hits = searchSync(trimmed, limit > 0 ? limit : 60, static_cast<float>(minScore), folderPrefix);
        for (const auto &h : hits) {
            QJsonObject o;
            o.insert(QStringLiteral("path"), h.meta.path);
            o.insert(QStringLiteral("score"), static_cast<double>(h.score));
            o.insert(QStringLiteral("kind"), QString::fromLatin1(photoKindName(h.meta.kind)));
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
    QJsonObject kinds;
    kinds.insert(QStringLiteral("photo"), static_cast<qint64>(m_store.countByKind(PhotoKind::Photo)));
    kinds.insert(QStringLiteral("infographic"), static_cast<qint64>(m_store.countByKind(PhotoKind::Infographic)));
    kinds.insert(QStringLiteral("screenshot"), static_cast<qint64>(m_store.countByKind(PhotoKind::Screenshot)));
    kinds.insert(QStringLiteral("document"), static_cast<qint64>(m_store.countByKind(PhotoKind::Document)));
    kinds.insert(QStringLiteral("texture"), static_cast<qint64>(m_store.countByKind(PhotoKind::TextureNoise)));

    const bool paused = isPaused();
    QString pauseReason;
    if (m_userPaused.load()) {
        pauseReason = QStringLiteral("user");
    } else if (m_onBattery.load() && !m_batteryOverride.load()) {
        pauseReason = QStringLiteral("battery");
    }

    QJsonObject obj;
    obj.insert(QStringLiteral("indexedCount"), static_cast<qint64>(m_store.count()));
    obj.insert(QStringLiteral("totalCandidates"), m_totalCandidates.load());
    obj.insert(QStringLiteral("skippedDirsCount"), m_skippedDirsCount.load());
    obj.insert(QStringLiteral("kinds"), kinds);
    obj.insert(QStringLiteral("indexing"), m_indexing.load());
    obj.insert(QStringLiteral("paused"), paused);
    obj.insert(QStringLiteral("pauseReason"), pauseReason);
    obj.insert(QStringLiteral("onBattery"), m_onBattery.load());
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
