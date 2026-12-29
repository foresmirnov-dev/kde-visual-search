/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "search_service.h"

#include <QByteArray>
#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusMessage>
#include <QDBusReply>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLoggingCategory>
#include <QMetaObject>
#include <QProcess>
#include <QStandardPaths>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#ifdef __GLIBC__
#include <malloc.h>
#endif

Q_LOGGING_CATEGORY(KDE_VISUAL_SEARCH, "org.kde.visualsearch", QtInfoMsg)

namespace KdeVisualSearch
{

namespace
{
QString resolveWorkerBinary()
{
    const QString sibling = QCoreApplication::applicationDirPath() + QStringLiteral("/kde-visual-search-worker");
    if (QFileInfo::exists(sibling) && QFileInfo(sibling).isExecutable()) {
        return sibling;
    }
    const QString inPath = QStandardPaths::findExecutable(QStringLiteral("kde-visual-search-worker"));
    return inPath;
}

bool decodeWorkerEmbedding(const QJsonObject &obj, QuantizedEmbedding &out)
{
    const double scale = obj.value(QStringLiteral("scale")).toDouble(-1.0);
    if (!std::isfinite(scale) || scale < 0.0) return false;
    const QByteArray raw = QByteArray::fromBase64(obj.value(QStringLiteral("q")).toString().toLatin1());
    if (static_cast<std::size_t>(raw.size()) != kEmbeddingDim) return false;
    out.scale = static_cast<float>(scale);
    std::memcpy(out.q.data(), raw.constData(), kEmbeddingDim);
    return true;
}

QJsonObject buildEstimateObject(const AdvisorReport &rep, const QStringList &includeFolders)
{
    // Group candidate counts by top-level subfolder under each root (so user sees largest folders).
    std::unordered_map<std::string, int> folderCounts;
    for (const QString &imgPath : rep.candidateImages) {
        const QFileInfo fi(imgPath);
        QString dir = fi.absolutePath();
        for (const QString &root : includeFolders) {
            const QString cleanRoot = QDir::cleanPath(root);
            if (dir.startsWith(cleanRoot + QLatin1Char('/'))) {
                const QString rel = dir.mid(cleanRoot.size() + 1);
                const auto slash = rel.indexOf(QLatin1Char('/'));
                dir = (slash > 0) ? (cleanRoot + QLatin1Char('/') + rel.left(slash)) : (cleanRoot + QLatin1Char('/') + rel);
                break;
            }
        }
        ++folderCounts[dir.toUtf8().toStdString()];
    }

    std::vector<std::pair<int, QString>> top;
    top.reserve(folderCounts.size());
    for (const auto &[k, v] : folderCounts) {
        top.emplace_back(v, QString::fromUtf8(k.data(), static_cast<qsizetype>(k.size())));
    }
    std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.first > b.first; });

    QJsonArray topArr;
    for (std::size_t i = 0; i < std::min<std::size_t>(top.size(), 10); ++i) {
        QJsonObject o;
        o.insert(QStringLiteral("path"), top[i].second);
        o.insert(QStringLiteral("count"), top[i].first);
        topArr.append(o);
    }

    const qint64 candidates = static_cast<qint64>(rep.candidateImages.size());
    // ~55 ms per image on GPU/NPU + ~1.1 KB per row in quantized SQLite DB.
    const double estSeconds = static_cast<double>(candidates) * 0.06;
    const double estDbMb = (static_cast<double>(candidates) * 1150.0) / (1024.0 * 1024.0);

    QJsonObject res;
    res.insert(QStringLiteral("candidateImages"), candidates);
    res.insert(QStringLiteral("skippedDirsCount"), static_cast<qint64>(rep.skippedDirs.size()));
    res.insert(QStringLiteral("skippedQaFiles"), static_cast<qint64>(rep.skippedQaFiles));
    res.insert(QStringLiteral("skippedRawDuplicates"), static_cast<qint64>(rep.skippedRawDuplicates));
    res.insert(QStringLiteral("estimatedSeconds"), std::round(estSeconds));
    res.insert(QStringLiteral("estimatedDbMb"), std::round(estDbMb * 10.0) / 10.0);
    res.insert(QStringLiteral("topDirs"), topArr);
    return res;
}
} // namespace

SearchService::SearchService(QObject *parent)
    : QObject(parent)
    , m_dirWatch(this)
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

    m_watchDebounceTimer.setSingleShot(true);
    m_watchDebounceTimer.setInterval(3'000);
    connect(&m_watchDebounceTimer, &QTimer::timeout, this, [this]() {
        startBackgroundIndexing();
    });

    connect(&m_dirWatch, &KDirWatch::dirty, this, &SearchService::onWatchedDirectoryChanged);
    connect(&m_dirWatch, &KDirWatch::created, this, &SearchService::onWatchedDirectoryChanged);
    connect(&m_dirWatch, &KDirWatch::deleted, this, &SearchService::onWatchedDirectoryChanged);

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
    setupBatteryAndPowerProfileMonitor();
    return true;
}

void SearchService::setupBatteryAndPowerProfileMonitor()
{
    QDBusConnection sysBus = QDBusConnection::systemBus();
    if (!sysBus.isConnected()) {
        return;
    }

    // 1. UPower OnBattery monitor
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

    // 2. PowerProfiles (power-profiles-daemon / tuned-ppd): pause in `power-saver` mode
    const QList<std::pair<QString, QString>> ppEndpoints = {
        {QStringLiteral("org.freedesktop.UPower.PowerProfiles"), QStringLiteral("/org/freedesktop/UPower/PowerProfiles")},
        {QStringLiteral("net.hadess.PowerProfiles"), QStringLiteral("/net/hadess/PowerProfiles")},
    };
    for (const auto &[svc, path] : ppEndpoints) {
        QDBusInterface pp(svc, path, QStringLiteral("org.freedesktop.DBus.Properties"), sysBus);
        if (pp.isValid()) {
            QDBusReply<QVariant> rep = pp.call(QStringLiteral("Get"), svc, QStringLiteral("ActiveProfile"));
            if (rep.isValid() && rep.value().toString() == QLatin1String("power-saver")) {
                m_powerSaver.store(true);
                qCInfo(KDE_VISUAL_SEARCH) << "Power-saver profile active: background visual indexing paused";
            }
            sysBus.connect(svc,
                           path,
                           QStringLiteral("org.freedesktop.DBus.Properties"),
                           QStringLiteral("PropertiesChanged"),
                           this,
                           SLOT(onPowerProfilePropertiesChanged(QString, QVariantMap, QStringList)));
            break;
        }
    }
}

void SearchService::onUPowerPropertiesChanged(const QString &interfaceName,
                                              const QVariantMap &changedProperties,
                                              const QStringList & /*invalidatedProperties*/)
{
    if (interfaceName != QLatin1String("org.freedesktop.UPower")
        || !changedProperties.contains(QStringLiteral("OnBattery"))) {
        return;
    }
    const bool onBatt = changedProperties.value(QStringLiteral("OnBattery")).toBool();
    m_onBattery.store(onBatt);
    if (!onBatt && !m_powerSaver.load()) {
        m_powerOverride.store(false);
        if (!m_userPaused.load()) {
            startBackgroundIndexing();
        }
    }
}

void SearchService::onPowerProfilePropertiesChanged(const QString &interfaceName,
                                                    const QVariantMap &changedProperties,
                                                    const QStringList & /*invalidatedProperties*/)
{
    if (!interfaceName.endsWith(QLatin1String("PowerProfiles"))
        || !changedProperties.contains(QStringLiteral("ActiveProfile"))) {
        return;
    }
    const bool saver = (changedProperties.value(QStringLiteral("ActiveProfile")).toString() == QLatin1String("power-saver"));
    m_powerSaver.store(saver);
    if (!saver && !m_onBattery.load()) {
        m_powerOverride.store(false);
        if (!m_userPaused.load()) {
            startBackgroundIndexing();
        }
    }
}

void SearchService::onWatchedDirectoryChanged(const QString & /*path*/)
{
    if (!isPaused()) {
        m_watchDebounceTimer.start();
    }
}

void SearchService::updateWatchedDirectories(const QStringList &dirs)
{
    // Reconcile watched directories cleanly so deleted/excluded dirs are removed and total watches stay <= 3000.
    constexpr int kMaxWatches = 3000;
    QStringList nextWatched;
    nextWatched.reserve(std::min<int>(static_cast<int>(dirs.size()), kMaxWatches));
    std::unordered_set<std::string> nextSet;
    for (const QString &d : dirs) {
        if (nextWatched.size() >= kMaxWatches) break;
        if (nextSet.insert(d.toUtf8().toStdString()).second) {
            nextWatched.push_back(d);
        }
    }
    for (const QString &oldDir : m_watchedDirs) {
        if (nextSet.count(oldDir.toUtf8().toStdString()) == 0) {
            m_dirWatch.removeDir(oldDir);
        }
    }
    for (const QString &d : nextWatched) {
        if (!m_dirWatch.contains(d)) {
            m_dirWatch.addDir(d, KDirWatch::WatchDirOnly);
        }
    }
    m_watchedDirs = std::move(nextWatched);
}

bool SearchService::isPaused() const
{
    if (m_userPaused.load()) return true;
    if ((m_onBattery.load() || m_powerSaver.load()) && !m_powerOverride.load()) return true;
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
    if (m_onBattery.load() || m_powerSaver.load()) {
        m_powerOverride.store(true);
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
        // Never silently drop a Resume/Reindex/KDirWatch/AC-power trigger while a previous scan is winding down.
        m_pendingRestart.store(true);
        return;
    }
    m_pendingRestart.store(false);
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

        // Collect unique visited parent directories for event-driven KDirWatch (inotify).
        std::unordered_set<std::string> visitedDirSet;
        QStringList watchDirs;
        for (const QString &root : settings.includeFolders) {
            const QString cr = QDir::cleanPath(root);
            if (visitedDirSet.insert(cr.toUtf8().toStdString()).second) {
                watchDirs.push_back(cr);
            }
        }
        for (const QString &f : files) {
            const QString pd = QFileInfo(f).absolutePath();
            if (visitedDirSet.insert(pd.toUtf8().toStdString()).second) {
                watchDirs.push_back(pd);
            }
        }
        QMetaObject::invokeMethod(this, [this, watchDirs = std::move(watchDirs)]() {
            updateWatchedDirectories(watchDirs);
        }, Qt::QueuedConnection);

        // 3. Remove legacy v1 rows now excluded by Smart Folder Advisor.
        std::unordered_set<std::string> allowedSet;
        allowedSet.reserve(files.size());
        for (const QString &f : files) {
            allowedSet.insert(f.toUtf8().toStdString());
        }
        const std::size_t prunedExcluded = m_store.pruneExcluded(allowedSet, settings.includeFolders);
        if (prunedExcluded > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Pruned" << prunedExcluded << "previously indexed noise/excluded files";
        }

        // 4. Compress legacy float32 rows to 4x smaller int8 blobs once + VACUUM.
        const std::size_t compacted = m_store.compactLegacyFloatRows();
        if (compacted > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Compacted" << compacted << "legacy float32 embeddings to int8 (4x smaller)";
        }

        // 5. Retroactively classify any rows with kind == Unknown (0 vision inference!).
        // Note: EXIF/XMP parsing via libexiv2 runs strictly inside the isolated worker process (never in-daemon).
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
            if (m_stop.load() || isPaused()) break;
            const QFileInfo fi(path);
            if (!fi.exists() || !fi.isFile() || !fi.isReadable()) continue;
            if (!m_store.isUpToDate(path, fi.lastModified().toSecsSinceEpoch(), fi.size())) {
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

        // Per-folder adaptive probe (in-memory only for this pass).
        struct FolderProbe {
            int total = 0;
            int noise = 0;
            bool skipRest = false;
            bool disabled = false;
            bool initialized = false;
        };
        std::unordered_map<std::string, FolderProbe> dirProbes;

        const QString workerBin = resolveWorkerBinary();
        constexpr int kWorkerRecycleBatch = 250; // Recycle isolated worker every 250 images to reclaim 100% driver RAM.

        std::unique_ptr<QProcess> workerProc;
        int processedInCurrentWorker = 0;

        auto stopWorker = [&]() {
            if (!workerProc) return;
            if (workerProc->state() == QProcess::Running) {
                workerProc->write("{\"cmd\":\"quit\"}\n");
                workerProc->closeWriteChannel();
                if (!workerProc->waitForFinished(3000)) {
                    workerProc->kill();
                    workerProc->waitForFinished(1000);
                }
            }
            workerProc.reset();
            processedInCurrentWorker = 0;
        };

        auto ensureWorker = [&]() -> bool {
            if (workerBin.isEmpty()) return false;
            if (workerProc && workerProc->state() == QProcess::Running && processedInCurrentWorker < kWorkerRecycleBatch) {
                return true;
            }
            stopWorker();
            workerProc = std::make_unique<QProcess>();
            workerProc->setProcessChannelMode(QProcess::SeparateChannels);
            workerProc->start(workerBin, QStringList{});
            if (!workerProc->waitForStarted(5000)) {
                qCWarning(KDE_VISUAL_SEARCH) << "Failed to start isolated worker:" << workerBin;
                workerProc.reset();
                return false;
            }
            processedInCurrentWorker = 0;
            return true;
        };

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

            // Fast rename/copy reuse in daemon without waking the worker process.
            const QString fastHash = computeFastFileHash(path, fsize);
            if (!fastHash.isEmpty()) {
                if (const auto reused = m_store.lookupByHash(fastHash, fsize)) {
                    PhotoMeta meta{path, mtime, fsize, 0, 0, reused->second, fastHash};
                    m_store.upsert(meta, reused->first, m_engine.modelName());
                    ++done;
                    m_queueRemaining.store(static_cast<int>(pending.size() - done));
                    continue;
                }
            }

            // Prefer isolated child worker process so daemon NEVER holds vision weights or image decoders in RAM.
            // Use JSON-line requests so filenames containing '\n' can never desynchronize the IPC stream.
            if (ensureWorker()) {
                QJsonObject reqObj;
                reqObj.insert(QStringLiteral("path"), path);
                const QByteArray reqLine = QJsonDocument(reqObj).toJson(QJsonDocument::Compact) + '\n';
                workerProc->write(reqLine);
                workerProc->waitForBytesWritten(3000);

                QByteArray respLine;
                const QDateTime deadline = QDateTime::currentDateTimeUtc().addMSecs(25'000);
                bool gotLine = false;
                while (!m_stop.load() && !isPaused() && QDateTime::currentDateTimeUtc() < deadline) {
                    if (workerProc->canReadLine()) {
                        respLine = workerProc->readLine().trimmed();
                        gotLine = true;
                        break;
                    }
                    if (workerProc->state() != QProcess::Running) {
                        break;
                    }
                    workerProc->waitForReadyRead(250);
                }

                if (m_stop.load() || isPaused()) {
                    break;
                }

                if (!gotLine) {
                    // Worker crashed or timed out on a corrupt/malicious image -> skip file and recycle worker cleanly!
                    qCWarning(KDE_VISUAL_SEARCH) << "Isolated worker crashed/timed out on" << path << "— marking skipped and recycling worker";
                    m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                    stopWorker();
                } else {
                    ++processedInCurrentWorker;
                    const QJsonObject obj = QJsonDocument::fromJson(respLine).object();
                    if (obj.value(QStringLiteral("ok")).toBool()) {
                        QuantizedEmbedding qemb;
                        if (decodeWorkerEmbedding(obj, qemb)) {
                            const PhotoKind kind = static_cast<PhotoKind>(obj.value(QStringLiteral("kind")).toInt(0));
                            const int w = obj.value(QStringLiteral("w")).toInt(0);
                            const int h = obj.value(QStringLiteral("h")).toInt(0);
                            const QString hStr = obj.value(QStringLiteral("hash")).toString();
                            const QString vDev = obj.value(QStringLiteral("visionDevice")).toString();
                            if (!vDev.isEmpty()) {
                                std::lock_guard<std::mutex> lk(m_metaMutex);
                                m_lastWorkerVisionDevice = vDev.toStdString();
                            }
                            PhotoMeta meta{path, mtime, fsize, w, h, kind, hStr.isEmpty() ? fastHash : hStr};
                            m_store.upsert(meta, qemb, m_engine.modelName());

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
                        }
                    } else {
                        m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                    }
                }
            } else {
                // Fallback only if worker binary is somehow absent.
                m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
            }

            ++done;
            m_queueRemaining.store(static_cast<int>(pending.size() - done));
        }

        // Always terminate the worker immediately when the batch finishes -> 0 MB vision RAM kept in idle!
        stopWorker();
        qCInfo(KDE_VISUAL_SEARCH) << "Background indexing finished. Total indexed:" << m_store.count();
    } catch (const std::exception &ex) {
        qCWarning(KDE_VISUAL_SEARCH) << "Indexing loop exception:" << ex.what();
    } catch (...) {
        qCWarning(KDE_VISUAL_SEARCH) << "Unknown exception in indexing loop";
    }

    m_indexing.store(false);
    m_queueRemaining.store(0);
    if (m_pendingRestart.exchange(false) && !isPaused()) {
        QMetaObject::invokeMethod(this, [this]() {
            startBackgroundIndexing();
        }, Qt::QueuedConnection);
    } else {
        QMetaObject::invokeMethod(&m_idleTimer, qOverload<>(&QTimer::start), Qt::QueuedConnection);
    }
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
    QMetaObject::invokeMethod(&m_idleTimer, qOverload<>(&QTimer::start), Qt::QueuedConnection);
    return QString::fromUtf8(QJsonDocument(arr).toJson(QJsonDocument::Compact));
}

QString SearchService::SimilarJson(const QString &imagePath, int limit)
{
    const QString cleanPath = QDir::cleanPath(imagePath);
    const int clampedLimit = std::clamp(limit > 0 ? limit : 20, 1, 100);

    auto buildHitsJson = [this, cleanPath, clampedLimit](const QuantizedEmbedding &refQ) -> QString {
        QJsonArray arr;
        SearchOptions opts;
        opts.limit = clampedLimit;
        opts.floorScore = 0.60f;
        opts.adaptiveGap = 0.25f;
        opts.excludePath = cleanPath;
        opts.collapseNearDuplicates = false;
        const auto hits = m_store.searchQuantized(refQ, opts);
        for (const auto &h : hits) {
            QJsonObject o;
            o.insert(QStringLiteral("path"), h.meta.path);
            o.insert(QStringLiteral("score"), static_cast<double>(h.score));
            o.insert(QStringLiteral("kind"), QString::fromLatin1(photoKindName(h.meta.kind)));
            o.insert(QStringLiteral("width"), h.meta.width);
            o.insert(QStringLiteral("height"), h.meta.height);
            arr.append(o);
        }
        return QString::fromUtf8(QJsonDocument(arr).toJson(QJsonDocument::Compact));
    };

    // Fast in-memory path (~1 ms): already indexed!
    if (const auto refQ = m_store.lookupEmbeddingByPath(cleanPath)) {
        return buildHitsJson(*refQ);
    }

    // Unindexed reference image: run isolated worker asynchronously via D-Bus delayed reply
    // so the main D-Bus event loop is NEVER blocked!
    if (calledFromDBus() && QFileInfo::exists(cleanPath)) {
        setDelayedReply(true);
        const QDBusMessage reqMsg = message();
        const QDBusConnection conn = connection();
        const QString workerBin = resolveWorkerBinary();
        std::thread([this, cleanPath, workerBin, reqMsg, conn, buildHitsJson]() {
            QString result = QStringLiteral("[]");
            if (!workerBin.isEmpty()) {
                QProcess proc;
                proc.setProcessChannelMode(QProcess::SeparateChannels);
                proc.start(workerBin, QStringList{});
                if (proc.waitForStarted(5000)) {
                    QJsonObject reqObj;
                    reqObj.insert(QStringLiteral("path"), cleanPath);
                    proc.write(QJsonDocument(reqObj).toJson(QJsonDocument::Compact) + "\n{\"cmd\":\"quit\"}\n");
                    proc.closeWriteChannel();
                    if (proc.waitForFinished(25'000)) {
                        const QJsonObject obj = QJsonDocument::fromJson(proc.readLine().trimmed()).object();
                        QuantizedEmbedding qtmp;
                        if (obj.value(QStringLiteral("ok")).toBool() && decodeWorkerEmbedding(obj, qtmp)) {
                            result = buildHitsJson(qtmp);
                        }
                    }
                }
            }
            conn.send(reqMsg.createReply(result));
        }).detach();
        return {};
    }
    return QStringLiteral("[]");
}

QString SearchService::EstimateJson(const QString &folder)
{
    auto compute = [folder]() -> QString {
        ScanSettings settings = loadDefaultScanSettings();
        if (!folder.trimmed().isEmpty()) {
            settings.includeFolders = {QDir::cleanPath(folder)};
        }
        const AdvisorReport rep = scanAndAdvise(settings);
        const QJsonObject res = buildEstimateObject(rep, settings.includeFolders);
        return QString::fromUtf8(QJsonDocument(res).toJson(QJsonDocument::Compact));
    };

    if (calledFromDBus()) {
        setDelayedReply(true);
        const QDBusMessage reqMsg = message();
        const QDBusConnection conn = connection();
        std::thread([compute, reqMsg, conn]() {
            conn.send(reqMsg.createReply(compute()));
        }).detach();
        return {};
    }
    return compute();
}

QString SearchService::AdvisorJson()
{
    auto compute = []() -> QString {
        const ScanSettings settings = loadDefaultScanSettings();
        const AdvisorReport rep = scanAndAdvise(settings);
        QJsonObject res = buildEstimateObject(rep, settings.includeFolders);

        QJsonArray incArr;
        for (const QString &inc : settings.includeFolders) {
            incArr.append(inc);
        }
        res.insert(QStringLiteral("includeFolders"), incArr);

        QJsonArray skippedArr;
        for (std::size_t i = 0; i < std::min<std::size_t>(rep.skippedDirs.size(), 60); ++i) {
            QJsonObject o;
            o.insert(QStringLiteral("path"), rep.skippedDirs[i].path);
            o.insert(QStringLiteral("reason"), rep.skippedDirs[i].reason);
            skippedArr.append(o);
        }
        res.insert(QStringLiteral("skippedDirs"), skippedArr);
        return QString::fromUtf8(QJsonDocument(res).toJson(QJsonDocument::Compact));
    };

    if (calledFromDBus()) {
        setDelayedReply(true);
        const QDBusMessage reqMsg = message();
        const QDBusConnection conn = connection();
        std::thread([compute, reqMsg, conn]() {
            conn.send(reqMsg.createReply(compute()));
        }).detach();
        return {};
    }
    return compute();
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
    } else if (m_onBattery.load() && !m_powerOverride.load()) {
        pauseReason = QStringLiteral("battery");
    } else if (m_powerSaver.load() && !m_powerOverride.load()) {
        pauseReason = QStringLiteral("power-saver");
    }

    QString visionDev;
    {
        std::lock_guard<std::mutex> lk(m_metaMutex);
        visionDev = QString::fromStdString(m_lastWorkerVisionDevice);
    }

    const QFileInfo dbFi(QString::fromStdString(VectorStore::defaultDbPath().string()));

    QJsonObject obj;
    obj.insert(QStringLiteral("indexedCount"), static_cast<qint64>(m_store.count()));
    obj.insert(QStringLiteral("dbSizeBytes"), dbFi.exists() ? dbFi.size() : 0);
    obj.insert(QStringLiteral("totalCandidates"), m_totalCandidates.load());
    obj.insert(QStringLiteral("skippedDirsCount"), m_skippedDirsCount.load());
    obj.insert(QStringLiteral("kinds"), kinds);
    obj.insert(QStringLiteral("indexing"), m_indexing.load());
    obj.insert(QStringLiteral("paused"), paused);
    obj.insert(QStringLiteral("pauseReason"), pauseReason);
    obj.insert(QStringLiteral("onBattery"), m_onBattery.load());
    obj.insert(QStringLiteral("powerSaver"), m_powerSaver.load());
    obj.insert(QStringLiteral("queueRemaining"), m_queueRemaining.load());
    obj.insert(QStringLiteral("visionDevice"), visionDev);
    obj.insert(QStringLiteral("textDevice"), QString::fromStdString(m_engine.textDevice()));
    obj.insert(QStringLiteral("model"), QString::fromStdString(m_engine.modelName()));
    obj.insert(QStringLiteral("isolatedWorker"), true);
    return QString::fromUtf8(QJsonDocument(obj).toJson(QJsonDocument::Compact));
}

void SearchService::Reindex()
{
    startBackgroundIndexing();
}

} // namespace KdeVisualSearch
