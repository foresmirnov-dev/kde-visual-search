/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "search_service.h"
#include "exif_classifier.h"

#include <kde_inference/engine.h>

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
#include <QPointer>
#include <QProcess>
#include <QSettings>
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

bool decodeWorkerDocEmbedding(const QJsonObject &obj, DocQuantizedEmbedding &out)
{
    const double scale = obj.value(QStringLiteral("scale")).toDouble(-1.0);
    if (!std::isfinite(scale) || scale < 0.0) return false;
    const QByteArray raw = QByteArray::fromBase64(obj.value(QStringLiteral("q")).toString().toLatin1());
    if (raw.size() < 32 || raw.size() > 4096) return false;
    out.scale = static_cast<float>(scale);
    out.q.resize(static_cast<std::size_t>(raw.size()));
    std::memcpy(out.q.data(), raw.constData(), out.q.size());
    return true;
}

bool isDocumentSemanticIndexingEnabled()
{
    const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/kde-visual-searchrc");
    QSettings st(cfgPath, QSettings::IniFormat);
    return st.value(QStringLiteral("Documents/SemanticIndexing"), false).toBool();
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
    , m_configWatch(this)
{
    m_idleTimer.setSingleShot(true);
    m_idleTimer.setInterval(45'000);
    connect(&m_idleTimer, &QTimer::timeout, this, [this]() {
        if (!m_indexing.load()) {
            m_engine.releaseAllSessions();
            m_docEmbedder.releaseSession();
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

    connect(&m_configWatch, &KDirWatch::dirty, this, &SearchService::onLocalAiConfigChanged);
    connect(&m_configWatch, &KDirWatch::created, this, &SearchService::onLocalAiConfigChanged);
    connect(&m_configWatch, &KDirWatch::deleted, this, &SearchService::onLocalAiConfigChanged);

    if (auto *app = QCoreApplication::instance()) {
        connect(app, &QCoreApplication::aboutToQuit, this, [this]() {
            stopBackgroundIndexing();
            m_dbusPool.waitForDone(5000);
            m_engine.releaseAllSessions();
            m_docEmbedder.releaseSession();
        });
    }
    // Bound concurrent D-Bus async helper tasks (Similar/Estimate/Advisor) to prevent fork/CPU DoS.
    m_dbusPool.setMaxThreadCount(2);
}

SearchService::~SearchService()
{
    stopBackgroundIndexing();
    m_dbusPool.waitForDone(5000);
    m_engine.releaseAllSessions();
    m_docEmbedder.releaseSession();
}

bool SearchService::initialize(std::string *errorOut)
{
    if (!m_store.open(VectorStore::defaultDbPath(), errorOut)) {
        return false;
    }
    reloadLocalAiConfig();
    setupLocalAiConfigMonitor();
    std::string tokErr;
    if (!m_engine.ensureTokenizerLoaded(&tokErr)) {
        qCWarning(KDE_VISUAL_SEARCH) << "Tokenizer pre-load warning:" << QString::fromStdString(tokErr);
    }
    setupBatteryAndPowerProfileMonitor();
    return true;
}

void SearchService::setupLocalAiConfigMonitor()
{
    const QString cfgDir = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation);
    const QString cfgPath = cfgDir + QStringLiteral("/kde-local-airc");
    if (!cfgDir.isEmpty() && QDir(cfgDir).exists()) {
        m_configWatch.addFile(cfgPath);
    }
}

void SearchService::reloadLocalAiConfig()
{
    const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/kde-local-airc");

    bool pauseOnBatt = true;
    bool pauseOnSaver = true;
    QString prefDev = QStringLiteral("auto");
    QString prefBackend = QStringLiteral("auto");

    if (QFileInfo::exists(cfgPath)) {
        QSettings st(cfgPath, QSettings::IniFormat);
        pauseOnBatt = st.value(QStringLiteral("Power/PauseOnBattery"), true).toBool();
        pauseOnSaver = st.value(QStringLiteral("Power/PauseOnPowerSaver"), true).toBool();
        prefDev = st.value(QStringLiteral("Inference/PreferredDevice"), QStringLiteral("auto"))
                      .toString()
                      .trimmed()
                      .toLower();
        prefBackend = st.value(QStringLiteral("Inference/PreferredBackend"), QStringLiteral("auto"))
                          .toString()
                          .trimmed()
                          .toLower();
    }

    const bool wasPaused = isPaused();
    m_pauseOnBattery.store(pauseOnBatt);
    m_pauseOnPowerSaver.store(pauseOnSaver);

    SiglipConfig sc = m_engine.config();
    sc.devicePreference = prefDev.isEmpty()
        ? KdeInference::DeviceKind::Auto
        : KdeInference::parseDeviceKind(prefDev.toStdString());
    sc.backendPreference = prefBackend.isEmpty() ? std::string("auto") : prefBackend.toStdString();
    m_engine.setConfig(sc);

    const bool nowPaused = isPaused();
    if (!wasPaused && nowPaused) {
        m_stop.store(true);
        qCInfo(KDE_VISUAL_SEARCH) << "Background visual indexing paused after kde-local-airc power policy update";
    } else if (wasPaused && !nowPaused) {
        m_userForcedResume.store(false);
        startBackgroundIndexing();
    }
}

void SearchService::onLocalAiConfigChanged(const QString & /*path*/)
{
    reloadLocalAiConfig();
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
    const bool prevBatt = m_onBattery.exchange(onBatt);
    if (prevBatt != onBatt) {
        m_userForcedResume.store(false);
    }
    if (!onBatt && !m_powerSaver.load()) {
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
    const bool prevSaver = m_powerSaver.exchange(saver);
    if (prevSaver != saver) {
        m_userForcedResume.store(false);
    }
    if (!saver && !m_onBattery.load()) {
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

bool SearchService::isBatteryPaused() const
{
    return m_pauseOnBattery.load() && m_onBattery.load();
}

bool SearchService::isPowerSaverPaused() const
{
    return m_pauseOnPowerSaver.load() && m_powerSaver.load();
}

bool SearchService::isPowerBlocked() const
{
    return (isBatteryPaused() || isPowerSaverPaused()) && !m_userForcedResume.load();
}

bool SearchService::isPaused() const
{
    if (m_userPaused.load()) return true;
    if (isPowerBlocked()) return true;
    return false;
}

void SearchService::Pause()
{
    m_userPaused.store(true);
    m_userForcedResume.store(false);
    m_stop.store(true);
    qCInfo(KDE_VISUAL_SEARCH) << "Background visual indexing paused by user";
}

void SearchService::Resume()
{
    m_userPaused.store(false);
    if (isBatteryPaused() || isPowerSaverPaused()) {
        m_userForcedResume.store(true);
    }
    qCInfo(KDE_VISUAL_SEARCH) << "Background visual indexing resumed";
    startBackgroundIndexing();
}

void SearchService::startBackgroundIndexing(const QStringList &overrideFolders)
{
    reloadLocalAiConfig();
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
        // 0. Pre-flight check: verify inference backends and SigLIP2 models exist before scanning/indexing
        //    so a fresh install without downloaded models NEVER poisons index.db with status=0 skips!
        const bool hasBackends = !KdeInference::Engine::listBackends().empty();
        const bool hasVision = !KdeInference::Engine::resolveModel("siglip2-vision-fp16", "vision/siglip2-base/vision_model_fp16.onnx").empty()
            || !KdeInference::Engine::resolveModel("siglip2-vision", "vision/siglip2-base/vision_model_int8.onnx").empty()
            || !KdeInference::Engine::resolveModel("siglip2-vision-fp32", "vision/siglip2-base/vision_model.onnx").empty();
        const bool hasText = !KdeInference::Engine::resolveModel("siglip2-text-fp16", "vision/siglip2-base/text_model_fp16.onnx").empty()
            || !KdeInference::Engine::resolveModel("siglip2-text", "vision/siglip2-base/text_model_int8.onnx").empty()
            || !KdeInference::Engine::resolveModel("siglip2-text-fp32", "vision/siglip2-base/text_model.onnx").empty();
        if (!hasBackends || !hasVision || !hasText) {
            m_modelsMissing.store(true);
            qCWarning(KDE_VISUAL_SEARCH)
                << "Smart Search models or inference backends are not installed yet — pausing indexing cleanly (no DB rows skipped).";
            m_indexing.store(false);
            m_queueRemaining.store(0);
            return;
        }
        m_modelsMissing.store(false);

        // 1. Prune deleted files under mounted roots (protects unmounted volumes & external roots).
        m_store.pruneMissing(settings.includeFolders);
        m_store.pruneMissingDocuments(settings.includeFolders);

        // Opt-in semantic document indexing (only scans documents when explicitly enabled AND a model is installed).
        const auto docModel = TextEmbedder::resolveInstalledModel();
        const bool wantDocSemantic = isDocumentSemanticIndexingEnabled() && docModel.has_value();
        settings.collectDocuments = wantDocSemantic;

        // 2. Smart directory advisor scan (POSIX fast pass with pre-fetched mtime & size for images + videos + audio).
        const AdvisorReport advice = scanAndAdvise(settings);
        const auto &imageFiles = advice.candidateImageFiles;
        const auto &videoFiles = advice.candidateVideos;
        const auto &audioFiles = advice.candidateAudio;
        const auto &docFiles = advice.candidateDocuments;

        // Collect unique visited parent directories for event-driven KDirWatch (inotify).
        std::unordered_set<std::string> visitedDirSet;
        QStringList watchDirs;
        for (const QString &root : settings.includeFolders) {
            const QString cr = QDir::cleanPath(root);
            if (visitedDirSet.insert(cr.toUtf8().toStdString()).second) {
                watchDirs.push_back(cr);
            }
        }
        auto addParentDir = [&](const QString &f) {
            const auto slash = f.lastIndexOf(QLatin1Char('/'));
            if (slash > 0) {
                const QString pd = f.left(slash);
                if (visitedDirSet.insert(pd.toUtf8().toStdString()).second) {
                    watchDirs.push_back(pd);
                }
            }
        };
        for (const auto &cf : imageFiles) addParentDir(cf.path);
        for (const auto &vf : videoFiles) addParentDir(vf.path);
        QMetaObject::invokeMethod(this, [this, watchDirs = std::move(watchDirs)]() {
            updateWatchedDirectories(watchDirs);
        }, Qt::QueuedConnection);

        // 3. Remove legacy rows now excluded by Smart Folder Advisor (images + videos).
        std::unordered_set<std::string> allowedSet;
        allowedSet.reserve(imageFiles.size());
        for (const auto &cf : imageFiles) {
            allowedSet.insert(cf.path.toUtf8().toStdString());
        }
        const std::size_t prunedExcluded = m_store.pruneExcluded(allowedSet, settings.includeFolders);
        if (prunedExcluded > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Pruned" << prunedExcluded << "previously indexed noise/excluded images";
        }

        std::unordered_set<std::string> allowedVideos;
        allowedVideos.reserve(videoFiles.size() + audioFiles.size());
        for (const auto &vf : videoFiles) {
            allowedVideos.insert(vf.path.toUtf8().toStdString());
        }
        for (const auto &af : audioFiles) {
            allowedVideos.insert(af.path.toUtf8().toStdString());
        }
        m_store.pruneExcludedVideos(allowedVideos, settings.includeFolders);

        // 4. Compress legacy float32 rows to 4x smaller int8 blobs once + VACUUM.
        const std::size_t compacted = m_store.compactLegacyFloatRows();
        if (compacted > 0) {
            qCInfo(KDE_VISUAL_SEARCH) << "Compacted" << compacted << "legacy float32 embeddings to int8 (4x smaller)";
        }

        // 5. Retroactively classify any rows with kind == Unknown (0 vision inference!)
        //    and refine with EXIF/XMP/folder metadata so camera photos & screenshots are exact.
        const std::size_t classified = m_store.backfillUnknownKinds([this](const QuantizedEmbedding &q) {
            return m_engine.classifyQuantized(q);
        });
        if (classified > 0) {
            const std::size_t refined = m_store.refineKindsByMetadata(&classifyImageByMetadata);
            qCInfo(KDE_VISUAL_SEARCH) << "Classified visual kind for" << classified
                                      << "cached images (metadata refined:" << refined << ")";
        }

        std::unordered_set<std::string> topLevelDirs;
        for (const QString &root : settings.includeFolders) {
            topLevelDirs.insert(QDir::cleanPath(root).toUtf8().toStdString());
        }

        std::vector<CandidateFile> pendingImages;
        pendingImages.reserve(imageFiles.size());
        for (const auto &cf : imageFiles) {
            if (m_stop.load() || isPaused()) break;
            if (!m_store.isUpToDate(cf.path, cf.mtime, cf.size)) {
                pendingImages.push_back(cf);
            }
        }

        // Stratified 5-file probe ordering per directory: pick 5 evenly spaced files (0, N/4, N/2, 3N/4, N-1)
        // first in each folder so a folder starting with 5 icons followed by 500 real photos is NEVER falsely skipped!
        if (pendingImages.size() > 5) {
            std::vector<CandidateFile> reordered;
            reordered.reserve(pendingImages.size());
            std::unordered_map<std::string, std::vector<std::size_t>> byDir;
            std::vector<std::string> dirOrder;
            for (std::size_t i = 0; i < pendingImages.size(); ++i) {
                const auto slash = pendingImages[i].path.lastIndexOf(QLatin1Char('/'));
                const std::string dirKey = (slash > 0) ? pendingImages[i].path.left(slash).toUtf8().toStdString() : std::string();
                auto &vec = byDir[dirKey];
                if (vec.empty()) dirOrder.push_back(dirKey);
                vec.push_back(i);
            }
            for (const std::string &dk : dirOrder) {
                const auto &idxs = byDir[dk];
                const std::size_t n = idxs.size();
                if (n <= 5) {
                    for (std::size_t idx : idxs) reordered.push_back(pendingImages[idx]);
                    continue;
                }
                std::unordered_set<std::size_t> picked;
                const std::array<std::size_t, 5> samplePos = {0, n / 4, n / 2, (3 * n) / 4, n - 1};
                for (std::size_t pos : samplePos) {
                    if (picked.insert(pos).second) {
                        reordered.push_back(pendingImages[idxs[pos]]);
                    }
                }
                for (std::size_t pos = 0; pos < n; ++pos) {
                    if (picked.count(pos) == 0) {
                        reordered.push_back(pendingImages[idxs[pos]]);
                    }
                }
            }
            pendingImages = std::move(reordered);
        }

        // Index videos & audio speech when not paused by battery/power-saver policy (or explicitly resumed by user).
        std::vector<CandidateFile> pendingVideos;
        std::vector<CandidateFile> pendingAudio;
        std::vector<CandidateFile> pendingDocs;
        if (!isPowerBlocked()) {
            pendingVideos.reserve(videoFiles.size());
            for (const auto &vf : videoFiles) {
                if (m_stop.load() || isPaused()) break;
                if (!m_store.isVideoUpToDate(vf.path, vf.mtime, vf.size)) {
                    pendingVideos.push_back(vf);
                }
            }
            pendingAudio.reserve(audioFiles.size());
            for (const auto &af : audioFiles) {
                if (m_stop.load() || isPaused()) break;
                if (!m_store.isVideoUpToDate(af.path, af.mtime, af.size)) {
                    pendingAudio.push_back(af);
                }
            }
            if (wantDocSemantic && docModel.has_value()) {
                pendingDocs.reserve(docFiles.size());
                for (const auto &df : docFiles) {
                    if (m_stop.load() || isPaused()) break;
                    if (!m_store.isDocumentUpToDate(df.path, df.mtime, df.size, docModel->id)) {
                        pendingDocs.push_back(df);
                    }
                }
            }
        }

        const std::size_t totalPending = pendingImages.size() + pendingVideos.size() + pendingAudio.size() + pendingDocs.size();
        m_totalCandidates.store(static_cast<int>(imageFiles.size() + videoFiles.size() + audioFiles.size()));
        m_skippedDirsCount.store(static_cast<int>(advice.skippedDirs.size()));
        m_queueRemaining.store(static_cast<int>(totalPending));
        qCInfo(KDE_VISUAL_SEARCH) << "Smart scan:" << imageFiles.size() << "images,"
                                  << videoFiles.size() << "videos," << audioFiles.size() << "audio,"
                                  << advice.skippedDirs.size() << "dirs skipped,"
                                  << advice.skippedQaFiles << "QA sheets skipped,"
                                  << advice.skippedRawDuplicates << "RAW/ready/webp dups skipped,"
                                  << pendingImages.size() << "images +" << pendingVideos.size() << "videos +"
                                  << pendingAudio.size() << "audio to index,"
                                  << m_store.count() << "images +" << m_store.countByKind(PhotoKind::Video) << "videos +"
                                  << m_store.countByKind(PhotoKind::Audio) << "audio cached";

        struct FolderProbe {
            int total = 0;
            int noise = 0;
            bool skipRest = false;
            bool disabled = false;
            bool initialized = false;
        };
        std::unordered_map<std::string, FolderProbe> dirProbes;

        const QString workerBin = resolveWorkerBinary();
        constexpr int kWorkerRecycleBatch = 1000; // Recycle isolated worker every 1000 items or if worker RSS > 1400 MiB.
        constexpr qint64 kWorkerMaxRssMb = 1400;

        std::unique_ptr<QProcess> workerProc;
        int processedInCurrentWorker = 0;
        qint64 lastWorkerRssMb = 0;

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
            lastWorkerRssMb = 0;
        };

        auto ensureWorker = [&]() -> bool {
            if (workerBin.isEmpty()) return false;
            if (workerProc && workerProc->state() == QProcess::Running
                && processedInCurrentWorker < kWorkerRecycleBatch
                && lastWorkerRssMb < kWorkerMaxRssMb) {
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
            lastWorkerRssMb = 0;
            return true;
        };

        std::size_t done = 0;
        for (const auto &cf : pendingImages) {
            if (m_stop.load() || isPaused()) break;

            const QString &path = cf.path;
            const auto slash = path.lastIndexOf(QLatin1Char('/'));
            const QString parentDir = (slash > 0) ? path.left(slash) : QStringLiteral("/");
            const std::string dirKey = parentDir.toUtf8().toStdString();
            auto &probe = dirProbes[dirKey];
            if (!probe.initialized) {
                probe.initialized = true;
                if (topLevelDirs.count(dirKey) > 0 || m_store.hasNonNoiseInDir(parentDir)) {
                    probe.disabled = true;
                }
            }

            const int64_t mtime = cf.mtime;
            const int64_t fsize = cf.size;

            if (probe.skipRest) {
                ++done;
                m_queueRemaining.store(static_cast<int>(totalPending - done));
                continue;
            }

            // Compute fast hash ONCE in daemon for O(1) rename/copy reuse, then pass it to worker so it's never hashed twice!
            const QString fastHash = computeFastFileHash(path, fsize);
            if (!fastHash.isEmpty()) {
                if (const auto reused = m_store.lookupByHash(fastHash, fsize)) {
                    PhotoMeta meta{path, mtime, fsize, 0, 0, reused->second, fastHash, 0};
                    m_store.upsert(meta, reused->first, m_engine.modelName());
                    ++done;
                    m_queueRemaining.store(static_cast<int>(totalPending - done));
                    continue;
                }
            }

            if (ensureWorker()) {
                QJsonObject reqObj;
                reqObj.insert(QStringLiteral("path"), path);
                reqObj.insert(QStringLiteral("media"), QStringLiteral("image"));
                reqObj.insert(QStringLiteral("mtime"), static_cast<qint64>(mtime));
                reqObj.insert(QStringLiteral("size"), static_cast<qint64>(fsize));
                if (!fastHash.isEmpty()) reqObj.insert(QStringLiteral("hash"), fastHash);
                const QByteArray reqLine = QJsonDocument(reqObj).toJson(QJsonDocument::Compact) + '\n';
                workerProc->write(reqLine);
                workerProc->waitForBytesWritten(3000);

                QByteArray respLine;
                const int imgTimeoutMs = (processedInCurrentWorker == 0) ? 60'000 : 25'000;
                const QDateTime deadline = QDateTime::currentDateTimeUtc().addMSecs(imgTimeoutMs);
                bool gotLine = false;
                while (!m_stop.load() && !isPaused() && QDateTime::currentDateTimeUtc() < deadline) {
                    if (workerProc->canReadLine()) {
                        respLine = workerProc->readLine().trimmed();
                        gotLine = true;
                        break;
                    }
                    if (workerProc->state() != QProcess::Running) break;
                    workerProc->waitForReadyRead(250);
                }

                if (m_stop.load() || isPaused()) break;

                if (!gotLine) {
                    qCWarning(KDE_VISUAL_SEARCH) << "Isolated worker crashed/timed out on" << path << "— marking skipped and recycling worker";
                    m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                    stopWorker();
                } else {
                    ++processedInCurrentWorker;
                    const QJsonObject obj = QJsonDocument::fromJson(respLine).object();
                    lastWorkerRssMb = obj.value(QStringLiteral("rssMb")).toInteger(lastWorkerRssMb);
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
                            PhotoMeta meta{path, mtime, fsize, w, h, kind, hStr.isEmpty() ? fastHash : hStr, 0};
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
                    } else if (obj.value(QStringLiteral("fatalEnv")).toBool()) {
                        m_modelsMissing.store(true);
                        qCWarning(KDE_VISUAL_SEARCH) << "Fatal worker environment error — stopping batch without poisoning DB:"
                                                     << obj.value(QStringLiteral("error")).toString();
                        break;
                    } else if (obj.value(QStringLiteral("skip")).toBool(true)) {
                        m_store.markSkipped(path, mtime, fsize, m_engine.modelName());
                    }
                }
            } else {
                qCWarning(KDE_VISUAL_SEARCH) << "Worker binary unavailable — aborting image batch without poisoning DB";
                break;
            }

            ++done;
            m_queueRemaining.store(static_cast<int>(totalPending - done));
        }

        // Index videos when not blocked by power policy (explicit Resume() overrides battery pause).
        for (const auto &vf : pendingVideos) {
            if (m_stop.load() || isPaused()) break;

            if (ensureWorker()) {
                QJsonObject reqObj;
                reqObj.insert(QStringLiteral("path"), vf.path);
                reqObj.insert(QStringLiteral("media"), QStringLiteral("video"));
                reqObj.insert(QStringLiteral("mtime"), static_cast<qint64>(vf.mtime));
                reqObj.insert(QStringLiteral("size"), static_cast<qint64>(vf.size));
                const QByteArray reqLine = QJsonDocument(reqObj).toJson(QJsonDocument::Compact) + '\n';
                workerProc->write(reqLine);
                workerProc->waitForBytesWritten(3000);

                QByteArray respLine;
                const QDateTime deadline = QDateTime::currentDateTimeUtc().addMSecs(45'000);
                bool gotLine = false;
                while (!m_stop.load() && !isPaused() && QDateTime::currentDateTimeUtc() < deadline) {
                    if (workerProc->canReadLine()) {
                        respLine = workerProc->readLine().trimmed();
                        gotLine = true;
                        break;
                    }
                    if (workerProc->state() != QProcess::Running) break;
                    workerProc->waitForReadyRead(250);
                }

                if (m_stop.load() || isPaused()) break;

                if (!gotLine) {
                    qCWarning(KDE_VISUAL_SEARCH) << "Isolated worker crashed/timed out on video" << vf.path << "— skipping";
                    m_store.markVideoSkipped(vf.path, vf.mtime, vf.size, m_engine.modelName());
                    stopWorker();
                } else {
                    processedInCurrentWorker += 12; // Count each video as ~12 frames toward worker recycle budget
                    const QJsonObject obj = QJsonDocument::fromJson(respLine).object();
                    lastWorkerRssMb = obj.value(QStringLiteral("rssMb")).toInteger(lastWorkerRssMb);
                    if (obj.value(QStringLiteral("ok")).toBool()) {
                        std::vector<VideoKeyframe> kfs;
                        const QJsonArray fArr = obj.value(QStringLiteral("frames")).toArray();
                        kfs.reserve(static_cast<std::size_t>(fArr.size()));
                        for (const QJsonValue &fv : fArr) {
                            const QJsonObject fo = fv.toObject();
                            QuantizedEmbedding qe;
                            if (decodeWorkerEmbedding(fo, qe)) {
                                kfs.push_back(VideoKeyframe{fo.value(QStringLiteral("t")).toInt(0), qe});
                            }
                        }
                        std::vector<SpeechSegment> speechSegs;
                        const QJsonArray sArr = obj.value(QStringLiteral("speech")).toArray();
                        speechSegs.reserve(static_cast<std::size_t>(sArr.size()));
                        for (const QJsonValue &sv : sArr) {
                            const QJsonObject so = sv.toObject();
                            const QString stxt = so.value(QStringLiteral("text")).toString().simplified();
                            if (!stxt.isEmpty()) {
                                speechSegs.push_back(SpeechSegment{so.value(QStringLiteral("t")).toInt(0), stxt});
                            }
                        }
                        if (!kfs.empty() || !speechSegs.empty()) {
                            const QString vDev = obj.value(QStringLiteral("visionDevice")).toString();
                            if (!vDev.isEmpty()) {
                                std::lock_guard<std::mutex> lk(m_metaMutex);
                                m_lastWorkerVisionDevice = vDev.toStdString();
                            }
                            PhotoMeta vm;
                            vm.path = vf.path;
                            vm.mtime = vf.mtime;
                            vm.size = vf.size;
                            vm.width = obj.value(QStringLiteral("w")).toInt(0);
                            vm.height = obj.value(QStringLiteral("h")).toInt(0);
                            vm.durationSec = obj.value(QStringLiteral("durationSec")).toInt(0);
                            vm.kind = PhotoKind::Video;
                            vm.hash = obj.value(QStringLiteral("hash")).toString();
                            m_store.upsertVideo(vm, kfs, m_engine.modelName(), speechSegs);
                        } else {
                            m_store.markVideoSkipped(vf.path, vf.mtime, vf.size, m_engine.modelName());
                        }
                    } else if (obj.value(QStringLiteral("fatalEnv")).toBool()) {
                        qCWarning(KDE_VISUAL_SEARCH) << "Video indexing unavailable in current build — leaving videos unskipped:"
                                                     << obj.value(QStringLiteral("error")).toString();
                        break;
                    } else if (obj.value(QStringLiteral("skip")).toBool(true)) {
                        m_store.markVideoSkipped(vf.path, vf.mtime, vf.size, m_engine.modelName());
                    }
                }
            } else {
                break;
            }

            ++done;
            m_queueRemaining.store(static_cast<int>(totalPending - done));
        }

        // Index audio / voice recordings via TinyASR speech-to-text (timestamps + snippets in FTS5).
        for (const auto &af : pendingAudio) {
            if (m_stop.load() || isPaused()) break;

            if (processedInCurrentWorker >= kWorkerRecycleBatch || lastWorkerRssMb > kWorkerMaxRssMb) {
                stopWorker();
            }

            if (ensureWorker()) {
                QJsonObject reqObj;
                reqObj.insert(QStringLiteral("path"), af.path);
                reqObj.insert(QStringLiteral("media"), QStringLiteral("audio"));
                reqObj.insert(QStringLiteral("mtime"), static_cast<qint64>(af.mtime));
                reqObj.insert(QStringLiteral("size"), static_cast<qint64>(af.size));
                const QByteArray reqLine = QJsonDocument(reqObj).toJson(QJsonDocument::Compact) + '\n';
                workerProc->write(reqLine);
                workerProc->waitForBytesWritten(3000);

                QByteArray respLine;
                const QDateTime deadline = QDateTime::currentDateTimeUtc().addMSecs(45'000);
                bool gotLine = false;
                while (!m_stop.load() && !isPaused() && QDateTime::currentDateTimeUtc() < deadline) {
                    if (workerProc->canReadLine()) {
                        respLine = workerProc->readLine().trimmed();
                        gotLine = true;
                        break;
                    }
                    if (workerProc->state() != QProcess::Running) break;
                    workerProc->waitForReadyRead(250);
                }
                if (m_stop.load() || isPaused()) break;

                if (!gotLine) {
                    qCWarning(KDE_VISUAL_SEARCH) << "Isolated worker timed out on audio" << af.path << "— skipping";
                    m_store.markVideoSkipped(af.path, af.mtime, af.size, m_engine.modelName());
                    stopWorker();
                } else {
                    processedInCurrentWorker += 4;
                    const QJsonObject obj = QJsonDocument::fromJson(respLine).object();
                    lastWorkerRssMb = obj.value(QStringLiteral("rssMb")).toInteger(lastWorkerRssMb);
                    if (obj.value(QStringLiteral("ok")).toBool()) {
                        std::vector<SpeechSegment> speechSegs;
                        const QJsonArray sArr = obj.value(QStringLiteral("speech")).toArray();
                        speechSegs.reserve(static_cast<std::size_t>(sArr.size()));
                        for (const QJsonValue &sv : sArr) {
                            const QJsonObject so = sv.toObject();
                            const QString stxt = so.value(QStringLiteral("text")).toString().simplified();
                            if (!stxt.isEmpty()) {
                                speechSegs.push_back(SpeechSegment{so.value(QStringLiteral("t")).toInt(0), stxt});
                            }
                        }
                        if (!speechSegs.empty()) {
                            PhotoMeta am;
                            am.path = af.path;
                            am.mtime = af.mtime;
                            am.size = af.size;
                            am.durationSec = obj.value(QStringLiteral("durationSec")).toInt(0);
                            am.kind = PhotoKind::Audio;
                            am.hash = obj.value(QStringLiteral("hash")).toString();
                            m_store.upsertVideo(am, {}, m_engine.modelName(), speechSegs);
                        } else {
                            m_store.markVideoSkipped(af.path, af.mtime, af.size, m_engine.modelName());
                        }
                    } else if (obj.value(QStringLiteral("fatalEnv")).toBool()) {
                        qCWarning(KDE_VISUAL_SEARCH) << "Audio speech indexing unavailable — leaving audio unskipped:"
                                                     << obj.value(QStringLiteral("error")).toString();
                        break;
                    } else if (obj.value(QStringLiteral("skip")).toBool(true)) {
                        m_store.markVideoSkipped(af.path, af.mtime, af.size, m_engine.modelName());
                    }
                }
            } else {
                break;
            }

            ++done;
            m_queueRemaining.store(static_cast<int>(totalPending - done));
        }

        // Index opt-in semantic document chunks (`doc_chunks`) in the isolated worker.
        if (wantDocSemantic && docModel.has_value() && !pendingDocs.empty()) {
            for (const auto &df : pendingDocs) {
                if (m_stop.load() || isPaused()) break;

                if (processedInCurrentWorker >= kWorkerRecycleBatch || lastWorkerRssMb > kWorkerMaxRssMb) {
                    stopWorker();
                }

                if (ensureWorker()) {
                    QJsonObject reqObj;
                    reqObj.insert(QStringLiteral("path"), df.path);
                    reqObj.insert(QStringLiteral("media"), QStringLiteral("document"));
                    reqObj.insert(QStringLiteral("mtime"), static_cast<qint64>(df.mtime));
                    reqObj.insert(QStringLiteral("size"), static_cast<qint64>(df.size));
                    const QByteArray reqLine = QJsonDocument(reqObj).toJson(QJsonDocument::Compact) + '\n';
                    workerProc->write(reqLine);
                    workerProc->waitForBytesWritten(3000);

                    QByteArray respLine;
                    const QDateTime deadline = QDateTime::currentDateTimeUtc().addMSecs(45'000);
                    bool gotLine = false;
                    while (!m_stop.load() && !isPaused() && QDateTime::currentDateTimeUtc() < deadline) {
                        if (workerProc->canReadLine()) {
                            respLine = workerProc->readLine().trimmed();
                            gotLine = true;
                            break;
                        }
                        if (workerProc->state() != QProcess::Running) break;
                        workerProc->waitForReadyRead(250);
                    }
                    if (m_stop.load() || isPaused()) break;

                    if (!gotLine) {
                        qCWarning(KDE_VISUAL_SEARCH) << "Isolated worker timed out on document" << df.path << "— skipping";
                        m_store.markDocumentSkipped(df.path, df.mtime, df.size, docModel->id);
                        stopWorker();
                    } else {
                        processedInCurrentWorker += 6;
                        const QJsonObject obj = QJsonDocument::fromJson(respLine).object();
                        lastWorkerRssMb = obj.value(QStringLiteral("rssMb")).toInteger(lastWorkerRssMb);
                        if (obj.value(QStringLiteral("ok")).toBool()) {
                            const QString usedModel = obj.value(QStringLiteral("model")).toString();
                            const std::string modelStr = usedModel.isEmpty() ? docModel->id : usedModel.toStdString();
                            const QJsonArray cArr = obj.value(QStringLiteral("chunks")).toArray();
                            std::vector<DocChunkInput> chunks;
                            chunks.reserve(static_cast<std::size_t>(cArr.size()));
                            for (const QJsonValue &cv : cArr) {
                                const QJsonObject co = cv.toObject();
                                DocQuantizedEmbedding qe;
                                if (decodeWorkerDocEmbedding(co, qe)) {
                                    chunks.push_back(DocChunkInput{
                                        co.value(QStringLiteral("idx")).toInt(0),
                                        co.value(QStringLiteral("snippet")).toString(),
                                        std::move(qe),
                                    });
                                }
                            }
                            if (!chunks.empty()) {
                                m_store.upsertDocumentChunks(df.path, df.mtime, df.size, modelStr, chunks);
                            } else {
                                m_store.markDocumentSkipped(df.path, df.mtime, df.size, modelStr);
                            }
                        } else if (obj.value(QStringLiteral("fatalEnv")).toBool()) {
                            qCWarning(KDE_VISUAL_SEARCH) << "Document embedding unavailable — stopping doc batch:"
                                                         << obj.value(QStringLiteral("error")).toString();
                            break;
                        } else if (obj.value(QStringLiteral("skip")).toBool(true)) {
                            m_store.markDocumentSkipped(df.path, df.mtime, df.size, docModel->id);
                        }
                    }
                } else {
                    break;
                }

                ++done;
                m_queueRemaining.store(static_cast<int>(totalPending - done));
            }
        }

        // Always terminate the worker immediately when the batch finishes -> 0 MB vision RAM kept in idle!
        stopWorker();
        qCInfo(KDE_VISUAL_SEARCH) << "Background indexing finished. Total indexed:"
                                  << m_store.count() << "images +" << m_store.videoCount()
                                  << "videos (" << m_store.videoFrameCount() << "keyframes)";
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

std::vector<DocSearchHit> SearchService::searchDocumentsSync(const QString &query,
                                                             int limit,
                                                             float minScore,
                                                             const QString &folderPrefix)
{
    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty() || m_store.documentChunkCount() == 0) {
        return {};
    }
    std::string err;
    const auto qVec = m_docEmbedder.encodeQuery(trimmed, &err);
    if (!qVec.has_value()) {
        if (!err.empty()) {
            qCWarning(KDE_VISUAL_SEARCH) << "Document query embed failed:" << QString::fromStdString(err);
        }
        return {};
    }
    const DocQuantizedEmbedding qEmb = DocQuantizedEmbedding::quantize(*qVec);
    return m_store.searchDocuments(qEmb, folderPrefix, std::clamp(limit, 1, 200), minScore);
}

QString SearchService::SearchDocumentsJson(const QString &query,
                                           const QString &folderPrefix,
                                           int limit,
                                           double minScore)
{
    QJsonArray arr;
    const auto hits = searchDocumentsSync(query, limit > 0 ? limit : 40, static_cast<float>(minScore), folderPrefix);
    for (const auto &h : hits) {
        QJsonObject o;
        o.insert(QStringLiteral("path"), h.path);
        o.insert(QStringLiteral("score"), static_cast<double>(h.score));
        o.insert(QStringLiteral("chunkIdx"), h.chunkIdx);
        o.insert(QStringLiteral("snippet"), h.snippet);
        o.insert(QStringLiteral("mtime"), static_cast<qint64>(h.mtime));
        arr.append(o);
    }
    QMetaObject::invokeMethod(&m_idleTimer, qOverload<>(&QTimer::start), Qt::QueuedConnection);
    return QString::fromUtf8(QJsonDocument(arr).toJson(QJsonDocument::Compact));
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
            if (h.matchedTimestampSec >= 0) {
                o.insert(QStringLiteral("timestampSec"), h.matchedTimestampSec);
            }
            if (h.matchedBySpeech) {
                o.insert(QStringLiteral("matchSource"), QStringLiteral("speech"));
                if (!h.matchedSnippet.isEmpty()) {
                    o.insert(QStringLiteral("snippet"), h.matchedSnippet);
                }
            }
            if (h.meta.durationSec > 0) {
                o.insert(QStringLiteral("durationSec"), h.meta.durationSec);
            }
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

    // Unindexed reference image: run isolated worker on the bounded QThreadPool via D-Bus delayed reply
    // (prevents both main-loop blocking, use-after-free on daemon shutdown, and fork/CPU DoS).
    if (calledFromDBus() && QFileInfo::exists(cleanPath)) {
        setDelayedReply(true);
        const QDBusMessage reqMsg = message();
        const QDBusConnection conn = connection();
        const QString workerBin = resolveWorkerBinary();
        QPointer<SearchService> self(this);
        m_dbusPool.start([self, cleanPath, workerBin, reqMsg, conn, buildHitsJson]() {
            QString result = QStringLiteral("[]");
            if (self && !workerBin.isEmpty()) {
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
                        if (self && obj.value(QStringLiteral("ok")).toBool() && decodeWorkerEmbedding(obj, qtmp)) {
                            result = buildHitsJson(qtmp);
                        }
                    }
                }
            }
            conn.send(reqMsg.createReply(result));
        });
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
        m_dbusPool.start([compute, reqMsg, conn]() {
            conn.send(reqMsg.createReply(compute()));
        });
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
        m_dbusPool.start([compute, reqMsg, conn]() {
            conn.send(reqMsg.createReply(compute()));
        });
        return {};
    }
    return compute();
}

QString SearchService::StatusJson()
{
    QJsonObject kinds;
    kinds.insert(QStringLiteral("photo"), static_cast<qint64>(m_store.countByKind(PhotoKind::Photo)));
    kinds.insert(QStringLiteral("video"), static_cast<qint64>(m_store.countByKind(PhotoKind::Video)));
    kinds.insert(QStringLiteral("audio"), static_cast<qint64>(m_store.countByKind(PhotoKind::Audio)));
    kinds.insert(QStringLiteral("infographic"), static_cast<qint64>(m_store.countByKind(PhotoKind::Infographic)));
    kinds.insert(QStringLiteral("screenshot"), static_cast<qint64>(m_store.countByKind(PhotoKind::Screenshot)));
    kinds.insert(QStringLiteral("document"), static_cast<qint64>(m_store.countByKind(PhotoKind::Document)));
    kinds.insert(QStringLiteral("texture"), static_cast<qint64>(m_store.countByKind(PhotoKind::TextureNoise)));

    QJsonArray backendsArr;
    for (const auto &bi : KdeInference::Engine::listBackends()) {
        QStringList devNames;
        for (const auto d : bi.devices) {
            devNames.append(QString::fromLatin1(KdeInference::deviceKindName(d)));
        }
        backendsArr.append(QStringLiteral("%1 (%2)").arg(QString::fromStdString(bi.id), devNames.join(QStringLiteral("/"))));
    }

    reloadLocalAiConfig();
    const bool paused = isPaused();
    QString pauseReason;
    if (m_userPaused.load()) {
        pauseReason = QStringLiteral("user");
    } else if (isBatteryPaused() && !m_userForcedResume.load()) {
        pauseReason = QStringLiteral("battery");
    } else if (isPowerSaverPaused() && !m_userForcedResume.load()) {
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
    obj.insert(QStringLiteral("indexedVideos"), static_cast<qint64>(m_store.countByKind(PhotoKind::Video)));
    obj.insert(QStringLiteral("indexedAudio"), static_cast<qint64>(m_store.countByKind(PhotoKind::Audio)));
    obj.insert(QStringLiteral("indexedVideoFrames"), static_cast<qint64>(m_store.videoFrameCount()));
    obj.insert(QStringLiteral("indexedDocuments"), static_cast<qint64>(m_store.documentCount()));
    obj.insert(QStringLiteral("indexedDocChunks"), static_cast<qint64>(m_store.documentChunkCount()));
    obj.insert(QStringLiteral("docModelAvailable"), TextEmbedder::resolveInstalledModel().has_value());
    obj.insert(QStringLiteral("docSemanticEnabled"), isDocumentSemanticIndexingEnabled());
    obj.insert(QStringLiteral("dbSizeBytes"), dbFi.exists() ? dbFi.size() : 0);
    obj.insert(QStringLiteral("totalCandidates"), m_totalCandidates.load());
    obj.insert(QStringLiteral("skippedDirsCount"), m_skippedDirsCount.load());
    obj.insert(QStringLiteral("kinds"), kinds);
    obj.insert(QStringLiteral("modelsMissing"), m_modelsMissing.load());
    obj.insert(QStringLiteral("availableBackends"), backendsArr);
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
