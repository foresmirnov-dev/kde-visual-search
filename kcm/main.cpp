/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "model_catalog.h"

#include <KFormat>
#include <KIO/CommandLauncherJob>
#include <KLocalizedString>
#include <KPluginFactory>
#include <KPluginMetaData>
#include <KQuickConfigModule>

#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusPendingCall>
#include <QDBusPendingCallWatcher>
#include <QDBusPendingReply>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QRegularExpression>
#include <QSettings>
#include <QStandardPaths>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

#include <algorithm>

class KCMSmartSearch : public KQuickConfigModule
{
    Q_OBJECT
    Q_PROPERTY(bool serviceAvailable READ serviceAvailable NOTIFY statusChanged)
    Q_PROPERTY(bool modelsMissing READ modelsMissing NOTIFY statusChanged)
    Q_PROPERTY(bool indexing READ indexing NOTIFY statusChanged)
    Q_PROPERTY(bool paused READ paused NOTIFY statusChanged)
    Q_PROPERTY(QString pauseReason READ pauseReason NOTIFY statusChanged)
    Q_PROPERTY(qint64 indexedCount READ indexedCount NOTIFY statusChanged)
    Q_PROPERTY(qint64 indexedVideos READ indexedVideos NOTIFY statusChanged)
    Q_PROPERTY(qint64 indexedAudio READ indexedAudio NOTIFY statusChanged)
    Q_PROPERTY(qint64 indexedDocuments READ indexedDocuments NOTIFY statusChanged)
    Q_PROPERTY(qint64 indexedDocChunks READ indexedDocChunks NOTIFY statusChanged)
    Q_PROPERTY(qint64 queueRemaining READ queueRemaining NOTIFY statusChanged)
    Q_PROPERTY(QString formattedDbSize READ formattedDbSize NOTIFY statusChanged)
    Q_PROPERTY(QString deviceLabel READ deviceLabel NOTIFY statusChanged)
    Q_PROPERTY(QString kindsSummary READ kindsSummary NOTIFY statusChanged)
    Q_PROPERTY(QStringList includeFolders READ includeFolders NOTIFY advisorChanged)
    Q_PROPERTY(QVariantList topDirs READ topDirs NOTIFY advisorChanged)
    Q_PROPERTY(QVariantList skippedDirs READ skippedDirs NOTIFY advisorChanged)
    Q_PROPERTY(int skippedDirsTotal READ skippedDirsTotal NOTIFY advisorChanged)
    Q_PROPERTY(bool ocrEnabled READ ocrEnabled WRITE setOcrEnabled NOTIFY ocrChanged)
    Q_PROPERTY(bool docSemanticEnabled READ docSemanticEnabled WRITE setDocSemanticEnabled NOTIFY docConfigChanged)

    // Local model status & in-KCM downloader properties
    Q_PROPERTY(bool localAiKcmInstalled READ localAiKcmInstalled CONSTANT)
    Q_PROPERTY(QVariantList modelEntries READ modelEntries NOTIFY modelsChanged)
    Q_PROPERTY(bool hasMissingDownloadableModels READ hasMissingDownloadableModels NOTIFY modelsChanged)
    Q_PROPERTY(bool downloadingModels READ downloadingModels NOTIFY downloadChanged)
    Q_PROPERTY(double downloadProgress READ downloadProgress NOTIFY downloadChanged)
    Q_PROPERTY(QString downloadStatusText READ downloadStatusText NOTIFY downloadChanged)
    Q_PROPERTY(QString downloadError READ downloadError NOTIFY downloadChanged)

public:
    explicit KCMSmartSearch(QObject *parent, const KPluginMetaData &data)
        : KQuickConfigModule(parent, data)
    {
        const QString userLocaleDir = QDir::homePath() + QStringLiteral("/.local/share/locale");
        if (QDir(userLocaleDir).exists()) {
            KLocalizedString::addDomainLocaleDir(QByteArrayLiteral("kcm_smartsearch"), userLocaleDir);
        }
        setButtons(KQuickConfigModule::NoAdditionalButton);
        m_localAiKcmInstalled = detectLocalAiKcmInstalled();
        loadOcrConfig();
        loadDocSemanticConfig();
        refreshModels();
        refreshStatus();
        refreshAdvisor();
    }

    ~KCMSmartSearch() override
    {
        if (m_downloadProc && m_downloadProc->state() != QProcess::NotRunning) {
            m_downloadCancelled = true;
            m_downloadProc->terminate();
            if (!m_downloadProc->waitForFinished(1500)) {
                m_downloadProc->kill();
                m_downloadProc->waitForFinished(500);
            }
        }
    }

    bool serviceAvailable() const { return m_serviceAvailable; }
    bool modelsMissing() const { return m_daemonModelsMissing || m_localRequiredMissing; }
    bool indexing() const { return m_indexing; }
    bool paused() const { return m_paused; }
    QString pauseReason() const { return m_pauseReason; }
    qint64 indexedCount() const { return m_indexedCount; }
    qint64 indexedVideos() const { return m_indexedVideos; }
    qint64 indexedAudio() const { return m_indexedAudio; }
    qint64 indexedDocuments() const { return m_indexedDocuments; }
    qint64 indexedDocChunks() const { return m_indexedDocChunks; }
    qint64 queueRemaining() const { return m_queueRemaining; }
    QString formattedDbSize() const { return m_formattedDbSize; }
    QString deviceLabel() const { return m_deviceLabel; }
    QString kindsSummary() const { return m_kindsSummary; }
    QStringList includeFolders() const { return m_includeFolders; }
    QVariantList topDirs() const { return m_topDirs; }
    QVariantList skippedDirs() const { return m_skippedDirs; }
    int skippedDirsTotal() const { return m_skippedDirsTotal; }
    bool ocrEnabled() const { return m_ocrEnabled; }
    bool docSemanticEnabled() const { return m_docSemanticEnabled; }

    bool localAiKcmInstalled() const { return m_localAiKcmInstalled; }
    QVariantList modelEntries() const { return m_modelEntries; }
    bool hasMissingDownloadableModels() const { return m_hasMissingDownloadableModels; }
    bool downloadingModels() const { return m_downloadingModels; }
    double downloadProgress() const { return m_downloadProgress; }
    QString downloadStatusText() const { return m_downloadStatusText; }
    QString downloadError() const { return m_downloadError; }

    void setOcrEnabled(bool enabled)
    {
        if (m_ocrEnabled == enabled) return;
        m_ocrEnabled = enabled;
        const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
            + QStringLiteral("/kfilemetadata-ai-ocrrc");
        QSettings st(cfgPath, QSettings::IniFormat);
        st.setValue(QStringLiteral("General/Enabled"), enabled);
        st.sync();
        Q_EMIT ocrChanged();
    }

    void setDocSemanticEnabled(bool enabled)
    {
        if (m_docSemanticEnabled == enabled) return;
        m_docSemanticEnabled = enabled;
        const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
            + QStringLiteral("/kde-visual-searchrc");
        QSettings st(cfgPath, QSettings::IniFormat);
        st.setValue(QStringLiteral("Documents/SemanticIndexing"), enabled);
        st.sync();
        Q_EMIT docConfigChanged();
        if (enabled && m_serviceAvailable) {
            reindex();
        }
    }

    Q_INVOKABLE void refreshModels()
    {
        const auto summary = KdeVisualSearch::inspectLocalModels();
        const KFormat fmt;
        QVariantList entries;
        entries.reserve(summary.packs.size());

        auto localizedModelName = [](const QString &id, const QString &fallback) -> QString {
            if (id == QLatin1String("siglip2")) {
                return i18nc("@label local AI model name", "SigLIP 2 Vision/Text");
            }
            if (id == QLatin1String("tinyasr")) {
                return i18nc("@label local AI model name", "TinyASR Speech");
            }
            if (id == QLatin1String("ppocr")) {
                return i18nc("@label local AI model name", "PP-OCR");
            }
            if (id == QLatin1String("doc_embed")) {
                return i18nc("@label local AI model name", "Document Embeddings");
            }
            return fallback;
        };

        for (const auto &p : summary.packs) {
            QVariantMap m;
            m.insert(QStringLiteral("id"), p.id);
            m.insert(QStringLiteral("name"), localizedModelName(p.id, p.name));
            m.insert(QStringLiteral("installed"), p.installed);
            m.insert(QStringLiteral("required"), p.required);
            m.insert(QStringLiteral("downloadable"), p.downloadable);
            m.insert(QStringLiteral("downloadArg"), p.downloadArg);
            m.insert(QStringLiteral("statusText"),
                     p.installed
                         ? i18nc("@info model installed status with disk size",
                                 "Installed · %1",
                                 fmt.formatByteSize(p.installedBytes, 0))
                         : i18nc("@info model not installed status with approximate download size",
                                 "Not installed · ~%1",
                                 fmt.formatByteSize(p.estimatedBytes, 0)));
            entries.append(m);
        }

        const bool prevRequiredMissing = m_localRequiredMissing;
        m_modelEntries = std::move(entries);
        m_localRequiredMissing = summary.anyRequiredMissing;
        m_hasMissingDownloadableModels = summary.anyDownloadableMissing;
        Q_EMIT modelsChanged();
        if (prevRequiredMissing != m_localRequiredMissing) {
            Q_EMIT statusChanged();
        }
    }

    Q_INVOKABLE void startModelDownload(const QString &mode = QStringLiteral("--all"))
    {
        if (m_downloadingModels) return;

        // Strict allowlist of script flags
        QString safeMode = QStringLiteral("--all");
        if (mode == QLatin1String("--vision") || mode == QLatin1String("--speech")
            || mode == QLatin1String("--docs") || mode == QLatin1String("--all")
            || mode == QLatin1String("--all-with-docs")) {
            safeMode = mode;
        }

        const QString scriptPath = KdeVisualSearch::resolveDownloadModelsScript();
        if (scriptPath.isEmpty()) {
            m_downloadError = i18nc("@info:status", "Model installer script (download-models.sh) was not found.");
            Q_EMIT downloadChanged();
            return;
        }

        m_downloadCancelled = false;
        m_downloadingModels = true;
        m_downloadProgress = 0.0;
        m_currentStep = 0;
        m_totalSteps = 0;
        m_currentFile.clear();
        m_lastFailureLine.clear();
        m_stdoutBuf.clear();
        m_downloadError.clear();
        m_downloadStatusText = i18nc("@info:status", "Starting model download and SHA-256 verification…");
        Q_EMIT downloadChanged();

        if (m_downloadProc) {
            m_downloadProc->deleteLater();
        }
        m_downloadProc = new QProcess(this);
        m_downloadProc->setProcessChannelMode(QProcess::MergedChannels);

        connect(m_downloadProc, &QProcess::readyReadStandardOutput, this, [this]() {
            if (!m_downloadProc) return;
            m_stdoutBuf.append(m_downloadProc->readAllStandardOutput());
            int nl = -1;
            while ((nl = m_stdoutBuf.indexOf('\n')) >= 0) {
                const QString line = QString::fromUtf8(m_stdoutBuf.left(nl)).trimmed();
                m_stdoutBuf.remove(0, nl + 1);
                if (!line.isEmpty()) {
                    parseDownloadOutputLine(line);
                }
            }
        });

        connect(m_downloadProc, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
            if (!m_downloadProc || m_downloadCancelled) return;
            m_downloadingModels = false;
            m_downloadError = i18nc("@info:status", "Failed to start model installer: %1", m_downloadProc->errorString());
            Q_EMIT downloadChanged();
            refreshModels();
        });

        connect(m_downloadProc,
                &QProcess::finished,
                this,
                [this](int exitCode, QProcess::ExitStatus exitStatus) {
                    if (!m_stdoutBuf.isEmpty()) {
                        parseDownloadOutputLine(QString::fromUtf8(m_stdoutBuf).trimmed());
                        m_stdoutBuf.clear();
                    }
                    m_downloadingModels = false;
                    if (m_downloadCancelled) {
                        m_downloadProgress = 0.0;
                        m_downloadStatusText = i18nc("@info:status", "Model download cancelled.");
                        m_downloadError.clear();
                    } else if (exitStatus == QProcess::NormalExit && exitCode == 0) {
                        m_downloadProgress = 1.0;
                        m_downloadStatusText = i18nc("@info:status", "All models downloaded and verified (SHA-256).");
                        m_downloadError.clear();
                    } else {
                        m_downloadError = m_lastFailureLine.isEmpty()
                            ? i18nc("@info:status", "Model download failed (exit code %1).", exitCode)
                            : m_lastFailureLine;
                        m_downloadStatusText.clear();
                    }
                    refreshModels();
                    if (!m_downloadCancelled && exitStatus == QProcess::NormalExit && exitCode == 0 && m_serviceAvailable) {
                        reindex();
                    }
                    Q_EMIT downloadChanged();
                });

        m_downloadProc->start(QStringLiteral("/usr/bin/env"), {QStringLiteral("bash"), scriptPath, safeMode});
    }

    Q_INVOKABLE void cancelModelDownload()
    {
        if (!m_downloadProc || !m_downloadingModels) return;
        m_downloadCancelled = true;
        m_downloadStatusText = i18nc("@info:status", "Cancelling download and cleaning up temporary files…");
        Q_EMIT downloadChanged();
        m_downloadProc->terminate();
        QProcess *proc = m_downloadProc;
        QTimer::singleShot(2500, this, [proc]() {
            if (proc && proc->state() != QProcess::NotRunning) {
                proc->kill();
            }
        });
    }

    Q_INVOKABLE void refreshStatus()
    {
        refreshModels();
        QDBusMessage msg = QDBusMessage::createMethodCall(QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("/org/kde/KdeVisualSearch1"),
                                                          QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("StatusJson"));
        auto *w = new QDBusPendingCallWatcher(QDBusConnection::sessionBus().asyncCall(msg, 2000), this);
        connect(w, &QDBusPendingCallWatcher::finished, this, [this](QDBusPendingCallWatcher *watcher) {
            watcher->deleteLater();
            QDBusPendingReply<QString> rep = *watcher;
            if (!rep.isValid()) {
                m_serviceAvailable = false;
                Q_EMIT statusChanged();
                return;
            }
            const QJsonObject o = QJsonDocument::fromJson(rep.value().toUtf8()).object();
            m_serviceAvailable = true;
            m_daemonModelsMissing = o.value(QStringLiteral("modelsMissing")).toBool();
            m_indexing = o.value(QStringLiteral("indexing")).toBool();
            m_paused = o.value(QStringLiteral("paused")).toBool();
            m_pauseReason = o.value(QStringLiteral("pauseReason")).toString();
            m_indexedCount = o.value(QStringLiteral("indexedCount")).toInteger();
            m_indexedDocuments = o.value(QStringLiteral("indexedDocuments")).toInteger();
            m_indexedDocChunks = o.value(QStringLiteral("indexedDocChunks")).toInteger();
            m_queueRemaining = o.value(QStringLiteral("queueRemaining")).toInteger();

            const qint64 dbBytes = o.value(QStringLiteral("dbSizeBytes")).toInteger();
            m_formattedDbSize = KFormat().formatByteSize(dbBytes);

            auto formatDeviceLabel = [](const QString &raw) -> QString {
                if (raw.isEmpty()) return {};
                const auto colon = raw.indexOf(QLatin1Char(':'));
                if (colon <= 0) return raw;
                QString backend = raw.left(colon).trimmed();
                const QString dev = raw.mid(colon + 1).trimmed();
                if (backend.compare(QLatin1String("openvino"), Qt::CaseInsensitive) == 0) {
                    backend = QStringLiteral("OpenVINO");
                } else if (backend.compare(QLatin1String("onnxruntime"), Qt::CaseInsensitive) == 0) {
                    backend = QStringLiteral("ONNX Runtime");
                }
                return dev.isEmpty() ? backend : QStringLiteral("%1 (%2)").arg(backend, dev);
            };
            const QString vDev = formatDeviceLabel(o.value(QStringLiteral("visionDevice")).toString());
            const QString tDev = formatDeviceLabel(o.value(QStringLiteral("textDevice")).toString());
            QStringList availBackends;
            for (const QJsonValue &bv : o.value(QStringLiteral("availableBackends")).toArray()) {
                availBackends.append(bv.toString());
            }
            if (!vDev.isEmpty()) {
                m_deviceLabel = vDev;
            } else if (!tDev.isEmpty()) {
                m_deviceLabel = tDev;
            } else if (!availBackends.isEmpty()) {
                m_deviceLabel = i18nc("@info", "Idle · ready: %1", availBackends.join(QStringLiteral(", ")));
            } else {
                m_deviceLabel = i18nc("@info", "Idle (worker unloaded)");
            }

            const QJsonObject k = o.value(QStringLiteral("kinds")).toObject();
            m_indexedVideos = o.value(QStringLiteral("indexedVideos")).toInteger(k.value(QStringLiteral("video")).toInteger());
            m_indexedAudio = o.value(QStringLiteral("indexedAudio")).toInteger(k.value(QStringLiteral("audio")).toInteger());
            m_kindsSummary = i18nc("@info breakdown of indexed visual/media items",
                                   "Photos: %1 · Graphics: %2 · Videos: %3 · Audio: %4 · Screenshots: %5 · Document scans: %6",
                                   k.value(QStringLiteral("photo")).toInteger(),
                                   k.value(QStringLiteral("infographic")).toInteger(),
                                   m_indexedVideos,
                                   m_indexedAudio,
                                   k.value(QStringLiteral("screenshot")).toInteger(),
                                   k.value(QStringLiteral("document")).toInteger());
            Q_EMIT statusChanged();
        });
    }

    Q_INVOKABLE void refreshAdvisor()
    {
        QDBusMessage msg = QDBusMessage::createMethodCall(QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("/org/kde/KdeVisualSearch1"),
                                                          QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("AdvisorJson"));
        auto *w = new QDBusPendingCallWatcher(QDBusConnection::sessionBus().asyncCall(msg, 10'000), this);
        connect(w, &QDBusPendingCallWatcher::finished, this, [this](QDBusPendingCallWatcher *watcher) {
            watcher->deleteLater();
            QDBusPendingReply<QString> rep = *watcher;
            if (!rep.isValid()) return;

            const QJsonObject o = QJsonDocument::fromJson(rep.value().toUtf8()).object();
            const QString home = QDir::homePath();
            auto pretty = [&home](QString p) {
                if (p.startsWith(home)) p.replace(0, home.size(), QStringLiteral("~"));
                return p;
            };

            m_includeFolders.clear();
            for (const QJsonValue &v : o.value(QStringLiteral("includeFolders")).toArray()) {
                m_includeFolders.append(pretty(v.toString()));
            }

            m_topDirs.clear();
            for (const QJsonValue &v : o.value(QStringLiteral("topDirs")).toArray()) {
                const QJsonObject item = v.toObject();
                QVariantMap m;
                m.insert(QStringLiteral("path"), item.value(QStringLiteral("path")).toString());
                m.insert(QStringLiteral("displayPath"), pretty(item.value(QStringLiteral("path")).toString()));
                m.insert(QStringLiteral("count"), item.value(QStringLiteral("count")).toInt());
                m_topDirs.append(m);
            }

            m_skippedDirs.clear();
            for (const QJsonValue &v : o.value(QStringLiteral("skippedDirs")).toArray()) {
                const QJsonObject item = v.toObject();
                QVariantMap m;
                m.insert(QStringLiteral("displayPath"), pretty(item.value(QStringLiteral("path")).toString()));
                m.insert(QStringLiteral("reason"), item.value(QStringLiteral("reason")).toString());
                m_skippedDirs.append(m);
            }
            m_skippedDirsTotal = o.value(QStringLiteral("skippedDirsCount")).toInt();
            Q_EMIT advisorChanged();
        });
    }

    Q_INVOKABLE void togglePause()
    {
        const QString method = m_paused ? QStringLiteral("Resume") : QStringLiteral("Pause");
        QDBusMessage msg = QDBusMessage::createMethodCall(QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("/org/kde/KdeVisualSearch1"),
                                                          QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          method);
        auto *w = new QDBusPendingCallWatcher(QDBusConnection::sessionBus().asyncCall(msg, 2000), this);
        connect(w, &QDBusPendingCallWatcher::finished, this, [this](QDBusPendingCallWatcher *watcher) {
            watcher->deleteLater();
            refreshStatus();
        });
    }

    Q_INVOKABLE void reindex()
    {
        QDBusMessage msg = QDBusMessage::createMethodCall(QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("/org/kde/KdeVisualSearch1"),
                                                          QStringLiteral("org.kde.KdeVisualSearch1"),
                                                          QStringLiteral("Reindex"));
        QDBusConnection::sessionBus().asyncCall(msg, 2000);
        refreshStatus();
    }

    Q_INVOKABLE void excludeFolder(const QString &folderPath)
    {
        if (folderPath.isEmpty()) return;
        QString norm = QDir::cleanPath(folderPath);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        auto *proc = new QProcess(this);
        connect(proc, &QProcess::errorOccurred, this, [proc](QProcess::ProcessError) {
            proc->deleteLater();
        });
        connect(proc, &QProcess::finished, this, [this, proc](int exitCode, QProcess::ExitStatus exitStatus) {
            proc->deleteLater();
            if (exitStatus == QProcess::NormalExit && exitCode == 0) {
                reindex();
                refreshAdvisor();
            }
        });
        proc->start(QStringLiteral("balooctl6"),
                    {QStringLiteral("config"), QStringLiteral("add"), QStringLiteral("excludeFolders"), norm});
    }

    Q_INVOKABLE void openFileSearchSettings()
    {
        auto *job = new KIO::CommandLauncherJob(QStringLiteral("systemsettings"), {QStringLiteral("kcm_baloofile")});
        job->setDesktopName(QStringLiteral("systemsettings"));
        job->start();
    }

    Q_INVOKABLE void openLocalAiSettings()
    {
        const QString kcmshell = QStandardPaths::findExecutable(QStringLiteral("kcmshell6"));
        if (!kcmshell.isEmpty()) {
            auto *job = new KIO::CommandLauncherJob(kcmshell, {QStringLiteral("kcm_local_ai")});
            job->start();
            return;
        }
        auto *job = new KIO::CommandLauncherJob(QStringLiteral("systemsettings"), {QStringLiteral("kcm_local_ai")});
        job->setDesktopName(QStringLiteral("systemsettings"));
        job->start();
    }

Q_SIGNALS:
    void statusChanged();
    void advisorChanged();
    void ocrChanged();
    void docConfigChanged();
    void modelsChanged();
    void downloadChanged();

private:
    void parseDownloadOutputLine(const QString &line)
    {
        static const QRegularExpression stepRe(QStringLiteral("^\\[STEP\\s+(\\d+)/(\\d+)\\]\\s+(.+)$"));
        static const QRegularExpression progRe(QStringLiteral("^\\[PROGRESS\\]\\s+(\\d+)\\s+(.+)$"));

        const auto sm = stepRe.match(line);
        if (sm.hasMatch()) {
            m_currentStep = sm.captured(1).toInt();
            m_totalSteps = std::max(1, sm.captured(2).toInt());
            m_currentFile = sm.captured(3).trimmed();
            m_downloadProgress = std::clamp(static_cast<double>(m_currentStep - 1) / static_cast<double>(m_totalSteps), 0.0, 1.0);
            m_downloadStatusText = i18nc("@info:status",
                                         "Downloading %1 (%2/%3)…",
                                         m_currentFile,
                                         m_currentStep,
                                         m_totalSteps);
            Q_EMIT downloadChanged();
            return;
        }

        const auto pm = progRe.match(line);
        if (pm.hasMatch()) {
            const int pct = std::clamp(pm.captured(1).toInt(), 0, 100);
            const QString file = pm.captured(2).trimmed();
            if (m_totalSteps > 0 && m_currentStep > 0) {
                const double base = static_cast<double>(m_currentStep - 1);
                m_downloadProgress = std::clamp((base + static_cast<double>(pct) / 100.0) / static_cast<double>(m_totalSteps), 0.0, 1.0);
                m_downloadStatusText = i18nc("@info:status",
                                             "Downloading %1 (%2/%3) — %4%",
                                             file,
                                             m_currentStep,
                                             m_totalSteps,
                                             pct);
            } else {
                m_downloadProgress = static_cast<double>(pct) / 100.0;
                m_downloadStatusText = i18nc("@info:status", "Downloading %1 — %2%", file, pct);
            }
            Q_EMIT downloadChanged();
            return;
        }

        if (line.startsWith(QLatin1String("[OK]"))) {
            const QString rest = line.mid(4).trimmed();
            m_downloadStatusText = i18nc("@info:status", "Verified: %1", rest);
            refreshModels();
            Q_EMIT downloadChanged();
            return;
        }

        if (line.startsWith(QLatin1String("[FAIL]"))) {
            m_lastFailureLine = line.mid(6).trimmed();
        }
    }

    static bool detectLocalAiKcmInstalled()
    {
        const KPluginMetaData meta = KPluginMetaData::findPluginById(
            QStringLiteral("plasma/kcms/systemsettings"), QStringLiteral("kcm_local_ai"));
        if (meta.isValid()) {
            return true;
        }
        const QStringList candidates = {
            QDir::homePath() + QStringLiteral("/.local/lib/qt6/plugins/plasma/kcms/systemsettings/kcm_local_ai.so"),
            QDir::homePath() + QStringLiteral("/.local/lib64/qt6/plugins/plasma/kcms/systemsettings/kcm_local_ai.so"),
            QStringLiteral("/usr/lib/qt6/plugins/plasma/kcms/systemsettings/kcm_local_ai.so"),
            QStringLiteral("/usr/lib64/qt6/plugins/plasma/kcms/systemsettings/kcm_local_ai.so"),
        };
        for (const QString &p : candidates) {
            if (QFileInfo::exists(p)) {
                return true;
            }
        }
        return false;
    }

    void loadOcrConfig()
    {
        const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
            + QStringLiteral("/kfilemetadata-ai-ocrrc");
        QSettings st(cfgPath, QSettings::IniFormat);
        m_ocrEnabled = st.value(QStringLiteral("General/Enabled"), true).toBool();
    }

    void loadDocSemanticConfig()
    {
        const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
            + QStringLiteral("/kde-visual-searchrc");
        QSettings st(cfgPath, QSettings::IniFormat);
        m_docSemanticEnabled = st.value(QStringLiteral("Documents/SemanticIndexing"), false).toBool();
    }

    bool m_serviceAvailable = false;
    bool m_daemonModelsMissing = false;
    bool m_localRequiredMissing = false;
    bool m_indexing = false;
    bool m_paused = false;
    QString m_pauseReason;
    qint64 m_indexedCount = 0;
    qint64 m_indexedVideos = 0;
    qint64 m_indexedAudio = 0;
    qint64 m_indexedDocuments = 0;
    qint64 m_indexedDocChunks = 0;
    qint64 m_queueRemaining = 0;
    QString m_formattedDbSize;
    QString m_deviceLabel;
    QString m_kindsSummary;
    QStringList m_includeFolders;
    QVariantList m_topDirs;
    QVariantList m_skippedDirs;
    int m_skippedDirsTotal = 0;
    bool m_ocrEnabled = true;
    bool m_docSemanticEnabled = false;
    bool m_localAiKcmInstalled = false;

    QVariantList m_modelEntries;
    bool m_hasMissingDownloadableModels = false;
    bool m_downloadingModels = false;
    bool m_downloadCancelled = false;
    double m_downloadProgress = 0.0;
    int m_currentStep = 0;
    int m_totalSteps = 0;
    QString m_currentFile;
    QString m_downloadStatusText;
    QString m_downloadError;
    QString m_lastFailureLine;
    QByteArray m_stdoutBuf;
    QProcess *m_downloadProc = nullptr;
};

K_PLUGIN_CLASS_WITH_JSON(KCMSmartSearch, "kcm_smartsearch.json")

#include "main.moc"
