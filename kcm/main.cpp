/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include <KFormat>
#include <KIO/CommandLauncherJob>
#include <KLocalizedString>
#include <KPluginFactory>
#include <KQuickConfigModule>

#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusPendingCall>
#include <QDBusPendingCallWatcher>
#include <QDBusPendingReply>
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QSettings>
#include <QStandardPaths>
#include <QVariantList>
#include <QVariantMap>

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
    Q_PROPERTY(qint64 queueRemaining READ queueRemaining NOTIFY statusChanged)
    Q_PROPERTY(QString formattedDbSize READ formattedDbSize NOTIFY statusChanged)
    Q_PROPERTY(QString deviceLabel READ deviceLabel NOTIFY statusChanged)
    Q_PROPERTY(QString kindsSummary READ kindsSummary NOTIFY statusChanged)
    Q_PROPERTY(QStringList includeFolders READ includeFolders NOTIFY advisorChanged)
    Q_PROPERTY(QVariantList topDirs READ topDirs NOTIFY advisorChanged)
    Q_PROPERTY(QVariantList skippedDirs READ skippedDirs NOTIFY advisorChanged)
    Q_PROPERTY(int skippedDirsTotal READ skippedDirsTotal NOTIFY advisorChanged)
    Q_PROPERTY(bool ocrEnabled READ ocrEnabled WRITE setOcrEnabled NOTIFY ocrChanged)

public:
    explicit KCMSmartSearch(QObject *parent, const KPluginMetaData &data)
        : KQuickConfigModule(parent, data)
    {
        setButtons(KQuickConfigModule::NoAdditionalButton);
        loadOcrConfig();
        refreshStatus();
        refreshAdvisor();
    }

    bool serviceAvailable() const { return m_serviceAvailable; }
    bool modelsMissing() const { return m_modelsMissing; }
    bool indexing() const { return m_indexing; }
    bool paused() const { return m_paused; }
    QString pauseReason() const { return m_pauseReason; }
    qint64 indexedCount() const { return m_indexedCount; }
    qint64 indexedVideos() const { return m_indexedVideos; }
    qint64 indexedAudio() const { return m_indexedAudio; }
    qint64 queueRemaining() const { return m_queueRemaining; }
    QString formattedDbSize() const { return m_formattedDbSize; }
    QString deviceLabel() const { return m_deviceLabel; }
    QString kindsSummary() const { return m_kindsSummary; }
    QStringList includeFolders() const { return m_includeFolders; }
    QVariantList topDirs() const { return m_topDirs; }
    QVariantList skippedDirs() const { return m_skippedDirs; }
    int skippedDirsTotal() const { return m_skippedDirsTotal; }
    bool ocrEnabled() const { return m_ocrEnabled; }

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

    Q_INVOKABLE void refreshStatus()
    {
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
            m_modelsMissing = o.value(QStringLiteral("modelsMissing")).toBool();
            m_indexing = o.value(QStringLiteral("indexing")).toBool();
            m_paused = o.value(QStringLiteral("paused")).toBool();
            m_pauseReason = o.value(QStringLiteral("pauseReason")).toString();
            m_indexedCount = o.value(QStringLiteral("indexedCount")).toInteger();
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

Q_SIGNALS:
    void statusChanged();
    void advisorChanged();
    void ocrChanged();

private:
    void loadOcrConfig()
    {
        const QString cfgPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
            + QStringLiteral("/kfilemetadata-ai-ocrrc");
        QSettings st(cfgPath, QSettings::IniFormat);
        m_ocrEnabled = st.value(QStringLiteral("General/Enabled"), true).toBool();
    }

    bool m_serviceAvailable = false;
    bool m_modelsMissing = false;
    bool m_indexing = false;
    bool m_paused = false;
    QString m_pauseReason;
    qint64 m_indexedCount = 0;
    qint64 m_indexedVideos = 0;
    qint64 m_indexedAudio = 0;
    qint64 m_queueRemaining = 0;
    QString m_formattedDbSize;
    QString m_deviceLabel;
    QString m_kindsSummary;
    QStringList m_includeFolders;
    QVariantList m_topDirs;
    QVariantList m_skippedDirs;
    int m_skippedDirsTotal = 0;
    bool m_ocrEnabled = true;
};

K_PLUGIN_CLASS_WITH_JSON(KCMSmartSearch, "kcm_smartsearch.json")

#include "main.moc"
