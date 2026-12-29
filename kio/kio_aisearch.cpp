/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include <KIO/UDSEntry>
#include <KIO/WorkerBase>
#include <KLocalizedString>
#include <KPluginFactory>

#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusReply>
#include <QDateTime>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QMimeDatabase>
#include <QUrl>

#include <sys/stat.h>

#include <unordered_set>

namespace
{

/// Extract already-decoded UTF-8 search query from aisearch:/query or aisearch://host/path.
QString extractQuery(const QUrl &url)
{
    QString host = url.host();
    QString path = url.path();
    while (path.startsWith(QLatin1Char('/'))) {
        path.remove(0, 1);
    }
    while (path.endsWith(QLatin1Char('/'))) {
        path.chop(1);
    }

    QString combined;
    if (!host.isEmpty() && !path.isEmpty()) {
        combined = host + QLatin1Char(' ') + path;
    } else if (!path.isEmpty()) {
        combined = path;
    } else if (!host.isEmpty()) {
        combined = host;
    } else if (url.hasQuery()) {
        combined = url.query(QUrl::FullyDecoded);
    }
    return combined.replace(QLatin1Char('/'), QLatin1Char(' ')).simplified();
}

KIO::UDSEntry createDirEntry(const QString &udsName, const QString &displayName = {})
{
    KIO::UDSEntry entry;
    entry.fastInsert(KIO::UDSEntry::UDS_NAME, udsName);
    if (!displayName.isEmpty()) {
        entry.fastInsert(KIO::UDSEntry::UDS_DISPLAY_NAME, displayName);
    }
    entry.fastInsert(KIO::UDSEntry::UDS_FILE_TYPE, S_IFDIR);
    entry.fastInsert(KIO::UDSEntry::UDS_ACCESS, 0555);
    entry.fastInsert(KIO::UDSEntry::UDS_MIME_TYPE, QStringLiteral("inode/directory"));
    return entry;
}

class AiSearchWorker : public KIO::WorkerBase
{
public:
    AiSearchWorker(const QByteArray &poolSocket, const QByteArray &appSocket)
        : KIO::WorkerBase(QByteArrayLiteral("aisearch"), poolSocket, appSocket)
    {
    }

    KIO::WorkerResult stat(const QUrl &url) override
    {
        const QString q = extractQuery(url);
        const QString title = q.isEmpty()
            ? i18nc("@title", "Visual Photo Search")
            : i18nc("@title", "Photos matching \"%1\"", q);
        // UDS_NAME must never contain '/'; use "." for the virtual folder and UDS_DISPLAY_NAME for title.
        statEntry(createDirEntry(QStringLiteral("."), title));
        return KIO::WorkerResult::pass();
    }

    KIO::WorkerResult listDir(const QUrl &url) override
    {
        const QString query = extractQuery(url);

        QDBusInterface iface(QStringLiteral("org.kde.KdeVisualSearch1"),
                             QStringLiteral("/org/kde/KdeVisualSearch1"),
                             QStringLiteral("org.kde.KdeVisualSearch1"),
                             QDBusConnection::sessionBus());
        iface.setTimeout(30'000);

        if (!iface.isValid()) {
            return KIO::WorkerResult::fail(
                KIO::ERR_CANNOT_LAUNCH_PROCESS,
                i18nc("@info", "Visual Photo Search service (kde-visual-searchd) is not running."));
        }

        const QDBusReply<QString> reply = iface.call(QStringLiteral("SearchJson"), query, 80, 0.055);
        if (!reply.isValid()) {
            return KIO::WorkerResult::fail(
                KIO::ERR_INTERNAL,
                i18nc("@info", "Visual search query failed: %1", reply.error().message()));
        }

        QJsonParseError parseErr;
        const QJsonDocument doc = QJsonDocument::fromJson(reply.value().toUtf8(), &parseErr);
        if (parseErr.error != QJsonParseError::NoError || !doc.isArray()) {
            return KIO::WorkerResult::fail(
                KIO::ERR_INTERNAL,
                i18nc("@info", "Invalid JSON response from visual search daemon."));
        }
        const QJsonArray arr = doc.array();

        QMimeDatabase mimeDb;
        KIO::UDSEntryList entries;
        entries.reserve(arr.size() + 1);
        entries.append(createDirEntry(QStringLiteral(".")));

        std::unordered_set<QString> usedNames;
        int rank = 1;
        for (const QJsonValue &val : arr) {
            const QJsonObject obj = val.toObject();
            const QString path = obj.value(QStringLiteral("path")).toString();
            const QFileInfo fi(path);
            if (!fi.exists() || !fi.isFile()) {
                continue;
            }

            const QString baseName = fi.fileName();
            QString uniqueName = baseName;
            int suffixIdx = 2;
            while (!usedNames.insert(uniqueName).second) {
                const QString ext = fi.suffix();
                uniqueName = ext.isEmpty()
                    ? QStringLiteral("%1 (%2)").arg(fi.completeBaseName()).arg(suffixIdx++)
                    : QStringLiteral("%1 (%2).%3").arg(fi.completeBaseName()).arg(suffixIdx++).arg(ext);
            }

            KIO::UDSEntry entry;
            entry.fastInsert(KIO::UDSEntry::UDS_NAME, uniqueName);
            if (!query.isEmpty()) {
                const double score = obj.value(QStringLiteral("score")).toDouble();
                entry.fastInsert(KIO::UDSEntry::UDS_DISPLAY_NAME,
                                 QStringLiteral("#%1  %2  [%3]")
                                     .arg(rank, 2, 10, QLatin1Char('0'))
                                     .arg(baseName)
                                     .arg(score, 0, 'f', 3));
            } else {
                entry.fastInsert(KIO::UDSEntry::UDS_DISPLAY_NAME, baseName);
            }
            entry.fastInsert(KIO::UDSEntry::UDS_LOCAL_PATH, path);
            entry.fastInsert(KIO::UDSEntry::UDS_TARGET_URL, QUrl::fromLocalFile(path).toString());
            entry.fastInsert(KIO::UDSEntry::UDS_FILE_TYPE, S_IFREG);
            entry.fastInsert(KIO::UDSEntry::UDS_SIZE, fi.size());
            entry.fastInsert(KIO::UDSEntry::UDS_MODIFICATION_TIME, fi.lastModified().toSecsSinceEpoch());
            entry.fastInsert(KIO::UDSEntry::UDS_ACCESS_TIME, fi.lastRead().toSecsSinceEpoch());
            entry.fastInsert(KIO::UDSEntry::UDS_ACCESS, 0444);
            entry.fastInsert(KIO::UDSEntry::UDS_MIME_TYPE, mimeDb.mimeTypeForFile(fi).name());

            entries.append(std::move(entry));
            ++rank;
        }

        listEntries(entries);
        return KIO::WorkerResult::pass();
    }
};

class KIOPluginForMetaData : public QObject
{
    Q_OBJECT
    Q_PLUGIN_METADATA(IID "org.kde.kio.worker.aisearch" FILE "aisearch.json")
};

} // namespace

extern "C" {
int Q_DECL_EXPORT kdemain(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("kio_aisearch"));
    if (argc != 4) {
        return 1;
    }
    AiSearchWorker worker(argv[2], argv[3]);
    worker.dispatchLoop();
    return 0;
}
}

#include "kio_aisearch.moc"
