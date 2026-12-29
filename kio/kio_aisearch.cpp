/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include <KIO/UDSEntry>
#include <KIO/WorkerBase>
#include <KLocalizedString>
#include <KPluginFactory>

#ifdef HAVE_KF6_BALOO
#include <Baloo/IndexerConfig>
#include <Baloo/Query>
#include <Baloo/ResultIterator>
#endif

#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusReply>
#include <QDateTime>
#include <QDirIterator>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QMimeDatabase>
#include <QUrl>
#include <QUrlQuery>

#include <sys/stat.h>

#include <unordered_set>

namespace
{

struct ParsedWorkerRequest {
    QString query;
    QString folder;
    QString kind;
    QString title;
    bool hybrid = false;
};

ParsedWorkerRequest parseRequest(const QUrl &url)
{
    ParsedWorkerRequest req;
    const QUrlQuery uq(url);

    if (uq.hasQueryItem(QStringLiteral("q")) || uq.hasQueryItem(QStringLiteral("kind"))
        || uq.hasQueryItem(QStringLiteral("hybrid")) || uq.hasQueryItem(QStringLiteral("folder"))) {
        req.query = uq.queryItemValue(QStringLiteral("q"), QUrl::FullyDecoded).simplified();
        req.folder = uq.queryItemValue(QStringLiteral("folder"), QUrl::FullyDecoded).trimmed();
        req.kind = uq.queryItemValue(QStringLiteral("kind"), QUrl::FullyDecoded).trimmed().toLower();
        req.title = uq.queryItemValue(QStringLiteral("title"), QUrl::FullyDecoded).trimmed();
        const QString hyb = uq.queryItemValue(QStringLiteral("hybrid"), QUrl::FullyDecoded).trimmed().toLower();
        req.hybrid = (hyb == QLatin1String("1") || hyb == QLatin1String("true") || hyb == QLatin1String("yes"));
        return req;
    }

    // Legacy / direct `aisearch:/query` form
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
    req.query = combined.replace(QLatin1Char('/'), QLatin1Char(' ')).simplified();
    return req;
}

QString localizedKindReason(const QString &kind)
{
    if (kind == QLatin1String("photo")) {
        return i18nc("@info:tooltip reason why file matched", "Matched by image content · Photo");
    }
    if (kind == QLatin1String("infographic")) {
        return i18nc("@info:tooltip reason why file matched", "Matched by image content · Infographic");
    }
    if (kind == QLatin1String("screenshot")) {
        return i18nc("@info:tooltip reason why file matched", "Matched by image content · Screenshot");
    }
    if (kind == QLatin1String("document")) {
        return i18nc("@info:tooltip reason why file matched", "Matched by image content · Document scan");
    }
    return i18nc("@info:tooltip reason why file matched", "Matched by image content");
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

KIO::UDSEntry createFileEntry(const QFileInfo &fi,
                              const QString &uniqueName,
                              const QString &reasonComment,
                              int relevanceRank,
                              QMimeDatabase &mimeDb)
{
    const QString path = fi.absoluteFilePath();
    KIO::UDSEntry entry;
    entry.fastInsert(KIO::UDSEntry::UDS_NAME, uniqueName);
    // Keep file names clean and human-readable (no debug ranks or raw cosine scores).
    entry.fastInsert(KIO::UDSEntry::UDS_DISPLAY_NAME, fi.fileName());
    if (!reasonComment.isEmpty()) {
        entry.fastInsert(KIO::UDSEntry::UDS_COMMENT, reasonComment);
    }
    if (relevanceRank > 0) {
        entry.fastInsert(KIO::UDSEntry::UDS_EXTRA, QString::number(relevanceRank));
    }
    entry.fastInsert(KIO::UDSEntry::UDS_LOCAL_PATH, path);
    entry.fastInsert(KIO::UDSEntry::UDS_TARGET_URL, QUrl::fromLocalFile(path).toString());
    entry.fastInsert(KIO::UDSEntry::UDS_FILE_TYPE, fi.isDir() ? S_IFDIR : S_IFREG);
    entry.fastInsert(KIO::UDSEntry::UDS_SIZE, fi.size());
    entry.fastInsert(KIO::UDSEntry::UDS_MODIFICATION_TIME, fi.lastModified().toSecsSinceEpoch());
    entry.fastInsert(KIO::UDSEntry::UDS_ACCESS_TIME, fi.lastRead().toSecsSinceEpoch());
    entry.fastInsert(KIO::UDSEntry::UDS_ACCESS, fi.isDir() ? 0555 : 0444);
    entry.fastInsert(KIO::UDSEntry::UDS_MIME_TYPE,
                     fi.isDir() ? QStringLiteral("inode/directory") : mimeDb.mimeTypeForFile(fi).name());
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
        const ParsedWorkerRequest req = parseRequest(url);
        QString title = req.title;
        if (title.isEmpty()) {
            title = req.query.isEmpty()
                ? i18nc("@title", "Smart Search")
                : i18nc("@title", "Search results for “%1”", req.query);
        }
        statEntry(createDirEntry(QStringLiteral("."), title));
        return KIO::WorkerResult::pass();
    }

    KIO::WorkerResult listDir(const QUrl &url) override
    {
        const ParsedWorkerRequest req = parseRequest(url);

        QMimeDatabase mimeDb;
        KIO::UDSEntryList entries;
        entries.append(createDirEntry(QStringLiteral(".")));

        std::unordered_set<QString> usedNames;
        std::unordered_set<QString> seenPaths;
        int nextRank = 1;

        auto makeUniqueName = [&usedNames](const QFileInfo &fi) -> QString {
            const QString baseName = fi.fileName();
            QString uniqueName = baseName;
            int suffixIdx = 2;
            while (!usedNames.insert(uniqueName).second) {
                const QString ext = fi.suffix();
                uniqueName = ext.isEmpty()
                    ? QStringLiteral("%1 (%2)").arg(fi.completeBaseName()).arg(suffixIdx++)
                    : QStringLiteral("%1 (%2).%3").arg(fi.completeBaseName()).arg(suffixIdx++).arg(ext);
            }
            return uniqueName;
        };

#ifdef HAVE_KF6_BALOO
        // In unified hybrid mode (Dolphin Ctrl+F), exact Baloo matches (file names, document text, and OCR text)
        // come FIRST so users always see exact hits immediately alongside visual semantic image matches.
        const bool wantExact = req.hybrid && !req.query.isEmpty() && req.kind.isEmpty();
        bool usedBaloo = false;
        if (wantExact) {
            Baloo::IndexerConfig cfg;
            const bool balooCoversFolder = cfg.fileIndexingEnabled()
                && (req.folder.isEmpty() || cfg.shouldBeIndexed(req.folder));
            if (balooCoversFolder) {
                usedBaloo = true;
                // Escape Baloo/Xapian syntax characters (`:`, quotes, parens) so plain user text never crashes/mis-parses.
                QString safeQuery = req.query;
                safeQuery.replace(QLatin1Char('"'), QLatin1Char(' '));
                Baloo::Query bq;
                bq.setSearchString(safeQuery);
                bq.setLimit(50);
                if (!req.folder.isEmpty()) {
                    bq.setIncludeFolder(req.folder);
                }
                Baloo::ResultIterator it = bq.exec();
                while (it.next()) {
                    const QString path = it.filePath();
                    if (path.isEmpty() || !seenPaths.insert(path).second) {
                        continue;
                    }
                    const QFileInfo fi(path);
                    if (!fi.exists()) {
                        continue;
                    }
                    const QString reason = i18nc("@info:tooltip reason why file matched",
                                                 "Matched by file name or text content");
                    entries.append(createFileEntry(fi, makeUniqueName(fi), reason, nextRank++, mimeDb));
                }
            }
        }
        // Fallback when Baloo is disabled or does not index the requested local folder (e.g. /tmp or USB drive):
        // bounded filename scan so Ctrl+F still finds regular files and directories!
        if (wantExact && !usedBaloo && !req.folder.isEmpty() && QFileInfo::exists(req.folder)) {
            const QStringList terms = req.query.toLower().split(QLatin1Char(' '), Qt::SkipEmptyParts);
            QDirIterator dit(req.folder, QDir::AllEntries | QDir::NoDotAndDotDot, QDirIterator::Subdirectories);
            int visited = 0;
            int found = 0;
            while (dit.hasNext() && visited < 4000 && found < 50) {
                ++visited;
                const QString path = dit.next();
                const QFileInfo fi = dit.fileInfo();
                const QString nameLower = fi.fileName().toLower();
                bool matchAll = !terms.isEmpty();
                for (const QString &t : terms) {
                    if (!nameLower.contains(t)) {
                        matchAll = false;
                        break;
                    }
                }
                if (matchAll && seenPaths.insert(path).second) {
                    const QString reason = i18nc("@info:tooltip reason why file matched", "Matched by file name");
                    entries.append(createFileEntry(fi, makeUniqueName(fi), reason, nextRank++, mimeDb));
                    ++found;
                }
            }
        }
#endif

        QString visualQuery = req.query;
        if (!req.kind.isEmpty() && req.kind != QLatin1String("any")) {
            if (!visualQuery.contains(QLatin1String("type:"), Qt::CaseInsensitive)
                && !visualQuery.contains(QLatin1String("тип:"), Qt::CaseInsensitive)) {
                visualQuery = QStringLiteral("type:%1 %2").arg(req.kind, visualQuery).trimmed();
            }
        }

        QDBusInterface iface(QStringLiteral("org.kde.KdeVisualSearch1"),
                             QStringLiteral("/org/kde/KdeVisualSearch1"),
                             QStringLiteral("org.kde.KdeVisualSearch1"),
                             QDBusConnection::sessionBus());
        iface.setTimeout(30'000);

        if (iface.isValid()) {
            // In unified hybrid mode (no kind filter), keep a high visual confidence floor so only strong
            // semantic image matches mix with exact Baloo/OCR results (prevents drowning exact hits in 100+ slides).
            const double minScore = (req.hybrid && req.kind.isEmpty()) ? 0.095 : 0.068;
            const int maxVisual = (req.hybrid && req.kind.isEmpty()) ? 30 : 80;
            const QDBusReply<QString> reply = iface.call(
                QStringLiteral("SearchInFolderJson"), visualQuery, req.folder, maxVisual, minScore);
            if (reply.isValid()) {
                QJsonParseError parseErr;
                const QJsonDocument doc = QJsonDocument::fromJson(reply.value().toUtf8(), &parseErr);
                if (parseErr.error == QJsonParseError::NoError && doc.isArray()) {
                    for (const QJsonValue &val : doc.array()) {
                        const QJsonObject obj = val.toObject();
                        const QString path = obj.value(QStringLiteral("path")).toString();
                        if (path.isEmpty() || !seenPaths.insert(path).second) {
                            continue;
                        }
                        const QFileInfo fi(path);
                        if (!fi.exists() || !fi.isFile()) {
                            continue;
                        }
                        const QString kind = obj.value(QStringLiteral("kind")).toString();
                        entries.append(createFileEntry(fi, makeUniqueName(fi), localizedKindReason(kind), nextRank++, mimeDb));
                    }
                }
            }
        } else if (!req.hybrid) {
            return KIO::WorkerResult::fail(
                KIO::ERR_CANNOT_LAUNCH_PROCESS,
                i18nc("@info", "Visual Photo Search service (kde-visual-searchd) is not running."));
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
    KLocalizedString::setApplicationDomain(QByteArrayLiteral("kio_aisearch"));
    if (argc != 4) {
        return 1;
    }
    AiSearchWorker worker(argv[2], argv[3]);
    worker.dispatchLoop();
    return 0;
}
}

#include "kio_aisearch.moc"
