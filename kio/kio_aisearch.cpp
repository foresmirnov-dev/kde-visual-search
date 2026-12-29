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

#include <future>
#include <unordered_set>
#include <vector>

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

    QString host = url.host();
    QString path = url.path();
    while (path.startsWith(QLatin1Char('/'))) path.remove(0, 1);
    while (path.endsWith(QLatin1Char('/'))) path.chop(1);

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

QString formatTimestamp(int totalSec)
{
    if (totalSec < 0) totalSec = 0;
    const int hrs = totalSec / 3600;
    const int mins = (totalSec % 3600) / 60;
    const int secs = totalSec % 60;
    if (hrs > 0) {
        return QStringLiteral("%1:%2:%3")
            .arg(hrs, 2, 10, QLatin1Char('0'))
            .arg(mins, 2, 10, QLatin1Char('0'))
            .arg(secs, 2, 10, QLatin1Char('0'));
    }
    return QStringLiteral("%1:%2")
        .arg(mins, 2, 10, QLatin1Char('0'))
        .arg(secs, 2, 10, QLatin1Char('0'));
}

QString localizedKindReason(const QString &kind,
                            int timestampSec,
                            const QString &matchSource,
                            const QString &snippet)
{
    if (kind == QLatin1String("video")) {
        if (matchSource == QLatin1String("speech")) {
            if (!snippet.isEmpty() && timestampSec >= 0) {
                return i18nc("@info:tooltip reason why video matched by spoken words with timestamp and quote",
                             "Matched in video speech · %1 — “%2”",
                             formatTimestamp(timestampSec),
                             snippet);
            }
            if (timestampSec >= 0) {
                return i18nc("@info:tooltip reason why video matched by speech with timestamp",
                             "Matched in video speech · %1",
                             formatTimestamp(timestampSec));
            }
            return i18nc("@info:tooltip reason why video matched by speech", "Matched in video speech");
        }
        if (timestampSec >= 0) {
            return i18nc("@info:tooltip reason why video matched visually with timestamp",
                         "Matched in video frame · %1",
                         formatTimestamp(timestampSec));
        }
        return i18nc("@info:tooltip reason why video matched", "Matched in video");
    }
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
    // MatchExtension avoids opening and reading magic headers of 80+ files on every search!
    entry.fastInsert(KIO::UDSEntry::UDS_MIME_TYPE,
                     fi.isDir() ? QStringLiteral("inode/directory")
                                : mimeDb.mimeTypeForFile(fi, QMimeDatabase::MatchExtension).name());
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

        struct ExactHit {
            QString path;
            QString reason;
        };

        // Run Baloo/filename exact search in parallel with the semantic visual D-Bus query:
        // - In unified hybrid mode (`All`), search all file types in Baloo.
        // - In `Documents` mode, search real documents (PDF/DOCX/ODT/XLSX/PPTX/TXT/MD + OCR'd PDFs) in Baloo
        //   AND merge them with scanned document images from SigLIP2!
        const bool wantBalooDocs = (req.kind == QLatin1String("document")) && !req.query.isEmpty();
        const bool wantExact = (req.hybrid && !req.query.isEmpty() && req.kind.isEmpty()) || wantBalooDocs;
        std::future<std::vector<ExactHit>> exactFuture;
#ifdef HAVE_KF6_BALOO
        if (wantExact) {
            const QString queryCopy = req.query;
            const QString folderCopy = req.folder;
            exactFuture = std::async(std::launch::async, [queryCopy, folderCopy, wantBalooDocs]() {
                std::vector<ExactHit> out;
                static const QStringList kDocExts = {
                    QStringLiteral("pdf"), QStringLiteral("doc"), QStringLiteral("docx"),
                    QStringLiteral("odt"), QStringLiteral("rtf"), QStringLiteral("txt"),
                    QStringLiteral("md"), QStringLiteral("xls"), QStringLiteral("xlsx"),
                    QStringLiteral("ods"), QStringLiteral("csv"), QStringLiteral("ppt"),
                    QStringLiteral("pptx"), QStringLiteral("odp"), QStringLiteral("epub"),
                    QStringLiteral("djvu"), QStringLiteral("html"), QStringLiteral("htm"),
                };
                Baloo::IndexerConfig cfg;
                const bool balooCoversFolder = cfg.fileIndexingEnabled()
                    && (folderCopy.isEmpty() || cfg.shouldBeIndexed(folderCopy));
                if (balooCoversFolder) {
                    QString safeQuery = queryCopy;
                    safeQuery.replace(QLatin1Char('"'), QLatin1Char(' '));
                    Baloo::Query bq;
                    bq.setSearchString(safeQuery);
                    // Note: Baloo::Query::addType() ANDs multiple types together, so fetch a broader batch
                    // and filter document/office/text extensions cleanly in C++.
                    bq.setLimit(wantBalooDocs ? 250 : 50);
                    if (!folderCopy.isEmpty()) {
                        bq.setIncludeFolder(folderCopy);
                    }
                    Baloo::ResultIterator it = bq.exec();
                    const QString reason = wantBalooDocs
                        ? i18nc("@info:tooltip reason why document matched", "Matched document text or file name")
                        : i18nc("@info:tooltip reason why file matched", "Matched by file name or text content");
                    while (it.next() && out.size() < 50) {
                        const QString p = it.filePath();
                        if (p.isEmpty()) continue;
                        if (wantBalooDocs) {
                            const QString ext = QFileInfo(p).suffix().toLower();
                            if (!kDocExts.contains(ext)) continue;
                        }
                        out.push_back(ExactHit{p, reason});
                    }
                } else if (!folderCopy.isEmpty() && QFileInfo::exists(folderCopy)) {
                    const QStringList terms = queryCopy.toLower().split(QLatin1Char(' '), Qt::SkipEmptyParts);
                    QDirIterator dit(folderCopy, QDir::AllEntries | QDir::NoDotAndDotDot, QDirIterator::Subdirectories);
                    int visited = 0;
                    const QString reason = i18nc("@info:tooltip reason why file matched", "Matched by file name");
                    while (dit.hasNext() && visited < 4000 && out.size() < 50) {
                        ++visited;
                        const QString p = dit.next();
                        const QFileInfo dfi = dit.fileInfo();
                        if (wantBalooDocs && !kDocExts.contains(dfi.suffix().toLower())) {
                            continue;
                        }
                        const QString nameLower = dfi.fileName().toLower();
                        bool matchAll = !terms.isEmpty();
                        for (const QString &t : terms) {
                            if (!nameLower.contains(t)) {
                                matchAll = false;
                                break;
                            }
                        }
                        if (matchAll) {
                            out.push_back(ExactHit{p, reason});
                        }
                    }
                }
                return out;
            });
        }
#endif

        QString visualQuery = req.query;
        if (!req.kind.isEmpty() && req.kind != QLatin1String("any")) {
            if (!visualQuery.contains(QLatin1String("type:"), Qt::CaseInsensitive)
                && !visualQuery.contains(QStringLiteral("тип:"), Qt::CaseInsensitive)) {
                visualQuery = QStringLiteral("type:%1 %2").arg(req.kind, visualQuery).trimmed();
            }
        }

        QDBusInterface iface(QStringLiteral("org.kde.KdeVisualSearch1"),
                             QStringLiteral("/org/kde/KdeVisualSearch1"),
                             QStringLiteral("org.kde.KdeVisualSearch1"),
                             QDBusConnection::sessionBus());
        iface.setTimeout(30'000);

        QJsonArray visualArray;
        bool visualServiceOk = false;
        if (iface.isValid()) {
            visualServiceOk = true;
            // Calibrated confidence floors per media category cut off weak long tails.
            // Video max-pools over up to 12 frames per file, so its visual floor is higher
            // (while TinyASR spoken-word matches score 0.50..0.95 and always come through).
            double minScore = 0.095;
            int maxVisual = 80;
            if (req.hybrid && req.kind.isEmpty()) {
                minScore = 0.095;
                maxVisual = 30;
            } else if (req.kind == QLatin1String("photo")) {
                minScore = 0.098;
            } else if (req.kind == QLatin1String("screenshot")) {
                minScore = 0.095;
            } else if (req.kind == QLatin1String("video")) {
                minScore = 0.115;
            } else if (req.kind == QLatin1String("document")) {
                minScore = 0.098;
                maxVisual = 30;
            }
            const QDBusReply<QString> reply = iface.call(
                QStringLiteral("SearchInFolderJson"), visualQuery, req.folder, maxVisual, minScore);
            if (reply.isValid()) {
                QJsonParseError parseErr;
                const QJsonDocument doc = QJsonDocument::fromJson(reply.value().toUtf8(), &parseErr);
                if (parseErr.error == QJsonParseError::NoError && doc.isArray()) {
                    visualArray = doc.array();
                }
            }
        }

        // Collect parallel exact hits FIRST so exact filename/OCR results always lead hybrid search.
        if (exactFuture.valid()) {
            const auto exactHits = exactFuture.get();
            for (const auto &eh : exactHits) {
                if (!seenPaths.insert(eh.path).second) continue;
                const QFileInfo fi(eh.path);
                if (!fi.exists()) continue;
                entries.append(createFileEntry(fi, makeUniqueName(fi), eh.reason, nextRank++, mimeDb));
            }
        }

        if (!visualServiceOk && !req.hybrid) {
            return KIO::WorkerResult::fail(
                KIO::ERR_CANNOT_LAUNCH_PROCESS,
                i18nc("@info", "Visual Photo Search service (kde-visual-searchd) is not running."));
        }

        for (const QJsonValue &val : visualArray) {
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
            const int tsSec = obj.contains(QStringLiteral("timestampSec"))
                ? obj.value(QStringLiteral("timestampSec")).toInt(-1)
                : -1;
            const QString matchSource = obj.value(QStringLiteral("matchSource")).toString();
            const QString snippet = obj.value(QStringLiteral("snippet")).toString();
            entries.append(createFileEntry(
                fi, makeUniqueName(fi), localizedKindReason(kind, tsSec, matchSource, snippet), nextRank++, mimeDb));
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
