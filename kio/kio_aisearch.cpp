/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "fuzzy_match.h"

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
#include <QDir>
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

#include <algorithm>
#include <cmath>
#include <future>
#include <unordered_map>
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

QString translitRuToLat(const QString &s)
{
    QString out;
    out.reserve(s.size() * 2);
    for (const QChar ch : s.toLower()) {
        switch (ch.unicode()) {
        case 0x0430: out += QLatin1Char('a'); break; // а
        case 0x0431: out += QLatin1Char('b'); break; // б
        case 0x0432: out += QLatin1Char('v'); break; // в
        case 0x0433: out += QLatin1Char('g'); break; // г
        case 0x0434: out += QLatin1Char('d'); break; // д
        case 0x0435: case 0x0451: out += QLatin1Char('e'); break; // е, ё
        case 0x0436: out += QLatin1String("zh"); break; // ж
        case 0x0437: out += QLatin1Char('z'); break; // з
        case 0x0438: case 0x0439: out += QLatin1Char('i'); break; // и, й
        case 0x043A: out += QLatin1Char('k'); break; // к
        case 0x043B: out += QLatin1Char('l'); break; // л
        case 0x043C: out += QLatin1Char('m'); break; // м
        case 0x043D: out += QLatin1Char('n'); break; // н
        case 0x043E: out += QLatin1Char('o'); break; // о
        case 0x043F: out += QLatin1Char('p'); break; // п
        case 0x0440: out += QLatin1Char('r'); break; // р
        case 0x0441: out += QLatin1Char('s'); break; // с
        case 0x0442: out += QLatin1Char('t'); break; // т
        case 0x0443: out += QLatin1Char('u'); break; // у
        case 0x0444: out += QLatin1Char('f'); break; // ф
        case 0x0445: out += QLatin1String("h"); break; // х
        case 0x0446: out += QLatin1String("ts"); break; // ц
        case 0x0447: out += QLatin1String("ch"); break; // ч
        case 0x0448: out += QLatin1String("sh"); break; // ш
        case 0x0449: out += QLatin1String("shch"); break; // щ
        case 0x044B: out += QLatin1Char('y'); break; // ы
        case 0x044D: out += QLatin1Char('e'); break; // э
        case 0x044E: out += QLatin1String("yu"); break; // ю
        case 0x044F: out += QLatin1String("ya"); break; // я
        case 0x044A: case 0x044C: break; // ъ, ь
        default: out += ch; break;
        }
    }
    return out;
}

QString localizedKindReason(const QString &kind,
                            int timestampSec,
                            const QString &matchSource,
                            const QString &snippet)
{
    if (kind == QLatin1String("video") || kind == QLatin1String("audio")) {
        if (matchSource == QLatin1String("speech")) {
            if (!snippet.isEmpty() && timestampSec >= 0) {
                return QStringLiteral("%1 · “%2”").arg(formatTimestamp(timestampSec), snippet);
            }
            if (timestampSec >= 0) {
                return i18nc("@info:tooltip reason why media matched by speech with timestamp",
                             "Speech · %1",
                             formatTimestamp(timestampSec));
            }
            return i18nc("@info:tooltip reason why media matched by speech", "Matched in speech");
        }
        if (timestampSec >= 0) {
            return i18nc("@info:tooltip reason why video matched visually with timestamp",
                         "Frame · %1",
                         formatTimestamp(timestampSec));
        }
        return i18nc("@info:tooltip reason why video matched", "Matched in video");
    }
    if (kind == QLatin1String("photo")) {
        return i18nc("@info:tooltip reason why file matched", "Photo · visual match");
    }
    if (kind == QLatin1String("infographic")) {
        return i18nc("@info:tooltip reason why file matched", "Graphic · visual match");
    }
    if (kind == QLatin1String("screenshot")) {
        return i18nc("@info:tooltip reason why file matched", "Screenshot · visual match");
    }
    if (kind == QLatin1String("document")) {
        return i18nc("@info:tooltip reason why file matched", "Document scan · visual match");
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
                bool usedBaloo = false;
#ifdef HAVE_KF6_BALOO
                Baloo::IndexerConfig cfg;
                const bool balooCoversFolder = cfg.fileIndexingEnabled()
                    && (folderCopy.isEmpty() || cfg.shouldBeIndexed(folderCopy));
                if (balooCoversFolder) {
                    usedBaloo = true;
                    QString safeQuery = queryCopy;
                    safeQuery.replace(QLatin1Char('"'), QLatin1Char(' '));
                    Baloo::Query bq;
                    bq.setSearchString(safeQuery);
                    // Baloo::Query::addType() ANDs multiple types together and does not rank by relevance,
                    // so fetch a broader batch and rank cleanly in C++ by filename match + length normalization.
                    bq.setLimit(wantBalooDocs ? 300 : 120);
                    if (!folderCopy.isEmpty()) {
                        bq.setIncludeFolder(folderCopy);
                    }
                    Baloo::ResultIterator it = bq.exec();

                    QStringList rawTerms = queryCopy.toLower().split(QLatin1Char(' '), Qt::SkipEmptyParts);
                    QStringList terms;
                    QStringList latTerms;
                    for (const QString &t : rawTerms) {
                        if (t.size() < 2) continue;
                        terms.push_back(t);
                        const QString lat = translitRuToLat(t);
                        latTerms.push_back(lat);
                    }

                    struct RankedExact {
                        QString path;
                        QString reason;
                        double score;
                    };
                    std::vector<RankedExact> cands;
                    cands.reserve(256);

                    while (it.next()) {
                        const QString p = it.filePath();
                        if (p.isEmpty()) continue;
                        const QFileInfo fi(p);
                        const QString ext = fi.suffix().toLower();
                        if (wantBalooDocs && !kDocExts.contains(ext)) continue;

                        const QString fnameLow = fi.fileName().toLower();
                        const QString fnameLat = translitRuToLat(fnameLow);
                        const QStringList fnameTokens = KdeVisualSearch::tokenizeForFuzzy(fi.fileName(), 2);
                        const QStringList fnameLatTokens = KdeVisualSearch::tokenizeForFuzzy(fnameLat, 2);
                        int matchedTerms = 0;
                        for (int ti = 0; ti < terms.size(); ++ti) {
                            const QString stem = (terms[ti].size() >= 5) ? terms[ti].left(terms[ti].size() - 1) : terms[ti];
                            const QString latStem = (latTerms[ti].size() >= 5) ? latTerms[ti].left(latTerms[ti].size() - 1) : latTerms[ti];
                            bool termHit = fnameLow.contains(stem) || (!latStem.isEmpty() && fnameLat.contains(latStem));
                            if (!termHit) {
                                for (const QString &ft : fnameTokens) {
                                    if (KdeVisualSearch::fuzzyTokenMatches(terms[ti], ft)) {
                                        termHit = true;
                                        break;
                                    }
                                }
                            }
                            if (!termHit && !latTerms[ti].isEmpty()) {
                                for (const QString &lft : fnameLatTokens) {
                                    if (KdeVisualSearch::fuzzyTokenMatches(latTerms[ti], lft)) {
                                        termHit = true;
                                        break;
                                    }
                                }
                            }
                            if (termHit) {
                                ++matchedTerms;
                            }
                        }

                        // Length-normalized relevance: strong boost for filename matches; penalize huge dump/CSV tables
                        // when the query only appeared inside a multi-megabyte catalog file.
                        double rankScore = 0.0;
                        if (matchedTerms > 0) {
                            rankScore += 100.0 * matchedTerms;
                            if (matchedTerms == terms.size() && !terms.isEmpty()) {
                                rankScore += 150.0;
                            }
                        }
                        if (ext == QLatin1String("pdf") || ext == QLatin1String("docx")
                            || ext == QLatin1String("odt") || ext == QLatin1String("epub")) {
                            rankScore += 15.0;
                        } else if (ext == QLatin1String("csv") && matchedTerms == 0) {
                            rankScore -= 25.0;
                        }
                        const double sizeKb = std::max(1.0, static_cast<double>(fi.size()) / 1024.0);
                        if (matchedTerms == 0) {
                            rankScore -= 3.0 * std::log2(sizeKb);
                        }

                        const QString reason = (matchedTerms > 0)
                            ? i18nc("@info:tooltip reason why document matched", "Matched file name")
                            : (wantBalooDocs
                                   ? i18nc("@info:tooltip reason why document matched", "Matched document text")
                                   : i18nc("@info:tooltip reason why file matched", "Matched file content"));
                        cands.push_back(RankedExact{p, reason, rankScore});
                    }

                    std::stable_sort(cands.begin(), cands.end(), [](const RankedExact &a, const RankedExact &b) {
                        return a.score > b.score;
                    });
                    const std::size_t keep = std::min<std::size_t>(cands.size(), 50);
                    out.reserve(keep);
                    for (std::size_t i = 0; i < keep; ++i) {
                        out.push_back(ExactHit{std::move(cands[i].path), std::move(cands[i].reason)});
                    }
                }
#endif
                if ((!usedBaloo || out.size() < 3) && !queryCopy.isEmpty()) {
                    QStringList scanRoots;
                    if (!folderCopy.isEmpty() && QFileInfo::exists(folderCopy)) {
                        scanRoots.push_back(folderCopy);
                    } else if (out.size() < 3) {
                        const QString home = QDir::homePath();
                        for (const QString &sub : {QStringLiteral("Documents"), QStringLiteral("Desktop"), QStringLiteral("Downloads")}) {
                            const QString p = home + QLatin1Char('/') + sub;
                            if (QFileInfo::exists(p)) scanRoots.push_back(p);
                        }
                    }

                    std::unordered_set<QString> alreadyOut;
                    for (const auto &eh : out) alreadyOut.insert(QDir::cleanPath(eh.path));

                    struct FuzzyFileCand {
                        QString path;
                        int dist;
                    };
                    std::vector<FuzzyFileCand> fuzzyCands;
                    int visited = 0;
                    for (const QString &root : scanRoots) {
                        if (visited >= 6000) break;
                        QDirIterator dit(root, QDir::Files | QDir::NoDotAndDotDot, QDirIterator::Subdirectories);
                        while (dit.hasNext() && visited < 6000 && fuzzyCands.size() < 80) {
                            ++visited;
                            const QString p = dit.next();
                            if (p.contains(QLatin1String("/.")) || p.contains(QLatin1String("/node_modules/"))
                                || p.contains(QLatin1String("/.venv/"))) {
                                continue;
                            }
                            const QFileInfo dfi = dit.fileInfo();
                            if (wantBalooDocs && !kDocExts.contains(dfi.suffix().toLower())) {
                                continue;
                            }
                            const int dist = KdeVisualSearch::fuzzyMatchFilename(queryCopy, dfi.fileName());
                            if (dist >= 0 && alreadyOut.insert(QDir::cleanPath(p)).second) {
                                fuzzyCands.push_back(FuzzyFileCand{p, dist});
                            }
                        }
                    }
                    std::stable_sort(fuzzyCands.begin(), fuzzyCands.end(), [](const FuzzyFileCand &a, const FuzzyFileCand &b) {
                        return a.dist < b.dist;
                    });
                    const QString exactReason = i18nc("@info:tooltip reason why file matched", "Matched file name");
                    const QString fuzzyReason = i18nc("@info:tooltip reason why file matched with typo tolerance", "Fuzzy file name match");
                    for (const auto &fc : fuzzyCands) {
                        if (out.size() >= 50) break;
                        out.push_back(ExactHit{fc.path, fc.dist == 0 ? exactReason : fuzzyReason});
                    }
                }
                return out;
            });
        }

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
        QJsonArray semanticDocArray;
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

            // In Documents mode, also query semantic `doc_chunks` embeddings for RRF fusion with Baloo!
            if (wantBalooDocs) {
                const QDBusReply<QString> docReply = iface.call(
                    QStringLiteral("SearchDocumentsJson"), req.query, req.folder, 50, 0.28);
                if (docReply.isValid()) {
                    QJsonParseError parseErr;
                    const QJsonDocument doc = QJsonDocument::fromJson(docReply.value().toUtf8(), &parseErr);
                    if (parseErr.error == QJsonParseError::NoError && doc.isArray()) {
                        semanticDocArray = doc.array();
                    }
                }
            }
        }

        // Collect parallel exact hits: in Documents mode with semantic doc_chunks hits, fuse via Reciprocal Rank Fusion (k=60).
        if (exactFuture.valid()) {
            const auto exactHits = exactFuture.get();
            if (wantBalooDocs && !semanticDocArray.isEmpty()) {
                struct RrfEntry {
                    QString path;
                    double score = 0.0;
                    bool inExact = false;
                    bool inSem = false;
                    QString exactReason;
                    QString snippet;
                };
                constexpr double kRrfK = 60.0;
                std::unordered_map<QString, std::size_t> byPath;
                std::vector<RrfEntry> fused;
                fused.reserve(exactHits.size() + static_cast<std::size_t>(semanticDocArray.size()));

                for (std::size_t i = 0; i < exactHits.size(); ++i) {
                    const QString clean = QDir::cleanPath(exactHits[i].path);
                    const double contrib = 1.0 / (kRrfK + static_cast<double>(i + 1));
                    auto it = byPath.find(clean);
                    if (it == byPath.end()) {
                        byPath.emplace(clean, fused.size());
                        fused.push_back(RrfEntry{clean, contrib, true, false, exactHits[i].reason, {}});
                    } else {
                        fused[it->second].score += contrib;
                    }
                }
                for (int i = 0; i < semanticDocArray.size(); ++i) {
                    const QJsonObject obj = semanticDocArray.at(i).toObject();
                    const QString clean = QDir::cleanPath(obj.value(QStringLiteral("path")).toString());
                    if (clean.isEmpty()) continue;
                    const QString snip = obj.value(QStringLiteral("snippet")).toString().simplified();
                    const double contrib = 1.0 / (kRrfK + static_cast<double>(i + 1));
                    auto it = byPath.find(clean);
                    if (it == byPath.end()) {
                        byPath.emplace(clean, fused.size());
                        fused.push_back(RrfEntry{clean, contrib, false, true, {}, snip});
                    } else {
                        fused[it->second].score += contrib;
                        fused[it->second].inSem = true;
                        if (fused[it->second].snippet.isEmpty()) fused[it->second].snippet = snip;
                    }
                }
                std::stable_sort(fused.begin(), fused.end(), [](const RrfEntry &a, const RrfEntry &b) {
                    return a.score > b.score;
                });

                for (const auto &fe : fused) {
                    if (!seenPaths.insert(fe.path).second) continue;
                    const QFileInfo fi(fe.path);
                    if (!fi.exists()) continue;
                    QString reason;
                    if (fe.inExact && fe.inSem && !fe.snippet.isEmpty()) {
                        reason = i18nc("@info:tooltip reason why document matched both exact and semantic",
                                       "Exact + semantic match · “%1”",
                                       fe.snippet);
                    } else if (fe.inSem && !fe.snippet.isEmpty()) {
                        reason = i18nc("@info:tooltip reason why document matched semantically",
                                       "Matched by meaning · “%1”",
                                       fe.snippet);
                    } else if (fe.inSem) {
                        reason = i18nc("@info:tooltip reason why document matched semantically",
                                       "Matched by meaning");
                    } else {
                        reason = fe.exactReason;
                    }
                    entries.append(createFileEntry(fi, makeUniqueName(fi), reason, nextRank++, mimeDb));
                }
            } else {
                for (const auto &eh : exactHits) {
                    if (!seenPaths.insert(eh.path).second) continue;
                    const QFileInfo fi(eh.path);
                    if (!fi.exists()) continue;
                    entries.append(createFileEntry(fi, makeUniqueName(fi), eh.reason, nextRank++, mimeDb));
                }
            }
        }

        if (!visualServiceOk && !req.hybrid) {
            return KIO::WorkerResult::fail(
                KIO::ERR_CANNOT_LAUNCH_PROCESS,
                i18nc("@info", "Local Smart Search service is not running."));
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
    const QString userLocaleDir = QDir::homePath() + QStringLiteral("/.local/share/locale");
    if (QDir(userLocaleDir).exists()) {
        KLocalizedString::addDomainLocaleDir(QByteArrayLiteral("kio_aisearch"), userLocaleDir);
    }
    if (argc != 4) {
        return 1;
    }
    AiSearchWorker worker(argv[2], argv[3]);
    worker.dispatchLoop();
    return 0;
}
}

#include "kio_aisearch.moc"
