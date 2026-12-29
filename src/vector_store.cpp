/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "vector_store.h"
#include "fuzzy_match.h"

#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

#include <sqlite3.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace KdeVisualSearch
{

namespace
{
constexpr std::size_t kLegacyFloatBytes = kEmbeddingDim * sizeof(float); // 3072
constexpr std::size_t kQuantizedBytes = sizeof(float) + kEmbeddingDim;   // 772

std::vector<uint8_t> serializeQuantized(const QuantizedEmbedding &q)
{
    std::vector<uint8_t> blob(kQuantizedBytes);
    std::memcpy(blob.data(), &q.scale, sizeof(float));
    std::memcpy(blob.data() + sizeof(float), q.q.data(), kEmbeddingDim);
    return blob;
}

bool deserializeEmbedding(const void *blob, std::size_t bytes, QuantizedEmbedding &out, bool &wasLegacyFloat)
{
    if (!blob) return false;
    if (bytes == kQuantizedBytes) {
        std::memcpy(&out.scale, blob, sizeof(float));
        if (!std::isfinite(out.scale) || out.scale < 0.0f) return false;
        std::memcpy(out.q.data(), static_cast<const uint8_t *>(blob) + sizeof(float), kEmbeddingDim);
        wasLegacyFloat = false;
        return true;
    }
    if (bytes == kLegacyFloatBytes) {
        Embedding f{};
        std::memcpy(f.data(), blob, kLegacyFloatBytes);
        for (float v : f) {
            if (!std::isfinite(v)) return false;
        }
        out = QuantizedEmbedding::quantize(f);
        wasLegacyFloat = true;
        return true;
    }
    return false;
}

std::string hashSizeKey(const QString &hash, int64_t size)
{
    if (hash.isEmpty()) return {};
    return hash.toStdString() + ":" + std::to_string(size);
}

void tryExecIgnoreError(sqlite3 *db, const char *sql)
{
    sqlite3_exec(db, sql, nullptr, nullptr, nullptr);
}

std::size_t kindSlot(PhotoKind k)
{
    const int iv = static_cast<int>(k);
    return (iv >= 0 && iv < 8) ? static_cast<std::size_t>(iv) : 0;
}

QString normalizedVideoStem(const QString &path)
{
    QString base = QFileInfo(path).completeBaseName().toLower();
    if (base.endsWith(QLatin1String("-raw")) || base.endsWith(QLatin1String("_raw"))) {
        base.chop(4);
    }
    return base;
}

class VideoDeduplicator
{
public:
    bool accept(const PhotoMeta &vm)
    {
        const std::string pathKey = vm.path.toUtf8().toStdString();
        if (!m_seenPaths.insert(pathKey).second) {
            return false;
        }
        if (!vm.hash.isEmpty()) {
            const std::string hashKey = vm.hash.toStdString();
            if (!m_seenHashes.insert(hashKey).second) {
                return false;
            }
        }
        const std::string stemKey = normalizedVideoStem(vm.path).toUtf8().toStdString();
        if (!stemKey.empty()) {
            auto &durs = m_seenStemDurations[stemKey];
            for (int prevDur : durs) {
                if (vm.durationSec <= 0 || prevDur <= 0) {
                    return false;
                }
                const int diff = std::abs(vm.durationSec - prevDur);
                const int maxDur = std::max(vm.durationSec, prevDur);
                // Collapse exact/re-encoded copies (<=3s) and trimmed/edited versions of the same
                // descriptively named clip (same stem & duration within 30%).
                const bool sameVersion = (diff <= 3) || (stemKey.size() >= 6 && diff * 10 <= maxDur * 3);
                if (sameVersion) {
                    return false;
                }
            }
            durs.push_back(vm.durationSec);
        }
        return true;
    }

private:
    std::unordered_set<std::string> m_seenPaths;
    std::unordered_set<std::string> m_seenHashes;
    std::unordered_map<std::string, std::vector<int>> m_seenStemDurations;
};

bool hasKeyboardMashRun(const QString &lower)
{
    if (lower.size() < 5) return false;
    static const QStringList kRows = {
        QStringLiteral("qwertyuiop"),
        QStringLiteral("poiuytrewq"),
        QStringLiteral("asdfghjkl"),
        QStringLiteral("lkjhgfdsa"),
        QStringLiteral("zxcvbnm"),
        QStringLiteral("mnbvcxz"),
        QStringLiteral("йцукенгшщзхъ"),
        QStringLiteral("ъхзщшгнекуцй"),
        QStringLiteral("фывапролджэ"),
        QStringLiteral("эждлорпавыф"),
        QStringLiteral("ячсмитьбю"),
        QStringLiteral("юбьтимсчя"),
    };
    for (qsizetype i = 0; i + 5 <= lower.size(); ++i) {
        const QStringView sub = QStringView(lower).mid(i, 5);
        for (const QString &row : kRows) {
            if (row.contains(sub)) {
                return true;
            }
        }
    }
    return false;
}

bool isLatinOrCyrillicLetter(QChar ch)
{
    const ushort u = ch.unicode();
    return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z')
        || (u >= 0x0400 && u <= 0x04FF);
}

bool isLatinOrCyrillicVowel(QChar ch)
{
    static const QString kVowels = QStringLiteral("aeiouyаеёиоуыэюя");
    return kVowels.contains(ch.toLower());
}

// Universal filter for queries that have no visual semantics for SigLIP2 (random keyboard mash,
// glued alphanumeric IDs/gibberish like "qwertyuiop123456" or "абракадабра987654321", or pure punctuation).
// Real document/standard codes ("ГОСТ 12.1.004", "СНиП 12-03", "ФЗ-116", "ISO 9001", "3D", "4K", "IMG 2026")
// remain untouched here AND are always searched via Baloo / filename / video FTS5 speech.
bool isLikelyNonVisualQuery(const QString &query)
{
    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty()) return true;

    bool hasSemanticChar = false;
    for (const QChar ch : trimmed) {
        if (ch.isLetterOrNumber() || ch.category() == QChar::Symbol_Other) {
            hasSemanticChar = true;
            break;
        }
    }
    if (!hasSemanticChar) {
        return true; // Pure punctuation like "???" or "///\\\"
    }

    // Split on whitespace and standard code separators ('-', '_', '.', '/', ':', ',', etc.)
    // so legitimate hyphenated/dotted codes ("ФЗ-116", "12.1.004", "COVID-19") stay cleanly separated.
    QStringList segments;
    QString cur;
    for (const QChar ch : trimmed) {
        if (ch.isLetterOrNumber()) {
            cur.append(ch);
        } else if (!cur.isEmpty()) {
            segments.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.isEmpty()) segments.push_back(cur);

    for (const QString &seg : segments) {
        const QString low = seg.toLower();
        if (hasKeyboardMashRun(low)) {
            return true;
        }

        // Check >= 6 identical consecutive characters (e.g., "aaaaaa", "zzzzzz").
        int runLen = 1;
        for (qsizetype i = 1; i < low.size(); ++i) {
            if (low[i] == low[i - 1]) {
                if (++runLen >= 6) return true;
            } else {
                runLen = 1;
            }
        }

        int letters = 0;
        int digits = 0;
        int latinCyr = 0;
        int vowels = 0;
        QString digitSeq;
        for (const QChar ch : low) {
            if (ch.isLetter()) {
                ++letters;
                if (isLatinOrCyrillicLetter(ch)) {
                    ++latinCyr;
                    if (isLatinOrCyrillicVowel(ch)) ++vowels;
                }
            } else if (ch.isDigit()) {
                ++digits;
                digitSeq.append(ch);
            }
        }

        // Glued alphanumeric gibberish/ID inside a single unseparated token (>=3 letters AND >=3 digits),
        // excluding a single 4-digit calendar year (1900..2099) attached to a word.
        if (letters >= 3 && digits >= 3) {
            bool isYearSuffix = false;
            if (digits == 4 && digitSeq.size() == 4) {
                const int yr = digitSeq.toInt();
                if (yr >= 1900 && yr <= 2099) {
                    isYearSuffix = true;
                }
            }
            if (!isYearSuffix) {
                return true;
            }
        }

        // Long vowelless Latin/Cyrillic consonant mash (e.g. "bcdfghjklm").
        if (digits == 0 && letters >= 9 && latinCyr == letters && vowels == 0) {
            return true;
        }
    }

    return false;
}
} // namespace

VectorStore::VectorStore() = default;

VectorStore::~VectorStore()
{
    close();
}

fs::path VectorStore::defaultDbPath()
{
    const QString dataDir = QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation);
    return fs::path(dataDir.toStdString()) / "kde-visual-search" / "index.db";
}

bool VectorStore::open(const fs::path &dbPath, std::string *errorOut)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_upsertPhotoStmt) {
        sqlite3_finalize(m_upsertPhotoStmt);
        m_upsertPhotoStmt = nullptr;
    }
    if (m_db) {
        sqlite3_close(m_db);
        m_db = nullptr;
    }

    std::error_code ec;
    fs::create_directories(dbPath.parent_path(), ec);
    ::chmod(dbPath.parent_path().c_str(), 0700);

    if (sqlite3_open(dbPath.c_str(), &m_db) != SQLITE_OK) {
        if (errorOut) *errorOut = m_db ? sqlite3_errmsg(m_db) : "sqlite3_open failed";
        if (m_db) {
            sqlite3_close(m_db);
            m_db = nullptr;
        }
        return false;
    }
    ::chmod(dbPath.c_str(), 0600);

    const char *initSql = R"SQL(
        PRAGMA page_size=16384;
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA busy_timeout=5000;
        PRAGMA mmap_size=268435456;
        CREATE TABLE IF NOT EXISTS photos (
            path TEXT PRIMARY KEY,
            mtime INTEGER NOT NULL,
            size INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL,
            hash TEXT NOT NULL DEFAULT '',
            kind INTEGER NOT NULL DEFAULT 0,
            status INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS videos (
            path TEXT PRIMARY KEY,
            mtime INTEGER NOT NULL,
            size INTEGER NOT NULL,
            duration_sec INTEGER NOT NULL DEFAULT 0,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            model TEXT NOT NULL,
            hash TEXT NOT NULL DEFAULT '',
            status INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS video_frames (
            path TEXT NOT NULL,
            timestamp_sec INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            PRIMARY KEY (path, timestamp_sec)
        );
        CREATE INDEX IF NOT EXISTS idx_video_frames_path ON video_frames(path);
        CREATE TABLE IF NOT EXISTS video_speech (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL,
            timestamp_sec INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_video_speech_path ON video_speech(path);
        CREATE VIRTUAL TABLE IF NOT EXISTS video_speech_fts USING fts5(
            text,
            content='video_speech',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE TRIGGER IF NOT EXISTS video_speech_ai AFTER INSERT ON video_speech BEGIN
            INSERT INTO video_speech_fts(rowid, text) VALUES (new.id, new.text);
        END;
        CREATE TRIGGER IF NOT EXISTS video_speech_ad AFTER DELETE ON video_speech BEGIN
            INSERT INTO video_speech_fts(video_speech_fts, rowid, text) VALUES('delete', old.id, old.text);
        END;
        CREATE TABLE IF NOT EXISTS doc_files (
            file_id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            mtime INTEGER NOT NULL,
            size INTEGER NOT NULL,
            model TEXT NOT NULL,
            status INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE IF NOT EXISTS doc_chunks (
            file_id INTEGER NOT NULL,
            path TEXT NOT NULL,
            mtime INTEGER NOT NULL,
            chunk_idx INTEGER NOT NULL,
            snippet TEXT NOT NULL,
            vec_int8 BLOB NOT NULL,
            PRIMARY KEY (file_id, chunk_idx)
        );
        CREATE INDEX IF NOT EXISTS idx_doc_chunks_path ON doc_chunks(path);
    )SQL";

    char *errMsg = nullptr;
    if (sqlite3_exec(m_db, initSql, nullptr, nullptr, &errMsg) != SQLITE_OK) {
        if (errorOut && errMsg) *errorOut = errMsg;
        sqlite3_free(errMsg);
        sqlite3_close(m_db);
        m_db = nullptr;
        return false;
    }

    tryExecIgnoreError(m_db, "ALTER TABLE photos ADD COLUMN hash TEXT NOT NULL DEFAULT '';");
    tryExecIgnoreError(m_db, "ALTER TABLE photos ADD COLUMN kind INTEGER NOT NULL DEFAULT 0;");
    tryExecIgnoreError(m_db, "ALTER TABLE photos ADD COLUMN status INTEGER NOT NULL DEFAULT 1;");
    tryExecIgnoreError(m_db, "CREATE INDEX IF NOT EXISTS idx_photos_hash ON photos(hash);");

    // Schema/classifier version migration: when kind anchors improve, reset cached kind=0 once so
    // backfillUnknownKinds() + refineKindsByMetadata() reclassify all existing vectors in <0.5s.
    {
        int userVer = 0;
        sqlite3_stmt *vstmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "PRAGMA user_version;", -1, &vstmt, nullptr) == SQLITE_OK) {
            if (sqlite3_step(vstmt) == SQLITE_ROW) {
                userVer = sqlite3_column_int(vstmt, 0);
            }
            sqlite3_finalize(vstmt);
        }
        constexpr int kCurrentKindClassifierVersion = 3;
        if (userVer < kCurrentKindClassifierVersion) {
            tryExecIgnoreError(m_db, "UPDATE photos SET kind = 0;");
            tryExecIgnoreError(m_db, "PRAGMA user_version = 3;");
        }
    }

    const char *upsertSql = R"SQL(
        INSERT INTO photos(path, mtime, size, width, height, model, embedding, hash, kind, status)
        VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 1)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            width=excluded.width,
            height=excluded.height,
            model=excluded.model,
            embedding=excluded.embedding,
            hash=excluded.hash,
            kind=excluded.kind,
            status=1
    )SQL";
    sqlite3_prepare_v2(m_db, upsertSql, -1, &m_upsertPhotoStmt, nullptr);

    return loadCacheLocked();
}

void VectorStore::close()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_upsertPhotoStmt) {
        sqlite3_finalize(m_upsertPhotoStmt);
        m_upsertPhotoStmt = nullptr;
    }
    if (m_db) {
        sqlite3_close(m_db);
        m_db = nullptr;
    }
    m_meta.clear();
    m_kinds.clear();
    m_vectors.clear();
    m_pathToIdx.clear();
    m_skipped.clear();
    m_hashToIdx.clear();
    m_kindCounts.fill(0);
    m_legacyFloatIndices.clear();
    m_videos.clear();
    m_videoFrames.clear();
    m_videoPathToIdx.clear();
    m_skippedVideos.clear();
    m_docFiles.clear();
    m_docChunks.clear();
    m_docPathToIdx.clear();
    m_skippedDocs.clear();
}

bool isAudioMediaPath(const QString &path)
{
    const QString ext = QFileInfo(path).suffix().toLower();
    return ext == QLatin1String("ogg") || ext == QLatin1String("opus")
        || ext == QLatin1String("m4a") || ext == QLatin1String("mp3")
        || ext == QLatin1String("wav") || ext == QLatin1String("flac")
        || ext == QLatin1String("aac") || ext == QLatin1String("amr")
        || ext == QLatin1String("wma");
}

void VectorStore::rebuildKindCountsLocked()
{
    m_kindCounts.fill(0);
    for (uint8_t k : m_kinds) {
        if (k < m_kindCounts.size()) {
            ++m_kindCounts[k];
        }
    }
    std::size_t vidCnt = 0;
    std::size_t audCnt = 0;
    for (const auto &v : m_videos) {
        if (v.kind == PhotoKind::Audio) {
            ++audCnt;
        } else {
            ++vidCnt;
        }
    }
    m_kindCounts[kindSlot(PhotoKind::Video)] = vidCnt;
    m_kindCounts[kindSlot(PhotoKind::Audio)] = audCnt;
}

bool VectorStore::loadCacheLocked()
{
    m_meta.clear();
    m_kinds.clear();
    m_vectors.clear();
    m_pathToIdx.clear();
    m_skipped.clear();
    m_hashToIdx.clear();
    m_kindCounts.fill(0);
    m_legacyFloatIndices.clear();
    m_videos.clear();
    m_videoFrames.clear();
    m_videoPathToIdx.clear();
    m_skippedVideos.clear();
    m_docFiles.clear();
    m_docChunks.clear();
    m_docPathToIdx.clear();
    m_skippedDocs.clear();
    if (!m_db) return false;

    // Pre-reserve exact capacity from COUNT(*) to prevent 2x reallocation spikes at 50k-200k photos!
    {
        sqlite3_stmt *cntStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "SELECT COUNT(*) FROM photos WHERE model = 'siglip2-base-patch16-224' AND status = 1", -1, &cntStmt, nullptr) == SQLITE_OK) {
            if (sqlite3_step(cntStmt) == SQLITE_ROW) {
                const auto total = static_cast<std::size_t>(std::max<int64_t>(0, sqlite3_column_int64(cntStmt, 0)));
                m_meta.reserve(total);
                m_kinds.reserve(total);
                m_vectors.reserve(total);
                m_pathToIdx.reserve(total);
                m_hashToIdx.reserve(total);
            }
            sqlite3_finalize(cntStmt);
        }
    }

    const char *sql =
        "SELECT path, mtime, size, width, height, embedding, hash, kind, status "
        "FROM photos WHERE model = 'siglip2-base-patch16-224'";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return false;
    }

    while (sqlite3_step(stmt) == SQLITE_ROW) {
        const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));
        if (!pathTxt) continue;
        const int64_t mtime = sqlite3_column_int64(stmt, 1);
        const int64_t size = sqlite3_column_int64(stmt, 2);
        const int status = sqlite3_column_int(stmt, 8);

        if (status == 0) {
            m_skipped[pathTxt] = {mtime, size};
            continue;
        }

        const int blobBytes = sqlite3_column_bytes(stmt, 5);
        const void *blob = sqlite3_column_blob(stmt, 5);
        QuantizedEmbedding qemb;
        bool wasLegacy = false;
        if (!deserializeEmbedding(blob, static_cast<std::size_t>(std::max(0, blobBytes)), qemb, wasLegacy)) {
            continue;
        }

        PhotoMeta meta;
        meta.path = QString::fromUtf8(pathTxt);
        meta.mtime = mtime;
        meta.size = size;
        meta.width = sqlite3_column_int(stmt, 3);
        meta.height = sqlite3_column_int(stmt, 4);
        if (const auto *hashTxt = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 6))) {
            meta.hash = QString::fromUtf8(hashTxt);
        }
        meta.kind = static_cast<PhotoKind>(sqlite3_column_int(stmt, 7));

        const std::size_t idx = m_meta.size();
        if (wasLegacy) m_legacyFloatIndices.push_back(idx);
        m_pathToIdx[pathTxt] = idx;
        if (!meta.hash.isEmpty()) {
            m_hashToIdx[hashSizeKey(meta.hash, meta.size)] = idx;
        }
        m_kinds.push_back(static_cast<uint8_t>(kindSlot(meta.kind)));
        m_meta.push_back(std::move(meta));
        m_vectors.push_back(qemb);
    }
    sqlite3_finalize(stmt);

    // Load videos + compact keyframe array (zero path duplication in RAM).
    {
        sqlite3_stmt *vStmt = nullptr;
        const char *vSql =
            "SELECT path, mtime, size, duration_sec, width, height, hash, status "
            "FROM videos WHERE model = 'siglip2-base-patch16-224'";
        if (sqlite3_prepare_v2(m_db, vSql, -1, &vStmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(vStmt) == SQLITE_ROW) {
                const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(vStmt, 0));
                if (!pathTxt) continue;
                const int64_t mtime = sqlite3_column_int64(vStmt, 1);
                const int64_t size = sqlite3_column_int64(vStmt, 2);
                const int status = sqlite3_column_int(vStmt, 7);
                if (status == 0) {
                    m_skippedVideos[pathTxt] = {mtime, size};
                    continue;
                }
                PhotoMeta vm;
                vm.path = QString::fromUtf8(pathTxt);
                vm.mtime = mtime;
                vm.size = size;
                vm.durationSec = sqlite3_column_int(vStmt, 3);
                vm.width = sqlite3_column_int(vStmt, 4);
                vm.height = sqlite3_column_int(vStmt, 5);
                vm.kind = isAudioMediaPath(vm.path) ? PhotoKind::Audio : PhotoKind::Video;
                if (const auto *hTxt = reinterpret_cast<const char *>(sqlite3_column_text(vStmt, 6))) {
                    vm.hash = QString::fromUtf8(hTxt);
                }
                const std::size_t vIdx = m_videos.size();
                m_videoPathToIdx[pathTxt] = vIdx;
                m_videos.push_back(std::move(vm));
            }
            sqlite3_finalize(vStmt);
        }

        if (!m_videos.empty()) {
            sqlite3_stmt *fcStmt = nullptr;
            if (sqlite3_prepare_v2(m_db, "SELECT COUNT(*) FROM video_frames", -1, &fcStmt, nullptr) == SQLITE_OK) {
                if (sqlite3_step(fcStmt) == SQLITE_ROW) {
                    m_videoFrames.reserve(static_cast<std::size_t>(std::max<int64_t>(0, sqlite3_column_int64(fcStmt, 0))));
                }
                sqlite3_finalize(fcStmt);
            }

            sqlite3_stmt *fStmt = nullptr;
            const char *fSql = "SELECT path, timestamp_sec, embedding FROM video_frames";
            if (sqlite3_prepare_v2(m_db, fSql, -1, &fStmt, nullptr) == SQLITE_OK) {
                while (sqlite3_step(fStmt) == SQLITE_ROW) {
                    const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(fStmt, 0));
                    if (!pathTxt) continue;
                    auto vit = m_videoPathToIdx.find(pathTxt);
                    if (vit == m_videoPathToIdx.end()) continue;
                    const int blobBytes = sqlite3_column_bytes(fStmt, 2);
                    const void *blob = sqlite3_column_blob(fStmt, 2);
                    QuantizedEmbedding qemb;
                    bool wasLegacy = false;
                    if (!deserializeEmbedding(blob, static_cast<std::size_t>(std::max(0, blobBytes)), qemb, wasLegacy)) {
                        continue;
                    }
                    VideoFrameEntry fe;
                    fe.videoIdx = static_cast<uint32_t>(vit->second);
                    fe.timestampSec = static_cast<uint32_t>(std::max(0, sqlite3_column_int(fStmt, 1)));
                    fe.qemb = qemb;
                    m_videoFrames.push_back(fe);
                }
                sqlite3_finalize(fStmt);
            }
        }
    }

    // Load document files & semantic chunks (`doc_files` + `doc_chunks`).
    {
        sqlite3_stmt *dStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "SELECT file_id, path, mtime, size, model, status FROM doc_files", -1, &dStmt, nullptr)
            == SQLITE_OK) {
            std::unordered_map<int64_t, uint32_t> fileIdToDocIdx;
            while (sqlite3_step(dStmt) == SQLITE_ROW) {
                const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(dStmt, 1));
                if (!pathTxt) continue;
                const int64_t fileId = sqlite3_column_int64(dStmt, 0);
                const int64_t mtime = sqlite3_column_int64(dStmt, 2);
                const int64_t size = sqlite3_column_int64(dStmt, 3);
                const auto *modelTxt = reinterpret_cast<const char *>(sqlite3_column_text(dStmt, 4));
                const std::string model = modelTxt ? std::string(modelTxt) : std::string();
                const int status = sqlite3_column_int(dStmt, 5);
                if (status == 0) {
                    m_skippedDocs[pathTxt] = {mtime, size, model};
                    continue;
                }
                const uint32_t idx = static_cast<uint32_t>(m_docFiles.size());
                m_docPathToIdx[pathTxt] = idx;
                fileIdToDocIdx[fileId] = idx;
                m_docFiles.push_back(DocFileEntry{fileId, QString::fromUtf8(pathTxt), mtime, size, model});
            }
            sqlite3_finalize(dStmt);

            if (!m_docFiles.empty()) {
                sqlite3_stmt *cStmt = nullptr;
                if (sqlite3_prepare_v2(m_db,
                                       "SELECT file_id, chunk_idx, snippet, vec_int8 FROM doc_chunks",
                                       -1,
                                       &cStmt,
                                       nullptr)
                    == SQLITE_OK) {
                    while (sqlite3_step(cStmt) == SQLITE_ROW) {
                        const int64_t fileId = sqlite3_column_int64(cStmt, 0);
                        auto fit = fileIdToDocIdx.find(fileId);
                        if (fit == fileIdToDocIdx.end()) continue;
                        const int blobBytes = sqlite3_column_bytes(cStmt, 3);
                        const void *blob = sqlite3_column_blob(cStmt, 3);
                        DocQuantizedEmbedding qemb;
                        if (!DocQuantizedEmbedding::deserialize(blob, static_cast<std::size_t>(std::max(0, blobBytes)), qemb)) {
                            continue;
                        }
                        const auto *snipTxt = reinterpret_cast<const char *>(sqlite3_column_text(cStmt, 2));
                        DocChunkEntry ce;
                        ce.docIdx = fit->second;
                        ce.chunkIdx = sqlite3_column_int(cStmt, 1);
                        ce.snippet = snipTxt ? QString::fromUtf8(snipTxt) : QString();
                        ce.qemb = std::move(qemb);
                        m_docChunks.push_back(std::move(ce));
                    }
                    sqlite3_finalize(cStmt);
                }
            }
        }
    }

    rebuildKindCountsLocked();
    return true;
}

bool VectorStore::isUpToDate(const QString &path, int64_t mtime, int64_t size) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::string key = path.toUtf8().toStdString();
    if (auto it = m_pathToIdx.find(key); it != m_pathToIdx.end()) {
        const PhotoMeta &m = m_meta[it->second];
        return m.mtime == mtime && m.size == size;
    }
    if (auto it = m_skipped.find(key); it != m_skipped.end()) {
        return it->second.first == mtime && it->second.second == size;
    }
    return false;
}

bool VectorStore::isVideoUpToDate(const QString &path, int64_t mtime, int64_t size) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::string key = path.toUtf8().toStdString();
    if (auto it = m_videoPathToIdx.find(key); it != m_videoPathToIdx.end()) {
        const PhotoMeta &m = m_videos[it->second];
        return m.mtime == mtime && m.size == size;
    }
    if (auto it = m_skippedVideos.find(key); it != m_skippedVideos.end()) {
        return it->second.first == mtime && it->second.second == size;
    }
    return false;
}

std::optional<std::pair<QuantizedEmbedding, PhotoKind>> VectorStore::lookupByHash(const QString &hash, int64_t size) const
{
    const std::string hk = hashSizeKey(hash, size);
    if (hk.empty()) return std::nullopt;
    std::lock_guard<std::mutex> lock(m_mutex);
    auto it = m_hashToIdx.find(hk);
    if (it == m_hashToIdx.end()) return std::nullopt;
    return std::make_pair(m_vectors[it->second], m_meta[it->second].kind);
}

bool VectorStore::upsertFloat(const PhotoMeta &meta, const Embedding &emb, const std::string &modelName)
{
    return upsert(meta, QuantizedEmbedding::quantize(emb), modelName);
}

bool VectorStore::upsert(const PhotoMeta &meta, const QuantizedEmbedding &qemb, const std::string &modelName)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db || !m_upsertPhotoStmt) return false;

    PhotoMeta normMeta = meta;
    normMeta.path = QDir::cleanPath(meta.path);
    const QByteArray utf8Path = normMeta.path.toUtf8();
    const QByteArray utf8Hash = normMeta.hash.toUtf8();
    const auto blob = serializeQuantized(qemb);

    sqlite3_reset(m_upsertPhotoStmt);
    sqlite3_clear_bindings(m_upsertPhotoStmt);
    sqlite3_bind_text(m_upsertPhotoStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(m_upsertPhotoStmt, 2, normMeta.mtime);
    sqlite3_bind_int64(m_upsertPhotoStmt, 3, normMeta.size);
    sqlite3_bind_int(m_upsertPhotoStmt, 4, normMeta.width);
    sqlite3_bind_int(m_upsertPhotoStmt, 5, normMeta.height);
    sqlite3_bind_text(m_upsertPhotoStmt, 6, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
    sqlite3_bind_blob(m_upsertPhotoStmt, 7, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(m_upsertPhotoStmt, 8, utf8Hash.constData(), utf8Hash.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int(m_upsertPhotoStmt, 9, static_cast<int>(normMeta.kind));

    const bool ok = (sqlite3_step(m_upsertPhotoStmt) == SQLITE_DONE);
    sqlite3_reset(m_upsertPhotoStmt);
    if (!ok) return false;

    const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
    m_skipped.erase(key);

    const uint8_t newSlot = static_cast<uint8_t>(kindSlot(normMeta.kind));
    auto it = m_pathToIdx.find(key);
    std::size_t idx = 0;
    if (it != m_pathToIdx.end()) {
        idx = it->second;
        const std::string oldHk = hashSizeKey(m_meta[idx].hash, m_meta[idx].size);
        if (!oldHk.empty()) {
            if (auto hit = m_hashToIdx.find(oldHk); hit != m_hashToIdx.end() && hit->second == idx) {
                m_hashToIdx.erase(hit);
            }
        }
        const uint8_t oldSlot = m_kinds[idx];
        if (oldSlot != newSlot) {
            if (m_kindCounts[oldSlot] > 0) --m_kindCounts[oldSlot];
            ++m_kindCounts[newSlot];
            m_kinds[idx] = newSlot;
        }
        m_meta[idx] = normMeta;
        m_vectors[idx] = qemb;
    } else {
        idx = m_meta.size();
        m_pathToIdx[key] = idx;
        m_meta.push_back(normMeta);
        m_kinds.push_back(newSlot);
        m_vectors.push_back(qemb);
        ++m_kindCounts[newSlot];
    }
    if (!normMeta.hash.isEmpty()) {
        m_hashToIdx[hashSizeKey(normMeta.hash, normMeta.size)] = idx;
    }
    return true;
}

bool VectorStore::markSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return false;

    const char *sql = R"SQL(
        INSERT INTO photos(path, mtime, size, width, height, model, embedding, hash, kind, status)
        VALUES(?1, ?2, ?3, 0, 0, ?4, zeroblob(0), '', 0, 0)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            embedding=zeroblob(0),
            hash='',
            kind=0,
            status=0
    )SQL";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;

    const QByteArray utf8Path = path.toUtf8();
    sqlite3_bind_text(stmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, mtime);
    sqlite3_bind_int64(stmt, 3, size);
    sqlite3_bind_text(stmt, 4, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
    const bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    if (ok) {
        const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
        m_skipped[key] = {mtime, size};

        if (auto it = m_pathToIdx.find(key); it != m_pathToIdx.end()) {
            const std::size_t idx = it->second;
            const std::string oldHk = hashSizeKey(m_meta[idx].hash, m_meta[idx].size);
            if (!oldHk.empty()) {
                if (auto hit = m_hashToIdx.find(oldHk); hit != m_hashToIdx.end() && hit->second == idx) {
                    m_hashToIdx.erase(hit);
                }
            }
            const uint8_t oldSlot = m_kinds[idx];
            if (m_kindCounts[oldSlot] > 0) --m_kindCounts[oldSlot];
            const std::size_t last = m_meta.size() - 1;
            if (idx != last) {
                const std::string movedKey = m_meta[last].path.toUtf8().toStdString();
                const std::string movedHk = hashSizeKey(m_meta[last].hash, m_meta[last].size);
                m_meta[idx] = std::move(m_meta[last]);
                m_kinds[idx] = m_kinds[last];
                m_vectors[idx] = m_vectors[last];
                m_pathToIdx[movedKey] = idx;
                if (!movedHk.empty()) {
                    m_hashToIdx[movedHk] = idx;
                }
            }
            m_meta.pop_back();
            m_kinds.pop_back();
            m_vectors.pop_back();
            m_pathToIdx.erase(it);
        }
    }
    return ok;
}

bool VectorStore::upsertVideo(const PhotoMeta &meta,
                              const std::vector<VideoKeyframe> &frames,
                              const std::string &modelName,
                              const std::vector<SpeechSegment> &speech)
{
    if (frames.empty() && speech.empty()) return false;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return false;

    PhotoMeta normMeta = meta;
    normMeta.path = QDir::cleanPath(meta.path);
    normMeta.kind = isAudioMediaPath(normMeta.path) ? PhotoKind::Audio : PhotoKind::Video;
    const QByteArray utf8Path = normMeta.path.toUtf8();
    const QByteArray utf8Hash = normMeta.hash.toUtf8();

    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return false;
    }

    bool ok = true;
    sqlite3_stmt *vStmt = nullptr;
    const char *vSql = R"SQL(
        INSERT INTO videos(path, mtime, size, duration_sec, width, height, model, hash, status)
        VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            duration_sec=excluded.duration_sec,
            width=excluded.width,
            height=excluded.height,
            model=excluded.model,
            hash=excluded.hash,
            status=1
    )SQL";
    if (sqlite3_prepare_v2(m_db, vSql, -1, &vStmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(vStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int64(vStmt, 2, normMeta.mtime);
        sqlite3_bind_int64(vStmt, 3, normMeta.size);
        sqlite3_bind_int(vStmt, 4, normMeta.durationSec);
        sqlite3_bind_int(vStmt, 5, normMeta.width);
        sqlite3_bind_int(vStmt, 6, normMeta.height);
        sqlite3_bind_text(vStmt, 7, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
        sqlite3_bind_text(vStmt, 8, utf8Hash.constData(), utf8Hash.size(), SQLITE_TRANSIENT);
        ok = (sqlite3_step(vStmt) == SQLITE_DONE);
        sqlite3_finalize(vStmt);
    } else {
        ok = false;
    }

    if (ok) {
        sqlite3_stmt *delStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM video_frames WHERE path = ?1", -1, &delStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(delStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
            ok = (sqlite3_step(delStmt) == SQLITE_DONE);
            sqlite3_finalize(delStmt);
        } else {
            ok = false;
        }
    }

    if (ok) {
        sqlite3_stmt *delSpStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM video_speech WHERE path = ?1", -1, &delSpStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(delSpStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
            ok = (sqlite3_step(delSpStmt) == SQLITE_DONE);
            sqlite3_finalize(delSpStmt);
        } else {
            ok = false;
        }
    }

    if (ok && !frames.empty()) {
        sqlite3_stmt *insStmt = nullptr;
        if (sqlite3_prepare_v2(m_db,
                               "INSERT OR REPLACE INTO video_frames(path, timestamp_sec, embedding) VALUES(?1, ?2, ?3)",
                               -1,
                               &insStmt,
                               nullptr)
            == SQLITE_OK) {
            for (const VideoKeyframe &kf : frames) {
                const auto blob = serializeQuantized(kf.qemb);
                sqlite3_reset(insStmt);
                sqlite3_bind_text(insStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
                sqlite3_bind_int(insStmt, 2, std::max(0, kf.timestampSec));
                sqlite3_bind_blob(insStmt, 3, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
                if (sqlite3_step(insStmt) != SQLITE_DONE) {
                    ok = false;
                    break;
                }
            }
            sqlite3_finalize(insStmt);
        } else {
            ok = false;
        }
    }

    if (ok && !speech.empty()) {
        sqlite3_stmt *spStmt = nullptr;
        if (sqlite3_prepare_v2(m_db,
                               "INSERT INTO video_speech(path, timestamp_sec, text) VALUES(?1, ?2, ?3)",
                               -1,
                               &spStmt,
                               nullptr)
            == SQLITE_OK) {
            for (const SpeechSegment &seg : speech) {
                const QString cleanText = seg.text.simplified();
                if (cleanText.isEmpty()) continue;
                const QByteArray txtUtf8 = cleanText.toUtf8();
                sqlite3_reset(spStmt);
                sqlite3_bind_text(spStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
                sqlite3_bind_int(spStmt, 2, std::max(0, seg.timestampSec));
                sqlite3_bind_text(spStmt, 3, txtUtf8.constData(), txtUtf8.size(), SQLITE_TRANSIENT);
                if (sqlite3_step(spStmt) != SQLITE_DONE) {
                    ok = false;
                    break;
                }
            }
            sqlite3_finalize(spStmt);
        } else {
            ok = false;
        }
    }

    if (!ok || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }

    const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
    m_skippedVideos.erase(key);

    uint32_t vIdx = 0;
    if (auto it = m_videoPathToIdx.find(key); it != m_videoPathToIdx.end()) {
        vIdx = static_cast<uint32_t>(it->second);
        m_videos[vIdx] = normMeta;
        // Remove old frames for this videoIdx
        m_videoFrames.erase(std::remove_if(m_videoFrames.begin(), m_videoFrames.end(),
                                           [vIdx](const VideoFrameEntry &fe) { return fe.videoIdx == vIdx; }),
                            m_videoFrames.end());
    } else {
        vIdx = static_cast<uint32_t>(m_videos.size());
        m_videoPathToIdx[key] = vIdx;
        m_videos.push_back(normMeta);
        rebuildKindCountsLocked();
    }

    for (const VideoKeyframe &kf : frames) {
        m_videoFrames.push_back(VideoFrameEntry{vIdx, static_cast<uint32_t>(std::max(0, kf.timestampSec)), kf.qemb});
    }
    return true;
}

bool VectorStore::markVideoSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return false;
    const QByteArray utf8Path = QDir::cleanPath(path).toUtf8();
    const char *sql = R"SQL(
        INSERT INTO videos(path, mtime, size, duration_sec, width, height, model, hash, status)
        VALUES(?1, ?2, ?3, 0, 0, 0, ?4, '', 0)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            status=0
    )SQL";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, mtime);
    sqlite3_bind_int64(stmt, 3, size);
    sqlite3_bind_text(stmt, 4, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
    const bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    if (ok) {
        sqlite3_stmt *delStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM video_frames WHERE path = ?1", -1, &delStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(delStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
            sqlite3_step(delStmt);
            sqlite3_finalize(delStmt);
        }
        const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
        m_skippedVideos[key] = {mtime, size};
        if (m_videoPathToIdx.count(key) > 0) {
            loadCacheLocked();
        }
    }
    return ok;
}

std::size_t VectorStore::compactLegacyFloatRows()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db || m_legacyFloatIndices.empty()) return 0;

    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }

    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db,
                           "UPDATE photos SET embedding = ?1 WHERE path = ?2 AND length(embedding) = 3072",
                           -1,
                           &stmt,
                           nullptr)
        != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        return 0;
    }

    std::size_t updated = 0;
    bool allOk = true;
    for (std::size_t idx : m_legacyFloatIndices) {
        if (idx >= m_meta.size()) continue;
        const auto blob = serializeQuantized(m_vectors[idx]);
        const QByteArray utf8Path = m_meta[idx].path.toUtf8();
        sqlite3_reset(stmt);
        sqlite3_bind_blob(stmt, 1, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            allOk = false;
            break;
        }
        updated += static_cast<std::size_t>(sqlite3_changes(m_db));
    }
    sqlite3_finalize(stmt);

    if (!allOk || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        return 0;
    }

    m_legacyFloatIndices.clear();
    m_legacyFloatIndices.shrink_to_fit();
    sqlite3_exec(m_db, "VACUUM;", nullptr, nullptr, nullptr);
    sqlite3_exec(m_db, "PRAGMA wal_checkpoint(TRUNCATE);", nullptr, nullptr, nullptr);
    return updated;
}

std::size_t VectorStore::backfillUnknownKinds(const std::function<PhotoKind(const QuantizedEmbedding &)> &classifier)
{
    if (!classifier) return 0;

    std::vector<std::pair<std::string, QuantizedEmbedding>> todo;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (std::size_t i = 0; i < m_meta.size(); ++i) {
            if (m_meta[i].kind == PhotoKind::Unknown) {
                todo.emplace_back(m_meta[i].path.toUtf8().toStdString(), m_vectors[i]);
            }
        }
    }
    if (todo.empty()) return 0;

    std::vector<std::pair<std::string, PhotoKind>> results;
    results.reserve(todo.size());
    for (const auto &[pathKey, qemb] : todo) {
        const PhotoKind k = classifier(qemb);
        if (k != PhotoKind::Unknown) {
            results.emplace_back(pathKey, k);
        }
    }
    if (results.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "UPDATE photos SET kind = ?1 WHERE path = ?2", -1, &stmt, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        return 0;
    }

    std::size_t updated = 0;
    bool allOk = true;
    for (const auto &[pathKey, k] : results) {
        auto it = m_pathToIdx.find(pathKey);
        if (it == m_pathToIdx.end()) continue;
        sqlite3_reset(stmt);
        sqlite3_bind_int(stmt, 1, static_cast<int>(k));
        sqlite3_bind_text(stmt, 2, pathKey.data(), static_cast<int>(pathKey.size()), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            allOk = false;
            break;
        }
        m_meta[it->second].kind = k;
        m_kinds[it->second] = static_cast<uint8_t>(kindSlot(k));
        ++updated;
    }
    sqlite3_finalize(stmt);
    if (!allOk || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        loadCacheLocked();
        return 0;
    }
    rebuildKindCountsLocked();
    return updated;
}

std::size_t VectorStore::refineKindsByMetadata(const std::function<std::optional<PhotoKind>(const QString &)> &metaClassifier)
{
    if (!metaClassifier) return 0;

    std::vector<std::pair<std::string, std::pair<QString, PhotoKind>>> snapshot;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        snapshot.reserve(m_meta.size());
        for (const auto &m : m_meta) {
            snapshot.emplace_back(m.path.toUtf8().toStdString(), std::make_pair(m.path, m.kind));
        }
    }
    if (snapshot.empty()) return 0;

    std::vector<std::pair<std::string, PhotoKind>> updates;
    for (const auto &[pathKey, info] : snapshot) {
        if (const auto mk = metaClassifier(info.first); mk.has_value() && *mk != info.second) {
            updates.emplace_back(pathKey, *mk);
        }
    }
    if (updates.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "UPDATE photos SET kind = ?1 WHERE path = ?2", -1, &stmt, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        return 0;
    }

    std::size_t updated = 0;
    bool allOk = true;
    for (const auto &[pathKey, k] : updates) {
        auto it = m_pathToIdx.find(pathKey);
        if (it == m_pathToIdx.end()) continue;
        sqlite3_reset(stmt);
        sqlite3_bind_int(stmt, 1, static_cast<int>(k));
        sqlite3_bind_text(stmt, 2, pathKey.data(), static_cast<int>(pathKey.size()), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            allOk = false;
            break;
        }
        m_meta[it->second].kind = k;
        m_kinds[it->second] = static_cast<uint8_t>(kindSlot(k));
        ++updated;
    }
    sqlite3_finalize(stmt);
    if (!allOk || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        loadCacheLocked();
        return 0;
    }
    rebuildKindCountsLocked();
    return updated;
}

std::optional<QuantizedEmbedding> VectorStore::lookupEmbeddingByPath(const QString &path) const
{
    const std::string key = QDir::cleanPath(path).toUtf8().toStdString();
    std::lock_guard<std::mutex> lock(m_mutex);
    if (auto it = m_pathToIdx.find(key); it != m_pathToIdx.end()) {
        return m_vectors[it->second];
    }
    return std::nullopt;
}

std::size_t VectorStore::pruneMissing(const QStringList &knownRoots)
{
    QStringList activeRoots;
    for (const QString &root : knownRoots) {
        const QFileInfo rfi(root);
        if (!rfi.exists() || !rfi.isDir()) continue;
        if (QDir(root).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot)) continue;
        QString norm = QDir::cleanPath(root);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        activeRoots.push_back(norm);
    }

    auto underActive = [&](const QString &p) {
        if (knownRoots.isEmpty()) return true;
        for (const QString &ar : activeRoots) {
            if (p.startsWith(ar)) return true;
        }
        return false;
    };

    std::vector<QString> missingPhotos;
    std::vector<QString> missingVideos;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &m : m_meta) {
            if (underActive(m.path) && !QFileInfo::exists(m.path)) {
                missingPhotos.push_back(m.path);
            }
        }
        for (const auto &[skipKey, _] : m_skipped) {
            const QString sp = QString::fromUtf8(skipKey.data(), static_cast<qsizetype>(skipKey.size()));
            if (underActive(sp) && !QFileInfo::exists(sp)) {
                missingPhotos.push_back(sp);
            }
        }
        for (const auto &v : m_videos) {
            if (underActive(v.path) && !QFileInfo::exists(v.path)) {
                missingVideos.push_back(v.path);
            }
        }
        for (const auto &[skipKey, _] : m_skippedVideos) {
            const QString sp = QString::fromUtf8(skipKey.data(), static_cast<qsizetype>(skipKey.size()));
            if (underActive(sp) && !QFileInfo::exists(sp)) {
                missingVideos.push_back(sp);
            }
        }
    }
    if (missingPhotos.empty() && missingVideos.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }

    bool ok = true;
    if (!missingPhotos.empty()) {
        sqlite3_stmt *stmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM photos WHERE path = ?1", -1, &stmt, nullptr) == SQLITE_OK) {
            for (const QString &p : missingPhotos) {
                const QByteArray u = p.toUtf8();
                sqlite3_reset(stmt);
                sqlite3_bind_text(stmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
                if (sqlite3_step(stmt) != SQLITE_DONE) {
                    ok = false;
                    break;
                }
            }
            sqlite3_finalize(stmt);
        } else {
            ok = false;
        }
    }
    if (ok && !missingVideos.empty()) {
        sqlite3_stmt *vStmt = nullptr;
        sqlite3_stmt *fStmt = nullptr;
        sqlite3_stmt *sStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM videos WHERE path = ?1", -1, &vStmt, nullptr) == SQLITE_OK
            && sqlite3_prepare_v2(m_db, "DELETE FROM video_frames WHERE path = ?1", -1, &fStmt, nullptr) == SQLITE_OK
            && sqlite3_prepare_v2(m_db, "DELETE FROM video_speech WHERE path = ?1", -1, &sStmt, nullptr) == SQLITE_OK) {
            for (const QString &p : missingVideos) {
                const QByteArray u = p.toUtf8();
                sqlite3_reset(vStmt);
                sqlite3_bind_text(vStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
                sqlite3_reset(fStmt);
                sqlite3_bind_text(fStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
                sqlite3_reset(sStmt);
                sqlite3_bind_text(sStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
                if (sqlite3_step(vStmt) != SQLITE_DONE || sqlite3_step(fStmt) != SQLITE_DONE
                    || sqlite3_step(sStmt) != SQLITE_DONE) {
                    ok = false;
                    break;
                }
            }
        } else {
            ok = false;
        }
        if (vStmt) sqlite3_finalize(vStmt);
        if (fStmt) sqlite3_finalize(fStmt);
        if (sStmt) sqlite3_finalize(sStmt);
    }

    if (ok && sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK) {
        loadCacheLocked();
        return missingPhotos.size() + missingVideos.size();
    }
    sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
    return 0;
}

std::size_t VectorStore::pruneExcluded(const std::unordered_set<std::string> &allowedPaths,
                                       const QStringList &scannedRoots)
{
    if (scannedRoots.isEmpty()) return 0;
    QStringList activeRoots;
    for (const QString &root : scannedRoots) {
        const QFileInfo rfi(root);
        if (!rfi.exists() || !rfi.isDir()) continue;
        if (QDir(root).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot)) continue;
        QString norm = QDir::cleanPath(root);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        activeRoots.push_back(norm);
    }
    if (activeRoots.isEmpty()) return 0;

    std::vector<QString> toRemove;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &m : m_meta) {
            bool underActiveRoot = false;
            for (const QString &ar : activeRoots) {
                if (m.path.startsWith(ar)) {
                    underActiveRoot = true;
                    break;
                }
            }
            if (!underActiveRoot) continue;
            if (allowedPaths.find(m.path.toUtf8().toStdString()) == allowedPaths.end()) {
                toRemove.push_back(m.path);
            }
        }
    }
    if (toRemove.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }
    bool ok = true;
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM photos WHERE path = ?1", -1, &stmt, nullptr) == SQLITE_OK) {
        for (const QString &p : toRemove) {
            const QByteArray u = p.toUtf8();
            sqlite3_reset(stmt);
            sqlite3_bind_text(stmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            if (sqlite3_step(stmt) != SQLITE_DONE) {
                ok = false;
                break;
            }
        }
        sqlite3_finalize(stmt);
    } else {
        ok = false;
    }
    if (ok && sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK) {
        loadCacheLocked();
        return toRemove.size();
    }
    sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
    return 0;
}

std::size_t VectorStore::pruneExcludedVideos(const std::unordered_set<std::string> &allowedVideoPaths,
                                             const QStringList &scannedRoots)
{
    if (scannedRoots.isEmpty()) return 0;
    QStringList activeRoots;
    for (const QString &root : scannedRoots) {
        const QFileInfo rfi(root);
        if (!rfi.exists() || !rfi.isDir()) continue;
        if (QDir(root).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot)) continue;
        QString norm = QDir::cleanPath(root);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        activeRoots.push_back(norm);
    }
    if (activeRoots.isEmpty()) return 0;

    std::vector<QString> toRemove;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &v : m_videos) {
            bool underActive = false;
            for (const QString &ar : activeRoots) {
                if (v.path.startsWith(ar)) {
                    underActive = true;
                    break;
                }
            }
            if (!underActive) continue;
            if (allowedVideoPaths.find(v.path.toUtf8().toStdString()) == allowedVideoPaths.end()) {
                toRemove.push_back(v.path);
            }
        }
    }
    if (toRemove.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) return 0;
    bool ok = true;
    sqlite3_stmt *vStmt = nullptr;
    sqlite3_stmt *fStmt = nullptr;
    sqlite3_stmt *sStmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM videos WHERE path = ?1", -1, &vStmt, nullptr) == SQLITE_OK
        && sqlite3_prepare_v2(m_db, "DELETE FROM video_frames WHERE path = ?1", -1, &fStmt, nullptr) == SQLITE_OK
        && sqlite3_prepare_v2(m_db, "DELETE FROM video_speech WHERE path = ?1", -1, &sStmt, nullptr) == SQLITE_OK) {
        for (const QString &p : toRemove) {
            const QByteArray u = p.toUtf8();
            sqlite3_reset(vStmt);
            sqlite3_bind_text(vStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            sqlite3_reset(fStmt);
            sqlite3_bind_text(fStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            sqlite3_reset(sStmt);
            sqlite3_bind_text(sStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            if (sqlite3_step(vStmt) != SQLITE_DONE || sqlite3_step(fStmt) != SQLITE_DONE
                || sqlite3_step(sStmt) != SQLITE_DONE) {
                ok = false;
                break;
            }
        }
    } else {
        ok = false;
    }
    if (vStmt) sqlite3_finalize(vStmt);
    if (fStmt) sqlite3_finalize(fStmt);
    if (sStmt) sqlite3_finalize(sStmt);
    if (ok && sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK) {
        loadCacheLocked();
        return toRemove.size();
    }
    sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
    return 0;
}

bool VectorStore::hasNonNoiseInDir(const QString &dirPath) const
{
    QString prefix = QDir::cleanPath(dirPath);
    if (!prefix.endsWith(QLatin1Char('/'))) prefix.append(QLatin1Char('/'));
    std::lock_guard<std::mutex> lock(m_mutex);
    for (std::size_t i = 0; i < m_meta.size(); ++i) {
        if (m_kinds[i] == static_cast<uint8_t>(PhotoKind::TextureNoise)) continue;
        if (m_meta[i].path.startsWith(prefix)) {
            const qsizetype slashAfter = m_meta[i].path.indexOf(QLatin1Char('/'), prefix.size());
            if (slashAfter < 0) return true;
        }
    }
    return false;
}

std::vector<SearchHit> VectorStore::searchVideoSpeech(const QString &query,
                                                      const QString &folderPrefix,
                                                      int limit,
                                                      std::optional<PhotoKind> kindFilter) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db || limit <= 0 || m_videos.empty()) return {};

    const QString normQuery = normalizeFuzzyToken(query);
    // Build safe FTS5 prefix query from alphanumeric tokens (bounded to 16 tokens against FTS DoS).
    QStringList ftsTokens;
    QString cur;
    for (const QChar ch : normQuery) {
        if (ch.isLetterOrNumber()) {
            cur.append(ch);
        } else {
            if (cur.size() >= 2 && ftsTokens.size() < 16) {
                ftsTokens.push_back(QStringLiteral("\"%1\"*").arg(cur));
            }
            cur.clear();
        }
    }
    if (cur.size() >= 2 && ftsTokens.size() < 16) {
        ftsTokens.push_back(QStringLiteral("\"%1\"*").arg(cur));
    }
    if (ftsTokens.isEmpty()) return {};

    QString normFolder = folderPrefix.trimmed();
    if (!normFolder.isEmpty()) {
        normFolder = QDir::cleanPath(normFolder);
        if (!normFolder.endsWith(QLatin1Char('/'))) normFolder.append(QLatin1Char('/'));
    }

    const QString ftsExpr = ftsTokens.join(QLatin1Char(' '));
    const QByteArray ftsUtf8 = ftsExpr.toUtf8();

    const char *sql = R"SQL(
        SELECT vs.path, vs.timestamp_sec,
               snippet(video_speech_fts, 0, '', '', '…', 14) AS matched_quote,
               bm25(video_speech_fts) AS rank_score
        FROM video_speech_fts
        JOIN video_speech vs ON vs.id = video_speech_fts.rowid
        WHERE video_speech_fts MATCH ?1
        ORDER BY rank_score ASC
        LIMIT ?2
    )SQL";

    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return {};
    }
    sqlite3_bind_text(stmt, 1, ftsUtf8.constData(), ftsUtf8.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, std::clamp(limit * 4, 20, 400));

    std::vector<SearchHit> hits;
    VideoDeduplicator videoDedup;
    while (sqlite3_step(stmt) == SQLITE_ROW && static_cast<int>(hits.size()) < limit) {
        const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));
        if (!pathTxt) continue;
        const std::string key(pathTxt);

        auto vit = m_videoPathToIdx.find(key);
        if (vit == m_videoPathToIdx.end()) continue;
        const PhotoMeta &vm = m_videos[vit->second];
        if (kindFilter.has_value() && vm.kind != *kindFilter) continue;
        if (!normFolder.isEmpty() && !vm.path.startsWith(normFolder)) continue;

        // Collapse duplicate copies of the same video (same hash or same stem + close duration).
        if (!videoDedup.accept(vm)) continue;

        const int tsSec = std::max(0, sqlite3_column_int(stmt, 1));
        QString snippet;
        if (const auto *txt = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 2))) {
            snippet = QString::fromUtf8(txt).simplified();
            if (snippet.size() > 96) {
                snippet = snippet.left(93).trimmed() + QStringLiteral("…");
            }
        }
        const double bm25Val = sqlite3_column_double(stmt, 3);
        // Convert negative SQLite BM25 score into high positive confidence (0.50..0.95) above visual scores.
        const float score = static_cast<float>(0.50 + 0.45 / (1.0 + std::exp(bm25Val * 0.25)));
        hits.push_back(SearchHit{vm, score, tsSec, true, snippet});
    }
    sqlite3_finalize(stmt);

    // Fuzzy fallback when exact FTS5 returned fewer than 3 hits: tolerates typos (Damerau-Levenshtein),
    // ё->е, RU/EN inflections, and minor ASR transcription slips.
    if (static_cast<int>(hits.size()) < std::min(limit, 3)) {
        const QStringList qTokens = tokenizeForFuzzy(query, 3);
        if (!qTokens.isEmpty() && qTokens.size() <= 8) {
            sqlite3_stmt *fStmt = nullptr;
            if (sqlite3_prepare_v2(m_db, "SELECT path, timestamp_sec, text FROM video_speech", -1, &fStmt, nullptr)
                == SQLITE_OK) {
                struct FuzzyCand {
                    PhotoMeta meta;
                    int tsSec = 0;
                    int totalDist = 0;
                    QString snippet;
                };
                std::vector<FuzzyCand> cands;
                cands.reserve(32);

                while (sqlite3_step(fStmt) == SQLITE_ROW) {
                    const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(fStmt, 0));
                    const auto *textTxt = reinterpret_cast<const char *>(sqlite3_column_text(fStmt, 2));
                    if (!pathTxt || !textTxt) continue;

                    const std::string key(pathTxt);
                    auto vit = m_videoPathToIdx.find(key);
                    if (vit == m_videoPathToIdx.end()) continue;
                    const PhotoMeta &vm = m_videos[vit->second];
                    if (kindFilter.has_value() && vm.kind != *kindFilter) continue;
                    if (!normFolder.isEmpty() && !vm.path.startsWith(normFolder)) continue;

                    const QString rawText = QString::fromUtf8(textTxt);
                    const QStringList rowTokens = tokenizeForFuzzy(rawText, 2);
                    if (rowTokens.isEmpty()) continue;

                    int totalDist = 0;
                    bool allMatched = true;
                    QString firstMatchedWord;
                    for (const QString &qt : qTokens) {
                        int bestD = 999;
                        QString bestWord;
                        for (const QString &rt : rowTokens) {
                            int d = 0;
                            if (fuzzyTokenMatches(qt, rt, &d)) {
                                if (d < bestD) {
                                    bestD = d;
                                    bestWord = rt;
                                    if (bestD == 0) break;
                                }
                            }
                        }
                        if (bestD > 10) {
                            allMatched = false;
                            break;
                        }
                        if (firstMatchedWord.isEmpty()) firstMatchedWord = bestWord;
                        totalDist += bestD;
                    }
                    if (!allMatched) continue;

                    const int tsSec = std::max(0, sqlite3_column_int(fStmt, 1));
                    QString snip = rawText.simplified();
                    if (snip.size() > 96) {
                        const qsizetype pos = firstMatchedWord.isEmpty()
                            ? -1
                            : normalizeFuzzyToken(snip).indexOf(firstMatchedWord);
                        if (pos > 28) {
                            const qsizetype start = std::max<qsizetype>(0, pos - 24);
                            snip = QStringLiteral("…") + snip.mid(start, 90).trimmed() + QStringLiteral("…");
                        } else {
                            snip = snip.left(93).trimmed() + QStringLiteral("…");
                        }
                    }
                    cands.push_back(FuzzyCand{vm, tsSec, totalDist, std::move(snip)});
                }
                sqlite3_finalize(fStmt);

                std::stable_sort(cands.begin(), cands.end(), [](const FuzzyCand &a, const FuzzyCand &b) {
                    return a.totalDist < b.totalDist;
                });
                for (auto &fc : cands) {
                    if (static_cast<int>(hits.size()) >= limit) break;
                    if (!videoDedup.accept(fc.meta)) continue;
                    const float avgDist = static_cast<float>(fc.totalDist) / static_cast<float>(qTokens.size());
                    const float score = std::clamp(0.49f - 0.06f * avgDist, 0.30f, 0.49f);
                    hits.push_back(SearchHit{std::move(fc.meta), score, fc.tsSec, true, std::move(fc.snippet)});
                }
            }
        }
    }

    return hits;
}

std::vector<SearchHit> VectorStore::search(const Embedding &queryEmb, const SearchOptions &opts) const
{
    return searchQuantized(QuantizedEmbedding::quantize(queryEmb), opts);
}

std::vector<SearchHit> VectorStore::searchQuantized(const QuantizedEmbedding &qQuery, const SearchOptions &opts) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (opts.limit <= 0) return {};

    QString normFolder = opts.folderPrefix.trimmed();
    if (!normFolder.isEmpty()) {
        normFolder = QDir::cleanPath(normFolder);
        if (!normFolder.endsWith(QLatin1Char('/'))) normFolder.append(QLatin1Char('/'));
    }
    const QString normExclude = opts.excludePath.isEmpty() ? QString() : QDir::cleanPath(opts.excludePath);

    QStringList lexTerms;
    lexTerms.reserve(opts.lexicalTerms.size());
    for (const QString &t : opts.lexicalTerms) {
        if (t.size() >= 3) lexTerms.push_back(t);
    }

    struct ScoredCand {
        float score;
        std::size_t idx;
        bool isVideo;
        int timestampSec;
        bool preBoosted = false;
    };

    const bool searchPhotos = !opts.kindFilter.has_value()
        || (*opts.kindFilter != PhotoKind::Video && *opts.kindFilter != PhotoKind::Audio);
    const bool searchVideos = !opts.kindFilter.has_value() || (*opts.kindFilter == PhotoKind::Video);

    // Calibrated category floors & adaptive gaps for normal semantic searches (floor in [0.075, 0.35)).
    // Explicit low-floor unit tests (<0.075) and high-floor image-similarity searches (>=0.35) keep caller values.
    const bool calibrate = (opts.floorScore >= 0.075f && opts.floorScore < 0.35f);
    float photoFloor = opts.floorScore;
    float tailPhotoFloor = opts.floorScore;
    float videoFloor = opts.floorScore;
    float effectiveGap = opts.adaptiveGap;
    if (calibrate) {
        if (!opts.kindFilter.has_value()) {
            photoFloor = std::max(photoFloor, 0.095f);
            tailPhotoFloor = photoFloor;
            videoFloor = std::max(videoFloor, 0.115f);
        } else {
            switch (*opts.kindFilter) {
            case PhotoKind::Photo:
                photoFloor = std::max(photoFloor, 0.098f);
                tailPhotoFloor = std::min(photoFloor, std::max(0.064f, opts.tailFloorScore));
                effectiveGap = std::clamp(effectiveGap, 0.015f, 0.070f);
                break;
            case PhotoKind::Infographic:
                photoFloor = std::max(photoFloor, 0.095f);
                tailPhotoFloor = photoFloor;
                effectiveGap = std::min(effectiveGap, 0.022f);
                break;
            case PhotoKind::Screenshot:
                photoFloor = std::max(photoFloor, 0.095f);
                tailPhotoFloor = photoFloor;
                effectiveGap = std::min(effectiveGap, 0.024f);
                break;
            case PhotoKind::Document:
                photoFloor = std::max(photoFloor, 0.098f);
                tailPhotoFloor = photoFloor;
                effectiveGap = std::min(effectiveGap, 0.020f);
                break;
            case PhotoKind::Video:
                videoFloor = std::max(videoFloor, 0.115f);
                effectiveGap = std::min(effectiveGap, 0.020f);
                break;
            default:
                break;
            }
        }
    }

    std::vector<ScoredCand> scored;
    float topSemScore = -1e9f;

    // 1. Scan photo vectors (SoA m_kinds check avoids touching 80-byte PhotoMeta when unscoped!).
    if (searchPhotos && !m_vectors.empty()) {
        const std::size_t n = m_vectors.size();
        const bool hasFolder = !normFolder.isEmpty();
        const bool hasExclude = !normExclude.isEmpty();
        const bool hasKind = opts.kindFilter.has_value();
        const uint8_t targetKind = hasKind ? static_cast<uint8_t>(kindSlot(*opts.kindFilter)) : 0;
        const uint8_t noiseKind = static_cast<uint8_t>(PhotoKind::TextureNoise);
        const bool trackDocDist = calibrate && hasKind && (*opts.kindFilter == PhotoKind::Document);

        std::vector<float> docDistScores;
        std::vector<ScoredCand> photoCands;
        double scoreSum = 0.0;
        double scoreSumSq = 0.0;
        std::size_t scannedCount = 0;
        const float scanFloor = tailPhotoFloor;
        const float preLexFloor = lexTerms.isEmpty() ? scanFloor : (scanFloor - 0.015f);
        for (std::size_t i = 0; i < n; ++i) {
            const uint8_t k = m_kinds[i];
            if (hasKind) {
                if (k != targetKind) continue;
            } else if (!opts.includeNoise && k == noiseKind) {
                continue;
            }
            if (hasExclude && m_meta[i].path == normExclude) continue;
            if (hasFolder && !m_meta[i].path.startsWith(normFolder)) continue;

            const float semScore = m_vectors[i].dotWith(qQuery);
            scoreSum += static_cast<double>(semScore);
            scoreSumSq += static_cast<double>(semScore) * static_cast<double>(semScore);
            ++scannedCount;
            if (trackDocDist) docDistScores.push_back(semScore);
            if (semScore >= scanFloor) {
                photoCands.push_back(ScoredCand{semScore, i, false, -1, false});
            } else if (semScore >= preLexFloor) {
                // Allow strong filename/path lexical match (+0.015) to rescue near-threshold visual hits
                // without applying the lexical boost twice later.
                for (const QString &lt : lexTerms) {
                    if (m_meta[i].path.contains(lt, Qt::CaseInsensitive)) {
                        photoCands.push_back(ScoredCand{semScore + 0.015f, i, false, -1, true});
                        break;
                    }
                }
            }
        }

        // Per-query two-stage statistical Z-score filter for Photos, Graphics (Infographic), and Screenshots
        // (0 ms overhead, computed in the same pass, active for any folder with N >= 5 items):
        //   Stage 1 (query acceptance on top-1): requires at least one genuine peak >= mean + minZScore * effStd
        //           and >= photoFloor, rejecting flat abstract noise and weak OOD queries even on small folders.
        //   Stage 2 (tail recall once top-1 passes): keeps sibling hits >= max(tailPhotoFloor, mean + tailZScore * effStd).
        float top1MinFloor = photoFloor;
        float tailMinFloor = tailPhotoFloor;
        const bool applyZScore = calibrate && scannedCount >= 5 && hasKind
            && (*opts.kindFilter == PhotoKind::Photo
                || *opts.kindFilter == PhotoKind::Infographic
                || *opts.kindFilter == PhotoKind::Screenshot);
        if (applyZScore) {
            const double mean = scoreSum / static_cast<double>(scannedCount);
            const double var = std::max(0.0, scoreSumSq / static_cast<double>(scannedCount) - mean * mean);
            const double sd = std::sqrt(var);
            // Clamp effective std so narrow abstract queries (especially at small N) cannot inflate Z-scores
            // and rich multi-hit visual collections are not penalized for a heavy right tail.
            const double effStd = std::clamp(sd, 0.0180, 0.0200);
            const double zFloorTop1 = mean + static_cast<double>(opts.minZScore) * effStd;
            const double effTailZ = std::min(static_cast<double>(opts.minZScore), static_cast<double>(opts.tailZScore));
            const double zFloorTail = mean + effTailZ * effStd;
            top1MinFloor = std::max(top1MinFloor, static_cast<float>(zFloorTop1));
            tailMinFloor = std::min(top1MinFloor, std::max(tailMinFloor, static_cast<float>(zFloorTail)));
        }

        // For scanned-document image search, require a real peak above the collection median
        // so generic text-bearing queries ("mars codex") don't flood results with every scanned page.
        if (trackDocDist && docDistScores.size() >= 15) {
            const std::size_t midIdx = docDistScores.size() / 2;
            std::nth_element(docDistScores.begin(),
                             docDistScores.begin() + static_cast<std::ptrdiff_t>(midIdx),
                             docDistScores.end());
            const float median = docDistScores[midIdx];
            const float docFloor = std::min(0.145f, median + 0.025f);
            top1MinFloor = std::max(top1MinFloor, docFloor);
            tailMinFloor = std::max(tailMinFloor, docFloor);
        }

        // Compositional grounding for long multi-word queries (>=3 content words): prevent single-word
        // shortcuts (e.g. matching only "Mars" on a 5-word fantasy OOD query) by requiring at least 2
        // distinct content words to align meaningfully with the candidate image.
        auto passesCompositionalCheck = [&](std::size_t photoIdx) -> bool {
            if (opts.contentWordEmbeddings.size() < 3) return true;
            int matchedWords = 0;
            const int needWords = std::max(2, static_cast<int>((opts.contentWordEmbeddings.size() + 1) / 2));
            for (const auto &wEmb : opts.contentWordEmbeddings) {
                if (m_vectors[photoIdx].dotWith(wEmb) >= 0.078f) {
                    if (++matchedWords >= needWords) return true;
                }
            }
            return false;
        };

        bool hasAcceptedTop1 = false;
        for (const ScoredCand &c : photoCands) {
            if (c.score >= top1MinFloor && passesCompositionalCheck(c.idx)) {
                hasAcceptedTop1 = true;
                break;
            }
        }

        if (hasAcceptedTop1) {
            for (const ScoredCand &c : photoCands) {
                if (c.score >= tailMinFloor && passesCompositionalCheck(c.idx)) {
                    if (c.score > topSemScore) topSemScore = c.score;
                    scored.push_back(c);
                }
            }
        }
    }

    // 2. Scan video keyframes (max-pool best frame + timestamp per video!).
    if (searchVideos && !m_videoFrames.empty()) {
        const std::size_t nv = m_videos.size();
        std::vector<float> bestScore(nv, -1e9f);
        std::vector<int> bestTs(nv, 0);
        std::vector<uint8_t> allowed(nv, 1);

        if (!normFolder.isEmpty() || !normExclude.isEmpty()) {
            for (std::size_t v = 0; v < nv; ++v) {
                if (!normExclude.isEmpty() && m_videos[v].path == normExclude) {
                    allowed[v] = 0;
                } else if (!normFolder.isEmpty() && !m_videos[v].path.startsWith(normFolder)) {
                    allowed[v] = 0;
                }
            }
        }

        for (const VideoFrameEntry &fe : m_videoFrames) {
            const uint32_t vi = fe.videoIdx;
            if (vi >= nv || !allowed[vi]) continue;
            const float s = fe.qemb.dotWith(qQuery);
            if (s > bestScore[vi]) {
                bestScore[vi] = s;
                bestTs[vi] = static_cast<int>(fe.timestampSec);
            }
        }

        // Robust lower-quartile (p25) query-bias baseline calibration for Video search:
        // unaffected even when 30%+ of the library matches the query, while cutting off flat high-bias
        // out-of-distribution queries (e.g. abstract phrases whose p25 background is elevated).
        float effVideoFloor = videoFloor;
        if (calibrate && opts.kindFilter.has_value() && *opts.kindFilter == PhotoKind::Video) {
            std::vector<float> validScores;
            validScores.reserve(nv);
            for (std::size_t v = 0; v < nv; ++v) {
                if (allowed[v] && bestScore[v] > -1e8f) {
                    validScores.push_back(bestScore[v]);
                }
            }
            if (validScores.size() >= 40) {
                const std::size_t p25Idx = validScores.size() / 4;
                std::nth_element(validScores.begin(),
                                 validScores.begin() + static_cast<std::ptrdiff_t>(p25Idx),
                                 validScores.end());
                const float p25 = validScores[p25Idx];
                effVideoFloor = std::max(effVideoFloor, p25 + 0.054f);
            }
        }

        for (std::size_t v = 0; v < nv; ++v) {
            if (!allowed[v]) continue;
            const float semScore = bestScore[v];
            if (semScore >= effVideoFloor) {
                if (semScore > topSemScore) topSemScore = semScore;
                scored.push_back(ScoredCand{semScore, v, true, bestTs[v]});
            }
        }
    }

    if (scored.empty()) return {};

    // Tight adaptive cutoff: combines per-type floor + gap from top semantic hit so weak tails
    // (e.g. non-river images under "река") are cleanly cut off while strong multi-match queries ("храм") keep all hits!
    const float adaptiveFloor = topSemScore - effectiveGap;
    std::vector<ScoredCand> filtered;
    filtered.reserve(scored.size());
    for (const ScoredCand &c : scored) {
        if (c.score < adaptiveFloor) continue;
        float finalScore = c.score;
        const PhotoMeta &meta = c.isVideo ? m_videos[c.idx] : m_meta[c.idx];
        if (!opts.kindFilter.has_value() && !c.isVideo && m_kinds[c.idx] == static_cast<uint8_t>(PhotoKind::Photo)) {
            finalScore += 0.006f;
        }
        if (!lexTerms.isEmpty() && !c.preBoosted) {
            // Zero-allocation case-insensitive substring check (replaces path.toLower()!).
            for (const QString &lt : lexTerms) {
                if (meta.path.contains(lt, Qt::CaseInsensitive)) {
                    finalScore += 0.015f;
                    break;
                }
            }
        }
        filtered.push_back(ScoredCand{finalScore, c.idx, c.isVideo, c.timestampSec, c.preBoosted});
    }

    const std::size_t limitSz = static_cast<std::size_t>(std::clamp(opts.limit, 1, 500));
    const std::size_t wantSort = std::min<std::size_t>(
        filtered.size(),
        opts.collapseNearDuplicates ? std::min<std::size_t>(filtered.size(), limitSz * 8) : limitSz);
    std::partial_sort(filtered.begin(), filtered.begin() + static_cast<std::ptrdiff_t>(wantSort), filtered.end(),
                      [](const ScoredCand &a, const ScoredCand &b) { return a.score > b.score; });

    std::vector<SearchHit> hits;
    hits.reserve(limitSz);
    std::vector<std::size_t> keptPhotoIndices;
    keptPhotoIndices.reserve(limitSz);
    VideoDeduplicator videoDedup;

    for (std::size_t i = 0; i < wantSort && hits.size() < limitSz; ++i) {
        const ScoredCand &c = filtered[i];
        if (c.isVideo) {
            if (opts.collapseNearDuplicates && !videoDedup.accept(m_videos[c.idx])) {
                continue;
            }
        } else if (opts.collapseNearDuplicates) {
            bool isDup = false;
            for (std::size_t prevIdx : keptPhotoIndices) {
                if (m_vectors[c.idx].dotWith(m_vectors[prevIdx]) >= 0.985f) {
                    isDup = true;
                    break;
                }
            }
            if (isDup) continue;
            keptPhotoIndices.push_back(c.idx);
        }
        const PhotoMeta &meta = c.isVideo ? m_videos[c.idx] : m_meta[c.idx];
        hits.push_back(SearchHit{meta, c.score, c.timestampSec});
    }
    return hits;
}

std::vector<PhotoMeta> VectorStore::recentPhotos(int limit,
                                                 bool includeNoise,
                                                 std::optional<PhotoKind> kindFilter,
                                                 const QString &folderPrefix) const
{
    QString normFolder = folderPrefix.trimmed();
    if (!normFolder.isEmpty()) {
        normFolder = QDir::cleanPath(normFolder);
        if (!normFolder.endsWith(QLatin1Char('/'))) normFolder.append(QLatin1Char('/'));
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    if (kindFilter.has_value() && (*kindFilter == PhotoKind::Video || *kindFilter == PhotoKind::Audio)) {
        std::vector<std::size_t> indices;
        indices.reserve(m_videos.size());
        for (std::size_t i = 0; i < m_videos.size(); ++i) {
            if (m_videos[i].kind != *kindFilter) continue;
            if (!normFolder.isEmpty() && !m_videos[i].path.startsWith(normFolder)) continue;
            indices.push_back(i);
        }
        const std::size_t k = std::min<std::size_t>(indices.size(), static_cast<std::size_t>(std::max(0, limit)));
        if (k == 0) return {};
        std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(k), indices.end(),
                          [&](std::size_t a, std::size_t b) { return m_videos[a].mtime > m_videos[b].mtime; });
        std::vector<PhotoMeta> out;
        out.reserve(k);
        for (std::size_t i = 0; i < k; ++i) out.push_back(m_videos[indices[i]]);
        return out;
    }

    std::vector<std::size_t> indices;
    indices.reserve(m_meta.size());
    for (std::size_t i = 0; i < m_meta.size(); ++i) {
        if (!normFolder.isEmpty() && !m_meta[i].path.startsWith(normFolder)) {
            continue;
        }
        if (kindFilter.has_value()) {
            if (m_meta[i].kind != *kindFilter) continue;
        } else if (!includeNoise && m_meta[i].kind == PhotoKind::TextureNoise) {
            continue;
        }
        indices.push_back(i);
    }
    const std::size_t k = std::min<std::size_t>(indices.size(), static_cast<std::size_t>(std::max(0, limit)));
    if (k == 0) return {};

    std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(k), indices.end(),
                      [&](std::size_t a, std::size_t b) { return m_meta[a].mtime > m_meta[b].mtime; });
    std::vector<PhotoMeta> out;
    out.reserve(k);
    for (std::size_t i = 0; i < k; ++i) {
        out.push_back(m_meta[indices[i]]);
    }
    return out;
}

std::size_t VectorStore::count() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_meta.size();
}

std::size_t VectorStore::videoCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_videos.size();
}

std::size_t VectorStore::videoFrameCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_videoFrames.size();
}

std::size_t VectorStore::countByKind(PhotoKind k) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_kindCounts[kindSlot(k)];
}

bool VectorStore::isDocumentUpToDate(const QString &path,
                                     int64_t mtime,
                                     int64_t size,
                                     const std::string &modelName) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::string key = QDir::cleanPath(path).toUtf8().toStdString();
    if (auto it = m_docPathToIdx.find(key); it != m_docPathToIdx.end()) {
        const auto &df = m_docFiles[it->second];
        return df.mtime == mtime && df.size == size && df.model == modelName;
    }
    if (auto it = m_skippedDocs.find(key); it != m_skippedDocs.end()) {
        return std::get<0>(it->second) == mtime && std::get<1>(it->second) == size
            && std::get<2>(it->second) == modelName;
    }
    return false;
}

bool VectorStore::upsertDocumentChunks(const QString &path,
                                       int64_t mtime,
                                       int64_t size,
                                       const std::string &modelName,
                                       const std::vector<DocChunkInput> &chunks)
{
    if (chunks.empty()) return false;
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return false;

    const QString normPath = QDir::cleanPath(path);
    const QByteArray utf8Path = normPath.toUtf8();

    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return false;
    }

    bool ok = true;
    int64_t fileId = 0;

    sqlite3_stmt *fStmt = nullptr;
    const char *fSql = R"SQL(
        INSERT INTO doc_files(path, mtime, size, model, status)
        VALUES(?1, ?2, ?3, ?4, 1)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            model=excluded.model,
            status=1
    )SQL";
    if (sqlite3_prepare_v2(m_db, fSql, -1, &fStmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(fStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int64(fStmt, 2, mtime);
        sqlite3_bind_int64(fStmt, 3, size);
        sqlite3_bind_text(fStmt, 4, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
        ok = (sqlite3_step(fStmt) == SQLITE_DONE);
        sqlite3_finalize(fStmt);
    } else {
        ok = false;
    }

    if (ok) {
        sqlite3_stmt *idStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "SELECT file_id FROM doc_files WHERE path = ?1", -1, &idStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(idStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
            if (sqlite3_step(idStmt) == SQLITE_ROW) {
                fileId = sqlite3_column_int64(idStmt, 0);
            } else {
                ok = false;
            }
            sqlite3_finalize(idStmt);
        } else {
            ok = false;
        }
    }

    if (ok) {
        sqlite3_stmt *delStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM doc_chunks WHERE file_id = ?1", -1, &delStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(delStmt, 1, fileId);
            ok = (sqlite3_step(delStmt) == SQLITE_DONE);
            sqlite3_finalize(delStmt);
        } else {
            ok = false;
        }
    }

    if (ok) {
        sqlite3_stmt *insStmt = nullptr;
        const char *insSql = R"SQL(
            INSERT INTO doc_chunks(file_id, path, mtime, chunk_idx, snippet, vec_int8)
            VALUES(?1, ?2, ?3, ?4, ?5, ?6)
        )SQL";
        if (sqlite3_prepare_v2(m_db, insSql, -1, &insStmt, nullptr) == SQLITE_OK) {
            for (const auto &ch : chunks) {
                const auto blob = ch.qemb.serialize();
                const QByteArray snipUtf8 = ch.snippet.toUtf8();
                sqlite3_reset(insStmt);
                sqlite3_bind_int64(insStmt, 1, fileId);
                sqlite3_bind_text(insStmt, 2, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
                sqlite3_bind_int64(insStmt, 3, mtime);
                sqlite3_bind_int(insStmt, 4, ch.chunkIdx);
                sqlite3_bind_text(insStmt, 5, snipUtf8.constData(), snipUtf8.size(), SQLITE_TRANSIENT);
                sqlite3_bind_blob(insStmt, 6, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
                if (sqlite3_step(insStmt) != SQLITE_DONE) {
                    ok = false;
                    break;
                }
            }
            sqlite3_finalize(insStmt);
        } else {
            ok = false;
        }
    }

    if (!ok || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        return false;
    }

    const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
    m_skippedDocs.erase(key);

    uint32_t docIdx = 0;
    if (auto it = m_docPathToIdx.find(key); it != m_docPathToIdx.end()) {
        docIdx = static_cast<uint32_t>(it->second);
        m_docFiles[docIdx] = DocFileEntry{fileId, normPath, mtime, size, modelName};
        m_docChunks.erase(std::remove_if(m_docChunks.begin(), m_docChunks.end(),
                                         [docIdx](const DocChunkEntry &ce) { return ce.docIdx == docIdx; }),
                          m_docChunks.end());
    } else {
        docIdx = static_cast<uint32_t>(m_docFiles.size());
        m_docPathToIdx[key] = docIdx;
        m_docFiles.push_back(DocFileEntry{fileId, normPath, mtime, size, modelName});
    }

    for (const auto &ch : chunks) {
        m_docChunks.push_back(DocChunkEntry{docIdx, ch.chunkIdx, ch.snippet, ch.qemb});
    }
    return true;
}

bool VectorStore::markDocumentSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return false;

    const QByteArray utf8Path = QDir::cleanPath(path).toUtf8();
    const char *sql = R"SQL(
        INSERT INTO doc_files(path, mtime, size, model, status)
        VALUES(?1, ?2, ?3, ?4, 0)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            model=excluded.model,
            status=0
    )SQL";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) return false;
    sqlite3_bind_text(stmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, mtime);
    sqlite3_bind_int64(stmt, 3, size);
    sqlite3_bind_text(stmt, 4, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
    const bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    if (ok) {
        sqlite3_stmt *delStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM doc_chunks WHERE path = ?1", -1, &delStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_text(delStmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
            sqlite3_step(delStmt);
            sqlite3_finalize(delStmt);
        }
        const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
        m_skippedDocs[key] = {mtime, size, modelName};
        if (m_docPathToIdx.count(key) > 0) {
            loadCacheLocked();
        }
    }
    return ok;
}

std::size_t VectorStore::pruneMissingDocuments(const QStringList &knownRoots)
{
    QStringList activeRoots;
    for (const QString &root : knownRoots) {
        const QFileInfo rfi(root);
        if (!rfi.exists() || !rfi.isDir()) continue;
        if (QDir(root).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot)) continue;
        QString norm = QDir::cleanPath(root);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        activeRoots.push_back(norm);
    }
    auto underActive = [&](const QString &p) {
        if (knownRoots.isEmpty()) return true;
        for (const QString &ar : activeRoots) {
            if (p.startsWith(ar)) return true;
        }
        return false;
    };

    std::vector<QString> missing;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &df : m_docFiles) {
            if (underActive(df.path) && !QFileInfo::exists(df.path)) {
                missing.push_back(df.path);
            }
        }
        for (const auto &[k, _] : m_skippedDocs) {
            const QString sp = QString::fromUtf8(k.data(), static_cast<qsizetype>(k.size()));
            if (underActive(sp) && !QFileInfo::exists(sp)) {
                missing.push_back(sp);
            }
        }
    }
    if (missing.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) return 0;

    bool ok = true;
    sqlite3_stmt *fStmt = nullptr;
    sqlite3_stmt *cStmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM doc_files WHERE path = ?1", -1, &fStmt, nullptr) == SQLITE_OK
        && sqlite3_prepare_v2(m_db, "DELETE FROM doc_chunks WHERE path = ?1", -1, &cStmt, nullptr) == SQLITE_OK) {
        for (const QString &p : missing) {
            const QByteArray u = p.toUtf8();
            sqlite3_reset(fStmt);
            sqlite3_bind_text(fStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            sqlite3_reset(cStmt);
            sqlite3_bind_text(cStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            if (sqlite3_step(fStmt) != SQLITE_DONE || sqlite3_step(cStmt) != SQLITE_DONE) {
                ok = false;
                break;
            }
        }
    } else {
        ok = false;
    }
    if (fStmt) sqlite3_finalize(fStmt);
    if (cStmt) sqlite3_finalize(cStmt);
    if (ok && sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK) {
        loadCacheLocked();
        return missing.size();
    }
    sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
    return 0;
}

std::size_t VectorStore::pruneExcludedDocuments(const std::unordered_set<std::string> &allowedDocPaths,
                                                const QStringList &scannedRoots)
{
    if (scannedRoots.isEmpty()) return 0;
    QStringList activeRoots;
    for (const QString &root : scannedRoots) {
        const QFileInfo rfi(root);
        if (!rfi.exists() || !rfi.isDir()) continue;
        if (QDir(root).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot)) continue;
        QString norm = QDir::cleanPath(root);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        activeRoots.push_back(norm);
    }
    if (activeRoots.isEmpty()) return 0;

    std::vector<QString> toRemove;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &df : m_docFiles) {
            bool under = false;
            for (const QString &ar : activeRoots) {
                if (df.path.startsWith(ar)) {
                    under = true;
                    break;
                }
            }
            if (!under) continue;
            if (allowedDocPaths.find(df.path.toUtf8().toStdString()) == allowedDocPaths.end()) {
                toRemove.push_back(df.path);
            }
        }
    }
    if (toRemove.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;
    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) return 0;
    bool ok = true;
    sqlite3_stmt *fStmt = nullptr;
    sqlite3_stmt *cStmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM doc_files WHERE path = ?1", -1, &fStmt, nullptr) == SQLITE_OK
        && sqlite3_prepare_v2(m_db, "DELETE FROM doc_chunks WHERE path = ?1", -1, &cStmt, nullptr) == SQLITE_OK) {
        for (const QString &p : toRemove) {
            const QByteArray u = p.toUtf8();
            sqlite3_reset(fStmt);
            sqlite3_bind_text(fStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            sqlite3_reset(cStmt);
            sqlite3_bind_text(cStmt, 1, u.constData(), u.size(), SQLITE_TRANSIENT);
            if (sqlite3_step(fStmt) != SQLITE_DONE || sqlite3_step(cStmt) != SQLITE_DONE) {
                ok = false;
                break;
            }
        }
    } else {
        ok = false;
    }
    if (fStmt) sqlite3_finalize(fStmt);
    if (cStmt) sqlite3_finalize(cStmt);
    if (ok && sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) == SQLITE_OK) {
        loadCacheLocked();
        return toRemove.size();
    }
    sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
    return 0;
}

std::vector<DocSearchHit> VectorStore::searchDocuments(const DocQuantizedEmbedding &qQuery,
                                                       const QString &folderPrefix,
                                                       int limit,
                                                       float minScore) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (limit <= 0 || m_docChunks.empty() || qQuery.q.empty()) return {};

    QString normFolder = folderPrefix.trimmed();
    if (!normFolder.isEmpty()) {
        normFolder = QDir::cleanPath(normFolder);
        if (!normFolder.endsWith(QLatin1Char('/'))) normFolder.append(QLatin1Char('/'));
    }

    const std::size_t nd = m_docFiles.size();
    std::vector<float> bestScore(nd, -1e9f);
    std::vector<int> bestChunkIdx(nd, -1);
    std::vector<const QString *> bestSnippet(nd, nullptr);

    for (const auto &ce : m_docChunks) {
        if (ce.docIdx >= nd) continue;
        if (ce.qemb.q.size() != qQuery.q.size()) continue;
        if (!normFolder.isEmpty() && !m_docFiles[ce.docIdx].path.startsWith(normFolder)) continue;
        const float s = ce.qemb.dotWith(qQuery);
        if (s > bestScore[ce.docIdx]) {
            bestScore[ce.docIdx] = s;
            bestChunkIdx[ce.docIdx] = ce.chunkIdx;
            bestSnippet[ce.docIdx] = &ce.snippet;
        }
    }

    std::vector<DocSearchHit> hits;
    for (std::size_t i = 0; i < nd; ++i) {
        if (bestScore[i] >= minScore && bestChunkIdx[i] >= 0) {
            const auto &df = m_docFiles[i];
            hits.push_back(DocSearchHit{
                df.fileId,
                df.path,
                df.mtime,
                bestChunkIdx[i],
                bestScore[i],
                bestSnippet[i] ? *bestSnippet[i] : QString(),
            });
        }
    }

    std::sort(hits.begin(), hits.end(), [](const DocSearchHit &a, const DocSearchHit &b) {
        return a.score > b.score;
    });
    if (static_cast<int>(hits.size()) > limit) {
        hits.resize(static_cast<std::size_t>(limit));
    }
    return hits;
}

std::size_t VectorStore::documentCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_docFiles.size();
}

std::size_t VectorStore::documentChunkCount() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_docChunks.size();
}

std::vector<RrfFusedItem> fuseRrfRankings(const std::vector<RrfRankedItem> &exactRanked,
                                          const std::vector<RrfRankedItem> &semanticRanked,
                                          double k,
                                          double exactWeight,
                                          double semanticWeight,
                                          int limit)
{
    if (limit <= 0) return {};
    const double safeK = std::max(1.0, k);
    std::unordered_map<std::string, std::size_t> byPath;
    std::vector<RrfFusedItem> fused;
    fused.reserve(exactRanked.size() + semanticRanked.size());

    for (std::size_t i = 0; i < exactRanked.size(); ++i) {
        const auto &item = exactRanked[i];
        if (item.path.isEmpty()) continue;
        const std::string key = QDir::cleanPath(item.path).toUtf8().toStdString();
        const double contrib = exactWeight / (safeK + static_cast<double>(i + 1));
        auto it = byPath.find(key);
        if (it == byPath.end()) {
            byPath[key] = fused.size();
            fused.push_back(RrfFusedItem{item.path, contrib, true, false, item.reason, {}});
        } else {
            fused[it->second].rrfScore += contrib;
            fused[it->second].inExact = true;
            if (fused[it->second].exactReason.isEmpty()) {
                fused[it->second].exactReason = item.reason;
            }
        }
    }

    for (std::size_t i = 0; i < semanticRanked.size(); ++i) {
        const auto &item = semanticRanked[i];
        if (item.path.isEmpty()) continue;
        const std::string key = QDir::cleanPath(item.path).toUtf8().toStdString();
        const double contrib = semanticWeight / (safeK + static_cast<double>(i + 1));
        auto it = byPath.find(key);
        if (it == byPath.end()) {
            byPath[key] = fused.size();
            fused.push_back(RrfFusedItem{item.path, contrib, false, true, {}, item.snippet});
        } else {
            fused[it->second].rrfScore += contrib;
            fused[it->second].inSemantic = true;
            if (fused[it->second].semanticSnippet.isEmpty()) {
                fused[it->second].semanticSnippet = item.snippet;
            }
        }
    }

    std::stable_sort(fused.begin(), fused.end(), [](const RrfFusedItem &a, const RrfFusedItem &b) {
        if (std::fabs(a.rrfScore - b.rrfScore) > 1e-12) {
            return a.rrfScore > b.rrfScore;
        }
        if (a.inExact != b.inExact) return a.inExact;
        return a.path < b.path;
    });

    if (static_cast<int>(fused.size()) > limit) {
        fused.resize(static_cast<std::size_t>(limit));
    }
    return fused;
}

ParsedVisualQuery parseVisualQuery(const QString &rawQuery)
{
    ParsedVisualQuery pq;
    const QStringList tokens = rawQuery.simplified().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    QStringList posTokens;
    QStringList negTokens;

    for (const QString &tok : tokens) {
        const QString lower = tok.toLower();
        if (lower.startsWith(QLatin1String("type:")) || lower.startsWith(QStringLiteral("тип:"))) {
            const auto colon = tok.indexOf(QLatin1Char(':'));
            const QString val = tok.mid(colon + 1).trimmed().toLower();
            if (val == QLatin1String("all") || val == QStringLiteral("все")) {
                pq.includeNoise = true;
                pq.kindFilter.reset();
            } else if (auto k = parsePhotoKindToken(val)) {
                pq.kindFilter = *k;
                if (*k == PhotoKind::TextureNoise) {
                    pq.includeNoise = true;
                }
            }
            continue;
        }
        if (tok.size() > 1 && tok.startsWith(QLatin1Char('-'))) {
            negTokens.push_back(tok.mid(1));
            continue;
        }
        posTokens.push_back(tok);
        if (tok.size() >= 3) {
            pq.lexicalTerms.push_back(tok);
        }
    }

    pq.positiveText = posTokens.join(QLatin1Char(' '));
    pq.negativeText = negTokens.join(QLatin1Char(' '));
    return pq;
}

std::vector<SearchHit> runVisualSearch(SiglipEngine &engine,
                                       const VectorStore &store,
                                       const QString &rawQuery,
                                       int limit,
                                       float floorScore,
                                       std::string *errorOut,
                                       const QString &folderPrefix)
{
    const int clampedLimit = std::clamp(limit, 1, 200);
    const ParsedVisualQuery pq = parseVisualQuery(rawQuery);
    if (pq.positiveText.isEmpty()) {
        if (pq.kindFilter.has_value() || pq.includeNoise) {
            const auto rec = store.recentPhotos(clampedLimit, pq.includeNoise, pq.kindFilter, folderPrefix);
            std::vector<SearchHit> hits;
            hits.reserve(rec.size());
            for (const auto &m : rec) {
                hits.push_back(SearchHit{m, 1.0f, (m.kind == PhotoKind::Video) ? 0 : -1});
            }
            return hits;
        }
        return {};
    }

    // Audio mode searches strictly spoken transcripts in indexed audio/voice files (sub-millisecond FTS5, 0 SigLIP2 needed!).
    if (pq.kindFilter.has_value() && *pq.kindFilter == PhotoKind::Audio) {
        return store.searchVideoSpeech(pq.positiveText, folderPrefix, clampedLimit, PhotoKind::Audio);
    }

    std::vector<SearchHit> visualHits;
    if (!isLikelyNonVisualQuery(pq.positiveText)) {
        std::string err;
        // SigLIP2 was trained with descriptive photo captions; wrapping short bare nouns with "a photo of ..."
        // in Photos and Videos modes measurably boosts real imagery over text-heavy title slides.
        QString encodeQuery = pq.positiveText;
        if (pq.kindFilter.has_value()
            && (*pq.kindFilter == PhotoKind::Photo || *pq.kindFilter == PhotoKind::Video)) {
            const QString low = encodeQuery.toLower();
            if (!low.startsWith(QLatin1String("a photo of ")) && !low.startsWith(QLatin1String("photo of "))
                && !low.startsWith(QStringLiteral("фото "))) {
                encodeQuery = QStringLiteral("a photo of ") + encodeQuery;
            }
        }
        auto qEmb = engine.encodeText(encodeQuery, &err);
        if (!qEmb.has_value()) {
            if (errorOut) *errorOut = err;
            return {};
        }

        if (!pq.negativeText.isEmpty()) {
            if (const auto negEmb = engine.encodeText(pq.negativeText, &err)) {
                double normSq = 0.0;
                for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
                    (*qEmb)[i] -= 0.65f * (*negEmb)[i];
                    normSq += static_cast<double>((*qEmb)[i]) * (*qEmb)[i];
                }
                const double norm = std::sqrt(normSq);
                if (norm > 1e-6) {
                    const float inv = static_cast<float>(1.0 / norm);
                    for (float &v : *qEmb) v *= inv;
                }
            }
        }

        SearchOptions opts;
        opts.limit = clampedLimit;
        opts.floorScore = floorScore;
        opts.adaptiveGap = 0.024f;
        opts.kindFilter = pq.kindFilter;
        opts.includeNoise = pq.includeNoise;
        opts.lexicalTerms = pq.lexicalTerms;
        opts.folderPrefix = folderPrefix;
        if (pq.kindFilter.has_value()
            && (*pq.kindFilter == PhotoKind::Photo
                || *pq.kindFilter == PhotoKind::Infographic
                || *pq.kindFilter == PhotoKind::Screenshot)) {
            // Measure visual concreteness on the normalized "a photo of ..." query representation
            // consistently across Photos, Graphics (Infographic), and Screenshots.
            float conc = 1.0f;
            if (*pq.kindFilter == PhotoKind::Photo) {
                conc = engine.visualConcreteness(*qEmb);
            } else {
                const QString photoWrapped = QStringLiteral("a photo of ") + pq.positiveText;
                if (const auto wrappedEmb = engine.encodeText(photoWrapped)) {
                    conc = engine.visualConcreteness(*wrappedEmb);
                }
            }

            // Two-word mixed-script / technical queries (e.g. "сварка TIG", "схема эвакуации"):
            // a technical acronym or qualifier can pull the joint phrase's concreteness down even
            // when a constituent word is strongly visual ("сварка"). Restrict to 2-word queries so
            // long abstract/OOD multi-word phrases don't inherit concreteness from a single word.
            if (conc < 0.026f) {
                const QStringList words = pq.positiveText.split(QLatin1Char(' '), Qt::SkipEmptyParts);
                if (words.size() == 2) {
                    for (const QString &w : words) {
                        QString clean;
                        for (const QChar ch : w) {
                            if (ch.isLetterOrNumber()) clean.append(ch);
                        }
                        if (clean.size() < 3) continue;
                        if (const auto tokEmb = engine.encodeText(QStringLiteral("a photo of ") + clean)) {
                            const float tokConc = engine.visualConcreteness(*tokEmb);
                            if (tokConc > conc) {
                                conc = tokConc;
                            }
                        }
                    }
                }
            }

            if (*pq.kindFilter == PhotoKind::Photo) {
                if (conc < 0.012f) {
                    opts.minZScore = 5.0f;
                    opts.tailZScore = 5.0f;
                    opts.tailFloorScore = 0.098f;
                    opts.adaptiveGap = 0.022f;
                } else if (conc < 0.022f) {
                    opts.minZScore = 3.65f;
                    opts.tailZScore = 1.65f;
                    opts.tailFloorScore = 0.072f;
                    opts.adaptiveGap = 0.048f;
                } else {
                    opts.minZScore = 2.75f;
                    opts.tailZScore = 1.15f;
                    opts.tailFloorScore = 0.066f;
                    opts.adaptiveGap = 0.062f;
                }

                // Collect content word embeddings for multi-word compositional grounding (>=3 content words)
                // so partial 1-word hits on absurd/OOD phrases ("единорог ест мороженое на марсе") are rejected.
                static const std::unordered_set<std::string> kStopWords = {
                    "the", "and", "for", "with", "from", "into", "onto", "over", "under", "near", "this", "that",
                    "для", "над", "под", "при", "про", "без", "или", "как", "это", "его", "она", "они", "ест",
                };
                QStringList contentWords;
                for (const QString &w : pq.positiveText.split(QLatin1Char(' '), Qt::SkipEmptyParts)) {
                    QString clean;
                    for (const QChar ch : w) {
                        if (ch.isLetterOrNumber()) clean.append(ch.toLower());
                    }
                    if (clean.size() >= 4 && kStopWords.count(clean.toUtf8().toStdString()) == 0) {
                        contentWords.push_back(clean);
                    }
                }
                if (contentWords.size() >= 3) {
                    const int maxWords = std::min<int>(static_cast<int>(contentWords.size()), 5);
                    opts.contentWordEmbeddings.reserve(static_cast<std::size_t>(maxWords));
                    for (int wi = 0; wi < maxWords; ++wi) {
                        if (const auto wEmb = engine.encodeText(QStringLiteral("a photo of ") + contentWords[wi])) {
                            opts.contentWordEmbeddings.push_back(QuantizedEmbedding::quantize(*wEmb));
                        }
                    }
                }
            } else if (*pq.kindFilter == PhotoKind::Infographic) {
                if (conc < 0.012f) {
                    opts.minZScore = 4.6f;
                    opts.tailZScore = 4.6f;
                } else if (conc < 0.026f) {
                    opts.minZScore = 3.8f;
                    opts.tailZScore = 3.8f;
                } else {
                    opts.minZScore = 2.85f;
                    opts.tailZScore = 2.50f;
                }
            } else if (*pq.kindFilter == PhotoKind::Screenshot) {
                if (conc < 0.012f) {
                    opts.minZScore = 4.6f;
                    opts.tailZScore = 4.6f;
                } else if (conc < 0.026f) {
                    opts.minZScore = 3.8f;
                    opts.tailZScore = 3.8f;
                } else {
                    opts.minZScore = 2.50f;
                    opts.tailZScore = 2.35f;
                }
            }
        }
        visualHits = store.search(*qEmb, opts);
    }

    // Hybrid Video/Audio Speech Search: fuse TinyASR spoken-word FTS5 matches (exact timestamp + quote!)
    // with SigLIP2 visual keyframe matches whenever searching Videos or All!
    if (!pq.kindFilter.has_value() || *pq.kindFilter == PhotoKind::Video) {
        auto speechHits = store.searchVideoSpeech(pq.positiveText, folderPrefix, clampedLimit, pq.kindFilter);
        if (!speechHits.empty()) {
            std::unordered_set<std::string> seenPhotoPaths;
            VideoDeduplicator videoDedup;
            std::vector<SearchHit> merged;
            merged.reserve(std::min<std::size_t>(static_cast<std::size_t>(clampedLimit),
                                                 speechHits.size() + visualHits.size()));
            for (auto &sh : speechHits) {
                if (static_cast<int>(merged.size()) >= clampedLimit) break;
                if (videoDedup.accept(sh.meta)) {
                    merged.push_back(std::move(sh));
                }
            }
            for (auto &vh : visualHits) {
                if (static_cast<int>(merged.size()) >= clampedLimit) break;
                if (vh.meta.kind == PhotoKind::Video) {
                    if (videoDedup.accept(vh.meta)) {
                        merged.push_back(std::move(vh));
                    }
                } else {
                    if (seenPhotoPaths.insert(vh.meta.path.toUtf8().toStdString()).second) {
                        merged.push_back(std::move(vh));
                    }
                }
            }
            return merged;
        }
    }
    return visualHits;
}

} // namespace KdeVisualSearch
