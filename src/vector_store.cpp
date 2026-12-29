/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "vector_store.h"

#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

#include <sqlite3.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sys/stat.h>

namespace fs = std::filesystem;

namespace KdeVisualSearch
{

namespace
{
constexpr std::size_t kLegacyFloatBytes = kEmbeddingDim * sizeof(float);       // 3072
constexpr std::size_t kQuantizedBytes = sizeof(float) + kEmbeddingDim;         // 772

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
    )SQL";

    char *errMsg = nullptr;
    if (sqlite3_exec(m_db, initSql, nullptr, nullptr, &errMsg) != SQLITE_OK) {
        if (errorOut && errMsg) *errorOut = errMsg;
        sqlite3_free(errMsg);
        sqlite3_close(m_db);
        m_db = nullptr;
        return false;
    }

    // Seamless schema migration from v1 databases (adds columns if missing).
    tryExecIgnoreError(m_db, "ALTER TABLE photos ADD COLUMN hash TEXT NOT NULL DEFAULT '';");
    tryExecIgnoreError(m_db, "ALTER TABLE photos ADD COLUMN kind INTEGER NOT NULL DEFAULT 0;");
    tryExecIgnoreError(m_db, "ALTER TABLE photos ADD COLUMN status INTEGER NOT NULL DEFAULT 1;");
    tryExecIgnoreError(m_db, "CREATE INDEX IF NOT EXISTS idx_photos_hash ON photos(hash);");

    return loadCacheLocked();
}

void VectorStore::close()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_db) {
        sqlite3_close(m_db);
        m_db = nullptr;
    }
    m_meta.clear();
    m_vectors.clear();
    m_pathToIdx.clear();
    m_skipped.clear();
    m_hashToIdx.clear();
}

bool VectorStore::loadCacheLocked()
{
    m_meta.clear();
    m_vectors.clear();
    m_pathToIdx.clear();
    m_skipped.clear();
    m_hashToIdx.clear();
    m_hadLegacyFloatRows = false;
    if (!m_db) return false;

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
        if (wasLegacy) m_hadLegacyFloatRows = true;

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
        m_pathToIdx[pathTxt] = idx;
        if (!meta.hash.isEmpty()) {
            m_hashToIdx[hashSizeKey(meta.hash, meta.size)] = idx;
        }
        m_meta.push_back(std::move(meta));
        m_vectors.push_back(qemb);
    }

    sqlite3_finalize(stmt);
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
    if (!m_db) return false;

    const char *sql = R"SQL(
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

    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return false;
    }

    PhotoMeta normMeta = meta;
    normMeta.path = QDir::cleanPath(meta.path);
    const QByteArray utf8Path = normMeta.path.toUtf8();
    const QByteArray utf8Hash = normMeta.hash.toUtf8();
    const auto blob = serializeQuantized(qemb);

    sqlite3_bind_text(stmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, normMeta.mtime);
    sqlite3_bind_int64(stmt, 3, normMeta.size);
    sqlite3_bind_int(stmt, 4, normMeta.width);
    sqlite3_bind_int(stmt, 5, normMeta.height);
    sqlite3_bind_text(stmt, 6, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 7, blob.data(), static_cast<int>(blob.size()), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 8, utf8Hash.constData(), utf8Hash.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 9, static_cast<int>(normMeta.kind));

    const bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (!ok) return false;

    const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
    m_skipped.erase(key);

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
        m_meta[idx] = normMeta;
        m_vectors[idx] = qemb;
    } else {
        idx = m_meta.size();
        m_pathToIdx[key] = idx;
        m_meta.push_back(normMeta);
        m_vectors.push_back(qemb);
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

        // Keep in-memory vectors/meta/hash cache strictly consistent if this path was previously indexed.
        if (auto it = m_pathToIdx.find(key); it != m_pathToIdx.end()) {
            const std::size_t idx = it->second;
            const std::string oldHk = hashSizeKey(m_meta[idx].hash, m_meta[idx].size);
            if (!oldHk.empty()) {
                if (auto hit = m_hashToIdx.find(oldHk); hit != m_hashToIdx.end() && hit->second == idx) {
                    m_hashToIdx.erase(hit);
                }
            }
            const std::size_t last = m_meta.size() - 1;
            if (idx != last) {
                const std::string movedKey = m_meta[last].path.toUtf8().toStdString();
                const std::string movedHk = hashSizeKey(m_meta[last].hash, m_meta[last].size);
                m_meta[idx] = std::move(m_meta[last]);
                m_vectors[idx] = m_vectors[last];
                m_pathToIdx[movedKey] = idx;
                if (!movedHk.empty()) {
                    m_hashToIdx[movedHk] = idx;
                }
            }
            m_meta.pop_back();
            m_vectors.pop_back();
            m_pathToIdx.erase(it);
        }
    }
    return ok;
}

std::size_t VectorStore::compactLegacyFloatRows()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db || !m_hadLegacyFloatRows) return 0;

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
    for (std::size_t i = 0; i < m_meta.size(); ++i) {
        const auto blob = serializeQuantized(m_vectors[i]);
        const QByteArray utf8Path = m_meta[i].path.toUtf8();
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

    m_hadLegacyFloatRows = false;
    // Reclaim freed 75% space on disk (as in digiKam DbCleaner) and truncate the WAL file.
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
        ++updated;
    }
    sqlite3_finalize(stmt);
    if (!allOk || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        loadCacheLocked();
        return 0;
    }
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
        ++updated;
    }
    sqlite3_finalize(stmt);
    if (!allOk || sqlite3_exec(m_db, "COMMIT;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        sqlite3_exec(m_db, "ROLLBACK;", nullptr, nullptr, nullptr);
        loadCacheLocked();
        return 0;
    }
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
    // Protect unmounted/empty root directories AND never wipe entries belonging to external roots
    // outside knownRoots (e.g., an external USB drive indexed via `kde-visual-search index /mnt/usb`).
    QStringList activeRoots;
    for (const QString &root : knownRoots) {
        const QFileInfo rfi(root);
        if (!rfi.exists() || !rfi.isDir()) continue;
        if (QDir(root).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot)) continue;
        QString norm = QDir::cleanPath(root);
        if (!norm.endsWith(QLatin1Char('/'))) norm.append(QLatin1Char('/'));
        activeRoots.push_back(norm);
    }

    std::vector<QString> missing;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &m : m_meta) {
            if (!knownRoots.isEmpty()) {
                bool underActiveRoot = false;
                for (const QString &ar : activeRoots) {
                    if (m.path.startsWith(ar)) {
                        underActiveRoot = true;
                        break;
                    }
                }
                if (!underActiveRoot) continue;
            }
            if (!QFileInfo::exists(m.path)) {
                missing.push_back(m.path);
            }
        }
        // Also prune deleted `status = 0` (m_skipped) entries under active roots so stale skips never accumulate.
        for (const auto &[skipKey, _] : m_skipped) {
            const QString sp = QString::fromUtf8(skipKey.data(), static_cast<qsizetype>(skipKey.size()));
            if (!knownRoots.isEmpty()) {
                bool underActiveRoot = false;
                for (const QString &ar : activeRoots) {
                    if (sp.startsWith(ar)) {
                        underActiveRoot = true;
                        break;
                    }
                }
                if (!underActiveRoot) continue;
            }
            if (!QFileInfo::exists(sp)) {
                missing.push_back(sp);
            }
        }
    }
    if (missing.empty()) return 0;

    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return 0;

    if (sqlite3_exec(m_db, "BEGIN TRANSACTION;", nullptr, nullptr, nullptr) != SQLITE_OK) {
        return 0;
    }
    bool ok = true;
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM photos WHERE path = ?1", -1, &stmt, nullptr) == SQLITE_OK) {
        for (const QString &p : missing) {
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
        return missing.size();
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

bool VectorStore::hasNonNoiseInDir(const QString &dirPath) const
{
    QString prefix = QDir::cleanPath(dirPath);
    if (!prefix.endsWith(QLatin1Char('/'))) prefix.append(QLatin1Char('/'));
    std::lock_guard<std::mutex> lock(m_mutex);
    for (const auto &m : m_meta) {
        if (m.kind == PhotoKind::TextureNoise) continue;
        if (m.path.startsWith(prefix)) {
            const qsizetype slashAfter = m.path.indexOf(QLatin1Char('/'), prefix.size());
            if (slashAfter < 0) {
                return true;
            }
        }
    }
    return false;
}

std::vector<SearchHit> VectorStore::search(const Embedding &queryEmb, const SearchOptions &opts) const
{
    return searchQuantized(QuantizedEmbedding::quantize(queryEmb), opts);
}

std::vector<SearchHit> VectorStore::searchQuantized(const QuantizedEmbedding &qQuery, const SearchOptions &opts) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::size_t n = m_meta.size();
    if (n == 0 || opts.limit <= 0) return {};

    QStringList lowerTerms;
    lowerTerms.reserve(opts.lexicalTerms.size());
    for (const QString &t : opts.lexicalTerms) {
        if (t.size() >= 3) lowerTerms.push_back(t.toLower());
    }

    QString normFolder = opts.folderPrefix.trimmed();
    if (!normFolder.isEmpty()) {
        normFolder = QDir::cleanPath(normFolder);
        if (!normFolder.endsWith(QLatin1Char('/'))) normFolder.append(QLatin1Char('/'));
    }
    const QString normExclude = opts.excludePath.isEmpty() ? QString() : QDir::cleanPath(opts.excludePath);

    std::vector<std::pair<float, std::size_t>> scored;
    scored.reserve(n);
    float topSemScore = -1e9f;

    for (std::size_t i = 0; i < n; ++i) {
        const PhotoMeta &m = m_meta[i];
        if (!normExclude.isEmpty() && m.path == normExclude) {
            continue;
        }
        if (!normFolder.isEmpty() && !m.path.startsWith(normFolder)) {
            continue;
        }
        if (opts.kindFilter.has_value()) {
            if (m.kind != *opts.kindFilter) continue;
        } else if (!opts.includeNoise && m.kind == PhotoKind::TextureNoise) {
            continue;
        }

        const float semScore = m_vectors[i].dotWith(qQuery);
        if (semScore > topSemScore) topSemScore = semScore;
        if (semScore >= opts.floorScore) {
            scored.emplace_back(semScore, i);
        }
    }

    if (scored.empty()) return {};

    // Adaptive query-dependent cutoff computed on PURE semantic score before lexical reranking
    // so an irrelevant filename hit cannot raise adaptiveFloor and drop true visual matches.
    const float adaptiveFloor = std::max(opts.floorScore, topSemScore - opts.adaptiveGap);
    std::vector<std::pair<float, std::size_t>> filtered;
    filtered.reserve(scored.size());
    for (const auto &[semScore, idx] : scored) {
        if (semScore < adaptiveFloor) continue;
        float finalScore = semScore;
        // Slight preference for real photographs over dense screenshots/cards on unfiltered queries
        // to counter hubness when a user's collection contains thousands of course slides/screenshots.
        if (!opts.kindFilter.has_value() && m_meta[idx].kind == PhotoKind::Photo) {
            finalScore += 0.008f;
        }
        if (!lowerTerms.isEmpty()) {
            const QString lowerPath = m_meta[idx].path.toLower();
            for (const QString &lt : lowerTerms) {
                if (lowerPath.contains(lt)) {
                    finalScore += 0.015f;
                    break;
                }
            }
        }
        filtered.emplace_back(finalScore, idx);
    }

    // Sort enough candidates to allow collapsing near-duplicate copies/resized variants while still filling `opts.limit`.
    const std::size_t limitSz = static_cast<std::size_t>(std::clamp(opts.limit, 1, 500));
    const std::size_t wantSort = std::min<std::size_t>(
        filtered.size(),
        opts.collapseNearDuplicates ? std::min<std::size_t>(filtered.size(), limitSz * 8) : limitSz);
    std::partial_sort(filtered.begin(), filtered.begin() + static_cast<std::ptrdiff_t>(wantSort), filtered.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });

    std::vector<SearchHit> hits;
    hits.reserve(static_cast<std::size_t>(opts.limit));
    std::vector<std::size_t> keptIndices;
    keptIndices.reserve(static_cast<std::size_t>(opts.limit));

    for (std::size_t i = 0; i < wantSort && static_cast<int>(hits.size()) < opts.limit; ++i) {
        const std::size_t idx = filtered[i].second;
        if (opts.collapseNearDuplicates) {
            bool isDup = false;
            for (std::size_t prevIdx : keptIndices) {
                if (m_vectors[idx].dotWith(m_vectors[prevIdx]) >= 0.985f) {
                    isDup = true;
                    break;
                }
            }
            if (isDup) continue;
        }
        keptIndices.push_back(idx);
        hits.push_back(SearchHit{m_meta[idx], filtered[i].first});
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

std::size_t VectorStore::countByKind(PhotoKind k) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    std::size_t c = 0;
    for (const auto &m : m_meta) {
        if (m.kind == k) ++c;
    }
    return c;
}

ParsedVisualQuery parseVisualQuery(const QString &rawQuery)
{
    ParsedVisualQuery pq;
    const QStringList tokens = rawQuery.simplified().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    QStringList posTokens;
    QStringList negTokens;

    for (const QString &tok : tokens) {
        const QString lower = tok.toLower();
        if (lower.startsWith(QLatin1String("type:")) || lower.startsWith(QLatin1String("тип:"))) {
            const auto colon = tok.indexOf(QLatin1Char(':'));
            const QString val = tok.mid(colon + 1).trimmed().toLower();
            if (val == QLatin1String("all") || val == QLatin1String("все")) {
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
        // Pure type filter (`type:photo`, `type:infographic`, `type:all`, etc.) returns recent matching items.
        if (pq.kindFilter.has_value() || pq.includeNoise) {
            const auto rec = store.recentPhotos(clampedLimit, pq.includeNoise, pq.kindFilter, folderPrefix);
            std::vector<SearchHit> hits;
            hits.reserve(rec.size());
            for (const auto &m : rec) {
                hits.push_back(SearchHit{m, 1.0f});
            }
            return hits;
        }
        return {};
    }

    std::string err;
    auto qEmb = engine.encodeText(pq.positiveText, &err);
    if (!qEmb.has_value()) {
        if (errorOut) *errorOut = err;
        return {};
    }

    // Vector subtraction for negative terms (`-скриншот`, `-text`, as in rclip).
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
    opts.adaptiveGap = 0.045f;
    opts.kindFilter = pq.kindFilter;
    opts.includeNoise = pq.includeNoise;
    opts.lexicalTerms = pq.lexicalTerms;
    opts.folderPrefix = folderPrefix;
    return store.search(*qEmb, opts);
}

} // namespace KdeVisualSearch
