/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "vector_store.h"

#include <QFileInfo>
#include <QStandardPaths>

#include <sqlite3.h>

#include <algorithm>
#include <cstring>

namespace fs = std::filesystem;

namespace KdeVisualSearch
{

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

    if (sqlite3_open(dbPath.c_str(), &m_db) != SQLITE_OK) {
        if (errorOut) *errorOut = m_db ? sqlite3_errmsg(m_db) : "sqlite3_open failed";
        if (m_db) {
            sqlite3_close(m_db);
            m_db = nullptr;
        }
        return false;
    }

    const char *initSql = R"SQL(
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA busy_timeout=5000;
        CREATE TABLE IF NOT EXISTS photos (
            path TEXT PRIMARY KEY,
            mtime INTEGER NOT NULL,
            size INTEGER NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            model TEXT NOT NULL,
            embedding BLOB NOT NULL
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
    m_matrix.clear();
    m_pathToIdx.clear();
}

bool VectorStore::loadCacheLocked()
{
    m_meta.clear();
    m_matrix.clear();
    m_pathToIdx.clear();
    if (!m_db) return false;

    const char *sql = "SELECT path, mtime, size, width, height, embedding FROM photos WHERE model = 'siglip2-base-patch16-224'";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return false;
    }

    while (sqlite3_step(stmt) == SQLITE_ROW) {
        const auto *pathTxt = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));
        const int blobBytes = sqlite3_column_bytes(stmt, 5);
        const void *blob = sqlite3_column_blob(stmt, 5);
        if (!pathTxt || !blob || static_cast<std::size_t>(blobBytes) != kEmbeddingDim * sizeof(float)) {
            continue;
        }

        PhotoMeta meta;
        meta.path = QString::fromUtf8(pathTxt);
        meta.mtime = sqlite3_column_int64(stmt, 1);
        meta.size = sqlite3_column_int64(stmt, 2);
        meta.width = sqlite3_column_int(stmt, 3);
        meta.height = sqlite3_column_int(stmt, 4);

        const std::size_t idx = m_meta.size();
        m_pathToIdx[pathTxt] = idx;
        m_meta.push_back(std::move(meta));
        const std::size_t oldSz = m_matrix.size();
        m_matrix.resize(oldSz + kEmbeddingDim);
        std::memcpy(m_matrix.data() + oldSz, blob, kEmbeddingDim * sizeof(float));
    }

    sqlite3_finalize(stmt);
    return true;
}

bool VectorStore::isUpToDate(const QString &path, int64_t mtime, int64_t size) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::string key = path.toUtf8().toStdString();
    auto it = m_pathToIdx.find(key);
    if (it == m_pathToIdx.end()) return false;
    const PhotoMeta &m = m_meta[it->second];
    return m.mtime == mtime && m.size == size;
}

bool VectorStore::upsert(const PhotoMeta &meta, const Embedding &emb, const std::string &modelName)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_db) return false;

    const char *sql = R"SQL(
        INSERT INTO photos(path, mtime, size, width, height, model, embedding)
        VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7)
        ON CONFLICT(path) DO UPDATE SET
            mtime=excluded.mtime,
            size=excluded.size,
            width=excluded.width,
            height=excluded.height,
            model=excluded.model,
            embedding=excluded.embedding
    )SQL";

    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        return false;
    }

    const QByteArray utf8Path = meta.path.toUtf8();
    sqlite3_bind_text(stmt, 1, utf8Path.constData(), utf8Path.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 2, meta.mtime);
    sqlite3_bind_int64(stmt, 3, meta.size);
    sqlite3_bind_int(stmt, 4, meta.width);
    sqlite3_bind_int(stmt, 5, meta.height);
    sqlite3_bind_text(stmt, 6, modelName.c_str(), static_cast<int>(modelName.size()), SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 7, emb.data(), static_cast<int>(kEmbeddingDim * sizeof(float)), SQLITE_TRANSIENT);

    const bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    if (!ok) return false;

    const std::string key(utf8Path.constData(), static_cast<std::size_t>(utf8Path.size()));
    auto it = m_pathToIdx.find(key);
    if (it != m_pathToIdx.end()) {
        m_meta[it->second] = meta;
        std::memcpy(m_matrix.data() + it->second * kEmbeddingDim, emb.data(), kEmbeddingDim * sizeof(float));
    } else {
        const std::size_t idx = m_meta.size();
        m_pathToIdx[key] = idx;
        m_meta.push_back(meta);
        const std::size_t oldSz = m_matrix.size();
        m_matrix.resize(oldSz + kEmbeddingDim);
        std::memcpy(m_matrix.data() + oldSz, emb.data(), kEmbeddingDim * sizeof(float));
    }
    return true;
}

std::size_t VectorStore::pruneMissing()
{
    std::vector<QString> missing;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto &m : m_meta) {
            if (!QFileInfo::exists(m.path)) {
                missing.push_back(m.path);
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

std::vector<SearchHit> VectorStore::search(const Embedding &queryEmb, int limit, float minScore) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::size_t n = m_meta.size();
    if (n == 0 || limit <= 0) return {};

    std::vector<std::pair<float, std::size_t>> scored;
    scored.reserve(n);

    const float *q = queryEmb.data();
    for (std::size_t i = 0; i < n; ++i) {
        const float *row = m_matrix.data() + i * kEmbeddingDim;
        float dot = 0.0f;
        for (std::size_t d = 0; d < kEmbeddingDim; ++d) {
            dot += row[d] * q[d];
        }
        if (dot >= minScore) {
            scored.emplace_back(dot, i);
        }
    }

    const std::size_t k = std::min<std::size_t>(scored.size(), static_cast<std::size_t>(limit));
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });

    std::vector<SearchHit> hits;
    hits.reserve(k);
    for (std::size_t i = 0; i < k; ++i) {
        hits.push_back(SearchHit{m_meta[scored[i].second], scored[i].first});
    }
    return hits;
}

std::vector<PhotoMeta> VectorStore::recentPhotos(int limit) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    const std::size_t n = m_meta.size();
    const std::size_t k = std::min<std::size_t>(n, static_cast<std::size_t>(std::max(0, limit)));
    if (k == 0) return {};

    std::vector<std::size_t> indices(n);
    for (std::size_t i = 0; i < n; ++i) indices[i] = i;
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

} // namespace KdeVisualSearch
