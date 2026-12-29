/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "siglip_engine.h"

#include <QString>

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct sqlite3;

namespace KdeVisualSearch
{

struct PhotoMeta {
    QString path;
    int64_t mtime = 0;
    int64_t size = 0;
    int width = 0;
    int height = 0;
};

struct SearchHit {
    PhotoMeta meta;
    float score = 0.0f;
};

class VectorStore
{
public:
    VectorStore();
    ~VectorStore();

    VectorStore(const VectorStore &) = delete;
    VectorStore &operator=(const VectorStore &) = delete;

    static std::filesystem::path defaultDbPath();

    bool open(const std::filesystem::path &dbPath = defaultDbPath(), std::string *errorOut = nullptr);
    void close();

    /// Returns true if path is already indexed with the exact same mtime & size.
    bool isUpToDate(const QString &path, int64_t mtime, int64_t size) const;

    bool upsert(const PhotoMeta &meta, const Embedding &emb, const std::string &modelName);
    std::size_t pruneMissing();

    /// Fast cosine similarity search across all cached embeddings in RAM (< 1 ms for 10k photos).
    std::vector<SearchHit> search(const Embedding &queryEmb, int limit = 40, float minScore = 0.05f) const;

    /// Returns most recently modified indexed photos (used for empty aisearch:/ listing).
    std::vector<PhotoMeta> recentPhotos(int limit = 60) const;

    std::size_t count() const;

private:
    bool loadCacheLocked();

    sqlite3 *m_db = nullptr;
    mutable std::mutex m_mutex;
    std::vector<PhotoMeta> m_meta;
    std::vector<float> m_matrix; // contiguous N * kEmbeddingDim float32
    std::unordered_map<std::string, std::size_t> m_pathToIdx;
};

} // namespace KdeVisualSearch
