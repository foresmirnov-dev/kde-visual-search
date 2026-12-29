/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "siglip_engine.h"

#include <QString>
#include <QStringList>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
    PhotoKind kind = PhotoKind::Unknown;
    QString hash;
};

struct SearchHit {
    PhotoMeta meta;
    float score = 0.0f;
};

struct SearchOptions {
    int limit = 40;
    /// Adaptive floor: results must score >= max(floorScore, topScore - adaptiveGap)
    float floorScore = 0.045f;
    float adaptiveGap = 0.045f;
    /// Empty = default (hide TextureNoise); or filter to specific PhotoKind; includeAll = allow TextureNoise too.
    std::optional<PhotoKind> kindFilter;
    bool includeNoise = false;
    /// Optional positive terms for lightweight filename/path lexical boost (+0.015).
    QStringList lexicalTerms;
    /// Optional normalized directory prefix (e.g. "/home/user/Pictures/") for Dolphin "Here" scope.
    QString folderPrefix;
    /// Optional path to exclude from results (e.g. the reference photo itself in `similar` search).
    QString excludePath;
    /// Collapse near-duplicate copies/resized variants (cosine >= 0.985) so burst shots don't flood top hits.
    bool collapseNearDuplicates = true;
};

struct ParsedVisualQuery {
    QString positiveText;
    QString negativeText;
    QStringList lexicalTerms;
    std::optional<PhotoKind> kindFilter;
    bool includeNoise = false;
};

/// Parses inline filters (`type:photo`, `type:infographic`, `type:screenshot`, `type:document`, `type:all`)
/// and negative terms (`-screenshot`, `-текст`) from any user query.
ParsedVisualQuery parseVisualQuery(const QString &rawQuery);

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

    /// Returns true if path is already indexed (or marked skipped/corrupt) with same mtime & size.
    bool isUpToDate(const QString &path, int64_t mtime, int64_t size) const;

    /// Reuse an existing quantized embedding & kind if a renamed/copied file has the same (hash, size).
    std::optional<std::pair<QuantizedEmbedding, PhotoKind>> lookupByHash(const QString &hash, int64_t size) const;

    bool upsert(const PhotoMeta &meta, const QuantizedEmbedding &qemb, const std::string &modelName);
    bool upsertFloat(const PhotoMeta &meta, const Embedding &emb, const std::string &modelName);
    bool markSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName);

    /// Retroactively classify any rows with kind == Unknown using already-stored embeddings (0 vision inference!).
    std::size_t backfillUnknownKinds(const std::function<PhotoKind(const QuantizedEmbedding &)> &classifier);

    /// Upgrade PhotoKind using fast EXIF/XMP/filename metadata on already-indexed files (0 vision inference!).
    std::size_t refineKindsByMetadata(const std::function<std::optional<PhotoKind>(const QString &)> &metaClassifier);

    /// Lookup stored quantized vector for an already-indexed path (used by `similar` search).
    std::optional<QuantizedEmbedding> lookupEmbeddingByPath(const QString &path) const;

    /// Compress legacy 3072-byte float32 rows to 772-byte int8 blobs and VACUUM SQLite.
    std::size_t compactLegacyFloatRows();

    /// Remove deleted files under mounted knownRoots (protects unmounted/empty mountpoints and external roots).
    std::size_t pruneMissing(const QStringList &knownRoots = {});

    /// Remove indexed entries under scannedRoots that are no longer in allowedPaths (e.g., newly excluded by advisor).
    std::size_t pruneExcluded(const std::unordered_set<std::string> &allowedPaths, const QStringList &scannedRoots);

    /// Returns true if any non-TextureNoise image is already indexed in the given directory.
    bool hasNonNoiseInDir(const QString &dirPath) const;

    /// Fast quantized int32 dot-product search with adaptive cutoff, kind filter, near-dup collapse & lexical boost.
    std::vector<SearchHit> search(const Embedding &queryEmb, const SearchOptions &opts = {}) const;
    std::vector<SearchHit> searchQuantized(const QuantizedEmbedding &qQuery, const SearchOptions &opts = {}) const;

    std::vector<PhotoMeta> recentPhotos(int limit = 60,
                                        bool includeNoise = false,
                                        std::optional<PhotoKind> kindFilter = std::nullopt,
                                        const QString &folderPrefix = {}) const;

    std::size_t count() const;
    std::size_t countByKind(PhotoKind k) const;

private:
    bool loadCacheLocked();

    sqlite3 *m_db = nullptr;
    mutable std::mutex m_mutex;
    std::vector<PhotoMeta> m_meta;
    std::vector<QuantizedEmbedding> m_vectors; // 772 bytes per photo -> 4x smaller than float32!
    std::unordered_map<std::string, std::size_t> m_pathToIdx;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> m_skipped;
    std::unordered_map<std::string, std::size_t> m_hashToIdx;
    bool m_hadLegacyFloatRows = false;
};

/// Shared query execution helper (used by both SearchService daemon and CLI offline fallback).
/// Supports inline `type:*` filters, `type:all`, pure type browsing, `-term` vector subtraction, and folder scoping.
std::vector<SearchHit> runVisualSearch(SiglipEngine &engine,
                                       const VectorStore &store,
                                       const QString &rawQuery,
                                       int limit,
                                       float floorScore = 0.045f,
                                       std::string *errorOut = nullptr,
                                       const QString &folderPrefix = {});

} // namespace KdeVisualSearch
