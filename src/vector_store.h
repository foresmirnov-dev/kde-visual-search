/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "siglip_engine.h"
#include "text_embedder.h"

#include <QString>
#include <QStringList>

#include <array>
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
struct sqlite3_stmt;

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
    int durationSec = 0; // Non-zero for Video items
};

struct VideoKeyframe {
    int timestampSec = 0;
    QuantizedEmbedding qemb;
};

struct SpeechSegment {
    int timestampSec = 0;
    QString text;
};

struct DocChunkInput {
    int chunkIdx = 0;
    QString snippet;
    DocQuantizedEmbedding qemb;
};

struct DocSearchHit {
    int64_t fileId = 0;
    QString path;
    int64_t mtime = 0;
    int chunkIdx = 0;
    float score = 0.0f;
    QString snippet;
};

struct RrfRankedItem {
    QString path;
    QString reason;
    QString snippet;
    double rawScore = 0.0;
};

struct RrfFusedItem {
    QString path;
    double rrfScore = 0.0;
    bool inExact = false;
    bool inSemantic = false;
    QString exactReason;
    QString semanticSnippet;
};

/// Reciprocal Rank Fusion (k=60) combining Baloo exact document hits with semantic `doc_chunks` hits.
std::vector<RrfFusedItem> fuseRrfRankings(const std::vector<RrfRankedItem> &exactRanked,
                                          const std::vector<RrfRankedItem> &semanticRanked,
                                          double k = 60.0,
                                          double exactWeight = 1.0,
                                          double semanticWeight = 1.0,
                                          int limit = 60);

struct SearchHit {
    PhotoMeta meta;
    float score = 0.0f;
    int matchedTimestampSec = -1; // >= 0 for Video matches
    bool matchedBySpeech = false;
    QString matchedSnippet;
};

struct SearchOptions {
    int limit = 40;
    /// Adaptive floor: results must score >= max(floorScore, topScore - adaptiveGap)
    float floorScore = 0.080f;
    float adaptiveGap = 0.024f;
    /// Empty = default (hide TextureNoise); or filter to specific PhotoKind; includeNoise = allow TextureNoise too.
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
    /// Per-query statistical Z-score cutoff for Photos, Graphics (Infographic), and Screenshots
    /// (`top1 >= mean + minZScore * effStd` for query acceptance; secondary hits use `tailZScore`).
    float minZScore = 2.75f;
    /// Tail Z-score for secondary hits (#2..#N) once top-1 passes the acceptance gate.
    float tailZScore = 2.75f;
    /// Minimum floor for secondary hits (#2..#N) once top-1 passes the acceptance gate (<= floorScore).
    float tailFloorScore = 0.098f;
    /// Optional per-word embeddings for compositional grounding on long multi-word queries (>=3 content words).
    std::vector<QuantizedEmbedding> contentWordEmbeddings;
};

struct ParsedVisualQuery {
    QString positiveText;
    QString negativeText;
    QStringList lexicalTerms;
    std::optional<PhotoKind> kindFilter;
    bool includeNoise = false;
};

/// Parses inline filters (`type:photo`, `type:video`, `type:infographic`, `type:screenshot`, `type:document`, `type:all`)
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
    bool isVideoUpToDate(const QString &path, int64_t mtime, int64_t size) const;

    /// Reuse an existing quantized embedding & kind if a renamed/copied file has the same (hash, size).
    std::optional<std::pair<QuantizedEmbedding, PhotoKind>> lookupByHash(const QString &hash, int64_t size) const;

    bool upsert(const PhotoMeta &meta, const QuantizedEmbedding &qemb, const std::string &modelName);
    bool upsertFloat(const PhotoMeta &meta, const Embedding &emb, const std::string &modelName);
    bool markSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName);

    /// Store a video, its quantized keyframe embeddings, and optional TinyASR timestamped speech segments.
    bool upsertVideo(const PhotoMeta &meta,
                     const std::vector<VideoKeyframe> &frames,
                     const std::string &modelName,
                     const std::vector<SpeechSegment> &speech = {});
    bool markVideoSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName);

    /// Sub-millisecond SQLite FTS5 search over indexed spoken transcripts in videos and audio files.
    std::vector<SearchHit> searchVideoSpeech(const QString &query,
                                             const QString &folderPrefix = {},
                                             int limit = 40,
                                             std::optional<PhotoKind> kindFilter = std::nullopt) const;

    /// Document semantic chunk index (`doc_chunks` table, backward-compatible migration).
    bool isDocumentUpToDate(const QString &path, int64_t mtime, int64_t size, const std::string &modelName) const;
    bool upsertDocumentChunks(const QString &path,
                              int64_t mtime,
                              int64_t size,
                              const std::string &modelName,
                              const std::vector<DocChunkInput> &chunks);
    bool markDocumentSkipped(const QString &path, int64_t mtime, int64_t size, const std::string &modelName);
    std::size_t pruneMissingDocuments(const QStringList &knownRoots = {});
    std::size_t pruneExcludedDocuments(const std::unordered_set<std::string> &allowedDocPaths,
                                       const QStringList &scannedRoots);
    std::vector<DocSearchHit> searchDocuments(const DocQuantizedEmbedding &qQuery,
                                              const QString &folderPrefix = {},
                                              int limit = 40,
                                              float minScore = 0.25f) const;
    std::size_t documentCount() const;
    std::size_t documentChunkCount() const;

    /// Retroactively classify any rows with kind == Unknown using already-stored embeddings (0 vision inference!).
    std::size_t backfillUnknownKinds(const std::function<PhotoKind(const QuantizedEmbedding &)> &classifier);

    /// Upgrade PhotoKind using fast EXIF/XMP/filename metadata on already-indexed files (0 vision inference!).
    std::size_t refineKindsByMetadata(const std::function<std::optional<PhotoKind>(const QString &)> &metaClassifier);

    /// Lookup stored quantized vector for an already-indexed path (used by `similar` search).
    std::optional<QuantizedEmbedding> lookupEmbeddingByPath(const QString &path) const;

    /// Compress legacy 3072-byte float32 rows to 772-byte int8 blobs and VACUUM SQLite.
    std::size_t compactLegacyFloatRows();

    /// Remove deleted files (photos + videos) under mounted knownRoots.
    std::size_t pruneMissing(const QStringList &knownRoots = {});

    /// Remove indexed entries under scannedRoots that are no longer in allowedPaths.
    std::size_t pruneExcluded(const std::unordered_set<std::string> &allowedPaths, const QStringList &scannedRoots);
    std::size_t pruneExcludedVideos(const std::unordered_set<std::string> &allowedVideoPaths, const QStringList &scannedRoots);

    /// Returns true if any non-TextureNoise image is already indexed in the given directory.
    bool hasNonNoiseInDir(const QString &dirPath) const;

    /// Fast AVX2 quantized dot-product search across photos and/or video keyframes.
    std::vector<SearchHit> search(const Embedding &queryEmb, const SearchOptions &opts = {}) const;
    std::vector<SearchHit> searchQuantized(const QuantizedEmbedding &qQuery, const SearchOptions &opts = {}) const;

    std::vector<PhotoMeta> recentPhotos(int limit = 60,
                                        bool includeNoise = false,
                                        std::optional<PhotoKind> kindFilter = std::nullopt,
                                        const QString &folderPrefix = {}) const;

    std::size_t count() const;
    std::size_t videoCount() const;
    std::size_t videoFrameCount() const;
    std::size_t countByKind(PhotoKind k) const;

private:
    struct VideoFrameEntry {
        uint32_t videoIdx = 0;
        uint32_t timestampSec = 0;
        QuantizedEmbedding qemb;
    };

    bool loadCacheLocked();
    void rebuildKindCountsLocked();

    sqlite3 *m_db = nullptr;
    sqlite3_stmt *m_upsertPhotoStmt = nullptr;
    mutable std::mutex m_mutex;

    // Photos (SoA hot arrays for fast scanning + O(1) kind counts)
    std::vector<PhotoMeta> m_meta;
    std::vector<uint8_t> m_kinds;
    std::vector<QuantizedEmbedding> m_vectors; // 772 bytes per photo
    std::unordered_map<std::string, std::size_t> m_pathToIdx;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> m_skipped;
    std::unordered_map<std::string, std::size_t> m_hashToIdx;
    std::array<std::size_t, 8> m_kindCounts{};
    std::vector<std::size_t> m_legacyFloatIndices;

    // Videos (1 PhotoMeta per video + compact VideoFrameEntry array: 780 B/frame, 0 path duplication!)
    std::vector<PhotoMeta> m_videos;
    std::vector<VideoFrameEntry> m_videoFrames;
    std::unordered_map<std::string, std::size_t> m_videoPathToIdx;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> m_skippedVideos;

    // Document semantic chunks (`doc_files` + `doc_chunks`)
    struct DocFileEntry {
        int64_t fileId = 0;
        QString path;
        int64_t mtime = 0;
        int64_t size = 0;
        std::string model;
    };
    struct DocChunkEntry {
        uint32_t docIdx = 0;
        int chunkIdx = 0;
        QString snippet;
        DocQuantizedEmbedding qemb;
    };
    std::vector<DocFileEntry> m_docFiles;
    std::vector<DocChunkEntry> m_docChunks;
    std::unordered_map<std::string, std::size_t> m_docPathToIdx;
    std::unordered_map<std::string, std::tuple<int64_t, int64_t, std::string>> m_skippedDocs;
};

/// Shared query execution helper (used by both SearchService daemon and CLI offline fallback).
std::vector<SearchHit> runVisualSearch(SiglipEngine &engine,
                                       const VectorStore &store,
                                       const QString &rawQuery,
                                       int limit,
                                       float floorScore = 0.080f,
                                       std::string *errorOut = nullptr,
                                       const QString &folderPrefix = {});

} // namespace KdeVisualSearch
