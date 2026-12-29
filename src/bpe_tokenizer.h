/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QString>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace KdeVisualSearch
{

/// Pure C++20 Gemma BPE tokenizer for SigLIP2 (256k multilingual vocab + byte fallback).
/// Uses a flat mmap-backed binary cache (`tokenizer_v2.bin`) for <0.5 ms cold loads and ~0 MiB dirty heap RAM.
class SiglipBpeTokenizer
{
public:
    static constexpr std::size_t kMaxSeqLen = 64;
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kEosId = 1;
    static constexpr int32_t kUnkId = 3;

    SiglipBpeTokenizer() = default;
    ~SiglipBpeTokenizer();

    SiglipBpeTokenizer(const SiglipBpeTokenizer &) = delete;
    SiglipBpeTokenizer &operator=(const SiglipBpeTokenizer &) = delete;

    bool load(const std::filesystem::path &tokenizerJsonPath,
              const std::filesystem::path &cachePath = {},
              std::string *errorOut = nullptr);

    bool isLoaded() const { return m_vocabCount > 0; }

    /// Encode UTF-8 text into fixed-length (64) SigLIP2 int64 token IDs (lowercase, ' ' -> '▁', + <eos>, padded with <pad>).
    std::vector<int64_t> encode(const QString &text) const;

    std::size_t vocabSize() const { return m_vocabCount; }
    std::size_t mergesSize() const { return m_mergeCount; }

    struct VocabEntry {
        uint32_t offset;
        uint16_t len;
        uint16_t pad;
        int32_t id;
    };
    static_assert(sizeof(VocabEntry) == 12);

    struct MergeEntry {
        uint64_t key;
        uint32_t rank;
        int32_t mergedId;
    };
    static_assert(sizeof(MergeEntry) == 16);

private:
    void resetStorage();
    bool loadFromMmapCache(const std::filesystem::path &cachePath, uint64_t srcSize, int64_t srcMtime);
    bool buildFlatFromJson(const std::filesystem::path &jsonPath,
                           const std::filesystem::path &cachePath,
                           uint64_t srcSize,
                           int64_t srcMtime,
                           std::string *errorOut);
    int32_t findVocabId(std::string_view token) const;
    const MergeEntry *findMerge(uint64_t key) const;
    void initByteTokens();

    // Active read-only views (point either into mmap region or fallback owned vectors).
    const VocabEntry *m_vocabData = nullptr;
    uint32_t m_vocabCount = 0;
    const MergeEntry *m_mergeData = nullptr;
    uint32_t m_mergeCount = 0;
    const char *m_arenaData = nullptr;
    uint32_t m_arenaBytes = 0;

    // mmap backing (preferred: 0 MiB Private_Dirty heap)
    void *m_mmapBase = nullptr;
    std::size_t m_mmapSize = 0;

    // Fallback owned flat storage (used only when cachePath is empty or mmap fails)
    std::vector<VocabEntry> m_ownedVocab;
    std::vector<MergeEntry> m_ownedMerges;
    std::vector<char> m_ownedArena;

    int32_t m_byteTokens[256] = {};
};

} // namespace KdeVisualSearch
