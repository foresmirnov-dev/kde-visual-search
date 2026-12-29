/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QString>

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace KdeVisualSearch
{

/// Pure C++20 Gemma BPE tokenizer for SigLIP2 (256k multilingual vocab + byte fallback).
/// Builds a compact binary cache beside ~/.cache/kde-inference/ for ~15 ms cold loads.
class SiglipBpeTokenizer
{
public:
    static constexpr std::size_t kMaxSeqLen = 64;
    static constexpr int32_t kPadId = 0;
    static constexpr int32_t kEosId = 1;
    static constexpr int32_t kUnkId = 3;

    bool load(const std::filesystem::path &tokenizerJsonPath,
              const std::filesystem::path &cachePath = {},
              std::string *errorOut = nullptr);

    bool isLoaded() const { return !m_vocab.empty(); }

    /// Encode UTF-8 text into fixed-length (64) SigLIP2 int64 token IDs (lowercase, ' ' -> '▁', + <eos>, padded with <pad>).
    std::vector<int64_t> encode(const QString &text) const;

    std::size_t vocabSize() const { return m_vocab.size(); }
    std::size_t mergesSize() const { return m_merges.size(); }

private:
    bool loadFromBinaryCache(const std::filesystem::path &cachePath, uint64_t srcSize, int64_t srcMtime);
    void saveBinaryCache(const std::filesystem::path &cachePath, uint64_t srcSize, int64_t srcMtime) const;
    bool parseTokenizerJson(const std::filesystem::path &jsonPath, std::string *errorOut);

    std::unordered_map<std::string, int32_t> m_vocab;
    // Key = (uint64_t(leftId) << 32) | uint32_t(rightId), Value = {rank, mergedId}
    struct MergeInfo {
        uint32_t rank;
        int32_t mergedId;
    };
    std::unordered_map<uint64_t, MergeInfo> m_merges;
    int32_t m_byteTokens[256] = {};
};

} // namespace KdeVisualSearch
