/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <kde_inference/engine.h>

#include <QString>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace KdeVisualSearch
{

/// Arbitrary-dimension int8-quantized embedding for document chunks (384 for E5-small, 1024 for BGE-M3).
struct DocQuantizedEmbedding {
    float scale = 0.0f;
    std::vector<int8_t> q;

    static DocQuantizedEmbedding quantize(const std::vector<float> &emb);
    float dotWith(const DocQuantizedEmbedding &other) const noexcept;
    std::vector<uint8_t> serialize() const;
    static bool deserialize(const void *blob, std::size_t bytes, DocQuantizedEmbedding &out);
};

struct DocumentTextChunk {
    int chunkIdx = 0;
    QString text;
    QString snippet;
};

struct InstalledDocModel {
    std::string id;         // e.g. "multilingual-e5-small" or "bge-m3-int8-ov"
    std::filesystem::path modelPath;
    std::filesystem::path tokenizerPath;
    bool useE5Prefix = false;
    bool clsPooling = false;
};

/// Pure C++20 SentencePiece Unigram Viterbi tokenizer for XLM-RoBERTa models (multilingual-e5-small, bge-m3).
class XlmRobertaUnigramTokenizer
{
public:
    static constexpr std::size_t kMaxSeqLen = 256;
    static constexpr int32_t kBosId = 0;
    static constexpr int32_t kPadId = 1;
    static constexpr int32_t kEosId = 2;
    static constexpr int32_t kUnkId = 3;

    bool load(const std::filesystem::path &tokenizerJsonPath,
              const std::filesystem::path &cachePath = {},
              std::string *errorOut = nullptr);

    bool isLoaded() const { return !m_pieceToIdScore.empty(); }
    std::size_t vocabSize() const { return m_pieceToIdScore.size(); }

    struct EncodedInput {
        std::vector<int64_t> inputIds;
        std::vector<int64_t> attentionMask;
    };

    EncodedInput encode(const QString &text, std::size_t maxLen = kMaxSeqLen) const;

private:
    bool loadBinaryCache(const std::filesystem::path &cachePath, uint64_t srcSize, int64_t srcMtime);
    void saveBinaryCache(const std::filesystem::path &cachePath, uint64_t srcSize, int64_t srcMtime) const;

    struct PieceInfo {
        int32_t id = 0;
        float score = -10.0f;
    };

    std::unordered_map<std::string, PieceInfo> m_pieceToIdScore;
    std::size_t m_maxPieceBytes = 0;
};

/// Extracts plain UTF-8 text from `.txt`, `.md`, `.pdf` (via `pdftotext`), or `.docx` (via `unzip` + XML strip).
QString extractDocumentText(const QString &filePath, std::size_t maxChars = 120'000);

/// Splits document text into overlapping semantic chunks with clean display snippets.
std::vector<DocumentTextChunk> chunkDocumentText(const QString &text,
                                                 int chunkChars = 600,
                                                 int overlapChars = 100,
                                                 int maxChunks = 24);

/// Local multilingual text embedding engine using `libkde-inference` (opt-in graceful skip when no model installed).
class TextEmbedder
{
public:
    TextEmbedder() = default;
    ~TextEmbedder();

    TextEmbedder(const TextEmbedder &) = delete;
    TextEmbedder &operator=(const TextEmbedder &) = delete;

    static std::optional<InstalledDocModel> resolveInstalledModel(const std::filesystem::path &genericDataDir = {});

    std::optional<std::vector<float>> encodeQuery(const QString &query, std::string *errorOut = nullptr) noexcept;
    std::optional<std::vector<float>> encodePassage(const QString &passage, std::string *errorOut = nullptr) noexcept;

    std::string modelId() const;
    std::string activeDevice() const;
    void releaseSession() noexcept;

private:
    bool ensureLoadedLocked(std::string *errorOut);
    std::optional<std::vector<float>> encodeInternal(const QString &text, bool isQuery, std::string *errorOut) noexcept;

    mutable std::mutex m_mutex;
    std::optional<InstalledDocModel> m_modelInfo;
    XlmRobertaUnigramTokenizer m_tokenizer;
    std::unique_ptr<KdeInference::Session> m_session;
    std::string m_activeDevice;
};

} // namespace KdeVisualSearch
