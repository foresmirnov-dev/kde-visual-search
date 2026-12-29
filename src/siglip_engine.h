/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "bpe_tokenizer.h"

#include <kde_inference/engine.h>
#include <QImage>
#include <QString>

#include <array>
#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

namespace KdeVisualSearch
{

constexpr std::size_t kEmbeddingDim = 768;
using Embedding = std::array<float, kEmbeddingDim>;

enum class PhotoKind : int {
    Unknown = 0,
    Photo = 1,
    Infographic = 2,
    Screenshot = 3,
    Document = 4,
    TextureNoise = 5,
    Video = 6,
    Audio = 7,
};

const char *photoKindName(PhotoKind k);
std::optional<PhotoKind> parsePhotoKindToken(const QString &tok);

/// Fast runtime-dispatched AVX2 (with portable scalar fallback) int8[768] dot product.
int32_t dotInt8Raw(const int8_t *a, const int8_t *b) noexcept;

/// Compact 4x quantized embedding (float32 scale + int8[768] = 772 bytes vs 3072 bytes float32).
struct QuantizedEmbedding {
    float scale = 0.0f;
    std::array<int8_t, kEmbeddingDim> q{};

    static QuantizedEmbedding quantize(const Embedding &emb);
    inline float dotWith(const QuantizedEmbedding &other) const noexcept
    {
        return static_cast<float>(dotInt8Raw(q.data(), other.q.data())) * (scale * other.scale);
    }
    float dotWithFloat(const Embedding &other) const;
};

struct SiglipConfig {
    std::string backendPreference = "auto";
    KdeInference::DeviceKind devicePreference = KdeInference::DeviceKind::Auto;
    bool preferFloat32 = true;
};

class SiglipEngine
{
public:
    SiglipEngine();
    ~SiglipEngine();

    SiglipEngine(const SiglipEngine &) = delete;
    SiglipEngine &operator=(const SiglipEngine &) = delete;

    void setConfig(const SiglipConfig &cfg);
    SiglipConfig config() const;

    bool ensureTokenizerLoaded(std::string *errorOut = nullptr) noexcept;
    std::optional<Embedding> encodeImage(const QImage &image, std::string *errorOut = nullptr) noexcept;
    /// Direct zero-copy fast path for pre-scaled 224x224 RGB24 frames (e.g. from libswscale video keyframes).
    std::optional<Embedding> encodeRgb224(const uint8_t *rgb24, int strideBytes, std::string *errorOut = nullptr) noexcept;
    /// Encodes a text query (with 100-entry LRU cache to eliminate repeat latency).
    std::optional<Embedding> encodeText(const QString &query, std::string *errorOut = nullptr) noexcept;

    /// Zero-shot visual kind classification using precomputed SigLIP2 text anchors (~0.01 ms per image).
    PhotoKind classifyEmbedding(const Embedding &emb) noexcept;
    PhotoKind classifyQuantized(const QuantizedEmbedding &qemb) noexcept;

    /// Zero-shot visual-vs-abstract concreteness margin for a query embedding (~0.001 ms, cached anchors).
    /// Positive = concrete visible scene/object; low/negative = abstract legal/administrative concept.
    float visualConcreteness(const Embedding &queryEmb) noexcept;

    void releaseVisionSession() noexcept;
    void releaseAllSessions() noexcept;

    std::string visionDevice() const;
    std::string textDevice() const;
    std::string modelName() const { return "siglip2-base-patch16-224"; }

private:
    bool ensureVisionLocked(const SiglipConfig &cfg, std::string *errorOut);
    bool ensureTextLocked(const SiglipConfig &cfg, std::string *errorOut);
    bool copyKindAnchors(std::array<Embedding, 5> &out) noexcept;

    mutable std::mutex m_cfgMutex;
    SiglipConfig m_cfg;
    std::string m_visionDevice;
    std::string m_textDevice;

    std::mutex m_visionMutex;
    std::unique_ptr<KdeInference::Session> m_visionSession;
    KdeInference::Tensor m_visionInput;

    std::mutex m_textMutex;
    SiglipBpeTokenizer m_tokenizer;
    std::unique_ptr<KdeInference::Session> m_textSession;

    // 100-entry LRU cache for text query embeddings (as in Immich).
    static constexpr std::size_t kTextCacheCap = 100;
    std::list<std::pair<std::string, Embedding>> m_textLru;
    std::unordered_map<std::string, decltype(m_textLru)::iterator> m_textLruMap;

    // Cached zero-shot text anchors for PhotoKind classification & visual concreteness.
    std::mutex m_anchorMutex;
    bool m_anchorsReady = false;
    std::array<Embedding, 5> m_kindAnchors{};
    bool m_concAnchorsReady = false;
    Embedding m_visAnchor{};
    Embedding m_absAnchor{};
};

} // namespace KdeVisualSearch
