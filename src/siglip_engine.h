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
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace KdeVisualSearch
{

constexpr std::size_t kEmbeddingDim = 768;
using Embedding = std::array<float, kEmbeddingDim>;

struct SiglipConfig {
    std::string backendPreference = "auto";
    /// Default GPU (with FP32 accumulation) -> CPU fallback; avoids NPU ConvInteger int8 bug.
    KdeInference::DeviceKind devicePreference = KdeInference::DeviceKind::Gpu;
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
    /// Encodes an image under m_visionMutex (never blocks concurrent text queries).
    std::optional<Embedding> encodeImage(const QImage &image, std::string *errorOut = nullptr) noexcept;
    /// Encodes a text query under m_textMutex (never blocked by background photo indexing).
    std::optional<Embedding> encodeText(const QString &query, std::string *errorOut = nullptr) noexcept;

    void releaseVisionSession() noexcept;
    void releaseAllSessions() noexcept;

    std::string visionDevice() const;
    std::string textDevice() const;
    std::string modelName() const { return "siglip2-base-patch16-224"; }

private:
    bool ensureVisionLocked(const SiglipConfig &cfg, std::string *errorOut);
    bool ensureTextLocked(const SiglipConfig &cfg, std::string *errorOut);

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
};

} // namespace KdeVisualSearch
