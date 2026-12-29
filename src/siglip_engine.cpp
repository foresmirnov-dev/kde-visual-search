/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "siglip_engine.h"

#include <QPainter>

#include <cmath>
#include <cstring>

namespace fs = std::filesystem;
using namespace KdeInference;

namespace KdeVisualSearch
{

namespace
{
constexpr int kImageSize = 224;

bool l2Normalize(const float *src, std::size_t n, Embedding &dst)
{
    if (!src || n != kEmbeddingDim) return false;
    double sumSq = 0.0;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        const float v = src[i];
        if (!std::isfinite(v)) return false;
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(sumSq);
    if (!std::isfinite(norm) || norm < 1e-6) return false;
    const float inv = static_cast<float>(1.0 / norm);
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        dst[i] = src[i] * inv;
    }
    return true;
}

const Tensor *pickPoolerOutput(const std::vector<NamedTensor> &outputs)
{
    for (const auto &[name, tensor] : outputs) {
        if (name == "pooler_output" && tensor.type == ElementType::Float32 && tensor.elementCount() == kEmbeddingDim) {
            return &tensor;
        }
    }
    for (auto it = outputs.rbegin(); it != outputs.rend(); ++it) {
        if (it->second.type == ElementType::Float32 && it->second.elementCount() == kEmbeddingDim) {
            return &it->second;
        }
    }
    return nullptr;
}

QImage prepareRgb224(const QImage &src)
{
    if (src.isNull()) return {};
    QImage opaque;
    if (src.hasAlphaChannel()) {
        opaque = QImage(src.size(), QImage::Format_RGB888);
        opaque.fill(Qt::white);
        QPainter p(&opaque);
        p.setCompositionMode(QPainter::CompositionMode_SourceOver);
        p.drawImage(0, 0, src);
        p.end();
    } else if (src.format() == QImage::Format_RGB888) {
        opaque = src;
    } else {
        opaque = src.convertToFormat(QImage::Format_RGB888);
    }
    if (opaque.isNull()) return {};
    if (opaque.width() == kImageSize && opaque.height() == kImageSize) {
        return opaque;
    }
    return opaque.scaled(kImageSize, kImageSize, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
}

} // namespace

SiglipEngine::SiglipEngine()
    : m_visionInput(Tensor::makeFloat32({1, 3, kImageSize, kImageSize}, 0.0f))
{
}

SiglipEngine::~SiglipEngine()
{
    releaseAllSessions();
}

void SiglipEngine::setConfig(const SiglipConfig &cfg)
{
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(m_cfgMutex);
        changed = (m_cfg.backendPreference != cfg.backendPreference
                   || m_cfg.devicePreference != cfg.devicePreference
                   || m_cfg.preferFloat32 != cfg.preferFloat32);
        m_cfg = cfg;
    }
    if (changed) {
        releaseAllSessions();
    }
}

SiglipConfig SiglipEngine::config() const
{
    std::lock_guard<std::mutex> lock(m_cfgMutex);
    return m_cfg;
}

bool SiglipEngine::ensureTokenizerLoaded(std::string *errorOut) noexcept
{
    try {
        std::lock_guard<std::mutex> lock(m_textMutex);
        if (m_tokenizer.isLoaded()) return true;
        const fs::path tokPath = Engine::sharedModelsRoot() / "vision" / "siglip2-base" / "tokenizer.json";
        const fs::path cachePath = Engine::defaultCacheDir() / "siglip2" / "tokenizer_v1.bin";
        return m_tokenizer.load(tokPath, cachePath, errorOut);
    } catch (const std::exception &ex) {
        if (errorOut) *errorOut = ex.what();
        return false;
    } catch (...) {
        if (errorOut) *errorOut = "Unknown error loading SigLIP2 tokenizer";
        return false;
    }
}

bool SiglipEngine::ensureVisionLocked(const SiglipConfig &cfg, std::string *errorOut)
{
    if (m_visionSession) return true;
    std::error_code ec;
    const fs::path modelPath = Engine::resolveModel("vision-siglip2-image", "vision/siglip2-base/vision_model_int8.onnx");
    if (!fs::exists(modelPath, ec) || ec) {
        if (errorOut) *errorOut = "SigLIP2 vision model not installed: " + modelPath.string();
        return false;
    }

    SessionOptions opts;
    opts.backendPreference = cfg.backendPreference;
    opts.devicePreference = cfg.devicePreference;
    opts.preferFloat32 = cfg.preferFloat32;
    opts.cacheDir = Engine::defaultCacheDir() / "siglip2" / "vision";
    opts.staticInputShapes["pixel_values"] = {1, 3, kImageSize, kImageSize};

    m_visionSession = Engine::loadModel(modelPath, opts);
    const std::string dev = m_visionSession->activeDeviceLabel();
    {
        std::lock_guard<std::mutex> lock(m_cfgMutex);
        m_visionDevice = dev;
    }
    return true;
}

bool SiglipEngine::ensureTextLocked(const SiglipConfig &cfg, std::string *errorOut)
{
    if (!m_tokenizer.isLoaded()) {
        const fs::path tokPath = Engine::sharedModelsRoot() / "vision" / "siglip2-base" / "tokenizer.json";
        const fs::path cachePath = Engine::defaultCacheDir() / "siglip2" / "tokenizer_v1.bin";
        if (!m_tokenizer.load(tokPath, cachePath, errorOut)) {
            return false;
        }
    }
    if (m_textSession) return true;
    std::error_code ec;
    const fs::path modelPath = Engine::resolveModel("vision-siglip2-text", "vision/siglip2-base/text_model_int8.onnx");
    if (!fs::exists(modelPath, ec) || ec) {
        if (errorOut) *errorOut = "SigLIP2 text model not installed: " + modelPath.string();
        return false;
    }

    SessionOptions opts;
    opts.backendPreference = cfg.backendPreference;
    opts.devicePreference = cfg.devicePreference;
    opts.preferFloat32 = cfg.preferFloat32;
    opts.cacheDir = Engine::defaultCacheDir() / "siglip2" / "text";
    opts.staticInputShapes["input_ids"] = {1, static_cast<int64_t>(SiglipBpeTokenizer::kMaxSeqLen)};

    m_textSession = Engine::loadModel(modelPath, opts);
    const std::string dev = m_textSession->activeDeviceLabel();
    {
        std::lock_guard<std::mutex> lock(m_cfgMutex);
        m_textDevice = dev;
    }
    return true;
}

std::optional<Embedding> SiglipEngine::encodeImage(const QImage &image, std::string *errorOut) noexcept
{
    try {
        const QImage rgb = prepareRgb224(image);
        if (rgb.isNull()) return std::nullopt;
        const SiglipConfig cfg = config();

        std::lock_guard<std::mutex> lock(m_visionMutex);
        if (!ensureVisionLocked(cfg, errorOut)) return std::nullopt;

        float *dst = m_visionInput.floatData();
        constexpr std::size_t plane = kImageSize * kImageSize;
        constexpr float inv = 1.0f / 127.5f;
        for (int y = 0; y < kImageSize; ++y) {
            const uchar *row = rgb.constScanLine(y);
            const std::size_t rowOff = static_cast<std::size_t>(y) * kImageSize;
            for (int x = 0; x < kImageSize; ++x) {
                const std::size_t idx = rowOff + static_cast<std::size_t>(x);
                dst[idx] = static_cast<float>(row[x * 3 + 0]) * inv - 1.0f;
                dst[plane + idx] = static_cast<float>(row[x * 3 + 1]) * inv - 1.0f;
                dst[2 * plane + idx] = static_cast<float>(row[x * 3 + 2]) * inv - 1.0f;
            }
        }

        const auto outputs = m_visionSession->run({{"pixel_values", m_visionInput}});
        const Tensor *pooler = pickPoolerOutput(outputs);
        if (!pooler) {
            if (errorOut) *errorOut = "SigLIP2 vision model returned no [1, 768] pooler_output tensor";
            return std::nullopt;
        }
        Embedding emb{};
        if (!l2Normalize(pooler->floatData(), pooler->elementCount(), emb)) {
            if (errorOut) *errorOut = "SigLIP2 vision embedding was non-finite or zero";
            return std::nullopt;
        }
        return emb;
    } catch (const std::exception &ex) {
        if (errorOut) *errorOut = ex.what();
        return std::nullopt;
    } catch (...) {
        if (errorOut) *errorOut = "Unknown error encoding image";
        return std::nullopt;
    }
}

std::optional<Embedding> SiglipEngine::encodeText(const QString &query, std::string *errorOut) noexcept
{
    try {
        const SiglipConfig cfg = config();

        std::lock_guard<std::mutex> lock(m_textMutex);
        if (!ensureTextLocked(cfg, errorOut)) return std::nullopt;

        const auto ids = m_tokenizer.encode(query);
        Tensor input = Tensor::makeInt64({1, static_cast<int64_t>(SiglipBpeTokenizer::kMaxSeqLen)}, 0);
        std::memcpy(input.int64Data(), ids.data(), ids.size() * sizeof(int64_t));

        const auto outputs = m_textSession->run({{"input_ids", input}});
        const Tensor *pooler = pickPoolerOutput(outputs);
        if (!pooler) {
            if (errorOut) *errorOut = "SigLIP2 text model returned no [1, 768] pooler_output tensor";
            return std::nullopt;
        }
        Embedding emb{};
        if (!l2Normalize(pooler->floatData(), pooler->elementCount(), emb)) {
            if (errorOut) *errorOut = "SigLIP2 text embedding was non-finite or zero";
            return std::nullopt;
        }
        return emb;
    } catch (const std::exception &ex) {
        if (errorOut) *errorOut = ex.what();
        return std::nullopt;
    } catch (...) {
        if (errorOut) *errorOut = "Unknown error encoding text";
        return std::nullopt;
    }
}

void SiglipEngine::releaseVisionSession() noexcept
{
    try {
        {
            std::lock_guard<std::mutex> lock(m_visionMutex);
            m_visionSession.reset();
        }
        {
            std::lock_guard<std::mutex> lock(m_cfgMutex);
            m_visionDevice.clear();
        }
    } catch (...) {
    }
}

void SiglipEngine::releaseAllSessions() noexcept
{
    try {
        {
            std::lock_guard<std::mutex> lock(m_visionMutex);
            m_visionSession.reset();
        }
        {
            std::lock_guard<std::mutex> lock(m_textMutex);
            m_textSession.reset();
        }
        {
            std::lock_guard<std::mutex> lock(m_cfgMutex);
            m_visionDevice.clear();
            m_textDevice.clear();
        }
    } catch (...) {
    }
}

std::string SiglipEngine::visionDevice() const
{
    std::lock_guard<std::mutex> lock(m_cfgMutex);
    return m_visionDevice;
}

std::string SiglipEngine::textDevice() const
{
    std::lock_guard<std::mutex> lock(m_cfgMutex);
    return m_textDevice;
}

} // namespace KdeVisualSearch
