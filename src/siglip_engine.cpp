/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "siglip_engine.h"

#include <QColorSpace>
#include <QPainter>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fs = std::filesystem;
using namespace KdeInference;

namespace KdeVisualSearch
{

const char *photoKindName(PhotoKind k)
{
    switch (k) {
    case PhotoKind::Photo: return "photo";
    case PhotoKind::Infographic: return "infographic";
    case PhotoKind::Screenshot: return "screenshot";
    case PhotoKind::Document: return "document";
    case PhotoKind::TextureNoise: return "texture";
    default: return "unknown";
    }
}

std::optional<PhotoKind> parsePhotoKindToken(const QString &tok)
{
    const QString s = tok.trimmed().toLower();
    if (s == QLatin1String("photo") || s == QLatin1String("photos") || s == QLatin1String("фото")) {
        return PhotoKind::Photo;
    }
    if (s == QLatin1String("infographic") || s == QLatin1String("card") || s == QLatin1String("slide")
        || s == QLatin1String("schema") || s == QLatin1String("инфографика") || s == QLatin1String("схема")) {
        return PhotoKind::Infographic;
    }
    if (s == QLatin1String("screenshot") || s == QLatin1String("ui") || s == QLatin1String("скриншот")) {
        return PhotoKind::Screenshot;
    }
    if (s == QLatin1String("document") || s == QLatin1String("doc") || s == QLatin1String("scan")
        || s == QLatin1String("документ") || s == QLatin1String("скан")) {
        return PhotoKind::Document;
    }
    if (s == QLatin1String("texture") || s == QLatin1String("noise") || s == QLatin1String("текстура")) {
        return PhotoKind::TextureNoise;
    }
    return std::nullopt;
}

QuantizedEmbedding QuantizedEmbedding::quantize(const Embedding &emb)
{
    QuantizedEmbedding out;
    float maxAbs = 0.0f;
    for (float v : emb) {
        const float a = std::fabs(v);
        if (a > maxAbs) maxAbs = a;
    }
    if (maxAbs < 1e-9f) {
        out.scale = 0.0f;
        out.q.fill(0);
        return out;
    }
    out.scale = maxAbs / 127.0f;
    const float inv = 127.0f / maxAbs;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        const int qi = static_cast<int>(std::lround(emb[i] * inv));
        out.q[i] = static_cast<int8_t>(std::clamp(qi, -127, 127));
    }
    return out;
}

float QuantizedEmbedding::dotWith(const QuantizedEmbedding &other) const
{
    int32_t acc = 0;
    const int8_t *a = q.data();
    const int8_t *b = other.q.data();
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return static_cast<float>(acc) * (scale * other.scale);
}

float QuantizedEmbedding::dotWithFloat(const Embedding &other) const
{
    float acc = 0.0f;
    const int8_t *a = q.data();
    const float *b = other.data();
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        acc += static_cast<float>(a[i]) * b[i];
    }
    return acc * scale;
}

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

    // Convert Display-P3 / AdobeRGB camera color profiles to sRGB before vision inference (as in Immich).
    // Only convert RGB color models (Grayscale8/Indexed8 return null on SRgb conversion in Qt6).
    QImage srgb = src;
    if (srgb.colorSpace().isValid()
        && srgb.colorSpace().colorModel() == QColorSpace::ColorModel::Rgb
        && srgb.colorSpace() != QColorSpace(QColorSpace::SRgb)) {
        const QImage converted = srgb.convertedToColorSpace(QColorSpace(QColorSpace::SRgb));
        if (!converted.isNull()) {
            srgb = converted;
        }
    }

    QImage opaque;
    if (srgb.hasAlphaChannel()) {
        opaque = QImage(srgb.size(), QImage::Format_RGB888);
        opaque.fill(Qt::white);
        QPainter p(&opaque);
        p.setCompositionMode(QPainter::CompositionMode_SourceOver);
        p.drawImage(0, 0, srgb);
        p.end();
    } else if (srgb.format() == QImage::Format_RGB888) {
        opaque = srgb;
    } else {
        opaque = srgb.convertToFormat(QImage::Format_RGB888);
    }
    if (opaque.isNull()) return {};
    if (opaque.width() == kImageSize && opaque.height() == kImageSize) {
        return opaque;
    }
    // SigLIP2 preprocessor_config specifies exact squash resize to 224x224.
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
        {
            std::lock_guard<std::mutex> lk(m_textMutex);
            m_textLru.clear();
            m_textLruMap.clear();
        }
        {
            std::lock_guard<std::mutex> lk(m_anchorMutex);
            m_anchorsReady = false;
        }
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
        const std::string key = query.trimmed().toLower().simplified().toUtf8().toStdString();
        const SiglipConfig cfg = config();

        std::lock_guard<std::mutex> lock(m_textMutex);
        if (auto it = m_textLruMap.find(key); it != m_textLruMap.end()) {
            m_textLru.splice(m_textLru.begin(), m_textLru, it->second);
            return it->second->second;
        }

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

        m_textLru.emplace_front(key, emb);
        m_textLruMap[key] = m_textLru.begin();
        while (m_textLru.size() > kTextCacheCap) {
            m_textLruMap.erase(m_textLru.back().first);
            m_textLru.pop_back();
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

bool SiglipEngine::copyKindAnchors(std::array<Embedding, 5> &out) noexcept
{
    std::lock_guard<std::mutex> lock(m_anchorMutex);
    if (!m_anchorsReady) {
        static const std::array<const char *, 5> kAnchorPrompts = {
            "this is a real life camera photograph of people, buildings, nature, streets, travel, church or objects",
            "this is a colorful educational infographic card, diagram, chart, poster or presentation slide with blocks and icons",
            "this is a computer desktop screenshot of a software window, terminal, browser, dialog box or application toolbar",
            "this is a scanned paper document, receipt, contract, certificate, form or printed black and white text page",
            "this is a flat seamless 3d texture map, game sprite sheet, warning sticker decal or video thumbnail contact sheet",
        };

        for (std::size_t i = 0; i < 5; ++i) {
            auto emb = encodeText(QString::fromLatin1(kAnchorPrompts[i]));
            if (!emb.has_value()) return false;
            m_kindAnchors[i] = *emb;
        }
        m_anchorsReady = true;
    }
    out = m_kindAnchors;
    return true;
}

PhotoKind SiglipEngine::classifyEmbedding(const Embedding &emb) noexcept
{
    std::array<Embedding, 5> anchors{};
    if (!copyKindAnchors(anchors)) return PhotoKind::Unknown;

    std::array<float, 5> scores{};
    int bestIdx = 0;
    float bestScore = -1e9f;
    for (int i = 0; i < 5; ++i) {
        float dot = 0.0f;
        for (std::size_t d = 0; d < kEmbeddingDim; ++d) {
            dot += emb[d] * anchors[i][d];
        }
        if (!std::isfinite(dot)) return PhotoKind::Photo;
        scores[i] = dot;
        if (dot > bestScore) {
            bestScore = dot;
            bestIdx = i;
        }
    }
    // Avoid falsely hiding uncertain/low-contrast real photos as TextureNoise.
    if (bestIdx == 4) {
        float bestOther = std::max({scores[0], scores[1], scores[2], scores[3]});
        if (bestScore < 0.04f || (bestScore - bestOther) < 0.008f) {
            bestIdx = static_cast<int>(std::max_element(scores.begin(), scores.begin() + 4) - scores.begin());
        }
    }
    return static_cast<PhotoKind>(bestIdx + 1);
}

PhotoKind SiglipEngine::classifyQuantized(const QuantizedEmbedding &qemb) noexcept
{
    std::array<Embedding, 5> anchors{};
    if (!copyKindAnchors(anchors)) return PhotoKind::Unknown;

    std::array<float, 5> scores{};
    int bestIdx = 0;
    float bestScore = -1e9f;
    for (int i = 0; i < 5; ++i) {
        const float dot = qemb.dotWithFloat(anchors[i]);
        if (!std::isfinite(dot)) return PhotoKind::Photo;
        scores[i] = dot;
        if (dot > bestScore) {
            bestScore = dot;
            bestIdx = i;
        }
    }
    if (bestIdx == 4) {
        float bestOther = std::max({scores[0], scores[1], scores[2], scores[3]});
        if (bestScore < 0.04f || (bestScore - bestOther) < 0.008f) {
            bestIdx = static_cast<int>(std::max_element(scores.begin(), scores.begin() + 4) - scores.begin());
        }
    }
    return static_cast<PhotoKind>(bestIdx + 1);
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
