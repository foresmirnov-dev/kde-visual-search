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
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
    case PhotoKind::Video: return "video";
    case PhotoKind::Audio: return "audio";
    default: return "unknown";
    }
}

std::optional<PhotoKind> parsePhotoKindToken(const QString &tok)
{
    const QString s = tok.trimmed().toLower();
    if (s == QLatin1String("photo") || s == QLatin1String("photos") || s == QStringLiteral("фото")) {
        return PhotoKind::Photo;
    }
    if (s == QLatin1String("video") || s == QLatin1String("videos") || s == QStringLiteral("видео")
        || s == QStringLiteral("ролик") || s == QStringLiteral("клип")) {
        return PhotoKind::Video;
    }
    if (s == QLatin1String("audio") || s == QLatin1String("voice") || s == QLatin1String("sound")
        || s == QStringLiteral("аудио") || s == QStringLiteral("голос")
        || s == QStringLiteral("голосовые") || s == QStringLiteral("диктофон")) {
        return PhotoKind::Audio;
    }
    if (s == QLatin1String("infographic") || s == QLatin1String("graphics") || s == QLatin1String("graphic")
        || s == QLatin1String("card") || s == QLatin1String("slide") || s == QLatin1String("schema")
        || s == QStringLiteral("инфографика") || s == QStringLiteral("графика")
        || s == QStringLiteral("картинка") || s == QStringLiteral("картинки") || s == QStringLiteral("схема")) {
        return PhotoKind::Infographic;
    }
    if (s == QLatin1String("screenshot") || s == QLatin1String("ui") || s == QStringLiteral("скриншот")) {
        return PhotoKind::Screenshot;
    }
    if (s == QLatin1String("document") || s == QLatin1String("doc") || s == QLatin1String("scan")
        || s == QStringLiteral("документ") || s == QStringLiteral("скан")) {
        return PhotoKind::Document;
    }
    if (s == QLatin1String("texture") || s == QLatin1String("noise") || s == QStringLiteral("текстура")) {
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

namespace
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
int32_t dotInt8Avx2(const int8_t *a, const int8_t *b) noexcept
{
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (std::size_t i = 0; i < kEmbeddingDim; i += 64) {
        const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        // |a| in [0..127] (values are quantized to [-127..127], never -128 -> exact signed product!)
        const __m256i ua0 = _mm256_sign_epi8(va0, va0);
        const __m256i sb0 = _mm256_sign_epi8(vb0, va0);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ua0, sb0), ones16));

        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i + 32));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i + 32));
        const __m256i ua1 = _mm256_sign_epi8(va1, va1);
        const __m256i sb1 = _mm256_sign_epi8(vb1, va1);
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ua1, sb1), ones16));
    }
    const __m256i sum256 = _mm256_add_epi32(acc0, acc1);
    const __m128i lo = _mm256_castsi256_si128(sum256);
    const __m128i hi = _mm256_extracti128_si256(sum256, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

int32_t dotInt8Scalar(const int8_t *a, const int8_t *b) noexcept
{
    int32_t acc = 0;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return acc;
}

using DotFn = int32_t (*)(const int8_t *, const int8_t *) noexcept;

DotFn selectDotInt8Impl() noexcept
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2")) {
        return &dotInt8Avx2;
    }
#endif
    return &dotInt8Scalar;
}
} // namespace

int32_t dotInt8Raw(const int8_t *a, const int8_t *b) noexcept
{
    static const DotFn impl = selectDotInt8Impl();
    return impl(a, b);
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

    // Scale down to 224x224 FIRST so ICC profile conversion and alpha compositing operate on
    // 50k pixels instead of 12M+ pixels (100x faster on high-res photos and transparent PNGs).
    QImage small = (src.width() == kImageSize && src.height() == kImageSize)
        ? src
        : src.scaled(kImageSize, kImageSize, Qt::IgnoreAspectRatio, Qt::SmoothTransformation);
    if (small.isNull()) return {};

    // Convert Display-P3 / AdobeRGB camera color profiles to sRGB before vision inference (as in Immich).
    // Only convert RGB color models (Grayscale8/Indexed8 return null on SRgb conversion in Qt6).
    if (small.colorSpace().isValid()
        && small.colorSpace().colorModel() == QColorSpace::ColorModel::Rgb
        && small.colorSpace() != QColorSpace(QColorSpace::SRgb)) {
        const QImage converted = small.convertedToColorSpace(QColorSpace(QColorSpace::SRgb));
        if (!converted.isNull()) {
            small = converted;
        }
    }

    if (small.hasAlphaChannel()) {
        QImage opaque(small.size(), QImage::Format_RGB888);
        opaque.fill(Qt::white);
        QPainter p(&opaque);
        p.setCompositionMode(QPainter::CompositionMode_SourceOver);
        p.drawImage(0, 0, small);
        p.end();
        return opaque;
    }
    if (small.format() == QImage::Format_RGB888) {
        return small;
    }
    return small.convertToFormat(QImage::Format_RGB888);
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
            m_concAnchorsReady = false;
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
        const fs::path cachePath = Engine::defaultCacheDir() / "siglip2" / "tokenizer_v2.bin";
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
    // Prefer clean native FP16 graph (no ONNX Runtime DynamicQuantizeLinear ops -> runs natively on Intel NPU
    // at ~21 ms with cos=1.00000, 1.85x faster than INT8 on GPU!), falling back to INT8 if FP16 is absent.
    fs::path modelPath = Engine::resolveModel("vision-siglip2-image-fp16", "vision/siglip2-base/vision_model_fp16.onnx");
    bool isFp16 = fs::exists(modelPath, ec) && !ec;
    if (!isFp16) {
        modelPath = Engine::resolveModel("vision-siglip2-image", "vision/siglip2-base/vision_model_int8.onnx");
        if (!fs::exists(modelPath, ec) || ec) {
            if (errorOut) *errorOut = "SigLIP2 vision model not installed: " + modelPath.string();
            return false;
        }
    }

    SessionOptions opts;
    opts.backendPreference = cfg.backendPreference;
    // INT8 DynamicQuantizeLinear graph overflows on Intel NPU -> use GPU for legacy INT8, Auto (NPU-first) for clean FP16.
    opts.devicePreference = (isFp16 || cfg.devicePreference != DeviceKind::Auto) ? cfg.devicePreference : DeviceKind::Gpu;
    opts.preferFloat32 = cfg.preferFloat32;
    opts.cacheDir = Engine::defaultCacheDir() / "siglip2" / (isFp16 ? "vision_fp16" : "vision");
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
        const fs::path cachePath = Engine::defaultCacheDir() / "siglip2" / "tokenizer_v2.bin";
        if (!m_tokenizer.load(tokPath, cachePath, errorOut)) {
            return false;
        }
    }
    if (m_textSession) return true;
    std::error_code ec;
    fs::path modelPath = Engine::resolveModel("vision-siglip2-text-fp16", "vision/siglip2-base/text_model_fp16.onnx");
    bool isFp16 = fs::exists(modelPath, ec) && !ec;
    if (!isFp16) {
        modelPath = Engine::resolveModel("vision-siglip2-text", "vision/siglip2-base/text_model_int8.onnx");
        if (!fs::exists(modelPath, ec) || ec) {
            if (errorOut) *errorOut = "SigLIP2 text model not installed: " + modelPath.string();
            return false;
        }
    }

    SessionOptions opts;
    opts.backendPreference = cfg.backendPreference;
    opts.devicePreference = (isFp16 || cfg.devicePreference != DeviceKind::Auto) ? cfg.devicePreference : DeviceKind::Gpu;
    opts.preferFloat32 = cfg.preferFloat32;
    opts.cacheDir = Engine::defaultCacheDir() / "siglip2" / (isFp16 ? "text_fp16" : "text");
    opts.staticInputShapes["input_ids"] = {1, static_cast<int64_t>(SiglipBpeTokenizer::kMaxSeqLen)};

    m_textSession = Engine::loadModel(modelPath, opts);
    const std::string dev = m_textSession->activeDeviceLabel();
    {
        std::lock_guard<std::mutex> lock(m_cfgMutex);
        m_textDevice = dev;
    }
    return true;
}

std::optional<Embedding> SiglipEngine::encodeRgb224(const uint8_t *rgb24, int strideBytes, std::string *errorOut) noexcept
{
    if (!rgb24 || strideBytes < kImageSize * 3) return std::nullopt;
    try {
        const SiglipConfig cfg = config();

        std::lock_guard<std::mutex> lock(m_visionMutex);
        if (!ensureVisionLocked(cfg, errorOut)) return std::nullopt;

        float *dst = m_visionInput.floatData();
        constexpr std::size_t plane = kImageSize * kImageSize;
        constexpr float inv = 1.0f / 127.5f;
        for (int y = 0; y < kImageSize; ++y) {
            const uint8_t *row = rgb24 + static_cast<std::size_t>(y) * static_cast<std::size_t>(strideBytes);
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
        if (errorOut) *errorOut = "Unknown error encoding RGB224 frame";
        return std::nullopt;
    }
}

std::optional<Embedding> SiglipEngine::encodeImage(const QImage &image, std::string *errorOut) noexcept
{
    try {
        const QImage rgb = prepareRgb224(image);
        if (rgb.isNull()) return std::nullopt;
        return encodeRgb224(rgb.constBits(), static_cast<int>(rgb.bytesPerLine()), errorOut);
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
        // Multi-prompt universal prototypes (averaged & L2-normalized per class) so light-background
        // diagrams/slides/cards are cleanly separated from real desktop/browser/app UI screenshots.
        static const std::array<std::vector<const char *>, 5> kAnchorGroups = {{
            {
                "a real life photograph taken with a camera of people, nature, street, building or objects",
                "a candid outdoor or indoor camera photo",
                "real world photography without text overlays",
            },
            {
                "an educational infographic card, diagram, flowchart, illustrated poster or presentation slide",
                "a graphic design slide with icons, boxes, arrows and explanatory text on a clean background",
                "a visual summary card, comic illustration, schematic drawing or video title card",
            },
            {
                "a computer desktop screenshot showing an operating system window, taskbar, browser address bar or terminal",
                "a screenshot of a software user interface, web page, settings panel, code editor or chat application",
                "a mobile phone or desktop app UI screen capture with menus and buttons",
            },
            {
                "a scanned paper document, printed contract, official certificate, form, invoice or receipt",
                "a black and white scanned page of printed text, legal paper or table document",
            },
            {
                "a flat seamless 3d texture map, game sprite sheet or repeating surface pattern",
                "a video thumbnail contact sheet grid or tiny flat monochrome icon",
            },
        }};

        for (std::size_t i = 0; i < 5; ++i) {
            Embedding acc{};
            int encoded = 0;
            for (const char *prompt : kAnchorGroups[i]) {
                auto emb = encodeText(QString::fromLatin1(prompt));
                if (!emb.has_value()) continue;
                for (std::size_t d = 0; d < kEmbeddingDim; ++d) {
                    acc[d] += (*emb)[d];
                }
                ++encoded;
            }
            if (encoded == 0 || !l2Normalize(acc.data(), kEmbeddingDim, m_kindAnchors[i])) {
                return false;
            }
        }
        m_anchorsReady = true;
    }
    out = m_kindAnchors;
    return true;
}

namespace
{
PhotoKind pickKindFromAnchorScores(const std::array<float, 5> &scores) noexcept
{
    int bestIdx = 0;
    float bestScore = -1e9f;
    for (int i = 0; i < 5; ++i) {
        if (!std::isfinite(scores[i])) return PhotoKind::Photo;
        if (scores[i] > bestScore) {
            bestScore = scores[i];
            bestIdx = i;
        }
    }
    // Require a clear UI signal for Screenshot when no EXIF/filename/folder metadata marked it:
    // slides, covers, and infographic cards with framed text boxes otherwise leak into Screenshots.
    if (bestIdx == 2
        && (scores[2] < 0.115f || (scores[2] - scores[1]) < 0.035f || (scores[2] - scores[0]) < 0.020f)) {
        if (scores[1] >= scores[0] && scores[1] >= scores[3]) {
            bestIdx = 1;
        } else if (scores[0] >= scores[3]) {
            bestIdx = 0;
        } else {
            bestIdx = 3;
        }
    }
    // Require a clear margin over Infographic for Document so text-heavy infographic cards
    // do not flood scanned paper document search results.
    if (bestIdx == 3 && (scores[3] < 0.065f || (scores[3] - scores[1]) < 0.020f)) {
        bestIdx = (scores[1] >= scores[0]) ? 1 : 0;
    }
    // Avoid falsely hiding uncertain/low-contrast real photos as TextureNoise.
    if (bestIdx == 4) {
        const float bestOther = std::max({scores[0], scores[1], scores[2], scores[3]});
        if (bestScore < 0.04f || (bestScore - bestOther) < 0.008f) {
            bestIdx = static_cast<int>(std::max_element(scores.begin(), scores.begin() + 4) - scores.begin());
        }
    }
    return static_cast<PhotoKind>(bestIdx + 1);
}
} // namespace

PhotoKind SiglipEngine::classifyEmbedding(const Embedding &emb) noexcept
{
    std::array<Embedding, 5> anchors{};
    if (!copyKindAnchors(anchors)) return PhotoKind::Unknown;

    std::array<float, 5> scores{};
    for (int i = 0; i < 5; ++i) {
        float dot = 0.0f;
        for (std::size_t d = 0; d < kEmbeddingDim; ++d) {
            dot += emb[d] * anchors[i][d];
        }
        scores[i] = dot;
    }
    return pickKindFromAnchorScores(scores);
}

PhotoKind SiglipEngine::classifyQuantized(const QuantizedEmbedding &qemb) noexcept
{
    std::array<Embedding, 5> anchors{};
    if (!copyKindAnchors(anchors)) return PhotoKind::Unknown;

    std::array<float, 5> scores{};
    for (int i = 0; i < 5; ++i) {
        scores[i] = qemb.dotWithFloat(anchors[i]);
    }
    return pickKindFromAnchorScores(scores);
}

float SiglipEngine::visualConcreteness(const Embedding &queryEmb) noexcept
{
    Embedding vis{};
    Embedding abs{};
    {
        std::lock_guard<std::mutex> lock(m_anchorMutex);
        if (!m_concAnchorsReady) {
            auto buildAvg = [this](std::initializer_list<const char *> prompts, Embedding &dst) -> bool {
                Embedding acc{};
                int n = 0;
                for (const char *p : prompts) {
                    auto emb = encodeText(QString::fromLatin1(p));
                    if (!emb.has_value()) continue;
                    for (std::size_t d = 0; d < kEmbeddingDim; ++d) {
                        acc[d] += (*emb)[d];
                    }
                    ++n;
                }
                return n > 0 && l2Normalize(acc.data(), kEmbeddingDim, dst);
            };
            const bool okVis = buildAvg(
                {
                    "a photo of a physical object, person, worker, animal, nature landscape, building, vehicle, tool, indoor office or kitchen",
                    "a photo of a concrete visible real-world scene, fire, equipment, helmet, road, forest, river or street",
                },
                m_visAnchor);
            const bool okAbs = buildAvg(
                {
                    "a photo of abstract legal regulation, bureaucratic rule, compliance, obligation, methodology, decree or qualification",
                    "a photo of non-visual administrative concept, legal liability, concentration level, duration, frequency, authorization or probability",
                },
                m_absAnchor);
            if (!okVis || !okAbs) {
                return 1.0f; // Graceful neutral fallback when text model is unavailable
            }
            m_concAnchorsReady = true;
        }
        vis = m_visAnchor;
        abs = m_absAnchor;
    }

    float dVis = 0.0f;
    float dAbs = 0.0f;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        dVis += queryEmb[i] * vis[i];
        dAbs += queryEmb[i] * abs[i];
    }
    return dVis - dAbs;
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
