/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "bpe_tokenizer.h"
#include "folder_advisor.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QImageReader>
#include <QPainter>
#include <QTemporaryDir>

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace KdeVisualSearch;

namespace
{
void require(bool cond, const std::string &msg)
{
    if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}
} // namespace

int main(int argc, char **argv)
{
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QGuiApplication app(argc, argv);

    QTemporaryDir tmp;
    require(tmp.isValid(), "QTemporaryDir failed");

    // 1. Test Gemma BPE tokenizer (multilingual + binary cache reload)
    SiglipBpeTokenizer tok;
    const auto tokJson = KdeInference::Engine::sharedModelsRoot() / "vision" / "siglip2-base" / "tokenizer.json";
    const auto cacheBin = std::filesystem::path(tmp.path().toStdString()) / "tok_cache.bin";
    std::string err;
    require(tok.load(tokJson, cacheBin, &err), "Tokenizer load failed: " + err);
    require(tok.vocabSize() == 256000, "Unexpected vocab size");
    const auto idsRu = tok.encode(QStringLiteral("храмы церковь"));
    const auto idsEn = tok.encode(QStringLiteral("church temple"));
    const auto idsDe = tok.encode(QStringLiteral("München Kirche"));
    const auto idsJa = tok.encode(QStringLiteral("東京 神社"));
    require(idsRu.size() == 64 && idsEn.size() == 64 && idsDe.size() == 64 && idsJa.size() == 64, "Wrong token length");
    require(idsRu[0] != 0 && idsEn[0] != 0 && idsDe[0] != 0 && idsJa[0] != 0, "Empty encoding");

    SiglipBpeTokenizer tokCached;
    require(tokCached.load(tokJson, cacheBin, &err), "Cached tokenizer load failed: " + err);
    require(tokCached.encode(QStringLiteral("храмы церковь")) == idsRu, "Binary cache mismatch");
    std::cout << "[1] Gemma BPE tokenizer (RU/EN/DE/JA + binary cache) passed\n";

    // 2. Test Smart Folder Advisor (CACHEDIR.TAG, 3D textures, raw/webp dedup, QA contact sheets, fast hash)
    const QString advRoot = tmp.filePath(QStringLiteral("adv"));
    QDir().mkpath(advRoot + QStringLiteral("/photos"));
    QDir().mkpath(advRoot + QStringLiteral("/course/raw"));
    QDir().mkpath(advRoot + QStringLiteral("/course/webp"));
    QDir().mkpath(advRoot + QStringLiteral("/wave3_tex"));
    QDir().mkpath(advRoot + QStringLiteral("/cached_dir"));
    {
        QFile f(advRoot + QStringLiteral("/cached_dir/CACHEDIR.TAG"));
        require(f.open(QIODevice::WriteOnly), "CACHEDIR.TAG write failed");
        f.write("Signature: 8a477f597d28d172789f06886806bc55\n");
    }
    auto saveDummy = [](const QString &p, QColor c) {
        QImage im(256, 256, QImage::Format_RGB888);
        im.fill(c);
        require(im.save(p), "Failed saving test image: " + p.toStdString());
    };
    saveDummy(advRoot + QStringLiteral("/photos/real_photo.png"), Qt::blue);
    saveDummy(advRoot + QStringLiteral("/photos/qa_sheet_01.png"), Qt::red);
    saveDummy(advRoot + QStringLiteral("/course/raw/card1.png"), Qt::green);
    saveDummy(advRoot + QStringLiteral("/course/raw/unique_raw_only.png"), Qt::cyan);
    saveDummy(advRoot + QStringLiteral("/course/webp/card1.webp"), Qt::green);
    saveDummy(advRoot + QStringLiteral("/wave3_tex/albedo.png"), Qt::yellow);
    saveDummy(advRoot + QStringLiteral("/cached_dir/ignored.png"), Qt::gray);

    ScanSettings advSettings;
    advSettings.includeFolders = {advRoot};
    const AdvisorReport advRep = scanAndAdvise(advSettings);
    require(advRep.candidateImages.size() == 3,
            "Expected exactly 3 candidate images (real_photo.png + webp/card1.webp + raw/unique_raw_only.png), got "
                + std::to_string(advRep.candidateImages.size()));
    require(advRep.skippedQaFiles == 1, "Expected 1 skipped QA contact sheet");
    require(advRep.skippedRawDuplicates == 1, "Expected 1 deduplicated raw/card1.png alongside webp/card1.webp");
    require(advRep.skippedDirs.size() >= 2, "Expected >=2 skipped dirs (wave3_tex, cached_dir)");
    std::cout << "[2] Smart Folder Advisor (CACHEDIR.TAG, *_tex, per-file raw/webp dedup, qa_sheet) passed\n";

    // 3. Test quantized int8 accuracy + VectorStore pre-hash dedup + kind filtering
    Embedding a{}, b{};
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        a[i] = std::sin(static_cast<float>(i) * 0.13f);
        b[i] = std::cos(static_cast<float>(i) * 0.07f);
    }
    auto normVec = [](Embedding &v) {
        double s = 0.0;
        for (float x : v) s += x * x;
        const float inv = static_cast<float>(1.0 / std::sqrt(s));
        for (float &x : v) x *= inv;
    };
    normVec(a);
    normVec(b);
    float exactDot = 0.0f;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) exactDot += a[i] * b[i];
    const float quantDot = QuantizedEmbedding::quantize(a).dotWith(QuantizedEmbedding::quantize(b));
    require(std::fabs(exactDot - quantDot) < 0.005f, "int8 quantization error exceeded 0.005");
    std::cout << "[3] int8 quantization parity passed (diff=" << std::fabs(exactDot - quantDot) << ")\n";

    // 4. Test SigLIP2 vision + text + kind classification + LRU cache + cross-vendor ORT parity
    VectorStore store;
    const auto dbPath = std::filesystem::path(tmp.path().toStdString()) / "test.db";
    require(store.open(dbPath, &err), "VectorStore open failed: " + err);

    SiglipEngine engine;
    const QString uiImgPath = tmp.filePath(QStringLiteral("ui_window.png"));
    {
        QImage ui(640, 400, QImage::Format_RGB888);
        ui.fill(QColor(240, 240, 245));
        QPainter p(&ui);
        p.fillRect(0, 0, 640, 36, QColor(45, 50, 60));
        p.setPen(Qt::white);
        p.drawText(16, 24, QStringLiteral("Settings - KDE Plasma"));
        p.fillRect(20, 60, 160, 320, QColor(225, 228, 234));
        p.setPen(Qt::black);
        p.drawText(210, 100, QStringLiteral("General Settings"));
        p.drawRect(210, 120, 380, 40);
        p.end();
        require(ui.save(uiImgPath), "Failed saving synthetic UI image");
    }

    QImage uiImg(uiImgPath);
    const auto embUi = engine.encodeImage(uiImg, &err);
    require(embUi.has_value(), "encodeImage failed: " + err);
    const PhotoKind kindUi = engine.classifyEmbedding(*embUi);
    const QFileInfo uiFi(uiImgPath);
    const QString uiHash = computeFastFileHash(uiImgPath, uiFi.size());
    require(!uiHash.isEmpty(), "Fast hash failed");
    require(store.upsertFloat(PhotoMeta{uiImgPath, uiFi.lastModified().toSecsSinceEpoch(), uiFi.size(),
                                        uiImg.width(), uiImg.height(), kindUi, uiHash},
                              *embUi, engine.modelName()),
            "upsertFloat failed");
    require(store.lookupByHash(uiHash, uiFi.size()).has_value(), "lookupByHash failed");
    std::cout << "[4] Encoded & classified UI image as '" << photoKindName(kindUi)
              << "' on " << engine.visionDevice() << "\n";

    // Text encode + LRU cache hit + cross-vendor ORT parity
    const auto qUi = engine.encodeText(QStringLiteral("computer software window screenshot"), &err);
    require(qUi.has_value(), "encodeText failed: " + err);
    const auto qUiCached = engine.encodeText(QStringLiteral("  Computer Software Window Screenshot "), &err);
    require(qUiCached.has_value() && *qUiCached == *qUi, "LRU text cache mismatch");

    SiglipConfig ortCfg;
    ortCfg.backendPreference = "onnxruntime";
    ortCfg.devicePreference = KdeInference::DeviceKind::Cpu;
    engine.setConfig(ortCfg);
    const auto qUiOrt = engine.encodeText(QStringLiteral("computer software window screenshot"), &err);
    require(qUiOrt.has_value(), "ONNX Runtime encodeText failed: " + err);
    double dot = 0.0;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) dot += static_cast<double>((*qUi)[i]) * (*qUiOrt)[i];
    std::cout << "[5] Cross-vendor OpenVINO vs ONNX Runtime cosine parity: " << dot << " (" << engine.textDevice() << ")\n";
    require(dot > 0.99, "OpenVINO vs ONNX Runtime text embedding parity too low");

    // Test Grayscale8 image encoding (verifies non-RGB color profile safety),
    // VectorStore markSkipped cache consistency, and runVisualSearch type:*/-minus queries.
    QImage grayImg(256, 256, QImage::Format_Grayscale8);
    grayImg.fill(128);
    const auto embGray = engine.encodeImage(grayImg, &err);
    require(embGray.has_value(), "Grayscale8 encodeImage failed: " + err);

    const auto typeHits = runVisualSearch(engine, store, QStringLiteral("type:all"), 10, 0.045f, &err);
    require(typeHits.size() == 1, "Expected 1 hit for pure type:all query");

    const auto minusHits = runVisualSearch(engine, store, QStringLiteral("computer window -dog"), 10, 0.01f, &err);
    require(!minusHits.empty(), "Expected hit for query with minus term");

    require(store.markSkipped(uiImgPath, uiFi.lastModified().toSecsSinceEpoch(), uiFi.size(), engine.modelName()),
            "markSkipped failed");
    require(store.count() == 0, "markSkipped must immediately remove item from in-memory cache");
    require(!store.lookupByHash(uiHash, uiFi.size()).has_value(), "markSkipped must clear hash cache");
    std::cout << "[6] Grayscale8 safety, type:all/-minus shared search, and markSkipped cache sync passed\n";

    engine.releaseAllSessions();
    std::cout << "ALL KDE VISUAL SEARCH V2 TESTS PASSED!\n";
    return 0;
}
