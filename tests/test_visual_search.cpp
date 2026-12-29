/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "bpe_tokenizer.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QImageReader>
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

    // Reload from binary cache and assert byte-identical output
    SiglipBpeTokenizer tokCached;
    require(tokCached.load(tokJson, cacheBin, &err), "Cached tokenizer load failed: " + err);
    require(tokCached.encode(QStringLiteral("храмы церковь")) == idsRu, "Binary cache mismatch");
    std::cout << "[1] Gemma BPE tokenizer (RU/EN/DE/JA + binary cache) passed\n";

    // 2. Test SigLIP2 vision + text on OpenVINO:GPU(f32) and cross-vendor ONNX Runtime:CPU
    VectorStore store;
    const auto dbPath = std::filesystem::path(tmp.path().toStdString()) / "test.db";
    require(store.open(dbPath, &err), "VectorStore open failed: " + err);

    SiglipEngine engine;
    QStringList sampleFiles;
    const QDir dlDir(QDir::homePath() + QStringLiteral("/Downloads"));
    for (const QFileInfo &fi : dlDir.entryInfoList({QStringLiteral("IMG_*.jpg")}, QDir::Files, QDir::Name)) {
        sampleFiles.push_back(fi.absoluteFilePath());
        if (sampleFiles.size() >= 6) break;
    }
    const QDir scDir(QDir::homePath() + QStringLiteral("/Pictures/Screenshots"));
    for (const QFileInfo &fi : scDir.entryInfoList({QStringLiteral("*.png")}, QDir::Files, QDir::Name)) {
        sampleFiles.push_back(fi.absoluteFilePath());
        if (sampleFiles.size() >= 8) break;
    }
    require(sampleFiles.size() >= 2, "Need at least 2 local images to run visual search test");

    for (const QString &p : sampleFiles) {
        QImageReader r(p);
        r.setAutoTransform(true);
        const QImage img = r.read();
        require(!img.isNull(), "Failed to read sample image: " + p.toStdString());
        const auto emb = engine.encodeImage(img, &err);
        require(emb.has_value(), "encodeImage failed: " + err);
        const QFileInfo fi(p);
        require(store.upsert(PhotoMeta{p, fi.lastModified().toSecsSinceEpoch(), fi.size(), img.width(), img.height()},
                             *emb, engine.modelName()),
                "upsert failed");
    }
    std::cout << "[2] Encoded " << store.count() << " images on " << engine.visionDevice() << "\n";

    // Query in Russian & English for desktop screenshot vs outdoor photos
    const auto qUi = engine.encodeText(QStringLiteral("окно интерфейс скриншот"), &err);
    require(qUi.has_value(), "encodeText failed: " + err);
    const auto hitsUi = store.search(*qUi, 3, -1.0f);
    require(!hitsUi.empty(), "No search hits returned");
    std::cout << "[3] Query 'окно интерфейс скриншот' top hit: " << hitsUi[0].meta.path.toStdString()
              << " (score=" << hitsUi[0].score << ") on " << engine.textDevice() << "\n";
    if (scDir.exists() && !scDir.entryList({QStringLiteral("*.png")}, QDir::Files).isEmpty()) {
        require(hitsUi[0].meta.path.endsWith(QLatin1String(".png")),
                "Expected screenshot PNG as top hit for UI screenshot query");
    }

    // 3. Cross-vendor ONNX Runtime:CPU parity check
    SiglipConfig ortCfg;
    ortCfg.backendPreference = "onnxruntime";
    ortCfg.devicePreference = KdeInference::DeviceKind::Cpu;
    engine.setConfig(ortCfg);
    const auto qUiOrt = engine.encodeText(QStringLiteral("окно интерфейс скриншот"), &err);
    require(qUiOrt.has_value(), "ONNX Runtime encodeText failed: " + err);
    double dot = 0.0;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) dot += static_cast<double>((*qUi)[i]) * (*qUiOrt)[i];
    std::cout << "[4] Cross-vendor OpenVINO vs ONNX Runtime cosine parity: " << dot << " (" << engine.textDevice() << ")\n";
    require(dot > 0.99, "OpenVINO vs ONNX Runtime text embedding parity too low");

    engine.releaseAllSessions();
    std::cout << "ALL KDE VISUAL SEARCH TESTS PASSED!\n";
    return 0;
}
