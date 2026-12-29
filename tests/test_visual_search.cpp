/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "bpe_tokenizer.h"
#include "exif_classifier.h"
#include "folder_advisor.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QProcess>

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

    // [7] Verify leading '▁' Russian BPE whole-word tokenization (regression for "храм" / "церковь")
    const auto idsHram = tok.encode(QStringLiteral("храм"));
    const auto idsChurch = tok.encode(QStringLiteral("церковь"));
    require(idsHram[0] == 200955 && idsHram[1] == 1, "Expected single whole-word token ▁храм (200955)");
    require(idsChurch[0] == 193372 && idsChurch[1] == 1, "Expected single whole-word token ▁церковь (193372)");

    // [8] Verify EXIF/metadata classifier (screenshot filename + corrupt file safety)
    const QString shotPath = tmp.filePath(QStringLiteral("Screenshot_20261229_220000.png"));
    saveDummy(shotPath, Qt::darkGray);
    require(classifyImageByMetadata(shotPath) == PhotoKind::Screenshot, "Screenshot filename detection failed");

    const QString corruptPath = tmp.filePath(QStringLiteral("corrupt_zero.jpg"));
    {
        QFile cf(corruptPath);
        require(cf.open(QIODevice::WriteOnly), "Failed creating corrupt file");
        cf.write("NOT A REAL JPEG GARBAGE DATA \xFF\xD8\x00\x01");
    }
    require(!classifyImageByMetadata(corruptPath).has_value(), "Corrupt file must not crash EXIF classifier");

    // [9] Verify near-duplicate collapsing + folder scoping (`Here`) + `similar` lookup
    const QString dirA = tmp.filePath(QStringLiteral("folder_a"));
    const QString dirB = tmp.filePath(QStringLiteral("folder_b"));
    QDir().mkpath(dirA);
    QDir().mkpath(dirB);
    const QString pA1 = dirA + QStringLiteral("/photo_a1.jpg");
    const QString pA2 = dirA + QStringLiteral("/photo_a2_dup.jpg");
    const QString pB1 = dirB + QStringLiteral("/photo_b1.jpg");
    require(store.upsertFloat(PhotoMeta{pA1, 100, 1000, 640, 480, PhotoKind::Photo, QStringLiteral("h1")}, *embUi, engine.modelName()), "upsert pA1");
    require(store.upsertFloat(PhotoMeta{pA2, 101, 1000, 640, 480, PhotoKind::Photo, QStringLiteral("h2")}, *embUi, engine.modelName()), "upsert pA2");
    require(store.upsertFloat(PhotoMeta{pB1, 102, 1000, 640, 480, PhotoKind::Photo, QStringLiteral("h3")}, *embGray, engine.modelName()), "upsert pB1");

    SearchOptions dupOpts;
    dupOpts.floorScore = 0.0f;
    dupOpts.collapseNearDuplicates = true;
    const auto dedupHits = store.search(*embUi, dupOpts);
    require(dedupHits.size() == 1, "Expected near-duplicate pA2 to collapse under pA1");

    SearchOptions folderOpts;
    folderOpts.floorScore = -1.0f;
    folderOpts.folderPrefix = dirB;
    const auto scopedHits = store.search(*embGray, folderOpts);
    require(scopedHits.size() == 1 && scopedHits[0].meta.path == pB1, "Folder scoping (`Here`) failed");

    const auto storedQ = store.lookupEmbeddingByPath(pA1);
    require(storedQ.has_value(), "lookupEmbeddingByPath failed");
    SearchOptions simOpts;
    simOpts.floorScore = 0.5f;
    simOpts.excludePath = pA1;
    simOpts.collapseNearDuplicates = false;
    const auto simHits = store.searchQuantized(*storedQ, simOpts);
    require(simHits.size() == 1 && simHits[0].meta.path == pA2, "Similar photo search failed");
    std::cout << "[7-9] Leading ▁ Russian BPE, EXIF/corrupt safety, near-dup collapse, folder scoping & similar passed\n";

    // [10] Verify isolated worker process end-to-end (valid image + corrupt file recovery)
    const QString workerBin = QCoreApplication::applicationDirPath() + QStringLiteral("/kde-visual-search-worker");
    if (QFileInfo::exists(workerBin)) {
        QProcess wp;
        wp.setProcessChannelMode(QProcess::SeparateChannels);
        wp.start(workerBin, QStringList{});
        require(wp.waitForStarted(5000), "Failed to start isolated worker");
        const QByteArray payload =
            QStringLiteral("{\"path\":\"%1\"}\n{\"path\":\"%2\"}\n{\"cmd\":\"quit\"}\n").arg(uiImgPath, corruptPath).toUtf8();
        wp.write(payload);
        wp.closeWriteChannel();
        require(wp.waitForFinished(30000), "Isolated worker did not finish cleanly");
        require(wp.exitCode() == 0, "Isolated worker exited non-zero");
        const QList<QByteArray> lines = wp.readAllStandardOutput().trimmed().split('\n');
        require(lines.size() == 2, "Expected 2 JSON lines from isolated worker");
        require(lines[0].contains("\"ok\":true"), "Worker failed on valid image");
        require(lines[1].contains("\"ok\":false"), "Worker should mark corrupt image as ok:false");
        std::cout << "[10] Isolated worker end-to-end (valid + corrupt file) passed\n";

        // [11] Verify video keyframe indexing & search via isolated worker (libavformat seek + SigLIP2)
        const QString testVid = tmp.filePath(QStringLiteral("sample_clip.mp4"));
        QProcess ff;
        ff.start(QStringLiteral("ffmpeg"),
                 {QStringLiteral("-y"), QStringLiteral("-v"), QStringLiteral("error"),
                  QStringLiteral("-f"), QStringLiteral("lavfi"),
                  QStringLiteral("-i"), QStringLiteral("testsrc=duration=6:size=320x240:rate=10"),
                  QStringLiteral("-c:v"), QStringLiteral("libx264"), QStringLiteral("-g"), QStringLiteral("10"),
                  QStringLiteral("-pix_fmt"), QStringLiteral("yuv420p"), testVid});
        if (ff.waitForFinished(15000) && ff.exitCode() == 0 && QFileInfo::exists(testVid)) {
            QProcess vwp;
            vwp.setProcessChannelMode(QProcess::SeparateChannels);
            vwp.start(workerBin, QStringList{});
            require(vwp.waitForStarted(5000), "Failed starting worker for video test");
            vwp.write(QStringLiteral("{\"path\":\"%1\",\"media\":\"video\"}\n{\"cmd\":\"quit\"}\n").arg(testVid).toUtf8());
            vwp.closeWriteChannel();
            require(vwp.waitForFinished(30000), "Worker did not finish video extraction");
            const QByteArray vLine = vwp.readAllStandardOutput().trimmed();
            require(vLine.contains("\"ok\":true") && vLine.contains("\"frames\":["),
                    "Worker failed video keyframe extraction: " + vLine.toStdString());

            // Also verify VectorStore video storage + type:video search + timestamp return
            PhotoMeta vm;
            vm.path = testVid;
            vm.mtime = 500;
            vm.size = QFileInfo(testVid).size();
            vm.durationSec = 6;
            vm.width = 320;
            vm.height = 240;
            vm.kind = PhotoKind::Video;
            const VideoKeyframe kf1{2, QuantizedEmbedding::quantize(*embUi)};
            const VideoKeyframe kf2{5, QuantizedEmbedding::quantize(*embGray)};
            const std::vector<SpeechSegment> speech = {
                {14, QStringLiteral("Перед растопкой котла должны быть прекращены ремонтные работы")},
                {42, QStringLiteral("Запускается система пожарного оповещения на пятом этаже")},
            };
            require(store.upsertVideo(vm, {kf1, kf2}, engine.modelName(), speech), "upsertVideo failed");
            require(store.videoCount() == 1 && store.videoFrameCount() == 2, "videoCount/videoFrameCount mismatch");

            SearchOptions vidOpts;
            vidOpts.kindFilter = PhotoKind::Video;
            vidOpts.floorScore = 0.5f;
            const auto vidHits = store.search(*embUi, vidOpts);
            require(vidHits.size() == 1 && vidHits[0].meta.path == testVid && vidHits[0].matchedTimestampSec == 2,
                    "Video keyframe search or best timestamp mismatch");

            // [12] Verify SQLite FTS5 speech-in-video search (exact timestamp + quote snippet + hybrid merge)
            const auto speechHits = store.searchVideoSpeech(QStringLiteral("растопк котл"), QString(), 10);
            require(speechHits.size() == 1 && speechHits[0].meta.path == testVid
                        && speechHits[0].matchedBySpeech && speechHits[0].matchedTimestampSec == 14
                        && speechHits[0].matchedSnippet.contains(QStringLiteral("котла")),
                    "FTS5 speech-in-video search mismatch");

            const auto hybridVidHits = runVisualSearch(engine, store, QStringLiteral("type:video пожарного оповещения"), 10, 0.08f, &err);
            require(!hybridVidHits.empty() && hybridVidHits[0].meta.path == testVid
                        && hybridVidHits[0].matchedBySpeech && hybridVidHits[0].matchedTimestampSec == 42,
                    "Hybrid runVisualSearch video speech merge failed");

            // [13] Verify video deduplication (by hash and by stem + close duration) across visual & hybrid search
            const QString dirV1 = tmp.filePath(QStringLiteral("vid_a"));
            const QString dirV2 = tmp.filePath(QStringLiteral("vid_b"));
            const QString dirV3 = tmp.filePath(QStringLiteral("vid_c"));
            QDir().mkpath(dirV1);
            QDir().mkpath(dirV2);
            QDir().mkpath(dirV3);

            PhotoMeta vmCopySameHash = vm;
            vmCopySameHash.path = dirV1 + QStringLiteral("/renamed_copy.mp4");
            vmCopySameHash.hash = QStringLiteral("deadbeef00112233");
            PhotoMeta vmOrigHash = vm;
            vmOrigHash.path = dirV2 + QStringLiteral("/clip_demo.mp4");
            vmOrigHash.hash = QStringLiteral("deadbeef00112233");
            vmOrigHash.durationSec = 133;
            PhotoMeta vmReencodedSameStem = vm;
            vmReencodedSameStem.path = dirV3 + QStringLiteral("/clip_demo.mp4");
            vmReencodedSameStem.hash = QStringLiteral("cafebabe44556677");
            vmReencodedSameStem.durationSec = 118; // Trimmed version (~11% shorter) of clip_demo.mp4

            PhotoMeta vmShort1 = vm;
            vmShort1.path = dirV1 + QStringLiteral("/v1.mp4");
            vmShort1.hash = QStringLiteral("aaaa1111");
            vmShort1.durationSec = 15;
            PhotoMeta vmShort2 = vm;
            vmShort2.path = dirV2 + QStringLiteral("/v1.mp4");
            vmShort2.hash = QStringLiteral("bbbb2222");
            vmShort2.durationSec = 180;

            require(store.upsertVideo(vmOrigHash, {kf1}, engine.modelName(), speech), "upsert vmOrigHash");
            require(store.upsertVideo(vmCopySameHash, {kf1}, engine.modelName(), {}), "upsert vmCopySameHash");
            require(store.upsertVideo(vmReencodedSameStem, {kf1}, engine.modelName(), {}), "upsert vmReencodedSameStem");
            require(store.upsertVideo(vmShort1, {kf1}, engine.modelName(), {}), "upsert vmShort1");
            require(store.upsertVideo(vmShort2, {kf1}, engine.modelName(), {}), "upsert vmShort2");

            SearchOptions dedupVidOpts;
            dedupVidOpts.kindFilter = PhotoKind::Video;
            dedupVidOpts.floorScore = 0.5f;
            dedupVidOpts.collapseNearDuplicates = true;
            const auto dedupVidHits = store.search(*embUi, dedupVidOpts);
            int clipDemoCount = 0;
            int hashDupCount = 0;
            int distinctShortCount = 0;
            for (const auto &h : dedupVidHits) {
                const QString base = QFileInfo(h.meta.path).completeBaseName();
                if (base == QLatin1String("clip_demo")) ++clipDemoCount;
                if (h.meta.hash == QLatin1String("deadbeef00112233")) ++hashDupCount;
                if (base == QLatin1String("v1")) ++distinctShortCount;
            }
            require(clipDemoCount <= 1, "Expected re-encoded/trimmed same-stem video duplicate to collapse");
            require(hashDupCount <= 1, "Expected same-hash renamed video duplicate to collapse");
            require(distinctShortCount == 2, "Expected unrelated short-named videos with very different durations to remain distinct");

            const auto hybridDedup = runVisualSearch(engine, store, QStringLiteral("type:video пожарного оповещения"), 10, 0.08f, &err);
            int hybridClipDemo = 0;
            for (const auto &h : hybridDedup) {
                if (QFileInfo(h.meta.path).completeBaseName() == QLatin1String("clip_demo")) ++hybridClipDemo;
            }
            require(hybridClipDemo <= 1, "Expected hybrid speech+visual video merge to collapse duplicate stems");
            std::cout << "[11-13] Video keyframes, TinyASR FTS5 speech search & hash/stem video dedup passed\n";
        }
    }

    // [14] Verify multilingual screenshot detection, Russian type: filters, and non-visual gibberish filtering
    for (const QString &name : {
             QStringLiteral("Снимок экрана 2026-12-29_00-05.png"),
             QStringLiteral("Bildschirmfoto 2026-12-27_14-10.png"),
             QStringLiteral("Capture d'écran 2026-12-26_11-00.png"),
             QStringLiteral("Zrzut ekranu 2026-12-25.png"),
         }) {
        const QString p = tmp.filePath(name);
        saveDummy(p, Qt::gray);
        require(classifyImageByMetadata(p) == PhotoKind::Screenshot,
                "International screenshot name detection failed for " + name.toStdString());
    }
    {
        const ParsedVisualQuery pqRu = parseVisualQuery(QStringLiteral("тип:фото храм"));
        require(pqRu.kindFilter == PhotoKind::Photo && pqRu.positiveText == QStringLiteral("храм"),
                "Russian тип:фото filter parsing failed");
        const ParsedVisualQuery pqVid = parseVisualQuery(QStringLiteral("тип:видео сварка"));
        require(pqVid.kindFilter == PhotoKind::Video && pqVid.positiveText == QStringLiteral("сварка"),
                "Russian тип:видео filter parsing failed");
    }
    {
        const auto gib1 = runVisualSearch(engine, store, QStringLiteral("type:photo абракадабра987654321"), 10, 0.082f, &err);
        const auto gib2 = runVisualSearch(engine, store, QStringLiteral("type:photo qwertyuiop123456"), 10, 0.082f, &err);
        const auto gib3 = runVisualSearch(engine, store, QStringLiteral("type:photo qwertyuiopasdfgh"), 10, 0.082f, &err);
        const auto gib4 = runVisualSearch(engine, store, QStringLiteral("???"), 10, 0.082f, &err);
        require(gib1.empty() && gib2.empty() && gib3.empty() && gib4.empty(),
                "Non-visual gibberish queries must return 0 visual hits");
    }
    std::cout << "[14] International screenshot names, Russian type: filters & gibberish visual gate passed\n";

    engine.releaseAllSessions();
    std::cout << "ALL KDE VISUAL SEARCH V5 TESTS PASSED!\n";
    return 0;
}
