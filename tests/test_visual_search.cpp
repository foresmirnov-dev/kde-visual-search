/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "bpe_tokenizer.h"
#include "exif_classifier.h"
#include "folder_advisor.h"
#include "fuzzy_match.h"
#include "krunner_adaptor.h"
#include "model_catalog.h"
#include "siglip_engine.h"
#include "text_embedder.h"
#include "vector_store.h"
#include "video_rotation.h"

#include <KLocalizedString>

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QPainter>
#include <QProcess>
#include <QTemporaryDir>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace KdeVisualSearch;

namespace
{
void require(bool cond, const std::string &msg)
{
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void saveDummyImage(const QString &path, QColor color, int w = 256, int h = 256)
{
    QImage im(w, h, QImage::Format_RGB888);
    im.fill(color);
    require(im.save(path), "Failed saving test image: " + path.toStdString());
}

Embedding makeUnitVector(float freqA, float freqB, float phase = 0.0f)
{
    Embedding v{};
    double sumSq = 0.0;
    for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
        const float x = std::sin(static_cast<float>(i) * freqA + phase)
            + 0.5f * std::cos(static_cast<float>(i) * freqB);
        v[i] = x;
        sumSq += static_cast<double>(x) * static_cast<double>(x);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sumSq));
    for (float &x : v) {
        x *= inv;
    }
    return v;
}

bool fileExists(const std::filesystem::path &p)
{
    std::error_code ec;
    return !p.empty() && std::filesystem::exists(p, ec) && !ec;
}
} // namespace

int main(int argc, char **argv)
{
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QGuiApplication app(argc, argv);
    KLocalizedString::setApplicationDomain(QByteArrayLiteral("kde-visual-search"));

    QTemporaryDir tmp;
    require(tmp.isValid(), "QTemporaryDir failed");

    std::string err;

    // =========================================================================
    // PART A: Model-free unit tests (ALWAYS run & pass on clean CI machines)
    // =========================================================================

    // [1] Smart Folder Advisor on a synthetic "dirty" home folder:
    //     CACHEDIR.TAG, .nomedia, node_modules, .venv, linked .git worktree,
    //     *_tex, CMakeCache.txt, qa_sheet*, raw/webp dedup + real photos.
    {
        const QString dirtyHome = tmp.filePath(QStringLiteral("dirty_home"));
        QDir().mkpath(dirtyHome + QStringLiteral("/Pictures/Trip"));
        QDir().mkpath(dirtyHome + QStringLiteral("/course/raw"));
        QDir().mkpath(dirtyHome + QStringLiteral("/course/webp"));
        QDir().mkpath(dirtyHome + QStringLiteral("/cached_dir"));
        QDir().mkpath(dirtyHome + QStringLiteral("/nomedia_dir"));
        QDir().mkpath(dirtyHome + QStringLiteral("/project/node_modules/pkg"));
        QDir().mkpath(dirtyHome + QStringLiteral("/project/.venv/lib"));
        QDir().mkpath(dirtyHome + QStringLiteral("/wt_feature/assets"));
        QDir().mkpath(dirtyHome + QStringLiteral("/wave3_tex"));
        QDir().mkpath(dirtyHome + QStringLiteral("/cmake_build/output"));

        auto writeMarker = [](const QString &path, const QByteArray &data) {
            QFile f(path);
            require(f.open(QIODevice::WriteOnly), "Marker write failed: " + path.toStdString());
            f.write(data);
        };
        writeMarker(dirtyHome + QStringLiteral("/cached_dir/CACHEDIR.TAG"),
                    "Signature: 8a477f597d28d172789f06886806bc55\n");
        writeMarker(dirtyHome + QStringLiteral("/nomedia_dir/.nomedia"), "");
        writeMarker(dirtyHome + QStringLiteral("/wt_feature/.git"),
                    "gitdir: /tmp/main-repo/.git/worktrees/wt_feature\n");
        writeMarker(dirtyHome + QStringLiteral("/cmake_build/CMakeCache.txt"),
                    "CMAKE_BUILD_TYPE:STRING=Release\n");

        // Real user images that MUST be discovered
        saveDummyImage(dirtyHome + QStringLiteral("/Pictures/Trip/real_photo.png"), Qt::blue);
        saveDummyImage(dirtyHome + QStringLiteral("/Pictures/Trip/vacation_01.jpg"), Qt::darkGreen);
        saveDummyImage(dirtyHome + QStringLiteral("/course/webp/card1.webp"), Qt::green);
        saveDummyImage(dirtyHome + QStringLiteral("/course/raw/unique_raw_only.png"), Qt::cyan);

        // Files that MUST be skipped or deduplicated
        saveDummyImage(dirtyHome + QStringLiteral("/Pictures/Trip/qa_sheet_01.png"), Qt::red);
        saveDummyImage(dirtyHome + QStringLiteral("/course/raw/card1.png"), Qt::green);
        saveDummyImage(dirtyHome + QStringLiteral("/cached_dir/ignored_cache.png"), Qt::gray);
        saveDummyImage(dirtyHome + QStringLiteral("/nomedia_dir/ignored_nomedia.png"), Qt::gray);
        saveDummyImage(dirtyHome + QStringLiteral("/project/node_modules/pkg/logo.png"), Qt::gray);
        saveDummyImage(dirtyHome + QStringLiteral("/project/.venv/lib/site_icon.png"), Qt::gray);
        saveDummyImage(dirtyHome + QStringLiteral("/wt_feature/assets/dup_worktree.png"), Qt::gray);
        saveDummyImage(dirtyHome + QStringLiteral("/wave3_tex/albedo.png"), Qt::yellow);
        saveDummyImage(dirtyHome + QStringLiteral("/cmake_build/output/rendered.png"), Qt::magenta);

        ScanSettings advSettings;
        advSettings.includeFolders = {dirtyHome};
        const AdvisorReport advRep = scanAndAdvise(advSettings);
        require(advRep.candidateImages.size() == 4,
                "Expected exactly 4 candidate images (real_photo.png, vacation_01.jpg, webp/card1.webp, raw/unique_raw_only.png), got "
                    + std::to_string(advRep.candidateImages.size()));
        require(advRep.skippedQaFiles == 1, "Expected 1 skipped QA contact sheet");
        require(advRep.skippedRawDuplicates == 1, "Expected 1 deduplicated raw/card1.png alongside webp/card1.webp");
        require(advRep.skippedDirs.size() >= 6,
                "Expected >=6 skipped dirs (cached_dir, nomedia_dir, node_modules, wt_feature, wave3_tex, cmake_build), got "
                    + std::to_string(advRep.skippedDirs.size()));
        require(advRep.recommendedBalooExcludes.size() >= 4,
                "Expected >=4 recommended Baloo excludes (CACHEDIR.TAG, .nomedia, *_tex, CMakeCache.txt)");
        std::cout << "[1] Smart Folder Advisor (dirty home: CACHEDIR.TAG, .nomedia, node_modules, .venv, .git worktree, *_tex, CMakeCache.txt) passed\n";
    }

    // [2] int8 quantization parity & deterministic fast file hash
    const Embedding vecA = makeUnitVector(0.13f, 0.05f, 0.1f);
    const Embedding vecB = makeUnitVector(0.07f, 0.19f, 1.4f);
    {
        float exactDot = 0.0f;
        for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
            exactDot += vecA[i] * vecB[i];
        }
        const float quantDot = QuantizedEmbedding::quantize(vecA).dotWith(QuantizedEmbedding::quantize(vecB));
        require(std::fabs(exactDot - quantDot) < 0.005f, "int8 quantization error exceeded 0.005");

        const QString hashFile = tmp.filePath(QStringLiteral("hash_probe.png"));
        saveDummyImage(hashFile, Qt::darkCyan);
        const QFileInfo hfi(hashFile);
        const QString h1 = computeFastFileHash(hashFile, hfi.size());
        const QString h2 = computeFastFileHash(hashFile, hfi.size());
        require(!h1.isEmpty() && h1 == h2, "Fast head+tail SHA-256 hash failed or non-deterministic");
        std::cout << "[2] int8 quantization parity (diff=" << std::fabs(exactDot - quantDot)
                  << ") & fast file hash passed\n";
    }

    // Open an offline VectorStore for model-free unit tests [3]-[7]
    VectorStore unitStore;
    const auto unitDbPath = std::filesystem::path(tmp.path().toStdString()) / "unit.db";
    require(unitStore.open(unitDbPath, &err), "Unit VectorStore open failed: " + err);
    SiglipEngine engine;

    // [3] Query parsing (EN/RU type: filters, minus terms) & model-free gibberish visual gate
    {
        const ParsedVisualQuery pqRu = parseVisualQuery(QStringLiteral("тип:фото храм -текст"));
        require(pqRu.kindFilter == PhotoKind::Photo
                    && pqRu.positiveText == QStringLiteral("храм")
                    && pqRu.negativeText == QStringLiteral("текст"),
                "Russian тип:фото + minus filter parsing failed");

        const ParsedVisualQuery pqVid = parseVisualQuery(QStringLiteral("тип:видео сварка"));
        require(pqVid.kindFilter == PhotoKind::Video && pqVid.positiveText == QStringLiteral("сварка"),
                "Russian тип:видео filter parsing failed");

        const ParsedVisualQuery pqAud = parseVisualQuery(QStringLiteral("type:audio диктофон"));
        require(pqAud.kindFilter == PhotoKind::Audio && pqAud.positiveText == QStringLiteral("диктофон"),
                "type:audio filter parsing failed");

        const ParsedVisualQuery pqAll = parseVisualQuery(QStringLiteral("type:all"));
        require(pqAll.includeNoise && pqAll.positiveText.isEmpty(), "type:all parsing failed");

        const QString synthPath = tmp.filePath(QStringLiteral("unit_photo.png"));
        require(unitStore.upsertFloat(
                    PhotoMeta{synthPath, 100, 2048, 640, 480, PhotoKind::Photo, QStringLiteral("unit_h0")},
                    vecA, "unit-synthetic"),
                "upsert unit_photo failed");

        // Pure type:all (empty positive text) returns indexed items without loading any ML model.
        const auto allHits = runVisualSearch(engine, unitStore, QStringLiteral("type:all"), 10, 0.045f, &err);
        require(allHits.size() == 1 && allHits[0].meta.path == synthPath,
                "Expected 1 hit for model-free type:all query");

        // Non-visual gibberish queries are rejected BEFORE calling SigLIP2 (works with 0 models installed!).
        const auto gib1 = runVisualSearch(engine, unitStore, QStringLiteral("type:photo абракадабра987654321"), 10, 0.082f, &err);
        const auto gib2 = runVisualSearch(engine, unitStore, QStringLiteral("type:photo qwertyuiop123456"), 10, 0.082f, &err);
        const auto gib3 = runVisualSearch(engine, unitStore, QStringLiteral("type:photo qwertyuiopasdfgh"), 10, 0.082f, &err);
        const auto gib4 = runVisualSearch(engine, unitStore, QStringLiteral("???"), 10, 0.082f, &err);
        require(gib1.empty() && gib2.empty() && gib3.empty() && gib4.empty(),
                "Non-visual gibberish queries must return 0 visual hits");
        std::cout << "[3] Query parsing (EN/RU type: & -minus) & model-free gibberish gate passed\n";
    }

    // [4] EXIF/metadata classifier (localized screenshot filenames + corrupt file safety)
    const QString corruptPath = tmp.filePath(QStringLiteral("corrupt_zero.jpg"));
    {
        for (const QString &name : {
                 QStringLiteral("Screenshot_20261229_220000.png"),
                 QStringLiteral("Снимок экрана 2026-12-29_00-05.png"),
                 QStringLiteral("Bildschirmfoto 2026-12-27_14-10.png"),
                 QStringLiteral("Capture d'écran 2026-12-26_11-00.png"),
                 QStringLiteral("Zrzut ekranu 2026-12-25.png"),
             }) {
            const QString p = tmp.filePath(name);
            saveDummyImage(p, Qt::darkGray);
            require(classifyImageByMetadata(p) == PhotoKind::Screenshot,
                    "Localized screenshot name detection failed for " + name.toStdString());
        }

        QFile cf(corruptPath);
        require(cf.open(QIODevice::WriteOnly), "Failed creating corrupt file");
        cf.write("NOT A REAL JPEG GARBAGE DATA \xFF\xD8\x00\x01");
        cf.close();
        require(!classifyImageByMetadata(corruptPath).has_value(), "Corrupt file must not crash EXIF classifier");
        std::cout << "[4] EXIF/metadata classifier (localized screenshots & corrupt JPEG safety) passed\n";
    }

    // [5] VectorStore core: near-duplicate collapse, folder scoping (`Here`), `similar`, `lookupByHash`, `markSkipped`
    {
        VectorStore coreStore;
        const auto coreDbPath = std::filesystem::path(tmp.path().toStdString()) / "core.db";
        require(coreStore.open(coreDbPath, &err), "Core VectorStore open failed: " + err);

        const QString dirA = tmp.filePath(QStringLiteral("folder_a"));
        const QString dirB = tmp.filePath(QStringLiteral("folder_b"));
        QDir().mkpath(dirA);
        QDir().mkpath(dirB);
        const QString pA1 = dirA + QStringLiteral("/photo_a1.jpg");
        const QString pA2 = dirA + QStringLiteral("/photo_a2_dup.jpg");
        const QString pB1 = dirB + QStringLiteral("/photo_b1.jpg");

        require(coreStore.upsertFloat(PhotoMeta{pA1, 100, 1000, 640, 480, PhotoKind::Photo, QStringLiteral("h1")}, vecA, "unit"), "upsert pA1");
        require(coreStore.upsertFloat(PhotoMeta{pA2, 101, 1000, 640, 480, PhotoKind::Photo, QStringLiteral("h2")}, vecA, "unit"), "upsert pA2");
        require(coreStore.upsertFloat(PhotoMeta{pB1, 102, 1000, 640, 480, PhotoKind::Photo, QStringLiteral("h3")}, vecB, "unit"), "upsert pB1");
        require(coreStore.lookupByHash(QStringLiteral("h1"), 1000).has_value(), "lookupByHash failed");

        SearchOptions dupOpts;
        dupOpts.floorScore = 0.0f;
        dupOpts.collapseNearDuplicates = true;
        const auto dedupHits = coreStore.search(vecA, dupOpts);
        require(dedupHits.size() == 1, "Expected near-duplicate pA2 to collapse under pA1");

        SearchOptions folderOpts;
        folderOpts.floorScore = -1.0f;
        folderOpts.folderPrefix = dirB;
        const auto scopedHits = coreStore.search(vecB, folderOpts);
        require(scopedHits.size() == 1 && scopedHits[0].meta.path == pB1, "Folder scoping (`Here`) failed");

        const auto storedQ = coreStore.lookupEmbeddingByPath(pA1);
        require(storedQ.has_value(), "lookupEmbeddingByPath failed");
        SearchOptions simOpts;
        simOpts.floorScore = 0.5f;
        simOpts.excludePath = pA1;
        simOpts.collapseNearDuplicates = false;
        const auto simHits = coreStore.searchQuantized(*storedQ, simOpts);
        require(simHits.size() == 1 && simHits[0].meta.path == pA2, "Similar photo search failed");

        require(coreStore.markSkipped(pA1, 100, 1000, "unit"), "markSkipped failed");
        require(coreStore.count() == 2, "markSkipped must immediately remove item from in-memory cache");
        require(!coreStore.lookupByHash(QStringLiteral("h1"), 1000).has_value(), "markSkipped must clear hash cache");
        std::cout << "[5] VectorStore core (near-dup collapse, folder scoping, similar, hash & markSkipped sync) passed\n";
    }

    // [6] SQLite FTS5 speech search (video & audio transcripts + exact timestamp & snippet, model-free)
    const QString synthVidPath = tmp.filePath(QStringLiteral("unit_clip.mp4"));
    const QString synthAudPath = tmp.filePath(QStringLiteral("voice_note.ogg"));
    const VideoKeyframe kfA{2, QuantizedEmbedding::quantize(vecA)};
    const VideoKeyframe kfB{5, QuantizedEmbedding::quantize(vecB)};
    const std::vector<SpeechSegment> sampleSpeech = {
        {14, QStringLiteral("Перед растопкой котла должны быть прекращены ремонтные работы")},
        {42, QStringLiteral("Запускается система пожарного оповещения на пятом этаже")},
    };
    {
        PhotoMeta vm;
        vm.path = synthVidPath;
        vm.mtime = 500;
        vm.size = 123456;
        vm.durationSec = 60;
        vm.width = 320;
        vm.height = 240;
        vm.kind = PhotoKind::Video;
        require(unitStore.upsertVideo(vm, {kfA, kfB}, "unit", sampleSpeech), "upsertVideo failed");
        require(unitStore.videoCount() == 1 && unitStore.videoFrameCount() == 2, "videoCount/videoFrameCount mismatch");

        SearchOptions vidOpts;
        vidOpts.kindFilter = PhotoKind::Video;
        vidOpts.floorScore = 0.5f;
        const auto vidHits = unitStore.search(vecA, vidOpts);
        require(vidHits.size() == 1 && vidHits[0].meta.path == synthVidPath && vidHits[0].matchedTimestampSec == 2,
                "Video keyframe search or best timestamp mismatch");

        const auto speechHits = unitStore.searchVideoSpeech(QStringLiteral("растопк котл"), QString(), 10);
        require(speechHits.size() == 1 && speechHits[0].meta.path == synthVidPath
                    && speechHits[0].matchedBySpeech && speechHits[0].matchedTimestampSec == 14
                    && speechHits[0].matchedSnippet.contains(QStringLiteral("котла")),
                "FTS5 speech-in-video search mismatch");

        // Audio voice-note FTS5 search via runVisualSearch (`type:audio` requires 0 SigLIP2 calls!)
        PhotoMeta am;
        am.path = synthAudPath;
        am.mtime = 501;
        am.size = 32000;
        am.durationSec = 25;
        am.kind = PhotoKind::Audio;
        require(unitStore.upsertVideo(am, {}, "tinyasr",
                                      {{9, QStringLiteral("Напомнить завтра проверить расписание поездов")}}),
                "upsertAudio failed");
        const auto audHits = runVisualSearch(engine, unitStore, QStringLiteral("type:audio расписание поездов"), 10, 0.08f, &err);
        require(audHits.size() == 1 && audHits[0].meta.path == synthAudPath
                    && audHits[0].matchedBySpeech && audHits[0].matchedTimestampSec == 9,
                "Pure FTS5 type:audio search mismatch");
        std::cout << "[6] SQLite FTS5 video & audio speech search (timestamps + snippets, model-free) passed\n";
    }

    // [7] Video deduplication (by content hash and by stem + close duration, model-free)
    {
        const QString dirV1 = tmp.filePath(QStringLiteral("vid_a"));
        const QString dirV2 = tmp.filePath(QStringLiteral("vid_b"));
        const QString dirV3 = tmp.filePath(QStringLiteral("vid_c"));
        QDir().mkpath(dirV1);
        QDir().mkpath(dirV2);
        QDir().mkpath(dirV3);

        PhotoMeta baseVm;
        baseVm.mtime = 500;
        baseVm.size = 654321;
        baseVm.width = 320;
        baseVm.height = 240;
        baseVm.kind = PhotoKind::Video;

        PhotoMeta vmOrigHash = baseVm;
        vmOrigHash.path = dirV2 + QStringLiteral("/clip_demo.mp4");
        vmOrigHash.hash = QStringLiteral("deadbeef00112233");
        vmOrigHash.durationSec = 133;

        PhotoMeta vmCopySameHash = baseVm;
        vmCopySameHash.path = dirV1 + QStringLiteral("/renamed_copy.mp4");
        vmCopySameHash.hash = QStringLiteral("deadbeef00112233");
        vmCopySameHash.durationSec = 133;

        PhotoMeta vmReencodedSameStem = baseVm;
        vmReencodedSameStem.path = dirV3 + QStringLiteral("/clip_demo.mp4");
        vmReencodedSameStem.hash = QStringLiteral("cafebabe44556677");
        vmReencodedSameStem.durationSec = 118; // Trimmed/re-encoded (~11% shorter)

        PhotoMeta vmShort1 = baseVm;
        vmShort1.path = dirV1 + QStringLiteral("/v1.mp4");
        vmShort1.hash = QStringLiteral("aaaa1111");
        vmShort1.durationSec = 15;

        PhotoMeta vmShort2 = baseVm;
        vmShort2.path = dirV2 + QStringLiteral("/v1.mp4");
        vmShort2.hash = QStringLiteral("bbbb2222");
        vmShort2.durationSec = 180;

        require(unitStore.upsertVideo(vmOrigHash, {kfA}, "unit", sampleSpeech), "upsert vmOrigHash");
        require(unitStore.upsertVideo(vmCopySameHash, {kfA}, "unit", {}), "upsert vmCopySameHash");
        require(unitStore.upsertVideo(vmReencodedSameStem, {kfA}, "unit", {}), "upsert vmReencodedSameStem");
        require(unitStore.upsertVideo(vmShort1, {kfA}, "unit", {}), "upsert vmShort1");
        require(unitStore.upsertVideo(vmShort2, {kfA}, "unit", {}), "upsert vmShort2");

        SearchOptions dedupVidOpts;
        dedupVidOpts.kindFilter = PhotoKind::Video;
        dedupVidOpts.floorScore = 0.5f;
        dedupVidOpts.collapseNearDuplicates = true;
        const auto dedupVidHits = unitStore.search(vecA, dedupVidOpts);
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
        require(distinctShortCount == 2,
                "Expected unrelated short-named videos with very different durations to remain distinct");
        std::cout << "[7] Video deduplication (hash + stem/duration collapse, distinct durations kept) passed\n";
    }

    // [7b] Local model catalog inspection (empty XDG dir vs populated fake models dir)
    {
        const auto emptyData = std::filesystem::path(tmp.path().toStdString()) / "empty_xdg_data";
        std::filesystem::create_directories(emptyData);
        const auto emptySummary = inspectLocalModels(emptyData);
        require(emptySummary.packs.size() == 4, "Expected 4 model packs in catalog");
        require(emptySummary.anyRequiredMissing, "Empty XDG dir must report required SigLIP2 missing");
        require(emptySummary.anyDownloadableMissing, "Empty XDG dir must report downloadable models missing");
        for (const auto &p : emptySummary.packs) {
            require(!p.installed && p.installedBytes == 0 && p.estimatedBytes > 0,
                    "Empty XDG dir pack must be marked not installed: " + p.id.toStdString());
        }

        // Populate synthetic SigLIP2 + TinyASR + PP-OCR + E5-small files
        const auto fakeData = std::filesystem::path(tmp.path().toStdString()) / "fake_xdg_data";
        auto touchFake = [&](const std::filesystem::path &rel, std::size_t bytes) {
            const auto full = fakeData / rel;
            std::filesystem::create_directories(full.parent_path());
            QFile f(QString::fromStdString(full.string()));
            require(f.open(QIODevice::WriteOnly), "touchFake failed");
            f.write(QByteArray(static_cast<qsizetype>(bytes), 'x'));
        };
        touchFake("ai-models/vision/siglip2-base/vision_model_fp16.onnx", 1024);
        touchFake("ai-models/vision/siglip2-base/text_model_fp16.onnx", 1024);
        touchFake("ai-models/vision/siglip2-base/tokenizer.json", 512);
        touchFake("ai-models/speech/tinyasr/en-ru-uk.tzf", 2048);
        touchFake("ai-models/speech/tinyasr/silero_vad.onnx", 512);
        touchFake("ai-models/ocr/PP-OCRv6_det_small.onnx", 512);
        touchFake("ai-models/ocr/PP-OCRv6_rec_small.onnx", 512);
        touchFake("ai-models/embeddings/multilingual-e5-small/model.onnx", 2048);
        touchFake("ai-models/embeddings/multilingual-e5-small/tokenizer.json", 512);

        const auto fullSummary = inspectLocalModels(fakeData);
        require(!fullSummary.anyRequiredMissing && !fullSummary.anyDownloadableMissing,
                "Populated XDG dir must report all 4 model packs installed");
        for (const auto &p : fullSummary.packs) {
            require(p.installed && p.installedBytes >= 1024,
                    "Populated pack must report installed + byte size: " + p.id.toStdString());
        }
        std::cout << "[7b] Model catalog inspection (empty vs populated XDG_DATA_HOME) passed\n";
    }

    // [7c] KRunner v2 prefixes, video/audio subtext (timestamps + quotes), actions & safe launch commands
    {
        const auto qPhoto = parseRunnerQuery(QStringLiteral("фото закат"));
        require(qPhoto.explicitTrigger && qPhoto.trigger == RunnerTrigger::Photo && qPhoto.term == QStringLiteral("закат"),
                "KRunner RU photo prefix parse failed");
        const auto qVideo = parseRunnerQuery(QStringLiteral("видео горы"));
        require(qVideo.explicitTrigger && qVideo.trigger == RunnerTrigger::Video && qVideo.term == QStringLiteral("горы"),
                "KRunner RU video prefix parse failed");
        const auto qAudio = parseRunnerQuery(QStringLiteral("аудио концентрацию"));
        require(qAudio.explicitTrigger && qAudio.trigger == RunnerTrigger::Audio && qAudio.term == QStringLiteral("концентрацию"),
                "KRunner RU audio prefix parse failed");
        const auto qDoc = parseRunnerQuery(QStringLiteral("документ инструкция"));
        require(qDoc.explicitTrigger && qDoc.trigger == RunnerTrigger::Document && qDoc.term == QStringLiteral("инструкция"),
                "KRunner RU doc prefix parse failed");
        const auto qDocEn = parseRunnerQuery(QStringLiteral("doc safety manual"));
        require(qDocEn.explicitTrigger && qDocEn.trigger == RunnerTrigger::Document && qDocEn.term == QStringLiteral("safety manual"),
                "KRunner EN doc prefix parse failed");
        const auto qGen = parseRunnerQuery(QStringLiteral("mountain"));
        require(!qGen.explicitTrigger && qGen.trigger == RunnerTrigger::General && qGen.term == QStringLiteral("mountain"),
                "KRunner general query parse failed");

        require(formatRunnerTimestamp(315) == QStringLiteral("05:15"), "Timestamp 315s formatting failed");
        require(formatRunnerTimestamp(72) == QStringLiteral("01:12"), "Timestamp 72s formatting failed");
        require(formatRunnerTimestamp(3665) == QStringLiteral("01:01:05"), "Timestamp 3665s formatting failed");

        // Build synthetic hits: video speech hit, video visual keyframe hit, document hit
        PhotoMeta vidSpeechMeta;
        vidSpeechMeta.path = tmp.filePath(QStringLiteral("lecture.mp4"));
        vidSpeechMeta.kind = PhotoKind::Video;
        SearchHit speechHit{vidSpeechMeta, 0.85f, 315, true, QStringLiteral("проверьте концентрацию газа")};

        PhotoMeta vidFrameMeta;
        vidFrameMeta.path = tmp.filePath(QStringLiteral("alps.mp4"));
        vidFrameMeta.kind = PhotoKind::Video;
        SearchHit frameHit{vidFrameMeta, 0.14f, 72, false, {}};

        const RemoteMatches vidMatches = buildRunnerMatchesFromHits(qVideo, {speechHit, frameHit}, {}, false);
        require(vidMatches.size() == 3, "Expected Dolphin match + 2 video matches");
        const auto &mSpeech = vidMatches[1];
        const QString speechSub = mSpeech.properties.value(QStringLiteral("subtext")).toString();
        const QStringList speechActs = mSpeech.properties.value(QStringLiteral("actions")).toStringList();
        require(speechSub == QStringLiteral("05:15 · “проверьте концентрацию газа”"),
                "KRunner video speech subtext mismatch: " + speechSub.toStdString());
        require(speechActs.contains(QStringLiteral("open-folder"))
                    && speechActs.contains(QStringLiteral("open-at-time"))
                    && speechActs.contains(QStringLiteral("copy-quote")),
                "KRunner speech match missing expected actions");

        const auto &mFrame = vidMatches[2];
        const QString frameSub = mFrame.properties.value(QStringLiteral("subtext")).toString();
        const QStringList frameActs = mFrame.properties.value(QStringLiteral("actions")).toStringList();
        require(frameSub.contains(QStringLiteral("01:12")),
                "KRunner video visual frame subtext missing timestamp 01:12: " + frameSub.toStdString());
        require(frameActs.contains(QStringLiteral("open-folder"))
                    && frameActs.contains(QStringLiteral("open-at-time"))
                    && !frameActs.contains(QStringLiteral("copy-quote")),
                "KRunner visual frame actions mismatch");

        // Launch command resolution (mpv, vlc, xdg-open fallback + `--` flag injection guard)
        const QString trickyPath = QStringLiteral("/tmp/-weird-file.mp4");
        const auto mpvCmd = resolveOpenAtTimeCommand(trickyPath, 315, QStringLiteral("/usr/bin/mpv"), QString());
        require(mpvCmd.program == QStringLiteral("/usr/bin/mpv")
                    && mpvCmd.arguments == QStringList({QStringLiteral("--start=315"), QStringLiteral("--"), trickyPath}),
                "mpv open-at-time command mismatch");
        const auto vlcCmd = resolveOpenAtTimeCommand(trickyPath, 72, QString(), QStringLiteral("/usr/bin/vlc"));
        require(vlcCmd.program == QStringLiteral("/usr/bin/vlc")
                    && vlcCmd.arguments == QStringList({QStringLiteral("--start-time=72"), QStringLiteral("--"), trickyPath}),
                "vlc open-at-time command mismatch");
        const auto xdgCmd = resolveOpenAtTimeCommand(trickyPath, 72, QString(), QString());
        require(xdgCmd.program == QStringLiteral("xdg-open")
                    && xdgCmd.arguments == QStringList({QStringLiteral("--"), trickyPath}),
                "xdg-open fallback command mismatch");
        std::cout << "[7c] KRunner v2 (prefixes, video/audio subtext, actions & safe timestamp launch) passed\n";
    }

    // [7d] Document semantic chunks (`doc_chunks` SQLite + int8 cosine + Reciprocal Rank Fusion)
    {
        auto makeDocVec = [](std::size_t dim, float freq, float phase) {
            std::vector<float> v(dim, 0.0f);
            double s2 = 0.0;
            for (std::size_t i = 0; i < dim; ++i) {
                v[i] = std::sin(static_cast<float>(i) * freq + phase);
                s2 += static_cast<double>(v[i]) * v[i];
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(s2));
            for (float &x : v) x *= inv;
            return v;
        };

        const auto dVec1 = makeDocVec(384, 0.11f, 0.2f);
        const auto dVec2 = makeDocVec(384, 0.29f, 1.3f);
        const DocQuantizedEmbedding qd1 = DocQuantizedEmbedding::quantize(dVec1);
        const DocQuantizedEmbedding qd2 = DocQuantizedEmbedding::quantize(dVec2);
        require(std::fabs(qd1.dotWith(qd1) - 1.0f) < 0.02f, "DocQuantizedEmbedding self-dot failed");

        const QString doc1 = tmp.filePath(QStringLiteral("safety_guide.pdf"));
        const QString doc2 = tmp.filePath(QStringLiteral("budget_2026.md"));
        {
            QFile f1(doc1); require(f1.open(QIODevice::WriteOnly), "create doc1"); f1.write("dummy");
            QFile f2(doc2); require(f2.open(QIODevice::WriteOnly), "create doc2"); f2.write("dummy");
        }

        require(unitStore.upsertDocumentChunks(
                    doc1, 1000, 4096, "multilingual-e5-small",
                    {DocChunkInput{0, QStringLiteral("Правила пожарной безопасности на объекте"), qd1},
                     DocChunkInput{1, QStringLiteral("Порядок действий при эвакуации персонала"), qd2}}),
                "upsertDocumentChunks doc1 failed");
        require(unitStore.upsertDocumentChunks(
                    doc2, 1001, 2048, "multilingual-e5-small",
                    {DocChunkInput{0, QStringLiteral("Финансовый план и бюджет на следующий год"), qd2}}),
                "upsertDocumentChunks doc2 failed");
        require(unitStore.documentCount() == 2 && unitStore.documentChunkCount() == 3,
                "documentCount/documentChunkCount mismatch");
        require(unitStore.isDocumentUpToDate(doc1, 1000, 4096, "multilingual-e5-small"),
                "isDocumentUpToDate should be true");
        require(!unitStore.isDocumentUpToDate(doc1, 1000, 4096, "bge-m3"),
                "isDocumentUpToDate must invalidate on model change");

        const auto docHits = unitStore.searchDocuments(qd1, {}, 10, 0.5f);
        require(docHits.size() == 1 && docHits[0].path == doc1 && docHits[0].chunkIdx == 0
                    && docHits[0].snippet.contains(QStringLiteral("пожарной")),
                "doc_chunks semantic search mismatch");

        // Verify backward-compatible reload from disk preserves siglip2 photos AND doc_chunks
        const QString compatPhoto = tmp.filePath(QStringLiteral("compat_photo.jpg"));
        require(unitStore.upsertFloat(
                    PhotoMeta{compatPhoto, 102, 2048, 640, 480, PhotoKind::Photo, QStringLiteral("compat_h1")},
                    vecA, "siglip2-base-patch16-224"),
                "upsert compat_photo failed");
        VectorStore reloadedStore;
        require(reloadedStore.open(unitDbPath, &err), "Reloading DB with doc_chunks failed: " + err);
        require(reloadedStore.documentCount() == 2 && reloadedStore.documentChunkCount() == 3
                    && reloadedStore.count() == 1,
                "Reloaded DB lost rows after doc_chunks migration");

        // Verify Reciprocal Rank Fusion (k=60): document present in BOTH exact and semantic outranks single-list top hit
        const std::vector<RrfRankedItem> exactList = {
            {QStringLiteral("/docs/only_exact.pdf"), QStringLiteral("Matched file name"), {}, 100.0},
            {QStringLiteral("/docs/both_hit.pdf"), QStringLiteral("Matched document text"), {}, 80.0},
        };
        const std::vector<RrfRankedItem> semList = {
            {QStringLiteral("/docs/only_semantic.pdf"), {}, QStringLiteral("Смысловое совпадение"), 0.88},
            {QStringLiteral("/docs/both_hit.pdf"), {}, QStringLiteral("Точное + смысловое совпадение"), 0.82},
        };
        const auto fused = fuseRrfRankings(exactList, semList, 60.0, 1.0, 1.0, 10);
        require(fused.size() == 3 && fused[0].path == QStringLiteral("/docs/both_hit.pdf")
                    && fused[0].inExact && fused[0].inSemantic,
                "RRF fusion must promote document present in both exact & semantic lists to #1");
        std::cout << "[7d] doc_chunks SQLite + int8 cosine + reload + RRF fusion passed\n";
    }

    // [7e] Fuzzy search (Damerau-Levenshtein + ё->е + RU/EN stemming + RU<->LAT translit) + gibberish rejection
    {
        // Add realistic Russian & English speech segments to unitStore
        PhotoMeta fuzzyAud;
        fuzzyAud.path = tmp.filePath(QStringLiteral("safety_briefing.mp3"));
        fuzzyAud.mtime = 600;
        fuzzyAud.size = 64000;
        fuzzyAud.durationSec = 120;
        fuzzyAud.kind = PhotoKind::Audio;
        require(unitStore.upsertVideo(
                    fuzzyAud,
                    {},
                    "tinyasr",
                    {{75, QStringLiteral("Обязательно измерьте концентрацию газа и напряжение сети")},
                     {105, QStringLiteral("Подробная инструкция по подъёму в mountain camp")}}),
                "upsert fuzzyAud failed");

        // Typo cases in speech: концентраця -> концентрацию, напряжеине -> напряжение, инстуркция -> инструкция, mountan -> mountain
        const auto fh1 = unitStore.searchVideoSpeech(QStringLiteral("концентраця"), {}, 5);
        require(!fh1.empty() && fh1[0].meta.path == fuzzyAud.path && fh1[0].matchedTimestampSec == 75,
                "Fuzzy speech search failed for typo 'концентраця'");

        const auto fh2 = unitStore.searchVideoSpeech(QStringLiteral("напряжеине"), {}, 5);
        require(!fh2.empty() && fh2[0].meta.path == fuzzyAud.path && fh2[0].matchedTimestampSec == 75,
                "Fuzzy speech search failed for transposition 'напряжеине'");

        const auto fh3 = unitStore.searchVideoSpeech(QStringLiteral("инстуркция"), {}, 5);
        require(!fh3.empty() && fh3[0].meta.path == fuzzyAud.path && fh3[0].matchedTimestampSec == 105,
                "Fuzzy speech search failed for typo 'инстуркция'");

        const auto fh4 = unitStore.searchVideoSpeech(QStringLiteral("mountan"), {}, 5);
        require(!fh4.empty() && fh4[0].meta.path == fuzzyAud.path && fh4[0].matchedTimestampSec == 105,
                "Fuzzy speech search failed for EN typo 'mountan'");

        const auto fhYo = unitStore.searchVideoSpeech(QStringLiteral("подъему"), {}, 5);
        require(!fhYo.empty() && fhYo[0].meta.path == fuzzyAud.path && fhYo[0].matchedTimestampSec == 105,
                "Fuzzy speech search failed for ё->е normalization 'подъему'");

        // Garbage string MUST NOT trigger false positives!
        const auto fhGarbage = unitStore.searchVideoSpeech(QStringLiteral("абвгджзйклмн"), {}, 5);
        require(fhGarbage.empty(), "Fuzzy speech search produced false positive on garbage 'абвгджзйклмн'");

        // Filename fuzzy matching (typos + ё->е + RU<->LAT translit + garbage guard)
        require(fuzzyMatchFilename(QStringLiteral("инстуркция"), QStringLiteral("Инструкция_по_охране_труда.pdf")) >= 0,
                "Fuzzy filename match failed for 'инстуркция'");
        require(fuzzyMatchFilename(QStringLiteral("mountan"), QStringLiteral("Mountain_Trail_Guide.md")) >= 0,
                "Fuzzy filename match failed for 'mountan'");
        require(fuzzyMatchFilename(QStringLiteral("концентраця"), QStringLiteral("kontsentratsiya_gaza.docx")) >= 0,
                "Fuzzy RU->LAT translit filename match failed for 'концентраця'");
        require(fuzzyMatchFilename(QStringLiteral("абвгджзйклмн"), QStringLiteral("Инструкция_по_охране_труда.pdf")) < 0,
                "Fuzzy filename match produced false positive on garbage 'абвгджзйклмн'");
        std::cout << "[7e] Fuzzy search (Damerau-Levenshtein, ё->е, RU/EN stems, translit & zero garbage FP) passed\n";
    }

    // [7f] Document text extraction (.md/.txt) & overlapping chunker (model-free)
    {
        const QString mdPath = tmp.filePath(QStringLiteral("sample_notes.md"));
        QFile mf(mdPath);
        require(mf.open(QIODevice::WriteOnly), "create sample_notes.md");
        mf.write("# Safety Overview\n\n");
        for (int i = 0; i < 20; ++i) {
            mf.write("Always check gas concentration and electrical voltage before entering confined spaces. ");
        }
        mf.close();

        const QString extracted = extractDocumentText(mdPath);
        require(extracted.contains(QStringLiteral("gas concentration")), "extractDocumentText failed on .md");
        const auto chunks = chunkDocumentText(extracted, 300, 60, 10);
        require(chunks.size() >= 3 && !chunks[0].snippet.isEmpty(), "chunkDocumentText failed to split text");
        std::cout << "[7f] Document text extraction (.md) & chunker (" << chunks.size() << " chunks) passed\n";
    }

    // [7g] Statistical Z-score background filter: rejects flat high-mean abstract noise while keeping sharp visual peaks
    {
        VectorStore zStore;
        const auto zDbPath = std::filesystem::path(tmp.path().toStdString()) / "zscore.db";
        require(zStore.open(zDbPath, &err), "zStore open failed: " + err);

        // Build query vector q = [1, 0, 0, ...] and 40 background photos whose cosine with q is tightly
        // clustered around mean = 0.095 (0.080..0.110), simulating an abstract non-visual query's flat shifted tail!
        Embedding qVec{};
        qVec[0] = 1.0f;

        auto makeCosVec = [](float targetCos, std::size_t orthoIdx) {
            Embedding v{};
            v[0] = targetCos;
            v[orthoIdx] = std::sqrt(std::max(0.0f, 1.0f - targetCos * targetCos));
            return v;
        };

        for (int i = 0; i < 40; ++i) {
            // Flat cluster in [0.080, 0.110] (mean ~0.095, sd ~0.009) — exceeds static 0.098 floor, but low Z-score!
            const float c = 0.080f + 0.030f * (static_cast<float>(i) / 39.0f);
            const QString p = tmp.filePath(QStringLiteral("flat_bg_%1.jpg").arg(i));
            require(zStore.upsertFloat(
                        PhotoMeta{p, 100 + i, 1024, 640, 480, PhotoKind::Photo, QStringLiteral("zh_%1").arg(i)},
                        makeCosVec(c, static_cast<std::size_t>(1 + (i % 700))),
                        "siglip2-base-patch16-224"),
                    "zStore bg upsert failed");
        }

        SearchOptions zOpts;
        zOpts.kindFilter = PhotoKind::Photo;
        zOpts.floorScore = 0.098f;
        zOpts.limit = 20;
        const auto flatHits = zStore.search(qVec, zOpts);
        require(flatHits.empty(),
                "Statistical Z-score filter must reject flat high-mean abstract noise (got "
                    + std::to_string(flatHits.size()) + " hits)");

        // Now add a genuine sharp visual match (cos = 0.22 -> Z >> 3.0) and verify it passes cleanly!
        const QString peakPath = tmp.filePath(QStringLiteral("real_peak_forest.jpg"));
        require(zStore.upsertFloat(
                    PhotoMeta{peakPath, 200, 2048, 640, 480, PhotoKind::Photo, QStringLiteral("zpeak")},
                    makeCosVec(0.22f, 750),
                    "siglip2-base-patch16-224"),
                "zStore peak upsert failed");
        const auto peakHits = zStore.search(qVec, zOpts);
        require(peakHits.size() == 1 && peakHits[0].meta.path == peakPath,
                "Statistical Z-score filter must keep genuine sharp visual peak");

        // Verify Z-score anti-noise ALSO protects Graphics (Infographic) and Screenshots!
        for (const PhotoKind k : {PhotoKind::Infographic, PhotoKind::Screenshot}) {
            for (int i = 0; i < 40; ++i) {
                const float c = 0.085f + 0.030f * (static_cast<float>(i) / 39.0f);
                const QString p = tmp.filePath(QStringLiteral("flat_%1_%2.png").arg(static_cast<int>(k)).arg(i));
                require(zStore.upsertFloat(
                            PhotoMeta{p, 300 + i, 1024, 640, 480, k, QStringLiteral("zk_%1_%2").arg(static_cast<int>(k)).arg(i)},
                            makeCosVec(c, static_cast<std::size_t>(1 + (i % 700))),
                            "siglip2-base-patch16-224"),
                        "zStore kind bg upsert failed");
            }
            SearchOptions kOpts;
            kOpts.kindFilter = k;
            kOpts.floorScore = 0.095f;
            kOpts.minZScore = (k == PhotoKind::Infographic) ? 2.85f : 2.35f;
            kOpts.limit = 20;
            const auto kFlat = zStore.search(qVec, kOpts);
            require(kFlat.empty(),
                    std::string("Z-score filter must reject flat noise for ") + photoKindName(k));

            const QString kPeak = tmp.filePath(QStringLiteral("peak_%1.png").arg(static_cast<int>(k)));
            require(zStore.upsertFloat(
                        PhotoMeta{kPeak, 400, 2048, 640, 480, k, QStringLiteral("zkpeak_%1").arg(static_cast<int>(k))},
                        makeCosVec(0.22f, 751),
                        "siglip2-base-patch16-224"),
                    "zStore kind peak upsert failed");
            const auto kHits = zStore.search(qVec, kOpts);
            require(kHits.size() == 1 && kHits[0].meta.path == kPeak,
                    std::string("Z-score filter must keep sharp visual peak for ") + photoKindName(k));
        }
        std::cout << "[7g] Statistical Z-score background filter (Photos, Graphics & Screenshots) passed\n";
    }

    // [7h] Video AV_PKT_DATA_DISPLAYMATRIX rotation parsing & QTransform pixel orientation (model-free)
    {
        constexpr int32_t kFp1 = 1 << 16;
        // Identity (0 deg): [1, 0, 0; 0, 1, 0; 0, 0, 1]
        const int32_t mat0[9] = {kFp1, 0, 0, 0, kFp1, 0, 0, 0, 1 << 30};
        // 90 deg CW (smartphone vertical video -> av_display_rotation_get returns -90 deg CCW)
        const int32_t mat90Cw[9] = {0, kFp1, 0, -kFp1, 0, 0, 0, 0, 1 << 30};
        // 180 deg
        const int32_t mat180[9] = {-kFp1, 0, 0, 0, -kFp1, 0, 0, 0, 1 << 30};
        // 270 deg CW (= 90 deg CCW -> av_display_rotation_get returns +90 deg CCW)
        const int32_t mat270Cw[9] = {0, -kFp1, 0, kFp1, 0, 0, 0, 0, 1 << 30};
        // Singular zero matrix must not produce NaN crash
        const int32_t matZero[9] = {};

        require(normalizeRotationCwDegrees(displayMatrixCcwDegrees(mat0)) == 0, "mat0 must map to 0 deg CW");
        require(normalizeRotationCwDegrees(displayMatrixCcwDegrees(mat90Cw)) == 90, "mat90Cw must map to 90 deg CW");
        require(normalizeRotationCwDegrees(displayMatrixCcwDegrees(mat180)) == 180, "mat180 must map to 180 deg CW");
        require(normalizeRotationCwDegrees(displayMatrixCcwDegrees(mat270Cw)) == 270, "mat270Cw must map to 270 deg CW");
        require(normalizeRotationCwDegrees(displayMatrixCcwDegrees(matZero)) == 0, "singular matrix must fall back to 0");

        // Paint a 224x224 RGB24 frame with a red stripe along the LEFT edge (x < 20):
        // after 90 deg CW rotation (smartphone held vertically), the red stripe MUST move to the TOP edge (y < 20)!
        std::vector<uint8_t> rgb(224 * 224 * 3, 0);
        for (int y = 0; y < 224; ++y) {
            for (int x = 0; x < 20; ++x) {
                const std::size_t off = (static_cast<std::size_t>(y) * 224 + static_cast<std::size_t>(x)) * 3;
                rgb[off + 0] = 255; // R
                rgb[off + 1] = 0;
                rgb[off + 2] = 0;
            }
        }
        rotateRgb224InPlace(rgb, 90);
        // Top-middle pixel (x=112, y=5) must now be red; left-middle pixel (x=5, y=112) must now be black.
        const std::size_t topMid = (5ULL * 224 + 112) * 3;
        const std::size_t leftMid = (112ULL * 224 + 5) * 3;
        require(rgb[topMid + 0] == 255 && rgb[topMid + 1] == 0 && rgb[topMid + 2] == 0,
                "90 deg CW rotation failed to move left edge to top edge");
        require(rgb[leftMid + 0] == 0 && rgb[leftMid + 1] == 0 && rgb[leftMid + 2] == 0,
                "90 deg CW rotation left stale pixels on left edge");

        // Rotating 270 deg CW back restores the red stripe to the left edge.
        rotateRgb224InPlace(rgb, 270);
        require(rgb[leftMid + 0] == 255 && rgb[topMid + 0] == 0,
                "270 deg CW inverse rotation failed to restore original orientation");
        std::cout << "[7h] Video DISPLAYMATRIX rotation parsing & 224x224 QTransform orientation passed\n";
    }

    // =========================================================================
    // PART B: Model / Backend / FFmpeg integration tests ([SKIP] when offline)
    // =========================================================================

    const auto tokJson = KdeInference::Engine::sharedModelsRoot() / "vision" / "siglip2-base" / "tokenizer.json";
    const bool hasTokenizer = fileExists(tokJson);

    const bool hasVisionModel =
        fileExists(KdeInference::Engine::resolveModel("vision-siglip2-image-fp16", "vision/siglip2-base/vision_model_fp16.onnx"))
        || fileExists(KdeInference::Engine::resolveModel("vision-siglip2-image", "vision/siglip2-base/vision_model_int8.onnx"));
    const bool hasTextModel = hasTokenizer
        && (fileExists(KdeInference::Engine::resolveModel("vision-siglip2-text-fp16", "vision/siglip2-base/text_model_fp16.onnx"))
            || fileExists(KdeInference::Engine::resolveModel("vision-siglip2-text", "vision/siglip2-base/text_model_int8.onnx")));

    const auto backends = KdeInference::Engine::listBackends();
    auto hasBackend = [&](const std::string &id) {
        for (const auto &b : backends) {
            if (b.id == id) return true;
        }
        return false;
    };

    // [8] Gemma BPE tokenizer (multilingual RU/EN/DE/JA + binary cache reload)
    // [9] Leading '▁' Russian BPE whole-word tokenization regression
    if (hasTokenizer) {
        SiglipBpeTokenizer tok;
        const auto cacheBin = std::filesystem::path(tmp.path().toStdString()) / "tok_cache.bin";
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
        std::cout << "[8] Gemma BPE tokenizer (RU/EN/DE/JA + binary cache) passed\n";

        const auto idsHram = tok.encode(QStringLiteral("храм"));
        const auto idsChurch = tok.encode(QStringLiteral("церковь"));
        require(idsHram[0] == 200955 && idsHram[1] == 1, "Expected single whole-word token ▁храм (200955)");
        require(idsChurch[0] == 193372 && idsChurch[1] == 1, "Expected single whole-word token ▁церковь (193372)");
        std::cout << "[9] Leading ▁ Russian BPE whole-word tokenization passed\n";
    } else {
        std::cout << "[8] [SKIP] SigLIP2 tokenizer.json not installed\n";
        std::cout << "[9] [SKIP] SigLIP2 tokenizer.json not installed\n";
    }

    // Prepare synthetic UI image used by integration tests [10], [11], [14]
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

    VectorStore mlStore;
    const auto mlDbPath = std::filesystem::path(tmp.path().toStdString()) / "ml.db";
    require(mlStore.open(mlDbPath, &err), "ML VectorStore open failed: " + err);

    std::optional<Embedding> qUiDefault;

    // [10] SigLIP2 vision encode, zero-shot classification & Grayscale8 color-profile safety
    if (hasVisionModel && hasTextModel && !backends.empty()) {
        QImage uiImg(uiImgPath);
        const auto embUi = engine.encodeImage(uiImg, &err);
        require(embUi.has_value(), "encodeImage failed: " + err);
        const PhotoKind kindUi = engine.classifyEmbedding(*embUi);
        const QFileInfo uiFi(uiImgPath);
        const QString uiHash = computeFastFileHash(uiImgPath, uiFi.size());
        require(mlStore.upsertFloat(PhotoMeta{uiImgPath, uiFi.lastModified().toSecsSinceEpoch(), uiFi.size(),
                                              uiImg.width(), uiImg.height(), kindUi, uiHash},
                                    *embUi, engine.modelName()),
                "mlStore upsertFloat failed");

        QImage grayImg(256, 256, QImage::Format_Grayscale8);
        grayImg.fill(128);
        const auto embGray = engine.encodeImage(grayImg, &err);
        require(embGray.has_value(), "Grayscale8 encodeImage failed: " + err);
        std::cout << "[10] SigLIP2 vision encode, zero-shot classification ('" << photoKindName(kindUi)
                  << "') & Grayscale8 safety passed on " << engine.visionDevice() << "\n";
    } else {
        std::cout << "[10] [SKIP] SigLIP2 models or kde-inference backends not installed\n";
    }

    // [11] SigLIP2 text encode, LRU cache hit & minus-word visual query
    if (hasVisionModel && hasTextModel && !backends.empty()) {
        qUiDefault = engine.encodeText(QStringLiteral("computer software window screenshot"), &err);
        require(qUiDefault.has_value(), "encodeText failed: " + err);
        const auto qUiCached = engine.encodeText(QStringLiteral("  Computer Software Window Screenshot "), &err);
        require(qUiCached.has_value() && *qUiCached == *qUiDefault, "LRU text cache mismatch");

        const auto minusHits = runVisualSearch(engine, mlStore, QStringLiteral("computer window -dog"), 10, 0.01f, &err);
        require(!minusHits.empty(), "Expected hit for query with minus term");
        std::cout << "[11] SigLIP2 text encode, LRU cache & minus-word search passed on " << engine.textDevice() << "\n";
    } else {
        std::cout << "[11] [SKIP] SigLIP2 models or kde-inference backends not installed\n";
    }

    // [12] Cross-vendor OpenVINO vs ONNX Runtime cosine parity
    if (hasTextModel && qUiDefault.has_value() && hasBackend("openvino") && hasBackend("onnxruntime")) {
        SiglipConfig ovCfg;
        ovCfg.backendPreference = "openvino";
        ovCfg.devicePreference = KdeInference::DeviceKind::Auto;
        engine.setConfig(ovCfg);
        const auto qUiOv = engine.encodeText(QStringLiteral("computer software window screenshot"), &err);
        require(qUiOv.has_value(), "OpenVINO encodeText failed: " + err);

        SiglipConfig ortCfg;
        ortCfg.backendPreference = "onnxruntime";
        ortCfg.devicePreference = KdeInference::DeviceKind::Cpu;
        engine.setConfig(ortCfg);
        const auto qUiOrt = engine.encodeText(QStringLiteral("computer software window screenshot"), &err);
        require(qUiOrt.has_value(), "ONNX Runtime encodeText failed: " + err);

        double dot = 0.0;
        for (std::size_t i = 0; i < kEmbeddingDim; ++i) {
            dot += static_cast<double>((*qUiOv)[i]) * static_cast<double>((*qUiOrt)[i]);
        }
        require(dot > 0.99, "OpenVINO vs ONNX Runtime text embedding parity too low");
        std::cout << "[12] Cross-vendor OpenVINO vs ONNX Runtime cosine parity: " << dot
                  << " (" << engine.textDevice() << ") passed\n";

        SiglipConfig autoCfg;
        engine.setConfig(autoCfg);
    } else {
        std::cout << "[12] [SKIP] Cross-vendor parity requires SigLIP2 text model + both openvino and onnxruntime backends\n";
    }

    // [13] Hybrid video speech + visual search & duplicate-stem merge via runVisualSearch
    if (hasTextModel && !backends.empty()) {
        const auto hybridVidHits =
            runVisualSearch(engine, unitStore, QStringLiteral("type:video пожарного оповещения"), 10, 0.08f, &err);
        require(!hybridVidHits.empty() && hybridVidHits[0].matchedBySpeech
                    && hybridVidHits[0].matchedTimestampSec == 42,
                "Hybrid runVisualSearch video speech merge failed");
        int hybridClipDemo = 0;
        for (const auto &h : hybridVidHits) {
            if (QFileInfo(h.meta.path).completeBaseName() == QLatin1String("clip_demo")) {
                ++hybridClipDemo;
            }
        }
        require(hybridClipDemo <= 1, "Expected hybrid speech+visual video merge to collapse duplicate stems");
        std::cout << "[13] Hybrid video speech + visual merge & duplicate-stem collapse passed\n";
    } else {
        std::cout << "[13] [SKIP] SigLIP2 text model or kde-inference backend not installed\n";
    }

    // [14] Isolated worker process end-to-end (valid image + corrupt file recovery)
    const QString workerBin = QCoreApplication::applicationDirPath() + QStringLiteral("/kde-visual-search-worker");
    if (QFileInfo::exists(workerBin) && hasVisionModel && !backends.empty()) {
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
        std::cout << "[14] Isolated worker end-to-end (valid + corrupt file recovery) passed\n";
    } else {
        std::cout << "[14] [SKIP] Isolated worker binary, SigLIP2 vision model, or backend not available\n";
    }

    // [15] Video keyframe extraction via isolated worker (ffmpeg + libavformat seek + SigLIP2)
    if (QFileInfo::exists(workerBin) && hasVisionModel && !backends.empty()) {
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

            // Also verify vertical smartphone video with AV_PKT_DATA_DISPLAYMATRIX (-90 CCW = 90 CW)
            // reports portrait display dimensions (w=240, h=320) instead of raw coded 320x240!
            const QString rotVid = tmp.filePath(QStringLiteral("sample_clip_rot90.mp4"));
            QProcess ffRot;
            ffRot.start(QStringLiteral("ffmpeg"),
                        {QStringLiteral("-y"), QStringLiteral("-v"), QStringLiteral("error"),
                         QStringLiteral("-display_rotation"), QStringLiteral("-90"),
                         QStringLiteral("-i"), testVid,
                         QStringLiteral("-c"), QStringLiteral("copy"), rotVid});
            if (ffRot.waitForFinished(15000) && ffRot.exitCode() == 0 && QFileInfo::exists(rotVid)) {
                QProcess rwp;
                rwp.setProcessChannelMode(QProcess::SeparateChannels);
                rwp.start(workerBin, QStringList{});
                require(rwp.waitForStarted(5000), "Failed starting worker for rotated video test");
                rwp.write(QStringLiteral("{\"path\":\"%1\",\"media\":\"video\"}\n{\"cmd\":\"quit\"}\n").arg(rotVid).toUtf8());
                rwp.closeWriteChannel();
                require(rwp.waitForFinished(30000), "Worker did not finish rotated video extraction");
                const QByteArray rLine = rwp.readAllStandardOutput().trimmed();
                require(rLine.contains("\"ok\":true") && rLine.contains("\"w\":240") && rLine.contains("\"h\":320"),
                        "Worker failed to apply DISPLAYMATRIX portrait orientation (expected w=240,h=320): "
                            + rLine.toStdString());
            }
            std::cout << "[15] Video keyframe extraction + DISPLAYMATRIX portrait rotation via isolated worker passed\n";
        } else {
            std::cout << "[15] [SKIP] ffmpeg CLI not available to synthesize test mp4 clip\n";
        }
    } else {
        std::cout << "[15] [SKIP] Isolated worker binary, SigLIP2 vision model, or backend not available\n";
    }

    // [16] Optional document semantic embedding end-to-end (TextEmbedder via libkde-inference)
    if (TextEmbedder::resolveInstalledModel().has_value() && !backends.empty()) {
        TextEmbedder docEmb;
        const auto qFire = docEmb.encodeQuery(QStringLiteral("пожарная безопасность и эвакуация"), &err);
        const auto pFire = docEmb.encodePassage(QStringLiteral("Инструкция по пожарной безопасности и порядку эвакуации сотрудников"), &err);
        const auto pCook = docEmb.encodePassage(QStringLiteral("Рецепт домашнего яблочного пирога с корицей"), &err);
        require(qFire.has_value() && pFire.has_value() && pCook.has_value(),
                "TextEmbedder encode failed: " + err);
        const float simFire = DocQuantizedEmbedding::quantize(*qFire).dotWith(DocQuantizedEmbedding::quantize(*pFire));
        const float simCook = DocQuantizedEmbedding::quantize(*qFire).dotWith(DocQuantizedEmbedding::quantize(*pCook));
        require(simFire > simCook + 0.08f,
                "TextEmbedder semantic ranking failed (simFire=" + std::to_string(simFire)
                    + " vs simCook=" + std::to_string(simCook) + ")");
        docEmb.releaseSession();
        std::cout << "[16] Document TextEmbedder (" << docEmb.modelId() << ") semantic ranking passed (simFire="
                  << simFire << " > simCook=" << simCook << ")\n";
    } else {
        std::cout << "[16] [SKIP] Document embedding model or kde-inference backend not installed\n";
    }

    engine.releaseAllSessions();
    std::cout << "ALL KDE VISUAL SEARCH TESTS PASSED!\n";
    return 0;
}
