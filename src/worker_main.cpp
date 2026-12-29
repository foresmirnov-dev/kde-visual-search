/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "exif_classifier.h"
#include "folder_advisor.h"
#include "siglip_engine.h"
#include "text_embedder.h"
#include "video_rotation.h"

#include <QByteArray>
#include <QCoreApplication>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSettings>
#include <QStandardPaths>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#ifdef HAVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/display.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}
#endif

#ifdef HAVE_TINYASR
#include <tinyasr.h>
#include <tinylid.h>
#include <QLocale>
#endif

using namespace KdeVisualSearch;

namespace
{
void emitJson(FILE *protoOut, const QJsonObject &obj)
{
    const QByteArray line = QJsonDocument(obj).toJson(QJsonDocument::Compact);
    std::fwrite(line.constData(), 1, static_cast<std::size_t>(line.size()), protoOut);
    std::fputc('\n', protoOut);
    std::fflush(protoOut);
}

qint64 currentRssMb()
{
    std::ifstream in("/proc/self/statm");
    long long sizePages = 0, rssPages = 0;
    if (!(in >> sizePages >> rssPages)) return 0;
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<qint64>((rssPages * ps) / (1024LL * 1024LL)) : 0;
}

#ifdef HAVE_FFMPEG
struct DecodedVideoFrame {
    int timestampSec = 0;
    std::vector<uint8_t> rgb224; // 224 * 224 * 3 bytes
};

int readStreamRotationCw(const AVStream *stream)
{
    if (!stream) return 0;
    const uint8_t *sdData = nullptr;
    std::size_t sdSize = 0;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 29, 100)
    if (stream->codecpar && stream->codecpar->coded_side_data && stream->codecpar->nb_coded_side_data > 0) {
        if (const AVPacketSideData *sd = av_packet_side_data_get(
                stream->codecpar->coded_side_data,
                stream->codecpar->nb_coded_side_data,
                AV_PKT_DATA_DISPLAYMATRIX)) {
            sdData = sd->data;
            sdSize = sd->size;
        }
    }
#else
    int legacySize = 0;
    sdData = av_stream_get_side_data(const_cast<AVStream *>(stream), AV_PKT_DATA_DISPLAYMATRIX, &legacySize);
    if (legacySize > 0) {
        sdSize = static_cast<std::size_t>(legacySize);
    }
#endif
    if (sdData && sdSize >= 9 * sizeof(int32_t)) {
        int32_t matrix[9]{};
        std::memcpy(matrix, sdData, sizeof(matrix));
        return normalizeRotationCwDegrees(av_display_rotation_get(matrix));
    }
    return 0;
}

int readFrameRotationCw(const AVFrame *f)
{
    if (!f) return 0;
    if (const AVFrameSideData *fsd = av_frame_get_side_data(f, AV_FRAME_DATA_DISPLAYMATRIX)) {
        if (fsd->data && fsd->size >= 9 * sizeof(int32_t)) {
            int32_t matrix[9]{};
            std::memcpy(matrix, fsd->data, sizeof(matrix));
            return normalizeRotationCwDegrees(av_display_rotation_get(matrix));
        }
    }
    return 0;
}

double meanBrightness(const uint8_t *rgb, std::size_t nBytes)
{
    uint64_t sum = 0;
    // Stride by 12 bytes (every 4th pixel) -> ~0.005 ms per frame
    for (std::size_t i = 0; i + 2 < nBytes; i += 12) {
        sum += static_cast<uint64_t>(rgb[i]) + rgb[i + 1] + rgb[i + 2];
    }
    const std::size_t samples = (nBytes / 12) * 3;
    return samples > 0 ? static_cast<double>(sum) / static_cast<double>(samples) : 0.0;
}

double meanL1Diff(const uint8_t *a, const uint8_t *b, std::size_t nBytes)
{
    uint64_t diff = 0;
    for (std::size_t i = 0; i < nBytes; i += 12) {
        diff += static_cast<uint64_t>(std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
        diff += static_cast<uint64_t>(std::abs(static_cast<int>(a[i + 1]) - static_cast<int>(b[i + 1])));
        diff += static_cast<uint64_t>(std::abs(static_cast<int>(a[i + 2]) - static_cast<int>(b[i + 2])));
    }
    const std::size_t samples = (nBytes / 12) * 3;
    return samples > 0 ? static_cast<double>(diff) / static_cast<double>(samples) : 255.0;
}

bool extractVideoKeyframes(const QString &path,
                           int maxFrames,
                           std::vector<DecodedVideoFrame> &outFrames,
                           int &outDurationSec,
                           int &outWidth,
                           int &outHeight,
                           std::string &errorOut)
{
    outFrames.clear();
    outDurationSec = 0;
    outWidth = 0;
    outHeight = 0;

    av_log_set_level(AV_LOG_QUIET);

    AVFormatContext *fmtCtx = nullptr;
    const QByteArray pathUtf8 = path.toUtf8();
    if (avformat_open_input(&fmtCtx, pathUtf8.constData(), nullptr, nullptr) < 0 || !fmtCtx) {
        errorOut = "avformat_open_input failed";
        return false;
    }

    AVCodecContext *codecCtx = nullptr;
    SwsContext *swsCtx = nullptr;
    AVFrame *frame = nullptr;
    AVPacket *pkt = nullptr;

    auto cleanup = [&]() {
        if (swsCtx) sws_freeContext(swsCtx);
        if (frame) av_frame_free(&frame);
        if (pkt) av_packet_free(&pkt);
        if (codecCtx) avcodec_free_context(&codecCtx);
        if (fmtCtx) avformat_close_input(&fmtCtx);
    };

    if (avformat_find_stream_info(fmtCtx, nullptr) < 0) {
        errorOut = "avformat_find_stream_info failed";
        cleanup();
        return false;
    }

    const AVCodec *codec = nullptr;
    const int streamIdx = av_find_best_stream(fmtCtx, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    if (streamIdx < 0 || !codec) {
        errorOut = "No decodable video stream";
        cleanup();
        return false;
    }

    AVStream *stream = fmtCtx->streams[streamIdx];
    codecCtx = avcodec_alloc_context3(codec);
    if (!codecCtx || avcodec_parameters_to_context(codecCtx, stream->codecpar) < 0) {
        errorOut = "avcodec_parameters_to_context failed";
        cleanup();
        return false;
    }

    // Single-threaded keyframe-only decode: zero frame-threading lag after av_seek_frame!
    codecCtx->skip_frame = AVDISCARD_NONKEY;
    codecCtx->thread_count = 1;

    if (avcodec_open2(codecCtx, codec, nullptr) < 0) {
        errorOut = "avcodec_open2 failed";
        cleanup();
        return false;
    }

    const int streamRotationCw = readStreamRotationCw(stream);

    outWidth = codecCtx->width;
    outHeight = codecCtx->height;
    if (outWidth <= 0 || outHeight <= 0 || outWidth > 16384 || outHeight > 16384) {
        errorOut = "Invalid video dimensions";
        cleanup();
        return false;
    }
    if (streamRotationCw == 90 || streamRotationCw == 270) {
        std::swap(outWidth, outHeight);
    }

    double durationSec = 0.0;
    if (fmtCtx->duration != AV_NOPTS_VALUE && fmtCtx->duration > 0) {
        durationSec = static_cast<double>(fmtCtx->duration) / static_cast<double>(AV_TIME_BASE);
    } else if (stream->duration != AV_NOPTS_VALUE && stream->duration > 0) {
        durationSec = static_cast<double>(stream->duration) * av_q2d(stream->time_base);
    }
    outDurationSec = std::max(0, static_cast<int>(std::lround(durationSec)));

    frame = av_frame_alloc();
    pkt = av_packet_alloc();
    if (!frame || !pkt) {
        errorOut = "AVFrame/AVPacket alloc failed";
        cleanup();
        return false;
    }

    constexpr int kSize = 224;
    constexpr std::size_t kRgbBytes = kSize * kSize * 3;
    int lastSwsW = 0;
    int lastSwsH = 0;
    int lastSwsFmt = -1;

    auto convertFrameToRgb224 = [&](const AVFrame *f, std::vector<uint8_t> &rgbOut) -> bool {
        if (f->width <= 0 || f->height <= 0 || f->format < 0) return false;
        if (!swsCtx || f->width != lastSwsW || f->height != lastSwsH || f->format != lastSwsFmt) {
            if (swsCtx) sws_freeContext(swsCtx);
            swsCtx = sws_getContext(f->width, f->height, static_cast<AVPixelFormat>(f->format),
                                    kSize, kSize, AV_PIX_FMT_RGB24,
                                    SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
            if (!swsCtx) return false;
            lastSwsW = f->width;
            lastSwsH = f->height;
            lastSwsFmt = f->format;
        }
        rgbOut.resize(kRgbBytes);
        uint8_t *dstPlanes[4] = {rgbOut.data(), nullptr, nullptr, nullptr};
        int dstLinesize[4] = {kSize * 3, 0, 0, 0};
        sws_scale(swsCtx, f->data, f->linesize, 0, f->height, dstPlanes, dstLinesize);
        const int rotCw = (streamRotationCw != 0) ? streamRotationCw : readFrameRotationCw(f);
        if (rotCw != 0) {
            rotateRgb224InPlace(rgbOut, rotCw);
        }
        return true;
    };

    auto decodeOneKeyframe = [&](int fallbackSec, DecodedVideoFrame &out) -> bool {
        int packetsRead = 0;
        bool sentKeyPacket = false;
        constexpr int kMaxPacketsPerSeek = 512;

        auto acceptFrame = [&]() -> bool {
            int tsSec = fallbackSec;
            const int64_t pts = (frame->best_effort_timestamp != AV_NOPTS_VALUE) ? frame->best_effort_timestamp : frame->pts;
            if (pts != AV_NOPTS_VALUE) {
                tsSec = std::max(0, static_cast<int>(std::lround(static_cast<double>(pts) * av_q2d(stream->time_base))));
            }
            const bool ok = convertFrameToRgb224(frame, out.rgb224);
            out.timestampSec = tsSec;
            av_frame_unref(frame);
            return ok;
        };

        while (packetsRead < kMaxPacketsPerSeek && av_read_frame(fmtCtx, pkt) >= 0) {
            if (pkt->stream_index != streamIdx) {
                av_packet_unref(pkt);
                continue;
            }
            ++packetsRead;
            const bool isKey = (pkt->flags & AV_PKT_FLAG_KEY) != 0;
            // Skip non-key packets before the first keyframe after seek.
            if (!sentKeyPacket && !isKey) {
                av_packet_unref(pkt);
                continue;
            }
            const int sendRes = avcodec_send_packet(codecCtx, pkt);
            av_packet_unref(pkt);
            if (sendRes < 0 && sendRes != AVERROR(EAGAIN)) {
                continue;
            }
            if (isKey) sentKeyPacket = true;
            if (avcodec_receive_frame(codecCtx, frame) == 0) {
                return acceptFrame();
            }
            // H.264/HEVC decoders with B-frame reordering may hold the single I-frame until drained.
            if (sentKeyPacket) {
                avcodec_send_packet(codecCtx, nullptr);
                if (avcodec_receive_frame(codecCtx, frame) == 0) {
                    avcodec_flush_buffers(codecCtx);
                    return acceptFrame();
                }
                avcodec_flush_buffers(codecCtx);
                sentKeyPacket = false;
            }
        }
        return false;
    };

    // Build evenly spaced seek targets (3..maxFrames keyframes across 5%..95% of duration).
    std::vector<int> targets;
    if (durationSec >= 2.0) {
        const int count = std::clamp(static_cast<int>(std::ceil(durationSec / 12.0)), 2, maxFrames);
        targets.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const double frac = (count == 1) ? 0.5 : (0.05 + 0.90 * (static_cast<double>(i) / static_cast<double>(count - 1)));
            const int t = static_cast<int>(std::floor(durationSec * frac));
            if (targets.empty() || t != targets.back()) {
                targets.push_back(t);
            }
        }
    } else {
        targets.push_back(0);
    }

    std::vector<DecodedVideoFrame> candidates;
    candidates.reserve(targets.size());
    int lastKeptTs = -1;

    for (int tSec : targets) {
        if (tSec > 0) {
            const int64_t seekTarget = av_rescale_q(static_cast<int64_t>(tSec) * AV_TIME_BASE,
                                                    AVRational{1, AV_TIME_BASE},
                                                    stream->time_base);
            av_seek_frame(fmtCtx, streamIdx, seekTarget, AVSEEK_FLAG_BACKWARD);
            avcodec_flush_buffers(codecCtx);
        }
        DecodedVideoFrame df;
        if (!decodeOneKeyframe(tSec, df)) {
            continue;
        }
        if (lastKeptTs >= 0 && std::abs(df.timestampSec - lastKeptTs) <= 1 && !candidates.empty()) {
            // Seek landed on the exact same keyframe as previous target -> skip duplicate
            if (meanL1Diff(df.rgb224.data(), candidates.back().rgb224.data(), kRgbBytes) < 10.0) {
                continue;
            }
        }
        lastKeptTs = df.timestampSec;
        candidates.push_back(std::move(df));
    }

    // Filter out pure black fade frames & static consecutive duplicates (always keep at least 1 frame!).
    for (auto &c : candidates) {
        const double bright = meanBrightness(c.rgb224.data(), kRgbBytes);
        if (bright < 10.0 && candidates.size() > 1) {
            continue;
        }
        if (!outFrames.empty() && meanL1Diff(c.rgb224.data(), outFrames.back().rgb224.data(), kRgbBytes) < 7.5) {
            continue;
        }
        outFrames.push_back(std::move(c));
    }
    if (outFrames.empty() && !candidates.empty()) {
        outFrames.push_back(std::move(candidates.front()));
    }

    cleanup();
    return !outFrames.empty();
}

#ifdef HAVE_TINYASR
struct SpeechChunk {
    int timestampSec = 0;
    QString text;
};

class TinyAsrRuntime
{
public:
    ~TinyAsrRuntime() { release(); }

    void release()
    {
        if (m_lid) {
            tinylid_free(m_lid);
            m_lid = nullptr;
        }
        if (m_models) {
            tinyasr_free(m_models);
            m_models = nullptr;
        }
    }

    bool ensureLoaded()
    {
        if (m_models) return true;
        if (m_attempted) return false;
        m_attempted = true;

        const std::filesystem::path dir = KdeInference::Engine::sharedModelsRoot() / "speech" / "tinyasr";
        const std::filesystem::path vadPath = dir / "silero_vad.onnx";
        if (!std::filesystem::exists(vadPath)) return false;

        // Pick first installed *.tzf model (prefer en-ru-uk.tzf if present).
        std::filesystem::path asrPath = dir / "en-ru-uk.tzf";
        if (!std::filesystem::exists(asrPath)) {
            std::error_code ec;
            for (const auto &ent : std::filesystem::directory_iterator(dir, ec)) {
                if (ent.is_regular_file() && ent.path().extension() == ".tzf") {
                    asrPath = ent.path();
                    break;
                }
            }
        }
        if (!std::filesystem::exists(asrPath)) return false;

        char err[512] = {};
        m_models = tinyasr_load_file(asrPath.c_str(), vadPath.c_str(), err, sizeof(err));
        if (!m_models) return false;

        tinyasr_set_threads(m_models, 4);

        const uint32_t lc = tinyasr_lang_count(m_models);
        for (uint32_t i = 0; i < lc; ++i) {
            if (const char *code = tinyasr_lang(m_models, i)) {
                if (!m_langList.empty()) m_langList.push_back(',');
                m_langList += code;
                m_langs.emplace_back(code);
            }
        }

        // Optional tinylid + Silero VAD for automatic language detection (en/ru/uk) and silence skip.
        const std::filesystem::path lidPath = dir / "tinylid.bin";
        if (std::filesystem::exists(lidPath)) {
            auto readBytes = [](const std::filesystem::path &p) -> std::vector<uint8_t> {
                std::ifstream f(p, std::ios::binary | std::ios::ate);
                if (!f.is_open()) return {};
                const auto sz = f.tellg();
                if (sz <= 0 || sz > 32 * 1024 * 1024) return {};
                std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
                f.seekg(0);
                f.read(reinterpret_cast<char *>(buf.data()), sz);
                return buf;
            };
            const auto lidBytes = readBytes(lidPath);
            if (!lidBytes.empty()) {
                m_lid = tinylid_load(lidBytes.data(), lidBytes.size());
                if (m_lid) {
                    tinylid_set_threads(m_lid, 2);
                    const auto vadBytes = readBytes(vadPath);
                    if (!vadBytes.empty()) {
                        tinylid_set_vad(m_lid, vadBytes.data(), vadBytes.size());
                    }
                }
            }
        }
        return true;
    }

    bool transcribeVideo(const QString &path, std::vector<SpeechChunk> &outChunks, int *durationSecOut = nullptr)
    {
        outChunks.clear();
        if (durationSecOut) *durationSecOut = 0;
        if (!ensureLoaded() || m_langs.empty()) return false;

        av_log_set_level(AV_LOG_QUIET);
        AVFormatContext *fmtCtx = nullptr;
        const QByteArray pathUtf8 = path.toUtf8();
        if (avformat_open_input(&fmtCtx, pathUtf8.constData(), nullptr, nullptr) < 0 || !fmtCtx) {
            return false;
        }

        AVCodecContext *codecCtx = nullptr;
        SwrContext *swrCtx = nullptr;
        AVFrame *frame = nullptr;
        AVPacket *pkt = nullptr;
        tinyasr_file *asrFile = nullptr;

        auto cleanup = [&]() {
            if (asrFile) tinyasr_file_free(asrFile);
            if (swrCtx) swr_free(&swrCtx);
            if (frame) av_frame_free(&frame);
            if (pkt) av_packet_free(&pkt);
            if (codecCtx) avcodec_free_context(&codecCtx);
            if (fmtCtx) avformat_close_input(&fmtCtx);
        };

        if (avformat_find_stream_info(fmtCtx, nullptr) < 0) {
            cleanup();
            return false;
        }
        if (durationSecOut && fmtCtx->duration > 0) {
            *durationSecOut = static_cast<int>(fmtCtx->duration / AV_TIME_BASE);
        }
        const AVCodec *codec = nullptr;
        const int streamIdx = av_find_best_stream(fmtCtx, AVMEDIA_TYPE_AUDIO, -1, -1, &codec, 0);
        if (streamIdx < 0 || !codec) {
            cleanup();
            return false;
        }

        codecCtx = avcodec_alloc_context3(codec);
        if (!codecCtx || avcodec_parameters_to_context(codecCtx, fmtCtx->streams[streamIdx]->codecpar) < 0
            || avcodec_open2(codecCtx, codec, nullptr) < 0
            || codecCtx->sample_rate <= 0) {
            cleanup();
            return false;
        }

        AVChannelLayout outLayout{};
        av_channel_layout_default(&outLayout, 1);
        if (swr_alloc_set_opts2(&swrCtx,
                                &outLayout, AV_SAMPLE_FMT_FLT, 16000,
                                &codecCtx->ch_layout, codecCtx->sample_fmt, codecCtx->sample_rate,
                                0, nullptr) < 0
            || !swrCtx || swr_init(swrCtx) < 0) {
            av_channel_layout_uninit(&outLayout);
            cleanup();
            return false;
        }
        av_channel_layout_uninit(&outLayout);

        frame = av_frame_alloc();
        pkt = av_packet_alloc();
        if (!frame || !pkt) {
            cleanup();
            return false;
        }

        // Accumulate speech segments in ~15-second buckets for precise Dolphin timestamp jump points!
        int curBucketStart = -1;
        QString curBucketText;
        auto flushBucket = [&]() {
            const QString clean = curBucketText.simplified();
            if (!clean.isEmpty() && curBucketStart >= 0) {
                outChunks.push_back(SpeechChunk{curBucketStart, clean});
            }
            curBucketStart = -1;
            curBucketText.clear();
        };

        auto consumeAsrJson = [&](const char *js) {
            if (!js || !*js) return;
            const QJsonArray arr = QJsonDocument::fromJson(QByteArray(js)).array();
            for (const QJsonValue &v : arr) {
                const QJsonObject w = v.toObject();
                const QString txt = w.value(QStringLiteral("text")).toString();
                if (txt.isEmpty() || txt == QLatin1String("\n") || txt == QLatin1String("\n\n")) continue;
                const int wStart = std::max(0, static_cast<int>(std::floor(w.value(QStringLiteral("start")).toDouble(0.0))));
                const bool join = w.value(QStringLiteral("join")).toBool(false);
                if (curBucketStart < 0) {
                    curBucketStart = wStart;
                } else if (wStart - curBucketStart >= 15 && !join && curBucketText.size() >= 24) {
                    flushBucket();
                    curBucketStart = wStart;
                }
                if (!curBucketText.isEmpty() && !join) {
                    curBucketText.append(QLatin1Char(' '));
                }
                curBucketText.append(txt);
            }
        };

        // Stream first ~35 seconds into a small probe buffer for automatic language detection (tinylid + VAD),
        // then stream remaining audio directly in 10-second chunks (~640 KB RAM!).
        constexpr std::size_t kProbeSamples = 16000 * 35;
        constexpr std::size_t kMaxSamples = 16000ULL * 1800ULL; // Cap at 30 minutes per video
        constexpr std::size_t kChunkSamples = 16000 * 10;

        std::vector<float> pcmBuf;
        pcmBuf.reserve(kProbeSamples);
        std::size_t totalSamples = 0;
        bool asrStarted = false;
        bool noSpeechDetected = false;

        auto startAsrWithBuffer = [&]() -> bool {
            if (asrStarted) return true;
            asrStarted = true;
            std::string chosenLang;
            if (m_lid && !pcmBuf.empty()) {
                char langBuf[32] = {};
                float prob = 0.0f;
                const int32_t det = tinylid_detect(m_lid, pcmBuf.data(), pcmBuf.size(),
                                                   m_langList.c_str(), langBuf, sizeof(langBuf), &prob);
                if (det == 0) {
                    // Silero VAD confirmed pure music/silence in the first 35s -> skip ASR cleanly!
                    noSpeechDetected = true;
                    return false;
                }
                if (det == 1 && langBuf[0] != '\0') {
                    chosenLang = langBuf;
                }
            }
            if (chosenLang.empty()) {
                const QString sysLang = QLocale::system().name().left(2).toLower();
                const std::string sysUtf8 = sysLang.toStdString();
                if (std::find(m_langs.begin(), m_langs.end(), sysUtf8) != m_langs.end()) {
                    chosenLang = sysUtf8;
                } else {
                    chosenLang = m_langs.front();
                }
            }

            char err[512] = {};
            asrFile = tinyasr_file_new(m_models, chosenLang.c_str(), 1 /* greedy fast */, err, sizeof(err));
            if (!asrFile) return false;

            // Context biasing from human-readable filename stem (boosts technical terms!).
            QString stem = QFileInfo(path).completeBaseName();
            stem.replace(QLatin1Char('_'), QLatin1Char(' '));
            stem.replace(QLatin1Char('-'), QLatin1Char(' '));
            const QByteArray stemUtf8 = stem.toUtf8();
            if (!stemUtf8.isEmpty()) {
                tinyasr_file_set_context(asrFile, stemUtf8.constData(), nullptr, nullptr, 1.2f);
            }

            for (std::size_t off = 0; off < pcmBuf.size(); off += kChunkSamples) {
                const std::size_t sz = std::min(kChunkSamples, pcmBuf.size() - off);
                tinyasr_file_push(asrFile, pcmBuf.data() + off, sz);
                while (const char *js = tinyasr_file_next(asrFile)) {
                    consumeAsrJson(js);
                }
            }
            pcmBuf.clear();
            return true;
        };

        std::vector<float> tmpOut;
        auto pushFrameAudio = [&](const AVFrame *f) {
            if (!f || f->nb_samples <= 0) return;
            const int64_t dstNb64 = av_rescale_rnd(
                swr_get_delay(swrCtx, codecCtx->sample_rate) + f->nb_samples,
                16000, codecCtx->sample_rate, AV_ROUND_UP);
            if (dstNb64 <= 0 || dstNb64 > 16000LL * 120LL) return;
            const int dstNb = static_cast<int>(dstNb64);
            tmpOut.resize(static_cast<std::size_t>(dstNb));
            uint8_t *outPlanes[1] = {reinterpret_cast<uint8_t *>(tmpOut.data())};
            const int got = swr_convert(swrCtx, outPlanes, dstNb,
                                        const_cast<const uint8_t **>(f->extended_data), f->nb_samples);
            if (got <= 0) return;
            totalSamples += static_cast<std::size_t>(got);
            pcmBuf.insert(pcmBuf.end(), tmpOut.begin(), tmpOut.begin() + got);

            if (!asrStarted && pcmBuf.size() >= kProbeSamples) {
                startAsrWithBuffer();
            } else if (asrStarted && asrFile && pcmBuf.size() >= kChunkSamples) {
                tinyasr_file_push(asrFile, pcmBuf.data(), pcmBuf.size());
                pcmBuf.clear();
                while (const char *js = tinyasr_file_next(asrFile)) {
                    consumeAsrJson(js);
                }
            }
        };

        constexpr int kMaxAudioPackets = 250000;
        int packetsRead = 0;
        while (totalSamples < kMaxSamples && !noSpeechDetected
               && packetsRead < kMaxAudioPackets
               && av_read_frame(fmtCtx, pkt) >= 0) {
            ++packetsRead;
            if (pkt->stream_index != streamIdx) {
                av_packet_unref(pkt);
                continue;
            }
            if (avcodec_send_packet(codecCtx, pkt) >= 0) {
                while (avcodec_receive_frame(codecCtx, frame) == 0) {
                    pushFrameAudio(frame);
                    av_frame_unref(frame);
                    if (totalSamples >= kMaxSamples || noSpeechDetected) break;
                }
            }
            av_packet_unref(pkt);
        }

        if (!noSpeechDetected) {
            if (!asrStarted) {
                startAsrWithBuffer();
            }
            if (asrFile) {
                if (!pcmBuf.empty()) {
                    tinyasr_file_push(asrFile, pcmBuf.data(), pcmBuf.size());
                    pcmBuf.clear();
                }
                tinyasr_file_finish(asrFile);
                while (const char *js = tinyasr_file_next(asrFile)) {
                    consumeAsrJson(js);
                }
            }
            flushBucket();
        }

        cleanup();
        return !outChunks.empty();
    }

private:
    bool m_attempted = false;
    tinyasr_models *m_models = nullptr;
    TinylidModel *m_lid = nullptr;
    std::string m_langList;
    std::vector<std::string> m_langs;
};
#endif
#endif
} // namespace

/// Isolated child worker process for image/video decoding, EXIF parsing, and SigLIP2 vision inference.
/// Reads JSON-line requests (`{"path":"...","media":"image"|"video","hash":"..."}` or `{"cmd":"quit"}`)
/// on stdin and emits compact JSON results on the dedicated original stdout fd.
int main(int argc, char **argv)
{
#ifdef __linux__
    ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
#endif
    const int protoFd = ::dup(STDOUT_FILENO);
    if (protoFd >= 0) {
        ::dup2(STDERR_FILENO, STDOUT_FILENO);
    }
    FILE *protoOut = (protoFd >= 0) ? ::fdopen(protoFd, "w") : stdout;
    if (!protoOut) {
        protoOut = stdout;
    }

    qputenv("QT_QPA_PLATFORM", "offscreen");
    QCoreApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("kde-visual-search-worker"));

    const int minSidePx = 128;
    SiglipEngine engine;
    {
        const QString localAiPath = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
            + QStringLiteral("/kde-local-airc");
        if (QFileInfo::exists(localAiPath)) {
            QSettings st(localAiPath, QSettings::IniFormat);
            SiglipConfig sc = engine.config();
            const QString prefDev = st.value(QStringLiteral("Inference/PreferredDevice"), QStringLiteral("auto"))
                                        .toString().trimmed().toLower();
            const QString prefBackend = st.value(QStringLiteral("Inference/PreferredBackend"), QStringLiteral("auto"))
                                            .toString().trimmed().toLower();
            if (!prefDev.isEmpty()) {
                sc.devicePreference = KdeInference::parseDeviceKind(prefDev.toStdString());
            }
            if (!prefBackend.isEmpty()) {
                sc.backendPreference = prefBackend.toStdString();
            }
            engine.setConfig(sc);
        }
    }
    TextEmbedder docEmbedder;
#if defined(HAVE_FFMPEG) && defined(HAVE_TINYASR)
    TinyAsrRuntime asrRuntime;
#endif

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) continue;
        if (line == "__QUIT__") break;

        QString path;
        QString media = QStringLiteral("image");
        QString providedHash;
        int64_t providedMtime = -1;
        int64_t providedSize = -1;
        bool enableAsr = true;

        if (!line.empty() && line.front() == '{') {
            const QJsonObject reqObj = QJsonDocument::fromJson(QByteArray(line.data(), static_cast<qsizetype>(line.size()))).object();
            if (reqObj.value(QStringLiteral("cmd")).toString() == QLatin1String("quit")) {
                break;
            }
            path = reqObj.value(QStringLiteral("path")).toString();
            const QString m = reqObj.value(QStringLiteral("media")).toString().trimmed().toLower();
            if (!m.isEmpty()) media = m;
            providedHash = reqObj.value(QStringLiteral("hash")).toString();
            if (reqObj.contains(QStringLiteral("mtime"))) providedMtime = reqObj.value(QStringLiteral("mtime")).toInteger(-1);
            if (reqObj.contains(QStringLiteral("size"))) providedSize = reqObj.value(QStringLiteral("size")).toInteger(-1);
            enableAsr = reqObj.value(QStringLiteral("asr")).toBool(true);
        } else {
            path = QString::fromUtf8(line.data(), static_cast<qsizetype>(line.size()));
        }

        if (path.isEmpty()) continue;

        QJsonObject res;
        res.insert(QStringLiteral("path"), path);
        res.insert(QStringLiteral("media"), media);

        int64_t fsize = providedSize;
        int64_t mtime = providedMtime;
        if (fsize < 0 || mtime < 0) {
            const QFileInfo fi(path);
            if (!fi.exists() || !fi.isFile() || !fi.isReadable()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("File unreadable"));
                emitJson(protoOut, res);
                continue;
            }
            fsize = fi.size();
            mtime = fi.lastModified().toSecsSinceEpoch();
        }
        res.insert(QStringLiteral("mtime"), static_cast<qint64>(mtime));
        res.insert(QStringLiteral("size"), static_cast<qint64>(fsize));

        if (media == QLatin1String("document")) {
            const auto modelInfo = TextEmbedder::resolveInstalledModel();
            if (!modelInfo.has_value()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), false);
                res.insert(QStringLiteral("fatalEnv"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("No document embedding model installed"));
                emitJson(protoOut, res);
                continue;
            }
            const QString docText = extractDocumentText(path);
            const auto chunks = chunkDocumentText(docText);
            if (chunks.empty()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("No extractable text in document"));
                emitJson(protoOut, res);
                continue;
            }
            QJsonArray chunksArr;
            std::string encErr;
            bool fatalEnv = false;
            for (const auto &ch : chunks) {
                const auto emb = docEmbedder.encodePassage(ch.text, &encErr);
                if (!emb.has_value()) {
                    if (encErr.find("not installed") != std::string::npos
                        || encErr.find("backend plugins") != std::string::npos) {
                        fatalEnv = true;
                        break;
                    }
                    continue;
                }
                const DocQuantizedEmbedding qemb = DocQuantizedEmbedding::quantize(*emb);
                QByteArray qBytes(reinterpret_cast<const char *>(qemb.q.data()),
                                  static_cast<qsizetype>(qemb.q.size()));
                QJsonObject co;
                co.insert(QStringLiteral("idx"), ch.chunkIdx);
                co.insert(QStringLiteral("snippet"), ch.snippet);
                co.insert(QStringLiteral("scale"), static_cast<double>(qemb.scale));
                co.insert(QStringLiteral("q"), QString::fromLatin1(qBytes.toBase64()));
                chunksArr.append(co);
            }
            if (fatalEnv) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), false);
                res.insert(QStringLiteral("fatalEnv"), true);
                res.insert(QStringLiteral("error"), QString::fromStdString(encErr));
                emitJson(protoOut, res);
                continue;
            }
            if (chunksArr.isEmpty()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QString::fromStdString(encErr.empty() ? "Failed encoding document chunks" : encErr));
                emitJson(protoOut, res);
                continue;
            }
            res.insert(QStringLiteral("ok"), true);
            res.insert(QStringLiteral("model"), QString::fromStdString(docEmbedder.modelId()));
            res.insert(QStringLiteral("chunks"), chunksArr);
            res.insert(QStringLiteral("rssMb"), currentRssMb());
            emitJson(protoOut, res);
            continue;
        }

        if (media == QLatin1String("audio")) {
#if defined(HAVE_FFMPEG) && defined(HAVE_TINYASR)
            if (!enableAsr) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), false);
                res.insert(QStringLiteral("fatalEnv"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("Audio speech indexing disabled"));
                emitJson(protoOut, res);
                continue;
            }
            std::vector<SpeechChunk> chunks;
            int durSec = 0;
            const bool transcribed = asrRuntime.transcribeVideo(path, chunks, &durSec);
            QJsonArray speechArr;
            if (transcribed) {
                for (const auto &sc : chunks) {
                    QJsonObject so;
                    so.insert(QStringLiteral("t"), sc.timestampSec);
                    so.insert(QStringLiteral("text"), sc.text);
                    speechArr.append(so);
                }
            }
            if (speechArr.isEmpty()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("No speech detected in audio"));
                emitJson(protoOut, res);
                continue;
            }
            res.insert(QStringLiteral("ok"), true);
            res.insert(QStringLiteral("w"), 0);
            res.insert(QStringLiteral("h"), 0);
            res.insert(QStringLiteral("durationSec"), durSec);
            res.insert(QStringLiteral("hash"), providedHash.isEmpty() ? computeFastFileHash(path, fsize) : providedHash);
            res.insert(QStringLiteral("speech"), speechArr);
            res.insert(QStringLiteral("rssMb"), currentRssMb());
            emitJson(protoOut, res);
#else
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), false);
            res.insert(QStringLiteral("fatalEnv"), true);
            res.insert(QStringLiteral("error"), QStringLiteral("Built without FFmpeg/TinyASR audio support"));
            emitJson(protoOut, res);
#endif
            continue;
        }

        if (media == QLatin1String("video")) {
#ifdef HAVE_FFMPEG
            std::vector<DecodedVideoFrame> frames;
            int durSec = 0, vw = 0, vh = 0;
            std::string decErr;
            if (!extractVideoKeyframes(path, 12, frames, durSec, vw, vh, decErr)) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QString::fromStdString(decErr));
                emitJson(protoOut, res);
                continue;
            }

            QJsonArray framesArr;
            for (const auto &df : frames) {
                std::string encErr;
                const auto emb = engine.encodeRgb224(df.rgb224.data(), 224 * 3, &encErr);
                if (!emb.has_value()) continue;
                const QuantizedEmbedding qemb = QuantizedEmbedding::quantize(*emb);
                QByteArray qBytes(reinterpret_cast<const char *>(qemb.q.data()), static_cast<qsizetype>(kEmbeddingDim));
                QJsonObject fo;
                fo.insert(QStringLiteral("t"), df.timestampSec);
                fo.insert(QStringLiteral("scale"), static_cast<double>(qemb.scale));
                fo.insert(QStringLiteral("q"), QString::fromLatin1(qBytes.toBase64()));
                framesArr.append(fo);
            }

            QJsonArray speechArr;
#ifdef HAVE_TINYASR
            if (enableAsr) {
                std::vector<SpeechChunk> chunks;
                if (asrRuntime.transcribeVideo(path, chunks)) {
                    for (const auto &sc : chunks) {
                        QJsonObject so;
                        so.insert(QStringLiteral("t"), sc.timestampSec);
                        so.insert(QStringLiteral("text"), sc.text);
                        speechArr.append(so);
                    }
                }
            }
#endif

            if (framesArr.isEmpty() && speechArr.isEmpty()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("Failed to encode any video keyframe or speech"));
                emitJson(protoOut, res);
                continue;
            }

            res.insert(QStringLiteral("ok"), true);
            res.insert(QStringLiteral("w"), vw);
            res.insert(QStringLiteral("h"), vh);
            res.insert(QStringLiteral("durationSec"), durSec);
            res.insert(QStringLiteral("hash"), providedHash.isEmpty() ? computeFastFileHash(path, fsize) : providedHash);
            res.insert(QStringLiteral("frames"), framesArr);
            if (!speechArr.isEmpty()) {
                res.insert(QStringLiteral("speech"), speechArr);
            }
            res.insert(QStringLiteral("visionDevice"), QString::fromStdString(engine.visionDevice()));
            res.insert(QStringLiteral("rssMb"), currentRssMb());
            emitJson(protoOut, res);
#else
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), false);
            res.insert(QStringLiteral("fatalEnv"), true);
            res.insert(QStringLiteral("error"), QStringLiteral("Built without FFmpeg support"));
            emitJson(protoOut, res);
#endif
            continue;
        }

        // Standard image path
        QImageReader reader(path);
        reader.setAutoTransform(true);
        const QSize sz = reader.size();
        int origW = 0;
        int origH = 0;
        if (sz.isValid()) {
            origW = sz.width();
            origH = sz.height();
            if (origW < minSidePx || origH < minSidePx
                || static_cast<qint64>(origW) * static_cast<qint64>(origH) > 60'000'000LL) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("Dimensions out of bounds"));
                emitJson(protoOut, res);
                continue;
            }
            if (origW > 224 || origH > 224) {
                reader.setScaledSize(QSize(224, 224));
            }
        }

        const QImage img = reader.read();
        if (img.isNull()) {
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), true);
            res.insert(QStringLiteral("error"), QStringLiteral("Decode failed"));
            emitJson(protoOut, res);
            continue;
        }
        if (origW == 0) {
            origW = img.width();
            origH = img.height();
            if (origW < minSidePx || origH < minSidePx) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("Image too small"));
                emitJson(protoOut, res);
                continue;
            }
        }

        std::string err;
        const auto emb = engine.encodeImage(img, &err);
        if (!emb.has_value()) {
            const bool fatalEnv = (err.find("not installed") != std::string::npos)
                || (err.find("backend plugins") != std::string::npos)
                || (err.find("Model file not found") != std::string::npos);
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), !fatalEnv);
            if (fatalEnv) {
                res.insert(QStringLiteral("fatalEnv"), true);
            }
            res.insert(QStringLiteral("error"), QString::fromStdString(err));
            emitJson(protoOut, res);
            continue;
        }

        const auto metaKind = classifyImageByMetadata(path);
        const PhotoKind kind = metaKind.has_value() ? *metaKind : engine.classifyEmbedding(*emb);
        const QuantizedEmbedding qemb = QuantizedEmbedding::quantize(*emb);
        const QString fastHash = providedHash.isEmpty() ? computeFastFileHash(path, fsize) : providedHash;

        QByteArray qBytes(reinterpret_cast<const char *>(qemb.q.data()), static_cast<qsizetype>(kEmbeddingDim));
        res.insert(QStringLiteral("ok"), true);
        res.insert(QStringLiteral("w"), origW);
        res.insert(QStringLiteral("h"), origH);
        res.insert(QStringLiteral("kind"), static_cast<int>(kind));
        res.insert(QStringLiteral("hash"), fastHash);
        res.insert(QStringLiteral("scale"), static_cast<double>(qemb.scale));
        res.insert(QStringLiteral("q"), QString::fromLatin1(qBytes.toBase64()));
        res.insert(QStringLiteral("visionDevice"), QString::fromStdString(engine.visionDevice()));
        res.insert(QStringLiteral("rssMb"), currentRssMb());
        emitJson(protoOut, res);
    }

    docEmbedder.releaseSession();
    engine.releaseAllSessions();
    if (protoOut != stdout) {
        std::fclose(protoOut);
    }
    return 0;
}
