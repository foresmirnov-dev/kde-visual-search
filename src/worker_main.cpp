/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "exif_classifier.h"
#include "folder_advisor.h"
#include "siglip_engine.h"

#include <QByteArray>
#include <QCoreApplication>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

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
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libswscale/swscale.h>
}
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

    outWidth = codecCtx->width;
    outHeight = codecCtx->height;
    if (outWidth <= 0 || outHeight <= 0 || outWidth > 16384 || outHeight > 16384) {
        errorOut = "Invalid video dimensions";
        cleanup();
        return false;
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

            if (framesArr.isEmpty()) {
                res.insert(QStringLiteral("ok"), false);
                res.insert(QStringLiteral("skip"), true);
                res.insert(QStringLiteral("error"), QStringLiteral("Failed to encode any video keyframe"));
                emitJson(protoOut, res);
                continue;
            }

            res.insert(QStringLiteral("ok"), true);
            res.insert(QStringLiteral("w"), vw);
            res.insert(QStringLiteral("h"), vh);
            res.insert(QStringLiteral("durationSec"), durSec);
            res.insert(QStringLiteral("hash"), providedHash.isEmpty() ? computeFastFileHash(path, fsize) : providedHash);
            res.insert(QStringLiteral("frames"), framesArr);
            res.insert(QStringLiteral("visionDevice"), QString::fromStdString(engine.visionDevice()));
            res.insert(QStringLiteral("rssMb"), currentRssMb());
            emitJson(protoOut, res);
#else
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), true);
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
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), true);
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

    engine.releaseAllSessions();
    if (protoOut != stdout) {
        std::fclose(protoOut);
    }
    return 0;
}
