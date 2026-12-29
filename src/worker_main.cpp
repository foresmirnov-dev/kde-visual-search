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
#include <QJsonDocument>
#include <QJsonObject>

#include <cstdio>
#include <iostream>
#include <string>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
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
} // namespace

/// Isolated child worker process for image decoding, EXIF parsing, and SigLIP2 vision inference.
/// Reads JSON-line requests (`{"path":"..."}` or `{"cmd":"quit"}`) on stdin and emits compact JSON
/// results on the dedicated original stdout fd (while redirecting fd 1 to stderr so stray driver/Qt
/// prints can never corrupt the IPC protocol).
int main(int argc, char **argv)
{
#ifdef __linux__
    ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
#endif
    // Isolate protocol stdout from any stray printf/std::cout inside OpenVINO/ORT/Qt plugins.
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
        if (line.empty()) {
            continue;
        }
        if (line == "__QUIT__") {
            break;
        }

        QString path;
        if (!line.empty() && line.front() == '{') {
            const QJsonObject reqObj = QJsonDocument::fromJson(QByteArray(line.data(), static_cast<qsizetype>(line.size()))).object();
            if (reqObj.value(QStringLiteral("cmd")).toString() == QLatin1String("quit")) {
                break;
            }
            path = reqObj.value(QStringLiteral("path")).toString();
        } else {
            path = QString::fromUtf8(line.data(), static_cast<qsizetype>(line.size()));
        }

        if (path.isEmpty()) {
            continue;
        }

        const QFileInfo fi(path);
        QJsonObject res;
        res.insert(QStringLiteral("path"), path);

        if (!fi.exists() || !fi.isFile() || !fi.isReadable()) {
            res.insert(QStringLiteral("ok"), false);
            res.insert(QStringLiteral("skip"), true);
            res.insert(QStringLiteral("error"), QStringLiteral("File unreadable"));
            emitJson(protoOut, res);
            continue;
        }

        const int64_t fsize = fi.size();
        const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
        res.insert(QStringLiteral("mtime"), static_cast<qint64>(mtime));
        res.insert(QStringLiteral("size"), static_cast<qint64>(fsize));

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
            if (origW > 384 || origH > 384) {
                reader.setScaledSize(sz.scaled(320, 320, Qt::KeepAspectRatio));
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
        const QString fastHash = computeFastFileHash(path, fsize);

        QByteArray qBytes(reinterpret_cast<const char *>(qemb.q.data()), static_cast<qsizetype>(kEmbeddingDim));
        res.insert(QStringLiteral("ok"), true);
        res.insert(QStringLiteral("w"), origW);
        res.insert(QStringLiteral("h"), origH);
        res.insert(QStringLiteral("kind"), static_cast<int>(kind));
        res.insert(QStringLiteral("hash"), fastHash);
        res.insert(QStringLiteral("scale"), static_cast<double>(qemb.scale));
        res.insert(QStringLiteral("q"), QString::fromLatin1(qBytes.toBase64()));
        res.insert(QStringLiteral("visionDevice"), QString::fromStdString(engine.visionDevice()));
        emitJson(protoOut, res);
    }

    engine.releaseAllSessions();
    if (protoOut != stdout) {
        std::fclose(protoOut);
    }
    return 0;
}
