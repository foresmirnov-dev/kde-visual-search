/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "model_catalog.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>

namespace fs = std::filesystem;

namespace KdeVisualSearch
{

namespace
{
bool isRegularFile(const fs::path &p)
{
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

qint64 sumDirectoryBytes(const fs::path &dir)
{
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) return 0;
    qint64 total = 0;
    for (const auto &ent : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code fec;
        if (ent.is_regular_file(fec) && !fec) {
            const auto sz = ent.file_size(fec);
            if (!fec) total += static_cast<qint64>(sz);
        }
    }
    return total;
}

fs::path resolveGenericDataDir(const fs::path &overrideDir)
{
    if (!overrideDir.empty()) return overrideDir;
    const QByteArray envXdg = qgetenv("XDG_DATA_HOME");
    if (!envXdg.isEmpty()) {
        return fs::path(QString::fromLocal8Bit(envXdg).toStdString());
    }
    const QString loc = QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation);
    if (!loc.isEmpty()) {
        return fs::path(loc.toStdString());
    }
    return fs::path(QDir::homePath().toStdString()) / ".local" / "share";
}
} // namespace

fs::path resolveAiModelsRoot()
{
    return resolveGenericDataDir({}) / "ai-models";
}

ModelCatalogSummary inspectLocalModels(const fs::path &genericDataDir)
{
    const fs::path dataRoot = resolveGenericDataDir(genericDataDir);
    const fs::path modelsRoot = dataRoot / "ai-models";

    ModelCatalogSummary out;

    // 1. SigLIP 2 Vision/Text (required for visual photo/video search)
    {
        ModelPackStatus pack;
        pack.id = QStringLiteral("siglip2");
        pack.name = QStringLiteral("SigLIP 2 Vision/Text");
        pack.required = true;
        pack.downloadable = true;
        pack.downloadArg = QStringLiteral("--vision");
        pack.estimatedBytes = 750LL * 1024 * 1024;

        const fs::path dir = modelsRoot / "vision" / "siglip2-base";
        const bool hasVision = isRegularFile(dir / "vision_model_fp16.onnx")
            || isRegularFile(dir / "vision_model_int8.onnx")
            || isRegularFile(dir / "vision_model.onnx");
        const bool hasText = isRegularFile(dir / "text_model_fp16.onnx")
            || isRegularFile(dir / "text_model_int8.onnx")
            || isRegularFile(dir / "text_model.onnx");
        const bool hasTok = isRegularFile(dir / "tokenizer.json");

        pack.installed = hasVision && hasText && hasTok;
        if (pack.installed) {
            pack.installedBytes = sumDirectoryBytes(dir);
            pack.installedPath = QString::fromStdString(dir.string());
        }
        out.packs.push_back(std::move(pack));
    }

    // 2. TinyASR Speech (video/audio spoken speech indexing)
    {
        ModelPackStatus pack;
        pack.id = QStringLiteral("tinyasr");
        pack.name = QStringLiteral("TinyASR Speech");
        pack.required = false;
        pack.downloadable = true;
        pack.downloadArg = QStringLiteral("--speech");
        pack.estimatedBytes = 45LL * 1024 * 1024;

        const fs::path dir = modelsRoot / "speech" / "tinyasr";
        const bool hasVad = isRegularFile(dir / "silero_vad.onnx");
        bool hasTzf = false;
        std::error_code ec;
        if (fs::is_directory(dir, ec) && !ec) {
            for (const auto &ent : fs::directory_iterator(dir, ec)) {
                if (ec) break;
                if (ent.is_regular_file() && ent.path().extension() == ".tzf") {
                    hasTzf = true;
                    break;
                }
            }
        }
        pack.installed = hasVad && hasTzf;
        if (pack.installed) {
            pack.installedBytes = sumDirectoryBytes(dir);
            pack.installedPath = QString::fromStdString(dir.string());
        }
        out.packs.push_back(std::move(pack));
    }

    // 3. PP-OCR (local text recognition inside images & scanned PDFs)
    {
        ModelPackStatus pack;
        pack.id = QStringLiteral("ppocr");
        pack.name = QStringLiteral("PP-OCR");
        pack.required = false;
        pack.downloadable = false;
        pack.estimatedBytes = 45LL * 1024 * 1024;

        const fs::path dir = modelsRoot / "ocr";
        bool hasDet = false;
        bool hasRec = false;
        std::error_code ec;
        if (fs::is_directory(dir, ec) && !ec) {
            for (const auto &ent : fs::directory_iterator(dir, ec)) {
                if (ec) break;
                if (!ent.is_regular_file() || ent.path().extension() != ".onnx") continue;
                const std::string fname = ent.path().filename().string();
                if (fname.find("det") != std::string::npos) hasDet = true;
                if (fname.find("rec") != std::string::npos) hasRec = true;
            }
        }
        pack.installed = hasDet && hasRec;
        if (pack.installed) {
            pack.installedBytes = sumDirectoryBytes(dir);
            pack.installedPath = QString::fromStdString(dir.string());
        }
        out.packs.push_back(std::move(pack));
    }

    // 4. Document Embeddings (multilingual-e5-small or bge-m3 for semantic doc_chunks)
    {
        ModelPackStatus pack;
        pack.id = QStringLiteral("doc_embed");
        pack.name = QStringLiteral("Document Embeddings");
        pack.required = false;
        pack.downloadable = true;
        pack.downloadArg = QStringLiteral("--docs");
        pack.estimatedBytes = 135LL * 1024 * 1024;

        const std::array<std::pair<fs::path, std::vector<const char *>>, 3> candidates = {{
            {modelsRoot / "embeddings" / "multilingual-e5-small", {"model.onnx", "model_int8.onnx"}},
            {modelsRoot / "embeddings" / "bge-m3", {"openvino_model.xml", "model.onnx", "model_int8.onnx"}},
            {dataRoot / "npu-ai-server" / "models" / "bge-m3-int8-ov", {"openvino_model.xml"}},
        }};

        for (const auto &[dir, modelNames] : candidates) {
            if (!isRegularFile(dir / "tokenizer.json")) continue;
            bool hasModel = false;
            for (const char *mn : modelNames) {
                if (isRegularFile(dir / mn)) {
                    hasModel = true;
                    break;
                }
            }
            if (hasModel) {
                pack.installed = true;
                pack.installedBytes = sumDirectoryBytes(dir);
                pack.installedPath = QString::fromStdString(dir.string());
                break;
            }
        }
        out.packs.push_back(std::move(pack));
    }

    for (const auto &p : out.packs) {
        if (!p.installed && p.required) {
            out.anyRequiredMissing = true;
        }
        if (!p.installed && p.downloadable) {
            out.anyDownloadableMissing = true;
        }
    }
    return out;
}

QString resolveDownloadModelsScript(const QString &extraSearchDir)
{
    QStringList candidates;
    if (!extraSearchDir.isEmpty()) {
        candidates.push_back(QDir(extraSearchDir).filePath(QStringLiteral("download-models.sh")));
    }

    const QString located = QStandardPaths::locate(QStandardPaths::GenericDataLocation,
                                                   QStringLiteral("kde-visual-search/download-models.sh"));
    if (!located.isEmpty()) {
        candidates.push_back(located);
    }

    // Standard user/system install prefixes even when XDG_DATA_HOME is overridden for isolated testing.
    candidates.push_back(QDir::homePath() + QStringLiteral("/.local/share/kde-visual-search/download-models.sh"));
    candidates.push_back(QStringLiteral("/usr/local/share/kde-visual-search/download-models.sh"));
    candidates.push_back(QStringLiteral("/usr/share/kde-visual-search/download-models.sh"));

    if (auto *app = QCoreApplication::instance()) {
        const QString appDir = app->applicationDirPath();
        candidates.push_back(QDir(appDir).filePath(QStringLiteral("../share/kde-visual-search/download-models.sh")));
        candidates.push_back(QDir(appDir).filePath(QStringLiteral("../scripts/download-models.sh")));
        candidates.push_back(QDir(appDir).filePath(QStringLiteral("scripts/download-models.sh")));
    }

    for (const QString &c : candidates) {
        const QFileInfo fi(c);
        if (fi.exists() && fi.isFile() && fi.isReadable()) {
            return fi.absoluteFilePath();
        }
    }
    return {};
}

} // namespace KdeVisualSearch
