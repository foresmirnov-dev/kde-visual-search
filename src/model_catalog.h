/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QString>
#include <QVector>

#include <cstdint>
#include <filesystem>

namespace KdeVisualSearch
{

struct ModelPackStatus {
    QString id;              // "siglip2", "tinyasr", "ppocr", "doc_embed"
    QString name;            // Human-readable name (e.g. "SigLIP 2 Vision/Text")
    bool installed = false;
    bool required = false;
    bool downloadable = true;
    QString downloadArg;     // e.g. "--vision", "--speech", "--docs", ""
    qint64 installedBytes = 0;
    qint64 estimatedBytes = 0;
    QString installedPath;
};

struct ModelCatalogSummary {
    QVector<ModelPackStatus> packs;
    bool anyRequiredMissing = false;
    bool anyDownloadableMissing = false;
};

/// Resolves the shared XDG data root for AI models (`${XDG_DATA_HOME:-~/.local/share}/ai-models`).
std::filesystem::path resolveAiModelsRoot();

/// Inspects installed local AI model packs under the given XDG generic data dir (defaults to XDG_DATA_HOME).
ModelCatalogSummary inspectLocalModels(const std::filesystem::path &genericDataDir = {});

/// Locates the installed `download-models.sh` helper script.
QString resolveDownloadModelsScript(const QString &extraSearchDir = {});

} // namespace KdeVisualSearch
