/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "siglip_engine.h"

#include <QString>

#include <optional>

namespace KdeVisualSearch
{

/// Fast metadata-based PhotoKind detector using libexiv2 (EXIF/XMP/IPTC) + filename heuristics.
/// Returns std::nullopt when metadata is inconclusive so the caller can fall back to SigLIP2 zero-shot.
std::optional<PhotoKind> classifyImageByMetadata(const QString &filePath) noexcept;

} // namespace KdeVisualSearch
