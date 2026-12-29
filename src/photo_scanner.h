/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QString>
#include <QStringList>

#include <vector>

namespace KdeVisualSearch
{

struct ScanSettings {
    QStringList includeFolders;
    QStringList excludeFolders;
    int minSidePx = 128;
    qint64 maxFileSizeBytes = 40LL * 1024 * 1024;
};

/// Reads default photo folders + respects user's Baloo exclude folders (~/.config/baloofilerc).
ScanSettings loadDefaultScanSettings();

/// Collects candidate image paths recursively, respecting exclusions and skipping hidden/cache directories.
std::vector<QString> collectImageFiles(const ScanSettings &settings);

} // namespace KdeVisualSearch
