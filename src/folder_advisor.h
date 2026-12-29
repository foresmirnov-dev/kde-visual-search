/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QString>
#include <QStringList>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace KdeVisualSearch
{

struct CandidateFile {
    QString path;
    int64_t mtime = 0;
    int64_t size = 0;
};

struct FolderDecision {
    QString path;
    bool included = true;
    QString reason;
    std::size_t imageCount = 0;
};

struct AdvisorReport {
    std::vector<FolderDecision> skippedDirs;
    std::vector<QString> candidateImages;
    std::vector<CandidateFile> candidateImageFiles;
    std::vector<CandidateFile> candidateVideos;
    std::vector<CandidateFile> candidateAudio;
    std::vector<CandidateFile> candidateDocuments;
    std::size_t skippedRawDuplicates = 0;
    std::size_t skippedQaFiles = 0;
    QStringList recommendedBalooExcludes;
};

struct ScanSettings {
    QStringList includeFolders;
    QStringList excludeFolders;
    int minSidePx = 128;
    qint64 maxFileSizeBytes = 40LL * 1024 * 1024;
    qint64 minVideoSizeBytes = 16LL * 1024;
    qint64 maxVideoSizeBytes = 10LL * 1024 * 1024 * 1024;
    qint64 minAudioSizeBytes = 4LL * 1024;
    qint64 maxAudioSizeBytes = 500LL * 1024 * 1024;
    bool collectDocuments = false;
    qint64 minDocSizeBytes = 16;
    qint64 maxDocSizeBytes = 50LL * 1024 * 1024;
    std::size_t maxDocumentsPerScan = 2000;
};

/// Reads default user content folders + respects ~/.config/baloofilerc exclude folders.
ScanSettings loadDefaultScanSettings();

/// Fast POSIX directory profiler: detects CACHEDIR.TAG, code/build repos, linked git worktrees,
/// NAS/library caches, QA contact sheets, cut_strips/trim_strips, 3D texture packs, and raw/webp or raw/ready duplicates.
AdvisorReport scanAndAdvise(const ScanSettings &settings);

/// Convenience wrapper returning only candidate image paths.
std::vector<QString> collectImageFiles(const ScanSettings &settings);

/// Fast head+tail file hash (SHA-256 of first 1 MiB + last 1 KiB + file size) for O(1) rename/copy dedup.
QString computeFastFileHash(const QString &filePath, qint64 fileSize);

} // namespace KdeVisualSearch
