/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "folder_advisor.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QStandardPaths>
#include <QTextStream>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace KdeVisualSearch
{

namespace
{

std::string toLowerAscii(std::string_view sv)
{
    std::string out(sv.size(), '\0');
    for (std::size_t i = 0; i < sv.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    return out;
}

std::string_view extOf(std::string_view name)
{
    const auto dot = name.rfind('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= name.size()) {
        return {};
    }
    return name.substr(dot + 1);
}

std::string_view stemOf(std::string_view name)
{
    const auto dot = name.rfind('.');
    if (dot == std::string_view::npos || dot == 0) {
        return name;
    }
    return name.substr(0, dot);
}

bool isStandardImageExt(std::string_view extLower)
{
    static const std::unordered_set<std::string_view> kExts = {
        "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "heic", "heif", "avif", "jxl",
    };
    return kExts.count(extLower) > 0;
}

bool isCameraRawExt(std::string_view extLower)
{
    static const std::unordered_set<std::string_view> kRaw = {
        "cr2", "cr3", "dng", "nef", "arw", "raf", "orf", "rw2",
    };
    return kRaw.count(extLower) > 0;
}

bool isVideoExt(std::string_view extLower)
{
    static const std::unordered_set<std::string_view> kVid = {
        "mp4", "mkv", "webm", "mov", "avi", "m4v",
    };
    return kVid.count(extLower) > 0;
}

bool isAudioExt(std::string_view extLower)
{
    static const std::unordered_set<std::string_view> kAud = {
        "ogg", "opus", "m4a", "mp3", "wav", "flac", "aac", "amr", "wma",
    };
    return kAud.count(extLower) > 0;
}

bool isDocumentExt(std::string_view extLower)
{
    static const std::unordered_set<std::string_view> kDocs = {
        "pdf", "md", "txt", "docx",
    };
    return kDocs.count(extLower) > 0;
}

bool isQaOrTempFileName(std::string_view fnameLower)
{
    return fnameLower.starts_with("qa_sheet")
        || fnameLower.starts_with("trim_strip")
        || fnameLower.starts_with("cut_strip")
        || fnameLower.starts_with("digikamtempfile.");
}

QString normalizeDirPath(QString path)
{
    path.replace(QStringLiteral("$HOME"), QDir::homePath());
    path = QDir::cleanPath(path);
    if (!path.endsWith(QLatin1Char('/'))) {
        path.append(QLatin1Char('/'));
    }
    return path;
}

bool isSkipDirName(const std::string &lower, QString &reasonOut, const std::string &origName)
{
    static const std::unordered_set<std::string_view> kSkipDirNames = {
        "node_modules", "bower_components", "site-packages", "dist-packages",
        "__pycache__", ".venv", "venv", ".git", ".cache", ".thumbnails", "thumbnails",
        "@eadir", "#recycle", "#snapshot", "$recycle.bin", "system volume information",
        "cmakefiles", ".mypy_cache", ".pytest_cache", ".ruff_cache", "lost+found",
        "proc", "sys", "dev", "run",
    };
    if (kSkipDirNames.count(lower) > 0) {
        reasonOut = QStringLiteral("System/code cache directory (%1)").arg(QString::fromUtf8(origName.data(), static_cast<qsizetype>(origName.size())));
        return true;
    }
    if (lower.ends_with(".photoslibrary") || lower.ends_with(".lrdata")
        || lower.ends_with(".lrlibrary") || lower.starts_with("appdata_")) {
        reasonOut = QStringLiteral("Application internal library/cache (%1)").arg(QString::fromUtf8(origName.data(), static_cast<qsizetype>(origName.size())));
        return true;
    }
    if (lower == "qa" || lower == "_sheets" || lower == "sheets"
        || lower == "trim_strips" || lower == "cut_strips"
        || lower == "_tmp_frames" || lower == "tmp_frames" || lower.ends_with("_qa")
        || lower == "tex" || lower.ends_with("_tex")
        || lower == "textures" || lower == "sprites" || lower == "icons") {
        reasonOut = QStringLiteral("Technical textures / QA contact sheets (%1)").arg(QString::fromUtf8(origName.data(), static_cast<qsizetype>(origName.size())));
        return true;
    }
    return false;
}

std::unordered_set<std::string> collectSiblingStems(const std::string &parentDir,
                                                    const char *siblingName,
                                                    bool videosMode)
{
    std::unordered_set<std::string> stems;
    const std::string sibPath = parentDir + "/" + siblingName;
    DIR *d = ::opendir(sibPath.c_str());
    if (!d) return stems;
    while (struct dirent *ent = ::readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        const std::string fnameLower = toLowerAscii(ent->d_name);
        const std::string_view ext = extOf(fnameLower);
        if (videosMode ? isVideoExt(ext) : (ext == "webp")) {
            stems.emplace(stemOf(fnameLower));
        }
    }
    ::closedir(d);
    return stems;
}

} // namespace

ScanSettings loadDefaultScanSettings()
{
    ScanSettings s;
    const QString home = QDir::homePath();
    for (const QString &rel : {
             QStringLiteral("Pictures"),
             QStringLiteral("Videos"),
             QStringLiteral("Downloads"),
             QStringLiteral("Documents"),
             QStringLiteral("Desktop"),
         }) {
        const QString p = home + QLatin1Char('/') + rel;
        if (QFileInfo::exists(p)) {
            s.includeFolders.push_back(p);
        }
    }

    const QString balooRc = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/baloofilerc");
    QFile f(balooRc);
    if (f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        QTextStream in(&f);
        bool inGeneral = true;
        QStringList customIncludes;
        while (!in.atEnd()) {
            const QString line = in.readLine().trimmed();
            if (line.startsWith(QLatin1Char('[')) && line.endsWith(QLatin1Char(']'))) {
                inGeneral = (line == QLatin1String("[General]"));
                continue;
            }
            if (!inGeneral) continue;
            if (line.startsWith(QLatin1String("exclude folders"))) {
                const auto eq = line.indexOf(QLatin1Char('='));
                if (eq > 0) {
                    const QString rhs = line.mid(eq + 1);
                    for (const QString &part : rhs.split(QLatin1Char(','), Qt::SkipEmptyParts)) {
                        const QString norm = normalizeDirPath(part.trimmed());
                        if (!norm.isEmpty()) {
                            s.excludeFolders.push_back(norm);
                        }
                    }
                }
            } else if (line.startsWith(QLatin1String("folders"))) {
                const auto eq = line.indexOf(QLatin1Char('='));
                if (eq > 0) {
                    const QString rhs = line.mid(eq + 1);
                    for (const QString &part : rhs.split(QLatin1Char(','), Qt::SkipEmptyParts)) {
                        QString clean = part.trimmed();
                        clean.replace(QStringLiteral("$HOME"), home);
                        clean = QDir::cleanPath(clean);
                        if (!clean.isEmpty() && clean != home && QFileInfo::exists(clean)) {
                            customIncludes.push_back(clean);
                        }
                    }
                }
            }
        }
        for (const QString &ci : customIncludes) {
            if (!s.includeFolders.contains(ci)) {
                s.includeFolders.push_back(ci);
            }
        }
    }
    return s;
}

AdvisorReport scanAndAdvise(const ScanSettings &settings)
{
    AdvisorReport report;
    std::unordered_set<std::string> seenFiles;
    std::unordered_set<std::string> seenDirs;

    std::vector<std::string> userExcludesUtf8;
    userExcludesUtf8.reserve(static_cast<std::size_t>(settings.excludeFolders.size()));
    for (const QString &ex : settings.excludeFolders) {
        userExcludesUtf8.push_back(normalizeDirPath(ex).toUtf8().toStdString());
    }

    static const QList<QByteArray> kQtSupportedFormats = QImageReader::supportedImageFormats();
    std::unordered_set<std::string> qtSupportedRaw;
    for (const QByteArray &fmt : kQtSupportedFormats) {
        qtSupportedRaw.insert(toLowerAscii(std::string_view(fmt.constData(), static_cast<std::size_t>(fmt.size()))));
    }

    auto recordSkippedDir = [&](const std::string &dirUtf8, const QString &skipReason, const std::string &dirLower) {
        const QString dirQ = QString::fromUtf8(dirUtf8.data(), static_cast<qsizetype>(dirUtf8.size()));
        report.skippedDirs.push_back(FolderDecision{dirQ, false, skipReason, 0});
        const bool safeForBalooExclude =
            skipReason.startsWith(QLatin1String("CMake build"))
            || skipReason.startsWith(QLatin1String("Cache directory"))
            || dirLower.ends_with("_tex")
            || dirLower == "trim_strips"
            || dirLower == "cut_strips"
            || dirLower.ends_with("_qa");
        if (safeForBalooExclude) {
            const std::string withSlash = (!dirUtf8.empty() && dirUtf8.back() == '/') ? dirUtf8 : (dirUtf8 + "/");
            bool alreadyCovered = false;
            for (const std::string &ex : userExcludesUtf8) {
                if (withSlash.starts_with(ex)) {
                    alreadyCovered = true;
                    break;
                }
            }
            if (!alreadyCovered) {
                report.recommendedBalooExcludes.push_back(QString::fromUtf8(withSlash.data(), static_cast<qsizetype>(withSlash.size())));
            }
        }
    };

    for (const QString &root : settings.includeFolders) {
        const std::string cleanRoot = QDir::cleanPath(root).toUtf8().toStdString();
        struct stat rootSt {};
        if (::stat(cleanRoot.c_str(), &rootSt) != 0 || !S_ISDIR(rootSt.st_mode)) {
            continue;
        }

        // Stack stores (dirPath, parentHasBuildManifest) to eliminate redundant parent stat() calls.
        std::vector<std::pair<std::string, uint8_t>> stack;
        stack.emplace_back(cleanRoot, 0);

        while (!stack.empty()) {
            auto [dirPath, parentFlags] = std::move(stack.back());
            stack.pop_back();
            if (!seenDirs.insert(dirPath).second) {
                continue;
            }

            const std::string withSlash = (!dirPath.empty() && dirPath.back() == '/') ? dirPath : (dirPath + "/");
            bool excludedByBaloo = false;
            for (const std::string &ex : userExcludesUtf8) {
                if (withSlash.starts_with(ex)) {
                    excludedByBaloo = true;
                    break;
                }
            }
            const auto slashPos = dirPath.rfind('/');
            const std::string dirName = (slashPos == std::string::npos) ? dirPath : dirPath.substr(slashPos + 1);
            const std::string dirLower = toLowerAscii(dirName);

            if (excludedByBaloo) {
                recordSkippedDir(dirPath, QStringLiteral("Excluded in baloofilerc"), dirLower);
                continue;
            }

            QString nameSkipReason;
            if (isSkipDirName(dirLower, nameSkipReason, dirName)) {
                recordSkippedDir(dirPath, nameSkipReason, dirLower);
                continue;
            }

            // Build output detection via parent flags (0 extra stat calls!).
            // bit 0 = Cargo.toml, bit 1 = package.json/CMakeLists.txt/pyproject.toml
            if (dirLower == "target" && (parentFlags & 1U)) {
                recordSkippedDir(dirPath, QStringLiteral("Rust Cargo build target directory"), dirLower);
                continue;
            }
            if ((dirLower == "build" || dirLower == "dist") && (parentFlags & 2U)) {
                recordSkippedDir(dirPath, QStringLiteral("Software build output directory"), dirLower);
                continue;
            }

            DIR *d = ::opendir(dirPath.c_str());
            if (!d) continue;
            const int dfd = ::dirfd(d);

            // Single POSIX readdir pass collects directory markers, child dirs, and candidate file names
            // WITHOUT calling stat() on irrelevant files (code, docs, binaries, etc.).
            bool hasCacheTag = false;
            bool hasCmakeCache = false;
            bool hasLinkedGitFile = false;
            uint8_t myBuildFlags = 0;

            std::vector<std::string> childDirs;
            struct PendingEntry {
                std::string name;
                std::string lower;
                std::string ext;
                bool isVideo;
                bool isRaw;
                bool isAudio;
                bool isDoc;
            };
            std::vector<PendingEntry> pendingFiles;
            std::unordered_set<std::string> processedStems;

            while (struct dirent *ent = ::readdir(d)) {
                const char *cname = ent->d_name;
                if (cname[0] == '.' && (cname[1] == '\0' || (cname[1] == '.' && cname[2] == '\0'))) {
                    continue;
                }

                // Check hidden/special markers in the same readdir pass!
                if (std::strcmp(cname, "CACHEDIR.TAG") == 0
                    || std::strcmp(cname, ".nomedia") == 0
                    || std::strcmp(cname, ".noindex") == 0) {
                    hasCacheTag = true;
                    break;
                }
                if (std::strcmp(cname, "CMakeCache.txt") == 0) {
                    hasCmakeCache = true;
                    break;
                }
                if (std::strcmp(cname, ".git") == 0) {
                    if (ent->d_type == DT_REG) {
                        hasLinkedGitFile = true;
                        break;
                    }
                    if (ent->d_type == DT_UNKNOWN) {
                        struct stat gst {};
                        if (::fstatat(dfd, cname, &gst, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(gst.st_mode)) {
                            hasLinkedGitFile = true;
                            break;
                        }
                    }
                    continue;
                }
                if (std::strcmp(cname, "Cargo.toml") == 0) {
                    myBuildFlags |= 1U;
                    continue;
                }
                if (std::strcmp(cname, "package.json") == 0
                    || std::strcmp(cname, "CMakeLists.txt") == 0
                    || std::strcmp(cname, "pyproject.toml") == 0) {
                    myBuildFlags |= 2U;
                    continue;
                }

                // Skip hidden files and hidden directories (`.git`, `.cache`, etc.)
                if (cname[0] == '.') {
                    continue;
                }

                unsigned char dtype = ent->d_type;
                if (dtype == DT_LNK) {
                    continue; // Match QDir::NoSymLinks
                }

                const std::string_view sv(cname);
                if (dtype == DT_DIR) {
                    childDirs.emplace_back(sv);
                    continue;
                }

                // Check extension BEFORE calling stat() when DT_REG or DT_UNKNOWN!
                if (dtype == DT_REG) {
                    const std::string lower = toLowerAscii(sv);
                    const std::string_view extSv = extOf(lower);
                    const bool stdImg = isStandardImageExt(extSv);
                    const bool rawImg = !stdImg && isCameraRawExt(extSv);
                    const bool vid = !stdImg && !rawImg && isVideoExt(extSv);
                    const bool aud = !stdImg && !rawImg && !vid && isAudioExt(extSv);
                    const bool doc = settings.collectDocuments && !stdImg && !rawImg && !vid && !aud
                        && report.candidateDocuments.size() < settings.maxDocumentsPerScan
                        && isDocumentExt(extSv);
                    if (!stdImg && !rawImg && !vid && !aud && !doc) {
                        continue;
                    }
                    if (isQaOrTempFileName(lower)) {
                        ++report.skippedQaFiles;
                        continue;
                    }
                    if (stdImg) {
                        processedStems.emplace(stemOf(lower));
                    }
                    pendingFiles.push_back(PendingEntry{std::string(sv), lower, std::string(extSv), vid, rawImg, aud, doc});
                } else if (dtype == DT_UNKNOWN) {
                    struct stat st {};
                    if (::fstatat(dfd, cname, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
                    if (S_ISDIR(st.st_mode)) {
                        childDirs.emplace_back(sv);
                    } else if (S_ISREG(st.st_mode)) {
                        const std::string lower = toLowerAscii(sv);
                        const std::string_view extSv = extOf(lower);
                        const bool stdImg = isStandardImageExt(extSv);
                        const bool rawImg = !stdImg && isCameraRawExt(extSv);
                        const bool vid = !stdImg && !rawImg && isVideoExt(extSv);
                        const bool aud = !stdImg && !rawImg && !vid && isAudioExt(extSv);
                        const bool doc = settings.collectDocuments && !stdImg && !rawImg && !vid && !aud
                            && report.candidateDocuments.size() < settings.maxDocumentsPerScan
                            && isDocumentExt(extSv);
                        if (!stdImg && !rawImg && !vid && !aud && !doc) continue;
                        if (isQaOrTempFileName(lower)) {
                            ++report.skippedQaFiles;
                            continue;
                        }
                        if (stdImg) {
                            processedStems.emplace(stemOf(lower));
                        }
                        pendingFiles.push_back(PendingEntry{std::string(sv), lower, std::string(extSv), vid, rawImg, aud, doc});
                    }
                }
            }

            if (hasCacheTag) {
                ::closedir(d);
                recordSkippedDir(dirPath, QStringLiteral("Cache directory (CACHEDIR.TAG)"), dirLower);
                continue;
            }
            if (hasCmakeCache) {
                ::closedir(d);
                recordSkippedDir(dirPath, QStringLiteral("CMake build directory"), dirLower);
                continue;
            }
            if (hasLinkedGitFile) {
                ::closedir(d);
                recordSkippedDir(dirPath, QStringLiteral("Linked git worktree (deduplicated)"), dirLower);
                continue;
            }

            // Push subdirectories in reverse lexical order so stack pops in lexical order.
            std::sort(childDirs.begin(), childDirs.end());
            for (auto it = childDirs.rbegin(); it != childDirs.rend(); ++it) {
                stack.emplace_back(withSlash + *it, myBuildFlags);
            }

            // Per-file deduplication for `raw/` alongside sibling `../webp/` (images) or `../ready/` (videos).
            std::unordered_set<std::string> siblingWebpStems;
            std::unordered_set<std::string> siblingReadyVideoStems;
            if (dirLower == "raw" && slashPos != std::string::npos && !pendingFiles.empty()) {
                const std::string parentDir = dirPath.substr(0, slashPos);
                siblingWebpStems = collectSiblingStems(parentDir, "webp", false);
                siblingReadyVideoStems = collectSiblingStems(parentDir, "ready", true);
            }

            for (const auto &pe : pendingFiles) {
                const std::string stemLower(stemOf(pe.lower));
                if (pe.isVideo) {
                    // Skip yt-dlp intermediate stream fragments like `video.raw.f605.mp4` or `clip.f251.webm`.
                    const auto lastDot = stemLower.rfind('.');
                    if (lastDot != std::string::npos && lastDot + 2 < stemLower.size() && stemLower[lastDot + 1] == 'f') {
                        bool allDigits = true;
                        for (std::size_t k = lastDot + 2; k < stemLower.size(); ++k) {
                            if (stemLower[k] < '0' || stemLower[k] > '9') {
                                allDigits = false;
                                break;
                            }
                        }
                        if (allDigits) {
                            ++report.skippedRawDuplicates;
                            continue;
                        }
                    }
                    if (!siblingReadyVideoStems.empty()) {
                        std::string strippedStem = stemLower;
                        if (strippedStem.ends_with("-raw") || strippedStem.ends_with("_raw")) {
                            strippedStem.resize(strippedStem.size() - 4);
                        }
                        if (siblingReadyVideoStems.count(stemLower) > 0
                            || siblingReadyVideoStems.count(strippedStem) > 0) {
                            ++report.skippedRawDuplicates;
                            continue;
                        }
                    }
                } else {
                    if (!siblingWebpStems.empty() && siblingWebpStems.count(stemLower) > 0) {
                        ++report.skippedRawDuplicates;
                        continue;
                    }
                    if (pe.isRaw) {
                        if (processedStems.count(stemLower) > 0) {
                            ++report.skippedRawDuplicates;
                            continue;
                        }
                        if (qtSupportedRaw.count(pe.ext) == 0) {
                            continue;
                        }
                    }
                }

                struct stat st {};
                if (::fstatat(dfd, pe.name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode)) {
                    continue;
                }
                const int64_t fsize = static_cast<int64_t>(st.st_size);
                const int64_t mtime = static_cast<int64_t>(st.st_mtim.tv_sec);

                if (pe.isVideo) {
                    if (fsize < settings.minVideoSizeBytes || fsize > settings.maxVideoSizeBytes) {
                        continue;
                    }
                } else if (pe.isAudio) {
                    if (fsize < settings.minAudioSizeBytes || fsize > settings.maxAudioSizeBytes) {
                        continue;
                    }
                } else if (pe.isDoc) {
                    if (fsize < settings.minDocSizeBytes || fsize > settings.maxDocSizeBytes) {
                        continue;
                    }
                    if (report.candidateDocuments.size() >= settings.maxDocumentsPerScan) {
                        continue;
                    }
                } else {
                    if (fsize <= 0 || fsize > settings.maxFileSizeBytes) {
                        continue;
                    }
                }

                const std::string fullUtf8 = withSlash + pe.name;
                if (!seenFiles.insert(fullUtf8).second) {
                    continue;
                }
                const QString fullQ = QString::fromUtf8(fullUtf8.data(), static_cast<qsizetype>(fullUtf8.size()));
                if (pe.isVideo) {
                    report.candidateVideos.push_back(CandidateFile{fullQ, mtime, fsize});
                } else if (pe.isAudio) {
                    report.candidateAudio.push_back(CandidateFile{fullQ, mtime, fsize});
                } else if (pe.isDoc) {
                    report.candidateDocuments.push_back(CandidateFile{fullQ, mtime, fsize});
                } else {
                    report.candidateImages.push_back(fullQ);
                    report.candidateImageFiles.push_back(CandidateFile{fullQ, mtime, fsize});
                }
            }

            ::closedir(d);
        }
    }

    std::sort(report.recommendedBalooExcludes.begin(), report.recommendedBalooExcludes.end());
    report.recommendedBalooExcludes.erase(
        std::unique(report.recommendedBalooExcludes.begin(), report.recommendedBalooExcludes.end()),
        report.recommendedBalooExcludes.end());
    QStringList collapsed;
    for (const QString &p : report.recommendedBalooExcludes) {
        if (collapsed.isEmpty() || !p.startsWith(collapsed.back())) {
            collapsed.push_back(p);
        }
    }
    report.recommendedBalooExcludes = std::move(collapsed);

    std::sort(report.candidateImages.begin(), report.candidateImages.end());
    std::sort(report.candidateImageFiles.begin(), report.candidateImageFiles.end(),
              [](const CandidateFile &a, const CandidateFile &b) { return a.path < b.path; });
    std::sort(report.candidateVideos.begin(), report.candidateVideos.end(),
              [](const CandidateFile &a, const CandidateFile &b) { return a.path < b.path; });
    return report;
}

std::vector<QString> collectImageFiles(const ScanSettings &settings)
{
    return scanAndAdvise(settings).candidateImages;
}

QString computeFastFileHash(const QString &filePath, qint64 fileSize)
{
    QFile f(filePath);
    if (!f.open(QIODevice::ReadOnly)) {
        return {};
    }
    QCryptographicHash hasher(QCryptographicHash::Sha256);
    constexpr qint64 kHeadBytes = 1024LL * 1024LL; // 1 MiB head (as in rclip)
    constexpr qint64 kTailBytes = 1024LL;          // 1 KiB tail

    const QByteArray head = f.read(kHeadBytes);
    hasher.addData(head);
    if (fileSize > kHeadBytes) {
        const qint64 tailPos = std::max<qint64>(kHeadBytes, fileSize - kTailBytes);
        if (f.seek(tailPos)) {
            hasher.addData(f.read(kTailBytes));
        }
    }
    hasher.addData(QByteArrayView(reinterpret_cast<const char *>(&fileSize), sizeof(fileSize)));
    return QString::fromLatin1(hasher.result().toHex());
}

} // namespace KdeVisualSearch
