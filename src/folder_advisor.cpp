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
#include <set>

namespace KdeVisualSearch
{

namespace
{

bool isStandardImageExt(const QString &ext)
{
    static const std::set<QString> kExts = {
        QStringLiteral("jpg"),
        QStringLiteral("jpeg"),
        QStringLiteral("png"),
        QStringLiteral("webp"),
        QStringLiteral("bmp"),
        QStringLiteral("tif"),
        QStringLiteral("tiff"),
        QStringLiteral("heic"),
        QStringLiteral("heif"),
        QStringLiteral("avif"),
        QStringLiteral("jxl"),
    };
    return kExts.count(ext) > 0;
}

bool isCameraRawExt(const QString &ext)
{
    static const std::set<QString> kRaw = {
        QStringLiteral("cr2"),
        QStringLiteral("cr3"),
        QStringLiteral("dng"),
        QStringLiteral("nef"),
        QStringLiteral("arw"),
        QStringLiteral("raf"),
        QStringLiteral("orf"),
        QStringLiteral("rw2"),
    };
    return kRaw.count(ext) > 0;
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

/// Returns empty string if directory should be traversed, or a human-readable skip reason.
QString classifyDirectorySkipReason(const QString &dirPath, const QStringList &userExcludes)
{
    const QString clean = QDir::cleanPath(dirPath);
    const QString withSlash = clean.endsWith(QLatin1Char('/')) ? clean : (clean + QLatin1Char('/'));
    for (const QString &ex : userExcludes) {
        if (withSlash.startsWith(ex)) {
            return QStringLiteral("Excluded in baloofilerc");
        }
    }

    const QFileInfo dirFi(clean);
    const QString name = dirFi.fileName();
    const QString lower = name.toLower();

    // 1. Standard freedesktop.org CACHEDIR.TAG marker.
    if (QFileInfo::exists(clean + QStringLiteral("/CACHEDIR.TAG"))) {
        return QStringLiteral("Cache directory (CACHEDIR.TAG)");
    }

    // 2. Well-known code dependencies, build outputs, NAS/OS trash and photo app internal bundles.
    static const std::set<QString> kSkipDirNames = {
        QStringLiteral("node_modules"),
        QStringLiteral("bower_components"),
        QStringLiteral("site-packages"),
        QStringLiteral("dist-packages"),
        QStringLiteral("__pycache__"),
        QStringLiteral(".venv"),
        QStringLiteral("venv"),
        QStringLiteral(".git"),
        QStringLiteral(".cache"),
        QStringLiteral(".thumbnails"),
        QStringLiteral("thumbnails"),
        QStringLiteral("@eadir"),
        QStringLiteral("#recycle"),
        QStringLiteral("#snapshot"),
        QStringLiteral("$recycle.bin"),
        QStringLiteral("system volume information"),
        QStringLiteral("cmakefiles"),
        QStringLiteral(".mypy_cache"),
        QStringLiteral(".pytest_cache"),
        QStringLiteral(".ruff_cache"),
        QStringLiteral("lost+found"),
    };
    if (kSkipDirNames.count(lower) > 0) {
        return QStringLiteral("System/code cache directory (%1)").arg(name);
    }

    if (lower.endsWith(QLatin1String(".photoslibrary")) || lower.endsWith(QLatin1String(".lrdata"))
        || lower.endsWith(QLatin1String(".lrlibrary")) || lower.startsWith(QLatin1String("appdata_"))) {
        return QStringLiteral("Application internal library/cache (%1)").arg(name);
    }

    // 3. Linked git worktrees: `.git` is a regular file rather than a directory (dedup vs main checkout).
    const QFileInfo gitEntry(clean + QStringLiteral("/.git"));
    if (gitEntry.exists() && gitEntry.isFile()) {
        return QStringLiteral("Linked git worktree (deduplicated)");
    }

    // 4. Build directories inside code repos (CMakeCache.txt or Cargo target dir).
    if (QFileInfo::exists(clean + QStringLiteral("/CMakeCache.txt"))) {
        return QStringLiteral("CMake build directory");
    }
    if (lower == QLatin1String("target") && QFileInfo::exists(dirFi.dir().filePath(QStringLiteral("Cargo.toml")))) {
        return QStringLiteral("Rust Cargo build target directory");
    }
    if ((lower == QLatin1String("build") || lower == QLatin1String("dist"))
        && (QFileInfo::exists(dirFi.dir().filePath(QStringLiteral("package.json")))
            || QFileInfo::exists(dirFi.dir().filePath(QStringLiteral("CMakeLists.txt")))
            || QFileInfo::exists(dirFi.dir().filePath(QStringLiteral("pyproject.toml"))))) {
        return QStringLiteral("Software build output directory");
    }

    // 5. Technical 3D textures, sprites, UI icons and QA contact-sheet directories.
    if (lower == QLatin1String("qa") || lower == QLatin1String("_sheets") || lower == QLatin1String("sheets")
        || lower == QLatin1String("trim_strips") || lower.endsWith(QLatin1String("_qa"))
        || lower == QLatin1String("tex") || lower.endsWith(QLatin1String("_tex"))
        || lower == QLatin1String("textures") || lower == QLatin1String("sprites")
        || lower == QLatin1String("icons")) {
        return QStringLiteral("Technical textures / QA contact sheets (%1)").arg(name);
    }

    return {};
}

bool isQaOrTempFileName(const QString &fnameLower)
{
    return fnameLower.startsWith(QLatin1String("qa_sheet"))
        || fnameLower.startsWith(QLatin1String("trim_strip"))
        || fnameLower.startsWith(QLatin1String("digikamtempfile."));
}

} // namespace

ScanSettings loadDefaultScanSettings()
{
    ScanSettings s;
    const QString home = QDir::homePath();
    for (const QString &rel : {
             QStringLiteral("Pictures"),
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
    std::set<QString> seenFiles;
    std::set<QString> seenDirs;

    for (const QString &root : settings.includeFolders) {
        if (!QFileInfo::exists(root)) continue;
        std::vector<QString> stack = {QDir::cleanPath(root)};

        while (!stack.empty()) {
            const QString dirPath = stack.back();
            stack.pop_back();
            if (!seenDirs.insert(dirPath).second) {
                continue;
            }

            const QString skipReason = classifyDirectorySkipReason(dirPath, settings.excludeFolders);
            if (!skipReason.isEmpty()) {
                report.skippedDirs.push_back(FolderDecision{dirPath, false, skipReason, 0});
                const QString normWithSlash = normalizeDirPath(dirPath);
                const QString dirLower = QFileInfo(dirPath).fileName().toLower();
                const bool safeForBalooExclude =
                    skipReason.startsWith(QLatin1String("CMake build"))
                    || skipReason.startsWith(QLatin1String("Cache directory"))
                    || dirLower.endsWith(QLatin1String("_tex"))
                    || dirLower == QLatin1String("trim_strips")
                    || dirLower.endsWith(QLatin1String("_qa"));
                if (safeForBalooExclude) {
                    bool alreadyCovered = false;
                    for (const QString &ex : settings.excludeFolders) {
                        if (normWithSlash.startsWith(ex)) {
                            alreadyCovered = true;
                            break;
                        }
                    }
                    if (!alreadyCovered) {
                        report.recommendedBalooExcludes.push_back(normWithSlash);
                    }
                }
                continue;
            }

            QDir dir(dirPath);
            const QFileInfoList entries = dir.entryInfoList(
                QDir::Files | QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks,
                QDir::Name);

            // If this directory is `raw/` with a sibling `../webp/` directory, collect sibling `.webp` stems
            // so we deduplicate per-file without dropping unique files in `raw/`.
            std::set<QString> siblingWebpStems;
            if (dir.dirName().compare(QLatin1String("raw"), Qt::CaseInsensitive) == 0) {
                QDir parentDir = dir;
                if (parentDir.cdUp()) {
                    const QFileInfo webpFi(parentDir.filePath(QStringLiteral("webp")));
                    if (webpFi.exists() && webpFi.isDir()) {
                        const QFileInfoList webpEntries = QDir(webpFi.absoluteFilePath())
                                                              .entryInfoList(QDir::Files | QDir::NoDotAndDotDot);
                        for (const QFileInfo &wfi : webpEntries) {
                            if (wfi.suffix().compare(QLatin1String("webp"), Qt::CaseInsensitive) == 0) {
                                siblingWebpStems.insert(wfi.completeBaseName().toLower());
                            }
                        }
                    }
                }
            }

            // First pass in this folder: collect processed image stems for RAW+JPEG deduplication.
            std::set<QString> processedStems;
            for (const QFileInfo &fi : entries) {
                if (fi.isFile() && isStandardImageExt(fi.suffix().toLower())) {
                    processedStems.insert(fi.completeBaseName().toLower());
                }
            }

            static const QList<QByteArray> kQtSupportedFormats = QImageReader::supportedImageFormats();

            for (const QFileInfo &fi : entries) {
                if (fi.fileName().startsWith(QLatin1Char('.'))) {
                    continue;
                }
                const QString fullPath = fi.absoluteFilePath();
                if (fi.isDir()) {
                    stack.push_back(fullPath);
                    continue;
                }
                if (!fi.isFile()) continue;
                if (fi.size() <= 0 || fi.size() > settings.maxFileSizeBytes) continue;

                const QString fnameLower = fi.fileName().toLower();
                if (isQaOrTempFileName(fnameLower)) {
                    ++report.skippedQaFiles;
                    continue;
                }

                const QString ext = fi.suffix().toLower();
                const QString stemLower = fi.completeBaseName().toLower();
                if (!siblingWebpStems.empty() && siblingWebpStems.count(stemLower) > 0) {
                    ++report.skippedRawDuplicates;
                    continue;
                }

                if (isCameraRawExt(ext)) {
                    if (processedStems.count(stemLower) > 0) {
                        ++report.skippedRawDuplicates;
                        continue;
                    }
                    // Keep standalone RAW only if Qt has an imageformat reader installed for it.
                    if (!kQtSupportedFormats.contains(ext.toLatin1())) {
                        continue;
                    }
                } else if (!isStandardImageExt(ext)) {
                    continue;
                }

                if (seenFiles.insert(fullPath).second) {
                    report.candidateImages.push_back(fullPath);
                }
            }
        }
    }

    // Deduplicate and collapse nested recommended Baloo exclude paths.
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
