/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "photo_scanner.h"

#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QStandardPaths>
#include <QTextStream>

#include <algorithm>
#include <set>

namespace KdeVisualSearch
{

namespace
{
bool isImageExtension(const QString &suffixLower)
{
    static const std::set<QString> kExts = {
        QStringLiteral("jpg"),
        QStringLiteral("jpeg"),
        QStringLiteral("png"),
        QStringLiteral("webp"),
        QStringLiteral("bmp"),
        QStringLiteral("tif"),
        QStringLiteral("tiff"),
    };
    return kExts.count(suffixLower) > 0;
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

bool isExcludedPath(const QString &path, const QStringList &excludeDirs)
{
    static const QStringList kBuiltInSkip = {
        QStringLiteral("/.cache/"),
        QStringLiteral("/.thumbnails/"),
        QStringLiteral("/thumbnails/"),
        QStringLiteral("/.git/"),
        QStringLiteral("/node_modules/"),
        QStringLiteral("/.venv/"),
        QStringLiteral("/venv/"),
        QStringLiteral("/__pycache__/"),
        QStringLiteral("/.local/share/Trash/"),
    };
    const QString clean = QDir::cleanPath(path);
    const QString withSlash = clean.endsWith(QLatin1Char('/')) ? clean : (clean + QLatin1Char('/'));
    for (const QString &frag : kBuiltInSkip) {
        if (withSlash.contains(frag)) return true;
    }
    for (const QString &ex : excludeDirs) {
        if (withSlash.startsWith(ex)) return true;
    }
    return false;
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

    // Read Baloo exclude folders from ~/.config/baloofilerc so we never scan code/cache trees.
    const QString balooRc = QStandardPaths::writableLocation(QStandardPaths::GenericConfigLocation)
        + QStringLiteral("/baloofilerc");
    QFile f(balooRc);
    if (f.open(QIODevice::ReadOnly | QIODevice::Text)) {
        QTextStream in(&f);
        while (!in.atEnd()) {
            const QString line = in.readLine().trimmed();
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
            }
        }
    }

    return s;
}

std::vector<QString> collectImageFiles(const ScanSettings &settings)
{
    std::vector<QString> files;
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
            if (isExcludedPath(dirPath, settings.excludeFolders)) {
                continue;
            }

            QDir dir(dirPath);
            const QFileInfoList entries = dir.entryInfoList(
                QDir::Files | QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks,
                QDir::Name);
            for (const QFileInfo &fi : entries) {
                const QString fullPath = fi.absoluteFilePath();
                if (fi.fileName().startsWith(QLatin1Char('.'))) {
                    continue;
                }
                if (fi.isDir()) {
                    if (!isExcludedPath(fullPath, settings.excludeFolders)) {
                        stack.push_back(fullPath);
                    }
                } else if (fi.isFile()) {
                    if (fi.size() <= 0 || fi.size() > settings.maxFileSizeBytes) continue;
                    if (!isImageExtension(fi.suffix().toLower())) continue;
                    if (seenFiles.insert(fullPath).second) {
                        files.push_back(fullPath);
                    }
                }
            }
        }
    }

    std::sort(files.begin(), files.end());
    return files;
}

} // namespace KdeVisualSearch
