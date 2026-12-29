/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "folder_advisor.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QCoreApplication>
#include <QDBusInterface>
#include <QDBusReply>
#include <QDir>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>

#include <iomanip>
#include <iostream>

using namespace KdeVisualSearch;

namespace
{
void printUsage()
{
    std::cout << "kde-visual-search — Cross-vendor semantic photo search for KDE (SigLIP2 + libkde-inference)\n\n"
              << "Usage:\n"
              << "  kde-visual-search status\n"
              << "  kde-visual-search advisor [--apply-baloo]\n"
              << "  kde-visual-search estimate [folder]\n"
              << "  kde-visual-search similar <image-path> [--limit 15]\n"
              << "  kde-visual-search search <query> [--limit 20] [--min-score 0.045]\n"
              << "      Supports inline filters: type:photo | type:infographic | type:screenshot | type:document | type:all\n"
              << "      Supports negative terms: e.g. \"церковь -скриншот\"\n"
              << "  kde-visual-search pause | resume | reindex\n"
              << "  kde-visual-search index [folder1 folder2 ...]\n";
}
} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    const QStringList args = app.arguments();
    if (args.size() < 2) {
        printUsage();
        return 0;
    }

    const QString cmd = args[1];

    if (cmd == QLatin1String("advisor")) {
        const bool applyBaloo = args.contains(QStringLiteral("--apply-baloo"));
        const ScanSettings settings = loadDefaultScanSettings();
        const AdvisorReport rep = scanAndAdvise(settings);

        std::cout << "=== KDE Visual Search — Smart Folder Advisor ===\n";
        std::cout << "Included roots:\n";
        for (const QString &inc : settings.includeFolders) {
            std::cout << "  + " << inc.toStdString() << "\n";
        }
        std::cout << "\nCandidate real images/infographics: " << rep.candidateImages.size() << "\n";
        std::cout << "Auto-skipped directories:           " << rep.skippedDirs.size() << "\n";
        std::cout << "Auto-skipped QA/contact files:      " << rep.skippedQaFiles << "\n";
        std::cout << "Auto-skipped RAW+JPEG duplicates:   " << rep.skippedRawDuplicates << "\n\n";

        std::size_t shown = 0;
        for (const auto &d : rep.skippedDirs) {
            if (shown++ < 25) {
                std::cout << "  - " << d.path.toStdString() << "  [" << d.reason.toStdString() << "]\n";
            }
        }
        if (rep.skippedDirs.size() > 25) {
            std::cout << "  ... and " << (rep.skippedDirs.size() - 25) << " more skipped directories.\n";
        }

        if (applyBaloo && !rep.recommendedBalooExcludes.isEmpty()) {
            std::cout << "\nSyncing " << rep.recommendedBalooExcludes.size() << " technical directories to Baloo excludes...\n";
            int added = 0;
            for (const QString &dir : rep.recommendedBalooExcludes) {
                const QString normDir = dir.endsWith(QLatin1Char('/')) ? dir : (dir + QLatin1Char('/'));
                if (QProcess::execute(QStringLiteral("balooctl6"),
                                      {QStringLiteral("config"), QStringLiteral("add"), QStringLiteral("excludeFolders"), normDir})
                    == 0) {
                    ++added;
                }
            }
            std::cout << "Synced " << added << " new folder exclude rules to Baloo.\n";
        }
        return 0;
    }

    QDBusInterface iface(QStringLiteral("org.kde.KdeVisualSearch1"),
                         QStringLiteral("/org/kde/KdeVisualSearch1"),
                         QStringLiteral("org.kde.KdeVisualSearch1"),
                         QDBusConnection::sessionBus());

    if (cmd == QLatin1String("status")) {
        if (iface.isValid()) {
            QDBusReply<QString> rep = iface.call(QStringLiteral("StatusJson"));
            if (rep.isValid()) {
                std::cout << rep.value().toStdString() << "\n";
                return 0;
            }
        }
        VectorStore store;
        std::string err;
        if (!store.open(VectorStore::defaultDbPath(), &err)) {
            std::cerr << "Failed to open index: " << err << "\n";
            return 1;
        }
        std::cout << "{\"daemon\":false,\"indexedCount\":" << store.count() << "}\n";
        return 0;
    }

    if (cmd == QLatin1String("pause") || cmd == QLatin1String("resume") || cmd == QLatin1String("reindex")) {
        if (!iface.isValid()) {
            std::cerr << "Daemon org.kde.KdeVisualSearch1 is not running.\n";
            return 1;
        }
        if (cmd == QLatin1String("pause")) {
            iface.call(QStringLiteral("Pause"));
            std::cout << "Background indexing paused.\n";
        } else if (cmd == QLatin1String("resume")) {
            iface.call(QStringLiteral("Resume"));
            std::cout << "Background indexing resumed.\n";
        } else {
            iface.call(QStringLiteral("Reindex"));
            std::cout << "Background reindex triggered.\n";
        }
        return 0;
    }

    if (cmd == QLatin1String("estimate")) {
        const QString folder = (args.size() >= 3) ? args[2] : QString();
        if (iface.isValid()) {
            QDBusReply<QString> rep = iface.call(QStringLiteral("EstimateJson"), folder);
            if (rep.isValid()) {
                std::cout << rep.value().toStdString() << "\n";
                return 0;
            }
        }
        ScanSettings s = loadDefaultScanSettings();
        if (!folder.isEmpty()) s.includeFolders = {folder};
        const AdvisorReport rep = scanAndAdvise(s);
        std::cout << "Candidates: " << rep.candidateImages.size()
                  << ", skipped dirs: " << rep.skippedDirs.size()
                  << ", est time: ~" << static_cast<int>(rep.candidateImages.size() * 0.06) << "s\n";
        return 0;
    }

    if (cmd == QLatin1String("similar") && args.size() >= 3) {
        const QString refPath = QFileInfo(args[2]).absoluteFilePath();
        int limit = 15;
        for (int i = 3; i + 1 < args.size(); ++i) {
            if (args[i] == QLatin1String("--limit")) {
                bool ok = false;
                const int v = args[i + 1].toInt(&ok);
                if (ok && v > 0) limit = v;
            }
        }
        if (iface.isValid()) {
            QDBusReply<QString> rep = iface.call(QStringLiteral("SimilarJson"), refPath, limit);
            if (rep.isValid()) {
                const auto doc = QJsonDocument::fromJson(rep.value().toUtf8());
                for (const QJsonValue &v : doc.array()) {
                    const QJsonObject o = v.toObject();
                    std::cout << std::fixed << std::setprecision(4) << o.value(QStringLiteral("score")).toDouble()
                              << "  [" << std::setw(11) << std::left
                              << o.value(QStringLiteral("kind")).toString().toStdString() << std::right << "]  "
                              << o.value(QStringLiteral("path")).toString().toStdString() << "\n";
                }
                return 0;
            }
        }
        std::cerr << "Daemon org.kde.KdeVisualSearch1 is not running.\n";
        return 1;
    }

    if (cmd == QLatin1String("search") && args.size() >= 3) {
        QString query;
        int limit = 20;
        double minScore = 0.045;
        for (int i = 2; i < args.size(); ++i) {
            if (args[i] == QLatin1String("--limit") && i + 1 < args.size()) {
                bool ok = false;
                const int v = args[++i].toInt(&ok);
                if (ok && v > 0) limit = v;
            } else if (args[i] == QLatin1String("--min-score") && i + 1 < args.size()) {
                bool ok = false;
                const double v = args[++i].toDouble(&ok);
                if (ok) minScore = v;
            } else {
                if (!query.isEmpty()) query.append(QLatin1Char(' '));
                query.append(args[i]);
            }
        }

        if (iface.isValid()) {
            QDBusReply<QString> rep = iface.call(QStringLiteral("SearchJson"), query, limit, minScore);
            if (rep.isValid()) {
                const auto doc = QJsonDocument::fromJson(rep.value().toUtf8());
                for (const QJsonValue &v : doc.array()) {
                    const QJsonObject o = v.toObject();
                    std::cout << std::fixed << std::setprecision(4) << o.value(QStringLiteral("score")).toDouble()
                              << "  [" << std::setw(11) << std::left
                              << o.value(QStringLiteral("kind")).toString().toStdString() << std::right << "]  "
                              << o.value(QStringLiteral("path")).toString().toStdString() << "\n";
                }
                return 0;
            }
        }

        VectorStore store;
        std::string err;
        if (!store.open(VectorStore::defaultDbPath(), &err)) {
            std::cerr << "Failed to open index: " << err << "\n";
            return 1;
        }
        SiglipEngine engine;
        const auto hits = runVisualSearch(engine, store, query, limit, static_cast<float>(minScore), &err);
        if (!err.empty()) {
            std::cerr << "Text encode failed: " << err << "\n";
            return 1;
        }
        for (const auto &h : hits) {
            std::cout << std::fixed << std::setprecision(4) << h.score
                      << "  [" << std::setw(11) << std::left << photoKindName(h.meta.kind) << std::right << "]  "
                      << h.meta.path.toStdString() << "\n";
        }
        return 0;
    }

    if (cmd == QLatin1String("index")) {
        ScanSettings settings = loadDefaultScanSettings();
        if (args.size() > 2) {
            settings.includeFolders = args.mid(2);
        }
        VectorStore store;
        std::string err;
        if (!store.open(VectorStore::defaultDbPath(), &err)) {
            std::cerr << "Failed to open index: " << err << "\n";
            return 1;
        }
        SiglipEngine engine;
        const auto files = collectImageFiles(settings);
        std::size_t added = 0;
        for (const QString &path : files) {
            const QFileInfo fi(path);
            const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
            const int64_t fsize = fi.size();
            if (store.isUpToDate(path, mtime, fsize)) continue;

            QImageReader::setAllocationLimit(128);
            QImageReader reader(path);
            reader.setAutoTransform(true);
            const QSize sz = reader.size();
            if (sz.isValid()) {
                if (sz.width() <= 0 || sz.height() <= 0
                    || static_cast<qint64>(sz.width()) * static_cast<qint64>(sz.height()) > 60'000'000LL) {
                    continue;
                }
                if (sz.width() > 384 || sz.height() > 384) {
                    QSize scaled = sz.scaled(320, 320, Qt::KeepAspectRatio);
                    scaled.setWidth(std::max(1, scaled.width()));
                    scaled.setHeight(std::max(1, scaled.height()));
                    reader.setScaledSize(scaled);
                }
            }
            const QImage img = reader.read();
            if (img.isNull()) continue;
            if (const auto emb = engine.encodeImage(img, &err)) {
                const PhotoKind k = engine.classifyEmbedding(*emb);
                const QString h = computeFastFileHash(path, fsize);
                PhotoMeta meta{path, mtime, fsize, sz.isValid() ? sz.width() : img.width(),
                               sz.isValid() ? sz.height() : img.height(), k, h};
                store.upsertFloat(meta, *emb, engine.modelName());
                ++added;
            }
        }
        std::cout << "Indexed " << added << " new photo(s). Total in DB: " << store.count() << "\n";
        return 0;
    }

    printUsage();
    return 1;
}
