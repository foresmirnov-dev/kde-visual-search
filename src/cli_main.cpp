/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "photo_scanner.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QCoreApplication>
#include <QDBusInterface>
#include <QDBusReply>
#include <QFileInfo>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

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
              << "  kde-visual-search search <query> [--limit 20] [--min-score 0.055]\n"
              << "  kde-visual-search reindex\n"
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
        store.open();
        std::cout << "{\"daemon\":false,\"indexedCount\":" << store.count() << "}\n";
        return 0;
    }

    if (cmd == QLatin1String("reindex")) {
        if (!iface.isValid()) {
            std::cerr << "Daemon org.kde.KdeVisualSearch1 is not running.\n";
            return 1;
        }
        iface.call(QStringLiteral("Reindex"));
        std::cout << "Background reindex triggered.\n";
        return 0;
    }

    if (cmd == QLatin1String("search") && args.size() >= 3) {
        QString query;
        int limit = 20;
        double minScore = 0.055;
        for (int i = 2; i < args.size(); ++i) {
            if (args[i] == QLatin1String("--limit") && i + 1 < args.size()) {
                limit = args[++i].toInt();
            } else if (args[i] == QLatin1String("--min-score") && i + 1 < args.size()) {
                minScore = args[++i].toDouble();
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
                              << "  " << o.value(QStringLiteral("path")).toString().toStdString() << "\n";
                }
                return 0;
            }
        }

        // Offline fallback when daemon is not running
        VectorStore store;
        std::string err;
        if (!store.open(VectorStore::defaultDbPath(), &err)) {
            std::cerr << "Failed to open index: " << err << "\n";
            return 1;
        }
        SiglipEngine engine;
        const auto qEmb = engine.encodeText(query, &err);
        if (!qEmb.has_value()) {
            std::cerr << "Text encode failed: " << err << "\n";
            return 1;
        }
        const auto hits = store.search(*qEmb, limit, static_cast<float>(minScore));
        for (const auto &h : hits) {
            std::cout << std::fixed << std::setprecision(4) << h.score << "  " << h.meta.path.toStdString() << "\n";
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
            if (store.isUpToDate(path, fi.lastModified().toSecsSinceEpoch(), fi.size())) {
                continue;
            }
            QImageReader reader(path);
            reader.setAutoTransform(true);
            const QImage img = reader.read();
            if (img.isNull() || img.width() < settings.minSidePx || img.height() < settings.minSidePx) {
                continue;
            }
            if (const auto emb = engine.encodeImage(img, &err)) {
                PhotoMeta meta{path, fi.lastModified().toSecsSinceEpoch(), fi.size(), img.width(), img.height()};
                store.upsert(meta, *emb, engine.modelName());
                ++added;
            }
        }
        std::cout << "Indexed " << added << " new photo(s). Total in DB: " << store.count() << "\n";
        return 0;
    }

    printUsage();
    return 1;
}
