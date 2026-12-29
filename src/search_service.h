/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "photo_scanner.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace KdeVisualSearch
{

class SearchService : public QObject
{
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.kde.KdeVisualSearch1")

public:
    explicit SearchService(QObject *parent = nullptr);
    ~SearchService() override;

    bool initialize(std::string *errorOut = nullptr);
    void startBackgroundIndexing(const QStringList &overrideFolders = {});
    void stopBackgroundIndexing();

    /// Direct C++ search used by KRunner adaptor and D-Bus SearchJson.
    std::vector<SearchHit> searchSync(const QString &query, int limit, float minScore);
    std::vector<PhotoMeta> recentPhotos(int limit) const;

public Q_SLOTS:
    /// Returns JSON array of {path, score, width, height, mtime, size}.
    QString SearchJson(const QString &query, int limit, double minScore);
    /// Returns JSON object with indexedCount, indexing, queueRemaining, visionDevice, textDevice, model.
    QString StatusJson();
    /// Triggers a background incremental re-scan of configured photo folders.
    void Reindex();

private:
    void indexingLoop(ScanSettings settings);

    SiglipEngine m_engine;
    VectorStore m_store;
    QTimer m_idleTimer;

    std::atomic<bool> m_stop{false};
    std::atomic<bool> m_indexing{false};
    std::atomic<int> m_queueRemaining{0};
    std::thread m_workerThread;
    std::mutex m_skipMutex;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> m_skippedFiles;
};

} // namespace KdeVisualSearch
