/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "folder_advisor.h"
#include "siglip_engine.h"
#include "vector_store.h"

#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <atomic>
#include <mutex>
#include <optional>
#include <thread>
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

    std::vector<SearchHit> searchSync(const QString &query, int limit, float floorScore = 0.045f);
    std::vector<PhotoMeta> recentPhotos(int limit, bool includeNoise = false) const;

public Q_SLOTS:
    QString SearchJson(const QString &query, int limit, double minScore);
    QString StatusJson();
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
};

} // namespace KdeVisualSearch
