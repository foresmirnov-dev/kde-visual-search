/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "folder_advisor.h"
#include "siglip_engine.h"
#include "text_embedder.h"
#include "vector_store.h"

#include <KDirWatch>

#include <QDBusContext>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QThreadPool>
#include <QTimer>
#include <QVariantMap>

#include <atomic>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace KdeVisualSearch
{

class SearchService : public QObject, protected QDBusContext
{
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.kde.KdeVisualSearch1")

public:
    explicit SearchService(QObject *parent = nullptr);
    ~SearchService() override;

    bool initialize(std::string *errorOut = nullptr);
    void startBackgroundIndexing(const QStringList &overrideFolders = {});
    void stopBackgroundIndexing();

    std::vector<SearchHit> searchSync(const QString &query,
                                      int limit,
                                      float floorScore = 0.045f,
                                      const QString &folderPrefix = {});
    std::vector<DocSearchHit> searchDocumentsSync(const QString &query,
                                                  int limit = 40,
                                                  float minScore = 0.25f,
                                                  const QString &folderPrefix = {});
    std::vector<PhotoMeta> recentPhotos(int limit,
                                        bool includeNoise = false,
                                        const QString &folderPrefix = {}) const;

public Q_SLOTS:
    QString SearchJson(const QString &query, int limit, double minScore);
    QString SearchInFolderJson(const QString &query, const QString &folderPrefix, int limit, double minScore);
    QString SearchDocumentsJson(const QString &query, const QString &folderPrefix, int limit, double minScore);
    QString SimilarJson(const QString &imagePath, int limit);
    QString EstimateJson(const QString &folder);
    QString AdvisorJson();
    QString StatusJson();
    void Pause();
    void Resume();
    void Reindex();

private Q_SLOTS:
    void onUPowerPropertiesChanged(const QString &interfaceName,
                                   const QVariantMap &changedProperties,
                                   const QStringList &invalidatedProperties);
    void onPowerProfilePropertiesChanged(const QString &interfaceName,
                                         const QVariantMap &changedProperties,
                                         const QStringList &invalidatedProperties);
    void onWatchedDirectoryChanged(const QString &path);
    void onLocalAiConfigChanged(const QString &path);

private:
    void setupBatteryAndPowerProfileMonitor();
    void setupLocalAiConfigMonitor();
    void reloadLocalAiConfig();
    void updateWatchedDirectories(const QStringList &dirs);
    bool isBatteryPaused() const;
    bool isPowerSaverPaused() const;
    bool isPowerBlocked() const;
    bool isPaused() const;
    void indexingLoop(ScanSettings settings);

    SiglipEngine m_engine;
    TextEmbedder m_docEmbedder;
    VectorStore m_store;
    QTimer m_idleTimer;
    QTimer m_watchDebounceTimer;
    KDirWatch m_dirWatch;
    KDirWatch m_configWatch;

    std::atomic<bool> m_stop{false};
    std::atomic<bool> m_indexing{false};
    std::atomic<bool> m_pendingRestart{false};
    std::atomic<bool> m_userPaused{false};
    std::atomic<bool> m_pauseOnBattery{true};
    std::atomic<bool> m_pauseOnPowerSaver{true};
    std::atomic<bool> m_onBattery{false};
    std::atomic<bool> m_powerSaver{false};
    std::atomic<bool> m_userForcedResume{false};
    std::atomic<bool> m_modelsMissing{false};
    std::atomic<int> m_queueRemaining{0};
    std::atomic<int> m_totalCandidates{0};
    std::atomic<int> m_skippedDirsCount{0};
    QStringList m_watchedDirs;
    std::string m_lastWorkerVisionDevice;
    mutable std::mutex m_metaMutex;
    std::thread m_workerThread;
    QThreadPool m_dbusPool;
};

} // namespace KdeVisualSearch
