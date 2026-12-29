/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include "search_service.h"

#include <QDBusArgument>
#include <QList>
#include <QObject>
#include <QString>
#include <QVariantMap>

namespace KdeVisualSearch
{

struct RemoteAction {
    QString id;
    QString text;
    QString iconName;
};

struct RemoteMatch {
    QString id;
    QString text;
    QString iconName;
    int type = 0; // KRunner::QueryMatch::CategoryRelevance (e.g. 100 = ExactMatch, 70 = PossibleMatch)
    double relevance = 0.0;
    QVariantMap properties;
};

struct RemoteImage {
    int width = 0;
    int height = 0;
    int rowStride = 0;
    bool hasAlpha = true;
    int bitsPerSample = 8;
    int channels = 4;
    QByteArray data;
};

using RemoteActions = QList<RemoteAction>;
using RemoteMatches = QList<RemoteMatch>;

/// Implements the standard KDE Plasma org.kde.krunner1 D-Bus Runner interface on /runner.
class KRunnerAdaptor : public QObject
{
    Q_OBJECT
    Q_CLASSINFO("D-Bus Interface", "org.kde.krunner1")

public:
    explicit KRunnerAdaptor(SearchService *service, QObject *parent = nullptr);

    static void registerDBusTypes();

public Q_SLOTS:
    KdeVisualSearch::RemoteActions Actions();
    KdeVisualSearch::RemoteMatches Match(const QString &query);
    void Run(const QString &matchId, const QString &actionId);
    void SetActivationToken(const QString &token);
    void Teardown();

private:
    SearchService *m_service = nullptr;
    QString m_activationToken;
};

} // namespace KdeVisualSearch

Q_DECLARE_METATYPE(KdeVisualSearch::RemoteAction)
Q_DECLARE_METATYPE(KdeVisualSearch::RemoteActions)
Q_DECLARE_METATYPE(KdeVisualSearch::RemoteMatch)
Q_DECLARE_METATYPE(KdeVisualSearch::RemoteMatches)
Q_DECLARE_METATYPE(KdeVisualSearch::RemoteImage)

QDBusArgument &operator<<(QDBusArgument &arg, const KdeVisualSearch::RemoteAction &action);
const QDBusArgument &operator>>(const QDBusArgument &arg, KdeVisualSearch::RemoteAction &action);

QDBusArgument &operator<<(QDBusArgument &arg, const KdeVisualSearch::RemoteMatch &match);
const QDBusArgument &operator>>(const QDBusArgument &arg, KdeVisualSearch::RemoteMatch &match);

QDBusArgument &operator<<(QDBusArgument &arg, const KdeVisualSearch::RemoteImage &img);
const QDBusArgument &operator>>(const QDBusArgument &arg, KdeVisualSearch::RemoteImage &img);
