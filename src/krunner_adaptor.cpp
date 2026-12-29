/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "krunner_adaptor.h"

#include <KLocalizedString>

#include <QDBusMetaType>
#include <QDir>
#include <QFileInfo>
#include <QImage>
#include <QImageReader>
#include <QProcess>
#include <QUrl>
#include <QUrlQuery>

#include <algorithm>
#include <cmath>

QDBusArgument &operator<<(QDBusArgument &arg, const KdeVisualSearch::RemoteAction &action)
{
    arg.beginStructure();
    arg << action.id << action.text << action.iconName;
    arg.endStructure();
    return arg;
}

const QDBusArgument &operator>>(const QDBusArgument &arg, KdeVisualSearch::RemoteAction &action)
{
    arg.beginStructure();
    arg >> action.id >> action.text >> action.iconName;
    arg.endStructure();
    return arg;
}

QDBusArgument &operator<<(QDBusArgument &arg, const KdeVisualSearch::RemoteMatch &match)
{
    arg.beginStructure();
    arg << match.id << match.text << match.iconName << match.type << match.relevance << match.properties;
    arg.endStructure();
    return arg;
}

const QDBusArgument &operator>>(const QDBusArgument &arg, KdeVisualSearch::RemoteMatch &match)
{
    arg.beginStructure();
    arg >> match.id >> match.text >> match.iconName >> match.type >> match.relevance >> match.properties;
    arg.endStructure();
    return arg;
}

QDBusArgument &operator<<(QDBusArgument &arg, const KdeVisualSearch::RemoteImage &img)
{
    arg.beginStructure();
    arg << img.width << img.height << img.rowStride << img.hasAlpha << img.bitsPerSample << img.channels << img.data;
    arg.endStructure();
    return arg;
}

const QDBusArgument &operator>>(const QDBusArgument &arg, KdeVisualSearch::RemoteImage &img)
{
    arg.beginStructure();
    arg >> img.width >> img.height >> img.rowStride >> img.hasAlpha >> img.bitsPerSample >> img.channels >> img.data;
    arg.endStructure();
    return arg;
}

namespace KdeVisualSearch
{

namespace
{
struct ParsedQuery {
    QString term;
    bool explicitTrigger = false;
};

ParsedQuery parseRunnerQuery(const QString &raw)
{
    const QString trimmed = raw.trimmed();
    static const QStringList kPrefixes = {
        QStringLiteral("photo "),
        QStringLiteral("photos "),
        QStringLiteral("img "),
        QStringLiteral("image "),
        QStringLiteral("pic "),
        QStringLiteral("фото "),
        QStringLiteral("фотки "),
        QStringLiteral("картинка "),
        QStringLiteral("картинки "),
        QStringLiteral("изображение "),
    };
    const QString lower = trimmed.toLower();
    for (const QString &pref : kPrefixes) {
        if (lower.startsWith(pref)) {
            return {trimmed.mid(pref.size()).trimmed(), true};
        }
    }
    return {trimmed, false};
}

RemoteImage makeThumbnail(const QString &path)
{
    RemoteImage out;
    // Guard main daemon against hostile image-bombs (KRunner thumbnails run in-process).
    QImageReader::setAllocationLimit(64);
    QImageReader reader(path);
    reader.setAutoTransform(true);
    const QSize sz = reader.size();
    if (sz.isValid()) {
        if (sz.width() <= 0 || sz.height() <= 0
            || static_cast<qint64>(sz.width()) * static_cast<qint64>(sz.height()) > 60'000'000LL) {
            return out;
        }
        if (sz.width() > 96 || sz.height() > 96) {
            QSize scaled = sz.scaled(64, 64, Qt::KeepAspectRatio);
            scaled.setWidth(std::max(1, scaled.width()));
            scaled.setHeight(std::max(1, scaled.height()));
            reader.setScaledSize(scaled);
        }
    }
    QImage img = reader.read();
    if (img.isNull()) return out;
    img = img.convertToFormat(QImage::Format_RGBA8888);
    out.width = img.width();
    out.height = img.height();
    out.rowStride = static_cast<int>(img.bytesPerLine());
    out.hasAlpha = true;
    out.bitsPerSample = 8;
    out.channels = 4;
    out.data = QByteArray(reinterpret_cast<const char *>(img.constBits()), static_cast<qsizetype>(img.sizeInBytes()));
    return out;
}
} // namespace

KRunnerAdaptor::KRunnerAdaptor(SearchService *service, QObject *parent)
    : QObject(parent)
    , m_service(service)
{
}

void KRunnerAdaptor::registerDBusTypes()
{
    qDBusRegisterMetaType<RemoteAction>();
    qDBusRegisterMetaType<RemoteActions>();
    qDBusRegisterMetaType<RemoteMatch>();
    qDBusRegisterMetaType<RemoteMatches>();
    qDBusRegisterMetaType<RemoteImage>();
}

RemoteActions KRunnerAdaptor::Actions()
{
    return {
        RemoteAction{
            QStringLiteral("open-folder"),
            i18nc("@action", "Open Containing Folder"),
            QStringLiteral("document-open-folder"),
        },
    };
}

RemoteMatches KRunnerAdaptor::Match(const QString &query)
{
    RemoteMatches matches;
    if (!m_service) return matches;

    const ParsedQuery pq = parseRunnerQuery(query);
    // Allow 1-2 char queries (e.g. CJK) when user explicitly prefixes `photo ` / `фото `.
    if (pq.term.isEmpty() || (!pq.explicitTrigger && pq.term.size() < 3)) {
        return matches;
    }

    const int limit = pq.explicitTrigger ? 6 : 3;
    // Higher confidence threshold for unprefixed KRunner queries to avoid visual noise when launching apps.
    const float minScore = pq.explicitTrigger ? 0.055f : 0.115f;
    const auto hits = m_service->searchSync(pq.term, limit, minScore);
    if (hits.empty()) {
        return matches;
    }

    const QString title = i18nc("@title", "Search Photos: “%1”", pq.term);
    QUrl dolphinQu;
    dolphinQu.setScheme(QStringLiteral("aisearch"));
    dolphinQu.setPath(QStringLiteral("/"));
    QUrlQuery dq;
    dq.addQueryItem(QStringLiteral("q"), QString::fromUtf8(QUrl::toPercentEncoding(pq.term)));
    dq.addQueryItem(QStringLiteral("hybrid"), QStringLiteral("0"));
    dq.addQueryItem(QStringLiteral("title"), QString::fromUtf8(QUrl::toPercentEncoding(title)));
    dolphinQu.setQuery(dq);
    const QString dolphinUrl = dolphinQu.toString(QUrl::FullyEncoded);
    if (pq.explicitTrigger || hits.size() >= 2) {
        RemoteMatch openDolphin;
        openDolphin.id = dolphinUrl;
        openDolphin.text = i18nc("@title", "Show all photo matches for \"%1\" in Dolphin", pq.term);
        openDolphin.iconName = QStringLiteral("system-file-manager");
        openDolphin.type = pq.explicitTrigger ? 100 : 50;
        openDolphin.relevance = pq.explicitTrigger ? 0.98 : 0.65;
        openDolphin.properties.insert(QStringLiteral("category"), i18nc("@title", "Visual Photo Search"));
        openDolphin.properties.insert(QStringLiteral("subtext"), i18nc("@info", "Open matching images in Dolphin"));
        openDolphin.properties.insert(QStringLiteral("actions"), QStringList{});
        matches.append(openDolphin);
    }

    auto localizedKind = [](PhotoKind k) -> QString {
        switch (k) {
        case PhotoKind::Photo: return i18nc("@label", "Photo");
        case PhotoKind::Infographic: return i18nc("@label", "Infographic");
        case PhotoKind::Screenshot: return i18nc("@label", "Screenshot");
        case PhotoKind::Document: return i18nc("@label", "Document");
        default: return i18nc("@label", "Image");
        }
    };

    const QString home = QDir::homePath();
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const auto &h = hits[i];
        const QFileInfo fi(h.meta.path);
        QString dirDisplay = fi.absolutePath();
        if (dirDisplay.startsWith(home)) {
            dirDisplay.replace(0, home.size(), QStringLiteral("~"));
        }

        RemoteMatch m;
        m.id = h.meta.path;
        m.text = fi.fileName();
        m.iconName = QStringLiteral("image-x-generic");
        m.type = pq.explicitTrigger ? 70 : 30;
        // Map SigLIP2 cosine score (0.06..0.18) smoothly into KRunner relevance (0.45..0.95).
        const double normRel = std::clamp((static_cast<double>(h.score) - 0.04) / 0.14, 0.0, 1.0);
        m.relevance = (pq.explicitTrigger ? 0.60 : 0.35) + 0.35 * normRel - 0.01 * static_cast<double>(i);

        QVariantMap props;
        props.insert(QStringLiteral("category"), i18nc("@title", "Visual Photo Search"));
        props.insert(QStringLiteral("subtext"),
                     QStringLiteral("%1 · %2 (%3×%4)")
                         .arg(dirDisplay, localizedKind(h.meta.kind))
                         .arg(h.meta.width)
                         .arg(h.meta.height));
        props.insert(QStringLiteral("urls"), QStringList{QUrl::fromLocalFile(h.meta.path).toString()});
        props.insert(QStringLiteral("actions"), QStringList{QStringLiteral("open-folder")});

        const RemoteImage thumb = makeThumbnail(h.meta.path);
        if (thumb.width > 0 && thumb.height > 0) {
            props.insert(QStringLiteral("icon-data"), QVariant::fromValue(thumb));
        }

        m.properties = std::move(props);
        matches.append(std::move(m));
    }

    return matches;
}

void KRunnerAdaptor::Run(const QString &matchId, const QString &actionId)
{
    QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
    if (!m_activationToken.isEmpty()) {
        env.insert(QStringLiteral("XDG_ACTIVATION_TOKEN"), m_activationToken);
    }

    QProcess proc;
    proc.setProcessEnvironment(env);

    if (matchId.startsWith(QLatin1String("aisearch:/"))) {
        proc.setProgram(QStringLiteral("dolphin"));
        proc.setArguments({QStringLiteral("--"), matchId});
        proc.startDetached();
        return;
    }

    // Security: validate matchId is an existing absolute local file before launching external tools
    // (prevents arbitrary URL opening or CLI flag injection over session D-Bus).
    const QFileInfo fi(matchId);
    if (!fi.isAbsolute() || !fi.exists()) {
        return;
    }
    const QString cleanPath = fi.absoluteFilePath();

    if (actionId == QLatin1String("open-folder")) {
        proc.setProgram(QStringLiteral("dolphin"));
        proc.setArguments({QStringLiteral("--select"), QStringLiteral("--"), cleanPath});
        proc.startDetached();
        return;
    }

    proc.setProgram(QStringLiteral("xdg-open"));
    proc.setArguments({QStringLiteral("--"), cleanPath});
    proc.startDetached();
}

void KRunnerAdaptor::SetActivationToken(const QString &token)
{
    m_activationToken = token;
}

void KRunnerAdaptor::Teardown()
{
    m_activationToken.clear();
}

} // namespace KdeVisualSearch
