/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "krunner_adaptor.h"

#include <KLocalizedString>

#include <QClipboard>
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusMetaType>
#include <QDBusReply>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QImage>
#include <QImageReader>
#include <QProcess>
#include <QStandardPaths>
#include <QUrl>
#include <QUrlQuery>

#include <algorithm>
#include <cmath>
#include <unordered_set>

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

RemoteImage makeImageThumbnail(const QString &path)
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

RemoteImage makeVideoCacheThumbnail(const QString &videoPath)
{
    const QFileInfo fi(videoPath);
    if (!fi.isAbsolute() || !fi.exists()) return {};

    const QByteArray uriBytes = QUrl::fromLocalFile(fi.absoluteFilePath()).toEncoded();
    const QString md5Hex = QString::fromLatin1(
        QCryptographicHash::hash(uriBytes, QCryptographicHash::Md5).toHex());
    const QString cacheRoot = QStandardPaths::writableLocation(QStandardPaths::GenericCacheLocation)
        + QStringLiteral("/thumbnails");

    for (const QString &sub : {QStringLiteral("normal"), QStringLiteral("large"), QStringLiteral("x-large")}) {
        const QString thumbPath = QStringLiteral("%1/%2/%3.png").arg(cacheRoot, sub, md5Hex);
        if (QFileInfo::exists(thumbPath)) {
            const RemoteImage img = makeImageThumbnail(thumbPath);
            if (img.width > 0 && img.height > 0) {
                return img;
            }
        }
    }
    return {};
}

QString iconNameForKind(PhotoKind kind, const QString &path)
{
    switch (kind) {
    case PhotoKind::Video:
        return QStringLiteral("video-x-generic");
    case PhotoKind::Audio:
        return QStringLiteral("audio-x-generic");
    case PhotoKind::Document: {
        const QString ext = QFileInfo(path).suffix().toLower();
        if (ext == QLatin1String("pdf")) return QStringLiteral("application-pdf");
        if (ext == QLatin1String("docx") || ext == QLatin1String("doc") || ext == QLatin1String("odt")) {
            return QStringLiteral("x-office-document");
        }
        if (ext == QLatin1String("md") || ext == QLatin1String("txt")) {
            return QStringLiteral("text-x-generic");
        }
        return QStringLiteral("document-properties");
    }
    default:
        return QStringLiteral("image-x-generic");
    }
}

QString localizedKind(PhotoKind k)
{
    switch (k) {
    case PhotoKind::Photo: return i18nc("@label", "Photo");
    case PhotoKind::Infographic: return i18nc("@label", "Infographic");
    case PhotoKind::Screenshot: return i18nc("@label", "Screenshot");
    case PhotoKind::Document: return i18nc("@label", "Document");
    case PhotoKind::Video: return i18nc("@label", "Video");
    case PhotoKind::Audio: return i18nc("@label", "Audio");
    default: return i18nc("@label", "Image");
    }
}

QString dolphinKindParam(RunnerTrigger trig)
{
    switch (trig) {
    case RunnerTrigger::Photo: return QStringLiteral("photo");
    case RunnerTrigger::Video: return QStringLiteral("video");
    case RunnerTrigger::Audio: return QStringLiteral("audio");
    case RunnerTrigger::Document: return QStringLiteral("document");
    default: return {};
    }
}

void copyTextToClipboard(const QString &text)
{
    if (text.isEmpty()) return;

    // Primary: KDE Plasma Klipper D-Bus (works cleanly from headless systemd daemon without QGuiApplication).
    QDBusInterface klipper(QStringLiteral("org.kde.klipper"),
                           QStringLiteral("/klipper"),
                           QStringLiteral("org.kde.klipper.klipper"),
                           QDBusConnection::sessionBus());
    if (klipper.isValid()) {
        const QDBusReply<void> rep = klipper.call(QStringLiteral("setClipboardContents"), text);
        if (rep.isValid()) {
            return;
        }
    }

    // Secondary: QClipboard when running inside a QGuiApplication (e.g. tests or GUI host).
    if (qobject_cast<QGuiApplication *>(QCoreApplication::instance())) {
        if (auto *cb = QGuiApplication::clipboard()) {
            cb->setText(text);
            return;
        }
    }

    // Tertiary: wl-copy on Wayland without shell interpolation.
    const QString wlCopy = QStandardPaths::findExecutable(QStringLiteral("wl-copy"));
    if (!wlCopy.isEmpty()) {
        auto *proc = new QProcess();
        QObject::connect(proc, &QProcess::finished, proc, &QObject::deleteLater);
        QObject::connect(proc, &QProcess::errorOccurred, proc, &QObject::deleteLater);
        proc->start(wlCopy, {QStringLiteral("--type"), QStringLiteral("text/plain;charset=utf-8")});
        if (proc->waitForStarted(1500)) {
            proc->write(text.toUtf8());
            proc->closeWriteChannel();
        } else {
            proc->deleteLater();
        }
    }
}
} // namespace

ParsedRunnerQuery parseRunnerQuery(const QString &raw)
{
    const QString trimmed = raw.trimmed();
    const QString lower = trimmed.toLower();

    struct PrefixRule {
        QString prefix;
        RunnerTrigger trigger;
    };
    static const QList<PrefixRule> kRules = {
        {QStringLiteral("photo "), RunnerTrigger::Photo},
        {QStringLiteral("photos "), RunnerTrigger::Photo},
        {QStringLiteral("img "), RunnerTrigger::Photo},
        {QStringLiteral("image "), RunnerTrigger::Photo},
        {QStringLiteral("pic "), RunnerTrigger::Photo},
        {QStringLiteral("фото "), RunnerTrigger::Photo},
        {QStringLiteral("фотки "), RunnerTrigger::Photo},
        {QStringLiteral("картинка "), RunnerTrigger::Photo},
        {QStringLiteral("картинки "), RunnerTrigger::Photo},
        {QStringLiteral("изображение "), RunnerTrigger::Photo},

        {QStringLiteral("video "), RunnerTrigger::Video},
        {QStringLiteral("videos "), RunnerTrigger::Video},
        {QStringLiteral("видео "), RunnerTrigger::Video},
        {QStringLiteral("ролик "), RunnerTrigger::Video},
        {QStringLiteral("клип "), RunnerTrigger::Video},

        {QStringLiteral("audio "), RunnerTrigger::Audio},
        {QStringLiteral("voice "), RunnerTrigger::Audio},
        {QStringLiteral("аудио "), RunnerTrigger::Audio},
        {QStringLiteral("голос "), RunnerTrigger::Audio},
        {QStringLiteral("диктофон "), RunnerTrigger::Audio},

        {QStringLiteral("document "), RunnerTrigger::Document},
        {QStringLiteral("documents "), RunnerTrigger::Document},
        {QStringLiteral("docs "), RunnerTrigger::Document},
        {QStringLiteral("doc "), RunnerTrigger::Document},
        {QStringLiteral("документы "), RunnerTrigger::Document},
        {QStringLiteral("документ "), RunnerTrigger::Document},
        {QStringLiteral("док "), RunnerTrigger::Document},
    };

    for (const auto &rule : kRules) {
        if (lower.startsWith(rule.prefix)) {
            return {trimmed.mid(rule.prefix.size()).trimmed(), rule.trigger, true};
        }
    }
    return {trimmed, RunnerTrigger::General, false};
}

QString formatRunnerTimestamp(int totalSec)
{
    if (totalSec < 0) totalSec = 0;
    const int hrs = totalSec / 3600;
    const int mins = (totalSec % 3600) / 60;
    const int secs = totalSec % 60;
    if (hrs > 0) {
        return QStringLiteral("%1:%2:%3")
            .arg(hrs, 2, 10, QLatin1Char('0'))
            .arg(mins, 2, 10, QLatin1Char('0'))
            .arg(secs, 2, 10, QLatin1Char('0'));
    }
    return QStringLiteral("%1:%2")
        .arg(mins, 2, 10, QLatin1Char('0'))
        .arg(secs, 2, 10, QLatin1Char('0'));
}

LaunchCommand resolveOpenAtTimeCommand(const QString &cleanPath,
                                       int timestampSec,
                                       std::optional<QString> mpvPath,
                                       std::optional<QString> vlcPath)
{
    const int clampedSec = std::clamp(timestampSec, 0, 86400 * 7);
    const QString mpv = mpvPath.has_value() ? *mpvPath : QStandardPaths::findExecutable(QStringLiteral("mpv"));
    if (!mpv.isEmpty()) {
        return {mpv, {QStringLiteral("--start=%1").arg(clampedSec), QStringLiteral("--"), cleanPath}};
    }
    const QString vlc = vlcPath.has_value() ? *vlcPath : QStandardPaths::findExecutable(QStringLiteral("vlc"));
    if (!vlc.isEmpty()) {
        return {vlc, {QStringLiteral("--start-time=%1").arg(clampedSec), QStringLiteral("--"), cleanPath}};
    }
    return {QStringLiteral("xdg-open"), {QStringLiteral("--"), cleanPath}};
}

RemoteMatches buildRunnerMatchesFromHits(const ParsedRunnerQuery &pq,
                                         const std::vector<SearchHit> &hits,
                                         const std::vector<DocSearchHit> &docHits,
                                         bool includeThumbnails)
{
    RemoteMatches matches;
    if (hits.empty() && docHits.empty()) {
        return matches;
    }

    const QString category = i18nc("@title", "Smart Search");

    const QString title = i18nc("@title", "Smart Search: “%1”", pq.term);
    QUrl dolphinQu;
    dolphinQu.setScheme(QStringLiteral("aisearch"));
    dolphinQu.setPath(QStringLiteral("/"));
    QUrlQuery dq;
    dq.addQueryItem(QStringLiteral("q"), QString::fromUtf8(QUrl::toPercentEncoding(pq.term)));
    const QString kindParam = dolphinKindParam(pq.trigger);
    if (!kindParam.isEmpty()) {
        dq.addQueryItem(QStringLiteral("kind"), kindParam);
    }
    dq.addQueryItem(QStringLiteral("hybrid"), pq.trigger == RunnerTrigger::General ? QStringLiteral("1") : QStringLiteral("0"));
    dq.addQueryItem(QStringLiteral("title"), QString::fromUtf8(QUrl::toPercentEncoding(title)));
    dolphinQu.setQuery(dq);
    const QString dolphinUrl = dolphinQu.toString(QUrl::FullyEncoded);

    const std::size_t totalHits = hits.size() + docHits.size();
    if (pq.explicitTrigger || totalHits >= 2) {
        RemoteMatch openDolphin;
        openDolphin.id = dolphinUrl;
        openDolphin.text = i18nc("@title", "Show all matches for “%1” in Dolphin", pq.term);
        openDolphin.iconName = QStringLiteral("system-file-manager");
        openDolphin.type = pq.explicitTrigger ? 100 : 50;
        openDolphin.relevance = pq.explicitTrigger ? 0.98 : 0.65;
        openDolphin.properties.insert(QStringLiteral("category"), category);
        openDolphin.properties.insert(QStringLiteral("subtext"), i18nc("@info", "Open matching files in Dolphin"));
        openDolphin.properties.insert(QStringLiteral("actions"), QStringList{});
        matches.append(openDolphin);
    }

    const QString home = QDir::homePath();
    auto formatDir = [&home](const QString &absDir) {
        QString d = absDir;
        if (d.startsWith(home)) {
            d.replace(0, home.size(), QStringLiteral("~"));
        }
        return d;
    };

    std::unordered_set<QString> seenPaths;

    // 1. Semantic document chunk hits first when user explicitly searched `doc`/`документ`.
    auto appendDocHits = [&]() {
        for (std::size_t i = 0; i < docHits.size(); ++i) {
            const auto &dh = docHits[i];
            if (!seenPaths.insert(dh.path).second) continue;
            const QFileInfo fi(dh.path);
            const QString dirDisplay = formatDir(fi.absolutePath());

            RemoteMatch m;
            m.id = dh.path;
            m.text = fi.fileName();
            m.iconName = iconNameForKind(PhotoKind::Document, dh.path);
            m.type = pq.explicitTrigger ? 70 : 35;
            const double normRel = std::clamp((static_cast<double>(dh.score) - 0.20) / 0.55, 0.0, 1.0);
            m.relevance = (pq.explicitTrigger ? 0.62 : 0.38) + 0.33 * normRel - 0.01 * static_cast<double>(i);

            QVariantMap props;
            props.insert(QStringLiteral("category"), category);
            QStringList actions{QStringLiteral("open-folder")};
            if (!dh.snippet.isEmpty()) {
                props.insert(QStringLiteral("subtext"),
                             i18nc("@info", "Document · “%1”", dh.snippet));
                actions.append(QStringLiteral("copy-quote"));
            } else {
                props.insert(QStringLiteral("subtext"),
                             QStringLiteral("%1 · %2").arg(dirDisplay, i18nc("@label", "Document")));
            }
            props.insert(QStringLiteral("urls"), QStringList{QUrl::fromLocalFile(dh.path).toString()});
            props.insert(QStringLiteral("actions"), actions);

            m.properties = std::move(props);
            matches.append(std::move(m));
        }
    };

    if (pq.trigger == RunnerTrigger::Document) {
        appendDocHits();
    }

    // 2. Visual, video, audio & speech hits
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const auto &h = hits[i];
        if (!seenPaths.insert(h.meta.path).second) continue;
        const QFileInfo fi(h.meta.path);
        const QString dirDisplay = formatDir(fi.absolutePath());

        RemoteMatch m;
        m.id = h.meta.path;
        m.text = fi.fileName();
        m.iconName = iconNameForKind(h.meta.kind, h.meta.path);
        m.type = pq.explicitTrigger ? 70 : 30;

        double normRel = 0.0;
        if (h.matchedBySpeech) {
            normRel = std::clamp((static_cast<double>(h.score) - 0.45) / 0.50, 0.0, 1.0);
        } else {
            normRel = std::clamp((static_cast<double>(h.score) - 0.04) / 0.14, 0.0, 1.0);
        }
        m.relevance = (pq.explicitTrigger ? 0.60 : 0.35) + 0.35 * normRel - 0.01 * static_cast<double>(i);

        QVariantMap props;
        props.insert(QStringLiteral("category"), category);

        QStringList actions{QStringLiteral("open-folder")};
        QString subtext;
        const bool isTimedMedia = (h.meta.kind == PhotoKind::Video || h.meta.kind == PhotoKind::Audio);

        if (isTimedMedia && h.matchedBySpeech) {
            if (h.matchedTimestampSec >= 0 && !h.matchedSnippet.isEmpty()) {
                subtext = QStringLiteral("%1 · “%2”")
                    .arg(formatRunnerTimestamp(h.matchedTimestampSec), h.matchedSnippet);
            } else if (h.matchedTimestampSec >= 0) {
                subtext = i18nc("@info", "Speech · %1", formatRunnerTimestamp(h.matchedTimestampSec));
            } else {
                subtext = i18nc("@info", "Matched in speech");
            }
            if (h.matchedTimestampSec >= 0) {
                actions.append(QStringLiteral("open-at-time"));
            }
            if (!h.matchedSnippet.isEmpty()) {
                actions.append(QStringLiteral("copy-quote"));
            }
        } else if (h.meta.kind == PhotoKind::Video) {
            if (h.matchedTimestampSec >= 0) {
                subtext = i18nc("@info", "Frame · %1", formatRunnerTimestamp(h.matchedTimestampSec));
                actions.append(QStringLiteral("open-at-time"));
            } else {
                subtext = i18nc("@info", "Matched in video");
            }
        } else if (h.meta.kind == PhotoKind::Audio) {
            subtext = QStringLiteral("%1 · %2").arg(dirDisplay, localizedKind(h.meta.kind));
        } else {
            subtext = QStringLiteral("%1 · %2 (%3×%4)")
                .arg(dirDisplay, localizedKind(h.meta.kind))
                .arg(h.meta.width)
                .arg(h.meta.height);
        }

        props.insert(QStringLiteral("subtext"), subtext);
        props.insert(QStringLiteral("urls"), QStringList{QUrl::fromLocalFile(h.meta.path).toString()});
        props.insert(QStringLiteral("actions"), actions);

        if (includeThumbnails) {
            RemoteImage thumb;
            if (h.meta.kind == PhotoKind::Video) {
                thumb = makeVideoCacheThumbnail(h.meta.path);
            } else if (h.meta.kind != PhotoKind::Audio) {
                thumb = makeImageThumbnail(h.meta.path);
            }
            if (thumb.width > 0 && thumb.height > 0) {
                props.insert(QStringLiteral("icon-data"), QVariant::fromValue(thumb));
            }
        }

        m.properties = std::move(props);
        matches.append(std::move(m));
    }

    if (pq.trigger != RunnerTrigger::Document) {
        appendDocHits();
    }

    return matches;
}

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
        RemoteAction{
            QStringLiteral("open-at-time"),
            i18nc("@action", "Open at Timestamp"),
            QStringLiteral("media-playback-start"),
        },
        RemoteAction{
            QStringLiteral("copy-quote"),
            i18nc("@action", "Copy Quote"),
            QStringLiteral("edit-copy"),
        },
    };
}

RemoteMatches KRunnerAdaptor::Match(const QString &query)
{
    if (!m_service) return {};

    const ParsedRunnerQuery pq = parseRunnerQuery(query);
    // Allow 1-2 char queries (e.g. CJK) when user explicitly prefixes photo/video/audio/doc.
    if (pq.term.isEmpty() || (!pq.explicitTrigger && pq.term.size() < 3)) {
        return {};
    }

    const int limit = pq.explicitTrigger ? 6 : 3;
    std::vector<SearchHit> hits;
    std::vector<DocSearchHit> docHits;

    switch (pq.trigger) {
    case RunnerTrigger::Photo:
        hits = m_service->searchSync(QStringLiteral("type:photo ") + pq.term, limit, 0.055f);
        if (hits.empty()) {
            hits = m_service->searchSync(pq.term, limit, 0.055f);
        }
        break;
    case RunnerTrigger::Video:
        hits = m_service->searchSync(QStringLiteral("type:video ") + pq.term, limit, 0.085f);
        break;
    case RunnerTrigger::Audio:
        hits = m_service->searchSync(QStringLiteral("type:audio ") + pq.term, limit, 0.05f);
        break;
    case RunnerTrigger::Document:
        docHits = m_service->searchDocumentsSync(pq.term, limit, 0.25f);
        hits = m_service->searchSync(QStringLiteral("type:document ") + pq.term, limit, 0.08f);
        break;
    case RunnerTrigger::General:
        // Higher confidence threshold for unprefixed KRunner queries to avoid visual noise when launching apps.
        hits = m_service->searchSync(pq.term, limit, 0.115f);
        docHits = m_service->searchDocumentsSync(pq.term, 2, 0.35f);
        break;
    }

    {
        std::lock_guard<std::mutex> lk(m_cacheMutex);
        if (m_matchCache.size() > 128) {
            m_matchCache.clear();
        }
        for (const auto &h : hits) {
            m_matchCache[h.meta.path] = MatchPayload{h.matchedTimestampSec, h.matchedSnippet};
        }
        for (const auto &dh : docHits) {
            m_matchCache[dh.path] = MatchPayload{-1, dh.snippet};
        }
    }

    return buildRunnerMatchesFromHits(pq, hits, docHits, true);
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

    MatchPayload payload;
    {
        std::lock_guard<std::mutex> lk(m_cacheMutex);
        if (auto it = m_matchCache.find(matchId); it != m_matchCache.end()) {
            payload = it->second;
        } else if (auto it2 = m_matchCache.find(cleanPath); it2 != m_matchCache.end()) {
            payload = it2->second;
        }
    }

    if (actionId == QLatin1String("open-folder")) {
        proc.setProgram(QStringLiteral("dolphin"));
        proc.setArguments({QStringLiteral("--select"), QStringLiteral("--"), cleanPath});
        proc.startDetached();
        return;
    }

    if (actionId == QLatin1String("copy-quote")) {
        if (!payload.quote.isEmpty()) {
            copyTextToClipboard(payload.quote);
        }
        return;
    }

    if (actionId == QLatin1String("open-at-time")) {
        const LaunchCommand cmd = resolveOpenAtTimeCommand(cleanPath, std::max(0, payload.timestampSec));
        proc.setProgram(cmd.program);
        proc.setArguments(cmd.arguments);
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
    std::lock_guard<std::mutex> lk(m_cacheMutex);
    m_matchCache.clear();
}

} // namespace KdeVisualSearch
