/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "krunner_adaptor.h"
#include "search_service.h"

#include <KLocalizedString>

#include <QCoreApplication>
#include <QDBusConnection>
#include <QDBusError>
#include <QDir>
#include <QSocketNotifier>
#include <QTimer>

#include <csignal>
#include <iostream>
#include <sys/socket.h>
#include <unistd.h>

namespace
{
int g_sigFd[2] = {-1, -1};

void handlePosixSignal(int sig)
{
    if (g_sigFd[0] >= 0) {
        const char b = static_cast<char>(sig);
        const ssize_t ignored = ::write(g_sigFd[0], &b, 1);
        (void)ignored;
    }
}
} // namespace

int main(int argc, char **argv)
{
    QCoreApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("kde-visual-searchd"));
    app.setApplicationVersion(QStringLiteral("0.2.0"));
    KLocalizedString::setApplicationDomain(QByteArrayLiteral("kde-visual-search"));
    const QString userLocaleDir = QDir::homePath() + QStringLiteral("/.local/share/locale");
    if (QDir(userLocaleDir).exists()) {
        KLocalizedString::addDomainLocaleDir(QByteArrayLiteral("kde-visual-search"), userLocaleDir);
    }

    // Async-signal-safe POSIX signal forwarding into Qt event loop.
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, g_sigFd) == 0) {
        auto *sigNotifier = new QSocketNotifier(g_sigFd[1], QSocketNotifier::Read, &app);
        QObject::connect(sigNotifier, &QSocketNotifier::activated, &app, []() {
            char buf[16];
            while (::read(g_sigFd[1], buf, sizeof(buf)) > 0) {
            }
            QCoreApplication::quit();
        });
        std::signal(SIGINT, handlePosixSignal);
        std::signal(SIGTERM, handlePosixSignal);
    }

    KdeVisualSearch::KRunnerAdaptor::registerDBusTypes();

    KdeVisualSearch::SearchService service;
    std::string err;
    if (!service.initialize(&err)) {
        std::cerr << "[kde-visual-searchd] Init failed: " << err << "\n";
        return 1;
    }

    KdeVisualSearch::KRunnerAdaptor runner(&service);

    QDBusConnection bus = QDBusConnection::sessionBus();
    if (!bus.isConnected()) {
        std::cerr << "[kde-visual-searchd] Cannot connect to session D-Bus\n";
        return 1;
    }
    if (!bus.registerService(QStringLiteral("org.kde.KdeVisualSearch1"))) {
        std::cerr << "[kde-visual-searchd] Failed to register D-Bus service org.kde.KdeVisualSearch1: "
                  << bus.lastError().message().toStdString() << "\n";
        return 1;
    }
    bus.registerObject(QStringLiteral("/org/kde/KdeVisualSearch1"),
                       &service,
                       QDBusConnection::ExportAllSlots);
    bus.registerObject(QStringLiteral("/runner"),
                       &runner,
                       QDBusConnection::ExportAllSlots);

    QTimer::singleShot(1000, &service, [&service]() {
        service.startBackgroundIndexing();
    });
    // Event-driven KDirWatch handles live file changes; periodic safety reconcile runs once per hour.
    QTimer periodic;
    periodic.setInterval(60 * 60 * 1000);
    QObject::connect(&periodic, &QTimer::timeout, &service, [&service]() {
        service.startBackgroundIndexing();
    });
    periodic.start();

    const int rc = app.exec();
    if (g_sigFd[0] >= 0) ::close(g_sigFd[0]);
    if (g_sigFd[1] >= 0) ::close(g_sigFd[1]);
    return rc;
}
