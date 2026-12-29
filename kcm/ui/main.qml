/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls as QQC2
import QtQuick.Layouts
import org.kde.kirigami as Kirigami
import org.kde.kcmutils as KCM

KCM.SimpleKCM {
    id: root

    implicitWidth: Kirigami.Units.gridUnit * 32
    implicitHeight: Kirigami.Units.gridUnit * 28

    property bool showSkippedDetails: false
    property string pendingExcludePath: ""
    property string pendingExcludeDisplay: ""

    Timer {
        interval: 2500
        repeat: true
        running: root.visible && (!kcm.serviceAvailable || kcm.indexing)
        onTriggered: {
            kcm.refreshStatus();
            if (!kcm.serviceAvailable) {
                kcm.refreshAdvisor();
            }
        }
    }

    Kirigami.PromptDialog {
        id: excludeConfirmDialog
        title: i18nc("@title:window", "Exclude Folder from Search?")
        subtitle: i18nc("@info", "Exclude “%1” from Smart Search and File Search? Its files will be removed from the search index.", root.pendingExcludeDisplay)
        standardButtons: Kirigami.Dialog.Ok | Kirigami.Dialog.Cancel
        onAccepted: {
            if (root.pendingExcludePath.length > 0) {
                kcm.excludeFolder(root.pendingExcludePath);
                root.pendingExcludePath = "";
                root.pendingExcludeDisplay = "";
            }
        }
    }

    actions: [
        Kirigami.Action {
            icon.name: kcm.paused ? "media-playback-start" : "media-playback-pause"
            text: kcm.paused
                ? i18nc("@action:button", "Resume Indexing")
                : i18nc("@action:button", "Pause Indexing")
            enabled: kcm.serviceAvailable
            onTriggered: kcm.togglePause()
        },
        Kirigami.Action {
            icon.name: "view-refresh-symbolic"
            text: i18nc("@action:button", "Reindex")
            enabled: kcm.serviceAvailable && !kcm.indexing
            onTriggered: kcm.reindex()
        }
    ]

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !kcm.serviceAvailable
            type: Kirigami.MessageType.Warning
            text: i18nc("@info", "Smart Search background service (kde-visual-searchd) is not running.")
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: kcm.serviceAvailable && kcm.modelsMissing
            type: Kirigami.MessageType.Warning
            text: i18nc("@info", "Smart Search models are not installed yet. Run scripts/download-models.sh to enable visual indexing.")
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: kcm.serviceAvailable && !kcm.modelsMissing && (kcm.paused || kcm.indexing)
            type: Kirigami.MessageType.Information
            text: {
                if (kcm.paused && kcm.pauseReason === "battery") {
                    return i18nc("@info", "Indexing is paused automatically on battery power (%1 images ready).", kcm.indexedCount);
                }
                if (kcm.paused && kcm.pauseReason === "power-saver") {
                    return i18nc("@info", "Indexing is paused in Power Saver mode (%1 images ready).", kcm.indexedCount);
                }
                if (kcm.paused) {
                    return i18nc("@info", "Indexing is paused (%1 images ready).", kcm.indexedCount);
                }
                return i18nc("@info", "Indexing images locally in isolated worker: %1 ready, %2 remaining…", kcm.indexedCount, kcm.queueRemaining);
            }
            actions: [
                Kirigami.Action {
                    icon.name: kcm.paused ? "media-playback-start" : "media-playback-pause"
                    text: kcm.paused
                        ? i18nc("@action:button", "Resume")
                        : i18nc("@action:button", "Pause")
                    onTriggered: kcm.togglePause()
                }
            ]
        }

        Kirigami.FormLayout {
            Layout.fillWidth: true

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: i18nc("@title:group", "Local Index Status")
            }

            QQC2.Label {
                Layout.fillWidth: true
                Kirigami.FormData.label: i18nc("@label", "Indexed Media:")
                text: i18nc("@info", "%1 images · %2 videos · %3 audio (%4 on disk)", kcm.indexedCount, kcm.indexedVideos, kcm.indexedAudio, kcm.formattedDbSize)
                wrapMode: Text.WordWrap
            }

            QQC2.Label {
                Layout.fillWidth: true
                Kirigami.FormData.label: i18nc("@label", "Media Categories:")
                text: kcm.kindsSummary
                wrapMode: Text.WordWrap
            }

            QQC2.Label {
                Layout.fillWidth: true
                Kirigami.FormData.label: i18nc("@label", "Documents:")
                text: i18nc("@info", "PDF, office, text files and OCR scans are indexed via File Search (Baloo)")
                wrapMode: Text.WordWrap
                opacity: 0.78
            }

            QQC2.Label {
                Layout.fillWidth: true
                Kirigami.FormData.label: i18nc("@label", "Execution:")
                text: i18nc("@info", "Isolated worker process (0 MB vision RAM when idle) · %1", kcm.deviceLabel)
                wrapMode: Text.WordWrap
            }

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: i18nc("@title:group", "Behavior & Privacy")
            }

            QQC2.CheckBox {
                Kirigami.FormData.label: i18nc("@label", "Text Recognition (OCR):")
                text: i18nc("@option:check", "Recognize text inside images and scanned PDFs locally")
                checked: kcm.ocrEnabled
                onToggled: kcm.ocrEnabled = checked
            }

            QQC2.Label {
                Layout.fillWidth: true
                Kirigami.FormData.label: i18nc("@label", "Power & Privacy:")
                text: i18nc("@info", "100% local (no network access). Automatically pauses on battery and in Power Saver mode.")
                wrapMode: Text.WordWrap
                opacity: 0.78
            }

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: i18nc("@title:group", "Indexed Folders (Synced with File Search)")
            }

            ColumnLayout {
                Layout.fillWidth: true
                Kirigami.FormData.label: i18nc("@label", "Watched Roots:")
                spacing: Kirigami.Units.smallSpacing

                QQC2.Label {
                    Layout.fillWidth: true
                    text: kcm.includeFolders.length > 0
                        ? kcm.includeFolders.join("  ·  ")
                        : i18nc("@info", "Synced with File Search settings")
                    wrapMode: Text.WordWrap
                }

                QQC2.Button {
                    icon.name: "configure"
                    text: i18nc("@action:button", "Configure Indexed Folders (Baloo)…")
                    onClicked: kcm.openFileSearchSettings()
                }
            }
        }

        Kirigami.Heading {
            level: 4
            text: i18nc("@title:group", "Largest Indexed Folders")
            visible: kcm.topDirs.length > 0
        }

        ColumnLayout {
            Layout.fillWidth: true
            spacing: Kirigami.Units.smallSpacing
            visible: kcm.topDirs.length > 0

            Repeater {
                model: kcm.topDirs

                delegate: RowLayout {
                    required property var modelData
                    Layout.fillWidth: true
                    spacing: Kirigami.Units.smallSpacing

                    QQC2.Label {
                        Layout.fillWidth: true
                        text: parent.modelData.displayPath
                        elide: Text.ElideMiddle
                    }

                    QQC2.Label {
                        text: i18nc("@info", "%1 images", parent.modelData.count)
                        opacity: 0.75
                    }

                    QQC2.ToolButton {
                        icon.name: "list-remove"
                        text: i18nc("@action:button", "Exclude")
                        display: QQC2.AbstractButton.TextBesideIcon
                        onClicked: {
                            root.pendingExcludePath = parent.modelData.path;
                            root.pendingExcludeDisplay = parent.modelData.displayPath;
                            excludeConfirmDialog.open();
                        }
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            QQC2.Button {
                flat: true
                icon.name: root.showSkippedDetails ? "arrow-down" : "arrow-right"
                text: i18nc("@action:button", "Automatically skipped technical folders (%1)", kcm.skippedDirsTotal)
                onClicked: root.showSkippedDetails = !root.showSkippedDetails
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            visible: root.showSkippedDetails
            spacing: Kirigami.Units.smallSpacing

            Repeater {
                model: kcm.skippedDirs

                delegate: RowLayout {
                    required property var modelData
                    Layout.fillWidth: true
                    spacing: Kirigami.Units.smallSpacing

                    QQC2.Label {
                        Layout.fillWidth: true
                        text: parent.modelData.displayPath
                        elide: Text.ElideMiddle
                        font.family: "monospace"
                    }

                    QQC2.Label {
                        text: parent.modelData.reason
                        opacity: 0.75
                    }
                }
            }
        }
    }
}
