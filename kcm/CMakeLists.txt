# SPDX-FileCopyrightText: 2026 kde-visual-search contributors
# SPDX-License-Identifier: BSD-3-Clause

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(KDE_INSTALL_PLUGINDIR "${CMAKE_INSTALL_LIBDIR}/qt6/plugins")
set(KDE_INSTALL_APPDIR "${CMAKE_INSTALL_DATADIR}/applications")

find_package(Qt6 REQUIRED COMPONENTS Gui Qml DBus)
find_package(KF6CoreAddons REQUIRED)
find_package(KF6I18n REQUIRED)
find_package(KF6KCMUtils REQUIRED)
find_package(KF6KIO REQUIRED)

add_definitions(-DTRANSLATION_DOMAIN=\"kcm_smartsearch\")

kcmutils_add_qml_kcm(kcm_smartsearch
    SOURCES
        main.cpp
        ../src/model_catalog.cpp
    INSTALL_NAMESPACE "plasma/kcms/systemsettings"
)
set_target_properties(kcm_smartsearch PROPERTIES PREFIX "")
target_include_directories(kcm_smartsearch PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")

target_link_libraries(kcm_smartsearch PRIVATE
    Qt6::Gui
    Qt6::Qml
    Qt6::DBus
    KF6::CoreAddons
    KF6::I18n
    KF6::KCMUtilsQuick
    KF6::KIOGui
)
