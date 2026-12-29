# SPDX-FileCopyrightText: 2026 kde-visual-search contributors
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.22)
project(kde-visual-search VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui DBus)
find_package(KF6KIO REQUIRED)
find_package(KF6I18n REQUIRED)
find_package(KF6CoreAddons REQUIRED)
find_package(KF6Baloo QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(EXIV2 IMPORTED_TARGET exiv2)
    pkg_check_modules(FFMPEG IMPORTED_TARGET libavformat libavcodec libswscale libswresample libavutil)
endif()
find_library(TINYASR_LIBRARY NAMES tinyasr HINTS "$ENV{HOME}/.local/lib" "/usr/local/lib" "/usr/lib")
find_path(TINYASR_INCLUDE_DIR NAMES tinyasr.h HINTS "$ENV{HOME}/.local/include" "/usr/local/include" "/usr/include")
find_path(TINYLID_INCLUDE_DIR NAMES tinylid.h HINTS "${TINYASR_INCLUDE_DIR}" "$ENV{HOME}/.local/include" "/usr/local/include" "/usr/include")
find_package(KdeInference REQUIRED)
find_package(SQLite3 REQUIRED)

add_library(kde_visual_search_core STATIC
    src/bpe_tokenizer.h
    src/bpe_tokenizer.cpp
    src/exif_classifier.h
    src/exif_classifier.cpp
    src/fuzzy_match.h
    src/fuzzy_match.cpp
    src/model_catalog.h
    src/model_catalog.cpp
    src/siglip_engine.h
    src/siglip_engine.cpp
    src/text_embedder.h
    src/text_embedder.cpp
    src/vector_store.h
    src/vector_store.cpp
    src/folder_advisor.h
    src/folder_advisor.cpp
)
target_include_directories(kde_visual_search_core PUBLIC src)
target_link_libraries(kde_visual_search_core PUBLIC
    Qt6::Core
    Qt6::Gui
    KdeInference::KdeInference
    SQLite3::SQLite3
)
if(EXIV2_FOUND)
    target_compile_definitions(kde_visual_search_core PUBLIC HAVE_EXIV2=1)
    target_link_libraries(kde_visual_search_core PUBLIC PkgConfig::EXIV2)
endif()

add_executable(kde-visual-searchd
    src/daemon_main.cpp
    src/search_service.h
    src/search_service.cpp
    src/krunner_adaptor.h
    src/krunner_adaptor.cpp
)
set_target_properties(kde-visual-searchd PROPERTIES
    INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR}"
)
target_link_libraries(kde-visual-searchd PRIVATE
    kde_visual_search_core
    Qt6::DBus
    KF6::I18n
    KF6::CoreAddons
)

add_executable(kde-visual-search-worker
    src/worker_main.cpp
)
set_target_properties(kde-visual-search-worker PROPERTIES
    INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR}"
)
target_link_libraries(kde-visual-search-worker PRIVATE
    kde_visual_search_core
)
if(FFMPEG_FOUND)
    target_compile_definitions(kde-visual-search-worker PRIVATE HAVE_FFMPEG=1)
    target_link_libraries(kde-visual-search-worker PRIVATE PkgConfig::FFMPEG)
    if(TINYASR_LIBRARY AND TINYASR_INCLUDE_DIR AND TINYLID_INCLUDE_DIR)
        message(STATUS "Found TinyASR: ${TINYASR_LIBRARY} (enabling speech-in-video & audio indexing in isolated worker)")
        target_compile_definitions(kde-visual-search-worker PRIVATE HAVE_TINYASR=1)
        target_include_directories(kde-visual-search-worker PRIVATE "${TINYASR_INCLUDE_DIR}" "${TINYLID_INCLUDE_DIR}")
        target_link_libraries(kde-visual-search-worker PRIVATE "${TINYASR_LIBRARY}" dl m pthread)
    endif()
endif()

add_executable(kde-visual-search
    src/cli_main.cpp
)
set_target_properties(kde-visual-search PROPERTIES
    INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR}"
)
target_link_libraries(kde-visual-search PRIVATE
    kde_visual_search_core
    Qt6::DBus
)

add_library(kio_aisearch MODULE
    kio/kio_aisearch.cpp
    src/fuzzy_match.cpp
)
target_include_directories(kio_aisearch PRIVATE src)
set_target_properties(kio_aisearch PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/kf6/kio"
    INSTALL_RPATH "\$ORIGIN/../../../..;${CMAKE_INSTALL_FULL_LIBDIR}"
)
target_compile_definitions(kio_aisearch PRIVATE
    TRANSLATION_DOMAIN="kio_aisearch"
)
target_link_libraries(kio_aisearch PRIVATE
    Qt6::Core
    Qt6::DBus
    KF6::KIOCore
    KF6::I18n
    KF6::CoreAddons
)
if(KF6Baloo_FOUND)
    target_compile_definitions(kio_aisearch PRIVATE HAVE_KF6_BALOO=1)
    target_link_libraries(kio_aisearch PRIVATE KF6::Baloo)
endif()

configure_file(
    data/kde-visual-searchd.service.in
    ${CMAKE_CURRENT_BINARY_DIR}/kde-visual-searchd.service
    @ONLY
)
configure_file(
    data/org.kde.KdeVisualSearch1.service.in
    ${CMAKE_CURRENT_BINARY_DIR}/org.kde.KdeVisualSearch1.service
    @ONLY
)

install(TARGETS kde-visual-searchd kde-visual-search kde-visual-search-worker
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
install(TARGETS kio_aisearch
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/qt6/plugins/kf6/kio"
)
install(FILES data/plasma-runner-kde-visual-search.desktop
    DESTINATION "${CMAKE_INSTALL_DATADIR}/krunner/dbusplugins"
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/org.kde.KdeVisualSearch1.service
    DESTINATION "${CMAKE_INSTALL_DATADIR}/dbus-1/services"
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/kde-visual-searchd.service
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/systemd/user"
)
install(PROGRAMS scripts/download-models.sh
    DESTINATION "${CMAKE_INSTALL_DATADIR}/kde-visual-search"
)

if(BUILD_TESTING)
    add_executable(test_visual_search
        tests/test_visual_search.cpp
        src/krunner_adaptor.cpp
        src/search_service.cpp
    )
    target_link_libraries(test_visual_search PRIVATE
        kde_visual_search_core
        Qt6::DBus
        KF6::I18n
        KF6::CoreAddons
    )
    add_test(NAME test_visual_search COMMAND test_visual_search)
endif()

find_package(KF6KCMUtils QUIET)
if(KF6KCMUtils_FOUND)
    add_subdirectory(kcm)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/po")
    ki18n_install(po)
endif()
