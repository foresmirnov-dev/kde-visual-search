#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 kde-visual-search contributors
# SPDX-License-Identifier: BSD-3-Clause

$XGETTEXT $(find kcm -name '*.cpp' -o -name '*.h' -o -name '*.qml' | sort) -o "$podir/kcm_smartsearch.pot"
$XGETTEXT $(find kio -name '*.cpp' -o -name '*.h' | sort) -o "$podir/kio_aisearch.pot"
$XGETTEXT $(find src -name '*.cpp' -o -name '*.h' | sort) -o "$podir/kde-visual-search.pot"
