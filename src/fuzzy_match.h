/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#pragma once

#include <QString>
#include <QStringList>

namespace KdeVisualSearch
{

/// Lowercases a token and normalizes Russian 'ё' -> 'е'.
QString normalizeFuzzyToken(const QString &tok);

/// Lightweight Russian/English suffix trimmer for inflection-tolerant matching.
QString stemFuzzyToken(const QString &normalizedTok);

/// Splits text into alphanumeric normalized tokens (length >= minLen).
QStringList tokenizeForFuzzy(const QString &text, int minLen = 2);

/// Optimal String Alignment (Damerau-Levenshtein) edit distance with early-exit bound.
/// Returns a value > maxDist if the true distance exceeds maxDist.
int damerauLevenshteinBounded(const QString &a, const QString &b, int maxDist);

/// Maximum allowed typo edits for a token of length len (0 for <4, 1 for 4..6, 2 for >=7).
int fuzzyMaxEditsForLength(int len);

/// Returns true if normalized query token matches candidate token (exact, prefix, stem, or Damerau-Levenshtein).
bool fuzzyTokenMatches(const QString &queryTok, const QString &candTok, int *outDistance = nullptr);

/// Transliterates Cyrillic text to Latin (for cross-script filename matching).
QString transliterateRuToLat(const QString &s);

/// Checks if ALL query tokens fuzzy-match tokens in filename (supports ё->е, Damerau-Levenshtein, RU<->LAT translit).
/// Returns total edit distance if matched, or -1 if not matched.
int fuzzyMatchFilename(const QString &query, const QString &fileName);

} // namespace KdeVisualSearch
