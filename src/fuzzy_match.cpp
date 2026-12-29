/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "fuzzy_match.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace KdeVisualSearch
{

QString normalizeFuzzyToken(const QString &tok)
{
    QString out = tok.toLower();
    out.replace(QChar(0x0451), QChar(0x0435)); // ё -> е
    return out;
}

QString stemFuzzyToken(const QString &normalizedTok)
{
    const int n = static_cast<int>(normalizedTok.size());
    if (n < 5) return normalizedTok;

    // Russian common noun/adjective/verb endings (longest first, keeping >= 4 char stem).
    static const QStringList kRuSuffixes = {
        QStringLiteral("ами"), QStringLiteral("ями"), QStringLiteral("ого"), QStringLiteral("его"),
        QStringLiteral("ому"), QStringLiteral("ему"), QStringLiteral("ыми"), QStringLiteral("ими"),
        QStringLiteral("ией"), QStringLiteral("ию"),  QStringLiteral("ия"),  QStringLiteral("ии"),
        QStringLiteral("ие"),  QStringLiteral("ой"),  QStringLiteral("ей"),  QStringLiteral("ом"),
        QStringLiteral("ем"),  QStringLiteral("ам"),  QStringLiteral("ям"),  QStringLiteral("ах"),
        QStringLiteral("ях"),  QStringLiteral("ов"),  QStringLiteral("ев"),  QStringLiteral("ый"),
        QStringLiteral("ий"),  QStringLiteral("ая"),  QStringLiteral("яя"),  QStringLiteral("ое"),
        QStringLiteral("ее"),  QStringLiteral("ые"),  QStringLiteral("ие"),  QStringLiteral("ую"),
        QStringLiteral("юю"),  QStringLiteral("ть"),  QStringLiteral("ся"),
        QStringLiteral("а"),   QStringLiteral("я"),   QStringLiteral("у"),   QStringLiteral("ю"),
        QStringLiteral("о"),   QStringLiteral("е"),   QStringLiteral("ы"),   QStringLiteral("и"),
    };
    for (const QString &suf : kRuSuffixes) {
        if (n - static_cast<int>(suf.size()) >= 4 && normalizedTok.endsWith(suf)) {
            return normalizedTok.left(n - static_cast<int>(suf.size()));
        }
    }

    // English common plural/gerund/past endings (keeping >= 4 char stem).
    static const QStringList kEnSuffixes = {
        QStringLiteral("ing"), QStringLiteral("ies"), QStringLiteral("ed"),
        QStringLiteral("es"),  QStringLiteral("s"),
    };
    for (const QString &suf : kEnSuffixes) {
        if (n - static_cast<int>(suf.size()) >= 4 && normalizedTok.endsWith(suf)) {
            return normalizedTok.left(n - static_cast<int>(suf.size()));
        }
    }
    return normalizedTok;
}

QStringList tokenizeForFuzzy(const QString &text, int minLen)
{
    QStringList out;
    QString cur;
    for (const QChar ch : text) {
        if (ch.isLetterOrNumber()) {
            cur.append(ch);
        } else {
            if (cur.size() >= minLen) {
                out.push_back(normalizeFuzzyToken(cur));
            }
            cur.clear();
        }
    }
    if (cur.size() >= minLen) {
        out.push_back(normalizeFuzzyToken(cur));
    }
    return out;
}

int damerauLevenshteinBounded(const QString &a, const QString &b, int maxDist)
{
    const int la = static_cast<int>(a.size());
    const int lb = static_cast<int>(b.size());
    if (std::abs(la - lb) > maxDist) return maxDist + 1;
    if (a == b) return 0;
    if (maxDist <= 0) return maxDist + 1;

    // Stack-allocated fast path for normal words (<= 64 chars)
    const int cols = lb + 1;
    std::vector<int> prev2(static_cast<std::size_t>(cols), 0);
    std::vector<int> prev1(static_cast<std::size_t>(cols), 0);
    std::vector<int> curr(static_cast<std::size_t>(cols), 0);

    for (int j = 0; j <= lb; ++j) prev1[static_cast<std::size_t>(j)] = j;

    for (int i = 1; i <= la; ++i) {
        curr[0] = i;
        int rowMin = i;
        const QChar ca = a.at(i - 1);
        for (int j = 1; j <= lb; ++j) {
            const QChar cb = b.at(j - 1);
            const int cost = (ca == cb) ? 0 : 1;
            int val = std::min({
                prev1[static_cast<std::size_t>(j)] + 1,
                curr[static_cast<std::size_t>(j - 1)] + 1,
                prev1[static_cast<std::size_t>(j - 1)] + cost,
            });
            if (i > 1 && j > 1 && ca == b.at(j - 2) && a.at(i - 2) == cb) {
                val = std::min(val, prev2[static_cast<std::size_t>(j - 2)] + 1);
            }
            curr[static_cast<std::size_t>(j)] = val;
            if (val < rowMin) rowMin = val;
        }
        if (rowMin > maxDist) {
            return maxDist + 1;
        }
        std::swap(prev2, prev1);
        std::swap(prev1, curr);
    }
    return prev1[static_cast<std::size_t>(lb)];
}

int fuzzyMaxEditsForLength(int len)
{
    if (len >= 7) return 2;
    if (len >= 4) return 1;
    return 0;
}

bool fuzzyTokenMatches(const QString &queryTok, const QString &candTok, int *outDistance)
{
    const QString q = normalizeFuzzyToken(queryTok);
    const QString c = normalizeFuzzyToken(candTok);
    if (q.isEmpty() || c.isEmpty()) return false;

    if (q == c) {
        if (outDistance) *outDistance = 0;
        return true;
    }

    const int qLen = static_cast<int>(q.size());
    const int cLen = static_cast<int>(c.size());

    // Prefix match (for 4+ char stems, e.g. "растопк" -> "растопкой")
    if (qLen >= 4 && c.startsWith(q)) {
        if (outDistance) *outDistance = 0;
        return true;
    }

    const int maxEdits = fuzzyMaxEditsForLength(qLen);
    if (maxEdits == 0) {
        return false;
    }

    // 1. Direct Damerau-Levenshtein on full tokens
    const int fullDist = damerauLevenshteinBounded(q, c, maxEdits);
    if (fullDist <= maxEdits) {
        if (outDistance) *outDistance = fullDist;
        return true;
    }

    // 2. Inflection-tolerant stem Damerau-Levenshtein (bounded length diff to prevent false positives)
    if (qLen >= 5 && cLen >= 5 && std::abs(qLen - cLen) <= 3) {
        const QString qStem = stemFuzzyToken(q);
        const QString cStem = stemFuzzyToken(c);
        const int minStemLen = std::min(static_cast<int>(qStem.size()), static_cast<int>(cStem.size()));
        if (minStemLen >= 4) {
            if (qStem == cStem) {
                if (outDistance) *outDistance = 0;
                return true;
            }
            const int stemMax = (minStemLen >= 7) ? 2 : 1;
            const int stemDist = damerauLevenshteinBounded(qStem, cStem, stemMax);
            if (stemDist <= stemMax) {
                if (outDistance) *outDistance = stemDist;
                return true;
            }
        }
    }

    return false;
}

QString transliterateRuToLat(const QString &s)
{
    QString out;
    out.reserve(s.size() * 2);
    for (const QChar ch : s.toLower()) {
        switch (ch.unicode()) {
        case 0x0430: out += QLatin1Char('a'); break;
        case 0x0431: out += QLatin1Char('b'); break;
        case 0x0432: out += QLatin1Char('v'); break;
        case 0x0433: out += QLatin1Char('g'); break;
        case 0x0434: out += QLatin1Char('d'); break;
        case 0x0435: case 0x0451: out += QLatin1Char('e'); break;
        case 0x0436: out += QLatin1String("zh"); break;
        case 0x0437: out += QLatin1Char('z'); break;
        case 0x0438: case 0x0439: out += QLatin1Char('i'); break;
        case 0x043A: out += QLatin1Char('k'); break;
        case 0x043B: out += QLatin1Char('l'); break;
        case 0x043C: out += QLatin1Char('m'); break;
        case 0x043D: out += QLatin1Char('n'); break;
        case 0x043E: out += QLatin1Char('o'); break;
        case 0x043F: out += QLatin1Char('p'); break;
        case 0x0440: out += QLatin1Char('r'); break;
        case 0x0441: out += QLatin1Char('s'); break;
        case 0x0442: out += QLatin1Char('t'); break;
        case 0x0443: out += QLatin1Char('u'); break;
        case 0x0444: out += QLatin1Char('f'); break;
        case 0x0445: out += QLatin1String("h"); break;
        case 0x0446: out += QLatin1String("ts"); break;
        case 0x0447: out += QLatin1String("ch"); break;
        case 0x0448: out += QLatin1String("sh"); break;
        case 0x0449: out += QLatin1String("shch"); break;
        case 0x044B: out += QLatin1Char('y'); break;
        case 0x044D: out += QLatin1Char('e'); break;
        case 0x044E: out += QLatin1String("yu"); break;
        case 0x044F: out += QLatin1String("ya"); break;
        case 0x044A: case 0x044C: break;
        default: out += ch; break;
        }
    }
    return out;
}

int fuzzyMatchFilename(const QString &query, const QString &fileName)
{
    const QStringList qTokens = tokenizeForFuzzy(query, 2);
    if (qTokens.isEmpty()) return -1;

    const QStringList nameTokens = tokenizeForFuzzy(fileName, 2);
    const QStringList latNameTokens = tokenizeForFuzzy(transliterateRuToLat(fileName), 2);
    if (nameTokens.isEmpty() && latNameTokens.isEmpty()) return -1;

    int totalDist = 0;
    for (const QString &qt : qTokens) {
        const QString qtLat = transliterateRuToLat(qt);
        int bestDist = 999;
        for (const QString &nt : nameTokens) {
            int d = 0;
            if (fuzzyTokenMatches(qt, nt, &d)) {
                bestDist = std::min(bestDist, d);
                if (bestDist == 0) break;
            }
        }
        if (bestDist > 0 && !qtLat.isEmpty()) {
            for (const QString &lnt : latNameTokens) {
                int d = 0;
                if (fuzzyTokenMatches(qtLat, lnt, &d)) {
                    bestDist = std::min(bestDist, d);
                    if (bestDist == 0) break;
                }
            }
        }
        if (bestDist > 10) {
            return -1;
        }
        totalDist += bestDist;
    }
    return totalDist;
}

} // namespace KdeVisualSearch
