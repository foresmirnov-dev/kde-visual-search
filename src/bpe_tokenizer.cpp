/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "bpe_tokenizer.h"

#include <QList>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>
#include <unistd.h>

namespace fs = std::filesystem;

namespace KdeVisualSearch
{

namespace
{
constexpr uint32_t kCacheMagic = 0x53474C32U; // "SGL2"
constexpr uint32_t kCacheVersion = 1;

uint64_t pairKey(int32_t a, int32_t b)
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

void appendUtf8(std::string &out, uint32_t cp)
{
    // Skip non-UTF8 surrogate code points if unpaired
    if (cp >= 0xD800U && cp <= 0xDFFFU) {
        cp = 0xFFFDU;
    }
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

bool parseHex4(const char *p, const char *end, uint32_t &out)
{
    if (end - p < 4) return false;
    uint32_t val = 0;
    for (int i = 0; i < 4; ++i) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        val <<= 4;
        if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + c - 'A');
        else return false;
    }
    out = val;
    return true;
}

void skipWs(const char *&p, const char *end)
{
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        ++p;
    }
}

bool parseJsonString(const char *&p, const char *end, std::string &out)
{
    skipWs(p, end);
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
        const char c = *p++;
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= end) return false;
            const char esc = *p++;
            switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parseHex4(p, end, cp)) return false;
                p += 4;
                if (cp >= 0xD800U && cp <= 0xDBFFU && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    uint32_t low = 0;
                    if (parseHex4(p + 2, end, low) && low >= 0xDC00U && low <= 0xDFFFU) {
                        p += 6;
                        cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
                    }
                }
                appendUtf8(out, cp);
                break;
            }
            default:
                out.push_back(esc);
                break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool parseJsonInt(const char *&p, const char *end, int32_t &out)
{
    skipWs(p, end);
    if (p >= end) return false;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
    }
    if (p >= end || *p < '0' || *p > '9') return false;
    int64_t val = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        const int digit = (*p++ - '0');
        if (val > (std::numeric_limits<int32_t>::max() - digit) / 10) {
            return false;
        }
        val = val * 10 + digit;
    }
    out = static_cast<int32_t>(neg ? -val : val);
    return true;
}

} // namespace

bool SiglipBpeTokenizer::loadFromBinaryCache(const fs::path &cachePath, uint64_t srcSize, int64_t srcMtime)
{
    std::ifstream in(cachePath, std::ios::binary);
    if (!in.is_open()) return false;

    uint32_t magic = 0, ver = 0;
    uint64_t cachedSize = 0;
    int64_t cachedMtime = 0;
    uint32_t vocabCount = 0, mergeCount = 0;
    in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char *>(&ver), sizeof(ver));
    in.read(reinterpret_cast<char *>(&cachedSize), sizeof(cachedSize));
    in.read(reinterpret_cast<char *>(&cachedMtime), sizeof(cachedMtime));
    in.read(reinterpret_cast<char *>(&vocabCount), sizeof(vocabCount));
    in.read(reinterpret_cast<char *>(&mergeCount), sizeof(mergeCount));
    if (!in || magic != kCacheMagic || ver != kCacheVersion || cachedSize != srcSize || cachedMtime != srcMtime
        || vocabCount == 0 || vocabCount > 2'000'000U || mergeCount > 5'000'000U) {
        return false;
    }

    std::unordered_map<std::string, int32_t> tmpVocab;
    tmpVocab.reserve(vocabCount);
    std::string tok;
    for (uint32_t i = 0; i < vocabCount; ++i) {
        uint16_t len = 0;
        int32_t id = 0;
        in.read(reinterpret_cast<char *>(&len), sizeof(len));
        in.read(reinterpret_cast<char *>(&id), sizeof(id));
        if (!in || id < 0) return false;
        tok.resize(len);
        if (len > 0) {
            in.read(tok.data(), len);
            if (!in) return false;
        }
        tmpVocab.emplace(tok, id);
    }

    std::unordered_map<uint64_t, MergeInfo> tmpMerges;
    tmpMerges.reserve(mergeCount);
    struct DiskMerge {
        uint64_t key;
        uint32_t rank;
        int32_t mergedId;
    };
    std::vector<DiskMerge> buf(mergeCount);
    in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(DiskMerge)));
    if (!in) return false;
    for (const auto &dm : buf) {
        if (dm.mergedId < 0) return false;
        tmpMerges.emplace(dm.key, MergeInfo{dm.rank, dm.mergedId});
    }
    m_vocab = std::move(tmpVocab);
    m_merges = std::move(tmpMerges);
    return true;
}

void SiglipBpeTokenizer::saveBinaryCache(const fs::path &cachePath, uint64_t srcSize, int64_t srcMtime) const
{
    std::error_code ec;
    fs::create_directories(cachePath.parent_path(), ec);
    // Unique per-process temp file prevents concurrent cold-start rename races.
    const fs::path tmpPath = cachePath.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return;

    const uint32_t magic = kCacheMagic;
    const uint32_t ver = kCacheVersion;
    const uint32_t vocabCount = static_cast<uint32_t>(m_vocab.size());
    const uint32_t mergeCount = static_cast<uint32_t>(m_merges.size());
    out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char *>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char *>(&srcSize), sizeof(srcSize));
    out.write(reinterpret_cast<const char *>(&srcMtime), sizeof(srcMtime));
    out.write(reinterpret_cast<const char *>(&vocabCount), sizeof(vocabCount));
    out.write(reinterpret_cast<const char *>(&mergeCount), sizeof(mergeCount));

    for (const auto &[tok, id] : m_vocab) {
        const uint16_t len = static_cast<uint16_t>(std::min<std::size_t>(tok.size(), 65535));
        out.write(reinterpret_cast<const char *>(&len), sizeof(len));
        out.write(reinterpret_cast<const char *>(&id), sizeof(id));
        if (len > 0) out.write(tok.data(), len);
    }

    struct DiskMerge {
        uint64_t key;
        uint32_t rank;
        int32_t mergedId;
    };
    std::vector<DiskMerge> buf;
    buf.reserve(m_merges.size());
    for (const auto &[k, v] : m_merges) {
        buf.push_back(DiskMerge{k, v.rank, v.mergedId});
    }
    out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(DiskMerge)));
    out.close();
    if (out.good()) {
        fs::rename(tmpPath, cachePath, ec);
    } else {
        fs::remove(tmpPath, ec);
    }
}

bool SiglipBpeTokenizer::parseTokenizerJson(const fs::path &jsonPath, std::string *errorOut)
{
    std::ifstream in(jsonPath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        if (errorOut) *errorOut = "Failed to open tokenizer.json: " + jsonPath.string();
        return false;
    }
    const auto sz = in.tellg();
    if (sz <= 0 || sz > 256 * 1024 * 1024) {
        if (errorOut) *errorOut = "Invalid tokenizer.json size";
        return false;
    }
    std::string raw(static_cast<std::size_t>(sz), '\0');
    in.seekg(0);
    in.read(raw.data(), sz);
    in.close();

    // Locate `"model"` -> `"vocab"` object and `"merges"` array cleanly.
    const std::size_t modelPos = raw.find("\"model\"");
    if (modelPos == std::string::npos) {
        if (errorOut) *errorOut = "Missing \"model\" section in tokenizer.json";
        return false;
    }
    const std::size_t vocabKeyPos = raw.find("\"vocab\"", modelPos);
    if (vocabKeyPos == std::string::npos) {
        if (errorOut) *errorOut = "Missing \"vocab\" in tokenizer.json";
        return false;
    }

    const char *base = raw.data();
    const char *end = base + raw.size();
    const char *p = base + vocabKeyPos + 7;
    skipWs(p, end);
    if (p >= end || *p != ':') return false;
    ++p;
    skipWs(p, end);
    if (p >= end || *p != '{') return false;
    ++p;

    m_vocab.clear();
    m_vocab.reserve(262144);
    std::string key;
    bool closedVocab = false;
    while (p < end) {
        skipWs(p, end);
        if (p < end && *p == '}') {
            ++p;
            closedVocab = true;
            break;
        }
        if (!parseJsonString(p, end, key)) {
            if (errorOut) *errorOut = "Malformed vocab key in tokenizer.json";
            return false;
        }
        skipWs(p, end);
        if (p >= end || *p != ':') return false;
        ++p;
        int32_t id = 0;
        if (!parseJsonInt(p, end, id)) {
            if (errorOut) *errorOut = "Malformed vocab id in tokenizer.json";
            return false;
        }
        m_vocab.emplace(key, id);
        skipWs(p, end);
        if (p < end && *p == ',') ++p;
    }

    if (!closedVocab) {
        if (errorOut) *errorOut = "Unterminated vocab object in tokenizer.json";
        return false;
    }

    const std::size_t mergesKeyPos = raw.find("\"merges\"", static_cast<std::size_t>(p - base));
    if (mergesKeyPos == std::string::npos) {
        if (errorOut) *errorOut = "Missing \"merges\" in tokenizer.json";
        return false;
    }
    p = base + mergesKeyPos + 8;
    skipWs(p, end);
    if (p >= end || *p != ':') return false;
    ++p;
    skipWs(p, end);
    if (p >= end || *p != '[') return false;
    ++p;

    m_merges.clear();
    m_merges.reserve(600000);
    std::string left, right, combined;
    uint32_t rank = 0;
    bool closedMerges = false;
    while (p < end) {
        skipWs(p, end);
        if (p < end && *p == ']') {
            ++p;
            closedMerges = true;
            break;
        }
        if (*p == '[') {
            ++p;
            if (!parseJsonString(p, end, left)) return false;
            skipWs(p, end);
            if (p >= end || *p != ',') return false;
            ++p;
            if (!parseJsonString(p, end, right)) return false;
            skipWs(p, end);
            if (p >= end || *p != ']') return false;
            ++p;
        } else if (*p == '"') {
            // Space-delimited merge format fallback ("a b")
            if (!parseJsonString(p, end, combined)) return false;
            const auto sp = combined.find(' ');
            if (sp == std::string::npos) {
                ++rank;
                skipWs(p, end);
                if (p < end && *p == ',') ++p;
                continue;
            }
            left = combined.substr(0, sp);
            right = combined.substr(sp + 1);
        } else {
            return false;
        }

        auto itL = m_vocab.find(left);
        auto itR = m_vocab.find(right);
        if (itL != m_vocab.end() && itR != m_vocab.end()) {
            combined.clear();
            combined.reserve(left.size() + right.size());
            combined.append(left);
            combined.append(right);
            auto itM = m_vocab.find(combined);
            if (itM != m_vocab.end()) {
                m_merges.emplace(pairKey(itL->second, itR->second), MergeInfo{rank, itM->second});
            }
        }
        ++rank;
        skipWs(p, end);
        if (p < end && *p == ',') ++p;
    }

    return closedMerges && !m_vocab.empty();
}

bool SiglipBpeTokenizer::load(const fs::path &tokenizerJsonPath,
                              const fs::path &cachePath,
                              std::string *errorOut)
{
    std::error_code ec;
    if (!fs::exists(tokenizerJsonPath, ec)) {
        if (errorOut) *errorOut = "tokenizer.json not found: " + tokenizerJsonPath.string();
        return false;
    }
    const uint64_t srcSize = fs::file_size(tokenizerJsonPath, ec);
    const int64_t srcMtime = fs::last_write_time(tokenizerJsonPath, ec).time_since_epoch().count();

    bool ok = false;
    if (!cachePath.empty()) {
        ok = loadFromBinaryCache(cachePath, srcSize, srcMtime);
    }
    if (!ok) {
        if (!parseTokenizerJson(tokenizerJsonPath, errorOut)) {
            return false;
        }
        if (!cachePath.empty()) {
            saveBinaryCache(cachePath, srcSize, srcMtime);
        }
    }

    // Precompute byte fallback token IDs ("<0x00>" .. "<0xFF>")
    for (int b = 0; b < 256; ++b) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        auto it = m_vocab.find(buf);
        m_byteTokens[b] = (it != m_vocab.end()) ? it->second : kUnkId;
    }
    return true;
}

std::vector<int64_t> SiglipBpeTokenizer::encode(const QString &text) const
{
    std::vector<int64_t> result(kMaxSeqLen, kPadId);
    if (m_vocab.empty()) {
        result[0] = kEosId;
        return result;
    }

    // SigLIP2 Gemma BPE normalization: lowercase + trim + collapse whitespace + prepend leading '▁' (U+2581)
    // and replace spaces with '▁'. Without the leading '▁', non-ASCII words like "храм" (▁храм=200955)
    // miss their whole-word vocab entry and fracture into meaningless sub-tokens.
    const QString lowered = text.trimmed().toLower().simplified();
    if (lowered.isEmpty()) {
        result[0] = kEosId;
        return result;
    }

    QString normalized;
    normalized.reserve(lowered.size() + 4);
    normalized.append(QChar(0x2581));
    for (const QChar ch : lowered) {
        normalized.append(ch == QLatin1Char(' ') ? QChar(0x2581) : ch);
    }

    // Convert each Unicode codepoint into its initial vocab ID (or UTF-8 byte fallback IDs).
    std::vector<int32_t> ids;
    ids.reserve(static_cast<std::size_t>(normalized.size()) * 2);

    const auto ucs4 = normalized.toUcs4();
    std::string utf8Char;
    for (const char32_t cp : ucs4) {
        utf8Char.clear();
        appendUtf8(utf8Char, static_cast<uint32_t>(cp));
        auto it = m_vocab.find(utf8Char);
        if (it != m_vocab.end()) {
            ids.push_back(it->second);
        } else {
            for (unsigned char byte : utf8Char) {
                ids.push_back(m_byteTokens[byte]);
            }
        }
    }

    // Standard BPE greedy lowest-rank merge loop (token IDs only -> zero string allocations!).
    while (ids.size() > 1) {
        uint32_t bestRank = std::numeric_limits<uint32_t>::max();
        int32_t bestMerged = -1;
        int32_t bestL = -1, bestR = -1;

        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = m_merges.find(pairKey(ids[i], ids[i + 1]));
            if (it != m_merges.end() && it->second.rank < bestRank) {
                bestRank = it->second.rank;
                bestMerged = it->second.mergedId;
                bestL = ids[i];
                bestR = ids[i + 1];
            }
        }
        if (bestMerged < 0) {
            break;
        }

        std::size_t w = 0;
        for (std::size_t i = 0; i < ids.size();) {
            if (i + 1 < ids.size() && ids[i] == bestL && ids[i + 1] == bestR) {
                ids[w++] = bestMerged;
                i += 2;
            } else {
                ids[w++] = ids[i++];
            }
        }
        ids.resize(w);
    }

    const std::size_t copyCount = std::min<std::size_t>(ids.size(), kMaxSeqLen - 1);
    for (std::size_t i = 0; i < copyCount; ++i) {
        result[i] = static_cast<int64_t>(ids[i]);
    }
    result[copyCount] = kEosId;
    return result;
}

} // namespace KdeVisualSearch
