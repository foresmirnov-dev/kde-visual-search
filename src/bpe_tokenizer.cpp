/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "bpe_tokenizer.h"

#include <QList>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fs = std::filesystem;

namespace KdeVisualSearch
{

namespace
{
constexpr uint32_t kCacheMagic = 0x53474C32U; // "SGL2"
constexpr uint32_t kCacheVersion = 2;

struct CacheHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t srcSize;
    int64_t srcMtime;
    uint32_t vocabCount;
    uint32_t mergeCount;
    uint32_t arenaBytes;
    uint32_t reserved;
};
static_assert(sizeof(CacheHeader) == 40);

uint64_t pairKey(int32_t a, int32_t b)
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

void appendUtf8(std::string &out, uint32_t cp)
{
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

constexpr std::size_t alignUp8(std::size_t n)
{
    return (n + 7U) & ~std::size_t(7U);
}

} // namespace

SiglipBpeTokenizer::~SiglipBpeTokenizer()
{
    resetStorage();
}

void SiglipBpeTokenizer::resetStorage()
{
    if (m_mmapBase && m_mmapBase != MAP_FAILED) {
        ::munmap(m_mmapBase, m_mmapSize);
    }
    m_mmapBase = nullptr;
    m_mmapSize = 0;
    m_vocabData = nullptr;
    m_vocabCount = 0;
    m_mergeData = nullptr;
    m_mergeCount = 0;
    m_arenaData = nullptr;
    m_arenaBytes = 0;
    m_ownedVocab.clear();
    m_ownedVocab.shrink_to_fit();
    m_ownedMerges.clear();
    m_ownedMerges.shrink_to_fit();
    m_ownedArena.clear();
    m_ownedArena.shrink_to_fit();
}

bool SiglipBpeTokenizer::loadFromMmapCache(const fs::path &cachePath, uint64_t srcSize, int64_t srcMtime)
{
    const int fd = ::open(cachePath.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(CacheHeader))
        || st.st_size > 128LL * 1024LL * 1024LL) {
        ::close(fd);
        return false;
    }

    const std::size_t fileSize = static_cast<std::size_t>(st.st_size);
    void *mapped = ::mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return false;
    }

    const auto *base = static_cast<const uint8_t *>(mapped);
    CacheHeader hdr{};
    std::memcpy(&hdr, base, sizeof(CacheHeader));

    if (hdr.magic != kCacheMagic || hdr.version != kCacheVersion || hdr.srcSize != srcSize || hdr.srcMtime != srcMtime
        || hdr.vocabCount == 0 || hdr.vocabCount > 2'000'000U || hdr.mergeCount > 5'000'000U
        || hdr.arenaBytes == 0 || hdr.arenaBytes > 64U * 1024U * 1024U) {
        ::munmap(mapped, fileSize);
        return false;
    }

    const std::size_t vocabOff = alignUp8(sizeof(CacheHeader));
    const std::size_t vocabBytes = static_cast<std::size_t>(hdr.vocabCount) * sizeof(VocabEntry);
    const std::size_t mergeOff = alignUp8(vocabOff + vocabBytes);
    const std::size_t mergeBytes = static_cast<std::size_t>(hdr.mergeCount) * sizeof(MergeEntry);
    const std::size_t arenaOff = alignUp8(mergeOff + mergeBytes);
    const std::size_t totalNeeded = arenaOff + static_cast<std::size_t>(hdr.arenaBytes);
    if (totalNeeded > fileSize) {
        ::munmap(mapped, fileSize);
        return false;
    }

    const auto *vPtr = reinterpret_cast<const VocabEntry *>(base + vocabOff);
    const auto *mPtr = reinterpret_cast<const MergeEntry *>(base + mergeOff);
    const auto *aPtr = reinterpret_cast<const char *>(base + arenaOff);

    // Quick structural integrity check on boundary entries (prevents corrupt file crashes).
    for (uint32_t i = 0; i < hdr.vocabCount; ++i) {
        if (static_cast<uint64_t>(vPtr[i].offset) + static_cast<uint64_t>(vPtr[i].len) > hdr.arenaBytes
            || vPtr[i].id < 0) {
            ::munmap(mapped, fileSize);
            return false;
        }
    }

    resetStorage();
    m_mmapBase = mapped;
    m_mmapSize = fileSize;
    m_vocabData = vPtr;
    m_vocabCount = hdr.vocabCount;
    m_mergeData = mPtr;
    m_mergeCount = hdr.mergeCount;
    m_arenaData = aPtr;
    m_arenaBytes = hdr.arenaBytes;
    return true;
}

bool SiglipBpeTokenizer::buildFlatFromJson(const fs::path &jsonPath,
                                           const fs::path &cachePath,
                                           uint64_t srcSize,
                                           int64_t srcMtime,
                                           std::string *errorOut)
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

    // Temporary map used ONLY during one-time JSON parsing, freed immediately after building flat cache.
    std::unordered_map<std::string, int32_t> tmpVocab;
    tmpVocab.reserve(262144);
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
        if (id >= 0) {
            tmpVocab.emplace(key, id);
        }
        skipWs(p, end);
        if (p < end && *p == ',') ++p;
    }

    if (!closedVocab || tmpVocab.empty()) {
        if (errorOut) *errorOut = "Unterminated or empty vocab object in tokenizer.json";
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

    std::vector<MergeEntry> merges;
    merges.reserve(600000);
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

        auto itL = tmpVocab.find(left);
        auto itR = tmpVocab.find(right);
        if (itL != tmpVocab.end() && itR != tmpVocab.end()) {
            combined.clear();
            combined.reserve(left.size() + right.size());
            combined.append(left);
            combined.append(right);
            auto itM = tmpVocab.find(combined);
            if (itM != tmpVocab.end()) {
                merges.push_back(MergeEntry{pairKey(itL->second, itR->second), rank, itM->second});
            }
        }
        ++rank;
        skipWs(p, end);
        if (p < end && *p == ',') ++p;
    }

    if (!closedMerges) {
        return false;
    }

    // Build flat sorted vocab + contiguous string arena.
    std::vector<std::pair<std::string, int32_t>> sortedVocab;
    sortedVocab.reserve(tmpVocab.size());
    std::size_t totalArenaBytes = 0;
    for (auto &[tok, id] : tmpVocab) {
        const std::size_t clampedLen = std::min<std::size_t>(tok.size(), 65535);
        totalArenaBytes += clampedLen;
        sortedVocab.emplace_back(tok.substr(0, clampedLen), id);
    }
    tmpVocab.clear();
    std::sort(sortedVocab.begin(), sortedVocab.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    std::vector<char> arena;
    arena.reserve(totalArenaBytes);
    std::vector<VocabEntry> flatVocab;
    flatVocab.reserve(sortedVocab.size());
    for (const auto &[tok, id] : sortedVocab) {
        const uint32_t off = static_cast<uint32_t>(arena.size());
        const uint16_t len = static_cast<uint16_t>(tok.size());
        arena.insert(arena.end(), tok.data(), tok.data() + len);
        flatVocab.push_back(VocabEntry{off, len, 0, id});
    }
    sortedVocab.clear();
    sortedVocab.shrink_to_fit();

    // Sort merges by key (keep lowest rank on duplicate key).
    std::sort(merges.begin(), merges.end(), [](const MergeEntry &a, const MergeEntry &b) {
        if (a.key != b.key) return a.key < b.key;
        return a.rank < b.rank;
    });
    merges.erase(std::unique(merges.begin(), merges.end(),
                             [](const MergeEntry &a, const MergeEntry &b) { return a.key == b.key; }),
                 merges.end());

    // Persist flat binary cache and mmap it immediately (frees 100% of temporary heap!).
    if (!cachePath.empty()) {
        std::error_code ec;
        fs::create_directories(cachePath.parent_path(), ec);
        const fs::path tmpPath = cachePath.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (out.is_open()) {
            CacheHeader hdr{};
            hdr.magic = kCacheMagic;
            hdr.version = kCacheVersion;
            hdr.srcSize = srcSize;
            hdr.srcMtime = srcMtime;
            hdr.vocabCount = static_cast<uint32_t>(flatVocab.size());
            hdr.mergeCount = static_cast<uint32_t>(merges.size());
            hdr.arenaBytes = static_cast<uint32_t>(arena.size());
            hdr.reserved = 0;

            const std::size_t vocabOff = alignUp8(sizeof(CacheHeader));
            const std::size_t vocabBytes = flatVocab.size() * sizeof(VocabEntry);
            const std::size_t mergeOff = alignUp8(vocabOff + vocabBytes);
            const std::size_t mergeBytes = merges.size() * sizeof(MergeEntry);
            const std::size_t arenaOff = alignUp8(mergeOff + mergeBytes);

            auto writePad = [&](std::size_t curPos, std::size_t targetPos) {
                static const char zeros[8] = {};
                if (targetPos > curPos) {
                    out.write(zeros, static_cast<std::streamsize>(targetPos - curPos));
                }
            };

            out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
            writePad(sizeof(hdr), vocabOff);
            out.write(reinterpret_cast<const char *>(flatVocab.data()), static_cast<std::streamsize>(vocabBytes));
            writePad(vocabOff + vocabBytes, mergeOff);
            out.write(reinterpret_cast<const char *>(merges.data()), static_cast<std::streamsize>(mergeBytes));
            writePad(mergeOff + mergeBytes, arenaOff);
            out.write(arena.data(), static_cast<std::streamsize>(arena.size()));
            out.close();

            if (out.good()) {
                fs::rename(tmpPath, cachePath, ec);
                if (!ec && loadFromMmapCache(cachePath, srcSize, srcMtime)) {
                    return true;
                }
            } else {
                fs::remove(tmpPath, ec);
            }
        }
    }

    // Fallback: keep flat owned vectors in RAM (~15 MiB, still 3.7x smaller than unordered_map).
    resetStorage();
    m_ownedVocab = std::move(flatVocab);
    m_ownedMerges = std::move(merges);
    m_ownedArena = std::move(arena);
    m_vocabData = m_ownedVocab.data();
    m_vocabCount = static_cast<uint32_t>(m_ownedVocab.size());
    m_mergeData = m_ownedMerges.data();
    m_mergeCount = static_cast<uint32_t>(m_ownedMerges.size());
    m_arenaData = m_ownedArena.data();
    m_arenaBytes = static_cast<uint32_t>(m_ownedArena.size());
    return m_vocabCount > 0;
}

int32_t SiglipBpeTokenizer::findVocabId(std::string_view token) const
{
    if (!m_vocabData || m_vocabCount == 0) return -1;
    uint32_t lo = 0;
    uint32_t hi = m_vocabCount;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const VocabEntry &e = m_vocabData[mid];
        const std::string_view cand(m_arenaData + e.offset, e.len);
        const int cmp = cand.compare(token);
        if (cmp < 0) {
            lo = mid + 1;
        } else if (cmp > 0) {
            hi = mid;
        } else {
            return e.id;
        }
    }
    return -1;
}

const SiglipBpeTokenizer::MergeEntry *SiglipBpeTokenizer::findMerge(uint64_t key) const
{
    if (!m_mergeData || m_mergeCount == 0) return nullptr;
    uint32_t lo = 0;
    uint32_t hi = m_mergeCount;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const uint64_t k = m_mergeData[mid].key;
        if (k < key) {
            lo = mid + 1;
        } else if (k > key) {
            hi = mid;
        } else {
            return &m_mergeData[mid];
        }
    }
    return nullptr;
}

void SiglipBpeTokenizer::initByteTokens()
{
    for (int b = 0; b < 256; ++b) {
        char buf[16];
        const int n = std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        const int32_t id = (n > 0) ? findVocabId(std::string_view(buf, static_cast<std::size_t>(n))) : -1;
        m_byteTokens[b] = (id >= 0) ? id : kUnkId;
    }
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
        ok = loadFromMmapCache(cachePath, srcSize, srcMtime);
    }
    if (!ok) {
        if (!buildFlatFromJson(tokenizerJsonPath, cachePath, srcSize, srcMtime, errorOut)) {
            return false;
        }
    }

    initByteTokens();
    return true;
}

std::vector<int64_t> SiglipBpeTokenizer::encode(const QString &text) const
{
    std::vector<int64_t> result(kMaxSeqLen, kPadId);
    if (!isLoaded()) {
        result[0] = kEosId;
        return result;
    }

    QString lowered = text.trimmed().toLower().simplified();
    if (lowered.isEmpty()) {
        result[0] = kEosId;
        return result;
    }
    // Bound input length before the O(N^2) BPE merge loop (SigLIP2 uses at most 64 tokens anyway).
    constexpr qsizetype kMaxInputChars = 512;
    if (lowered.size() > kMaxInputChars) {
        lowered.truncate(kMaxInputChars);
    }

    QString normalized;
    normalized.reserve(lowered.size() + 4);
    normalized.append(QChar(0x2581));
    for (const QChar ch : lowered) {
        normalized.append(ch == QLatin1Char(' ') ? QChar(0x2581) : ch);
    }

    std::vector<int32_t> ids;
    ids.reserve(static_cast<std::size_t>(normalized.size()) * 2);

    const auto ucs4 = normalized.toUcs4();
    std::string utf8Char;
    for (const char32_t cp : ucs4) {
        utf8Char.clear();
        appendUtf8(utf8Char, static_cast<uint32_t>(cp));
        const int32_t vid = findVocabId(utf8Char);
        if (vid >= 0) {
            ids.push_back(vid);
        } else {
            for (unsigned char byte : utf8Char) {
                ids.push_back(m_byteTokens[byte]);
            }
        }
    }

    while (ids.size() > 1) {
        uint32_t bestRank = std::numeric_limits<uint32_t>::max();
        int32_t bestMerged = -1;
        int32_t bestL = -1, bestR = -1;

        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            if (const MergeEntry *me = findMerge(pairKey(ids[i], ids[i + 1]))) {
                if (me->rank < bestRank) {
                    bestRank = me->rank;
                    bestMerged = me->mergedId;
                    bestL = ids[i];
                    bestR = ids[i + 1];
                }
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
