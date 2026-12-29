/*
    SPDX-FileCopyrightText: 2026 kde-visual-search contributors
    SPDX-License-Identifier: LGPL-2.0-or-later
*/

#include "text_embedder.h"

#include <QByteArray>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QStandardPaths>
#include <QXmlStreamReader>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace fs = std::filesystem;
using namespace KdeInference;

namespace KdeVisualSearch
{

namespace
{
constexpr uint32_t kUnigramCacheMagic = 0x554E4947U; // "UNIG"
constexpr uint32_t kUnigramCacheVersion = 1;

bool isRegularFile(const fs::path &p)
{
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

fs::path resolveGenericDataDir(const fs::path &overrideDir)
{
    if (!overrideDir.empty()) return overrideDir;
    const QByteArray envXdg = qgetenv("XDG_DATA_HOME");
    if (!envXdg.isEmpty()) {
        return fs::path(QString::fromLocal8Bit(envXdg).toStdString());
    }
    const QString loc = QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation);
    if (!loc.isEmpty()) {
        return fs::path(loc.toStdString());
    }
    return fs::path(QDir::homePath().toStdString()) / ".local" / "share";
}

bool l2NormalizeVec(std::vector<float> &vec)
{
    if (vec.empty()) return false;
    double sumSq = 0.0;
    for (float v : vec) {
        if (!std::isfinite(v)) return false;
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(sumSq);
    if (!std::isfinite(norm) || norm < 1e-6) return false;
    const float inv = static_cast<float>(1.0 / norm);
    for (float &v : vec) v *= inv;
    return true;
}

bool isUtf8Continuation(unsigned char c)
{
    return (c & 0xC0U) == 0x80U;
}
} // namespace

DocQuantizedEmbedding DocQuantizedEmbedding::quantize(const std::vector<float> &emb)
{
    DocQuantizedEmbedding out;
    out.q.resize(emb.size(), 0);
    float maxAbs = 0.0f;
    for (float v : emb) {
        const float a = std::fabs(v);
        if (a > maxAbs) maxAbs = a;
    }
    if (maxAbs < 1e-9f || emb.empty()) {
        out.scale = 0.0f;
        return out;
    }
    out.scale = maxAbs / 127.0f;
    const float inv = 127.0f / maxAbs;
    for (std::size_t i = 0; i < emb.size(); ++i) {
        const int qi = static_cast<int>(std::lround(emb[i] * inv));
        out.q[i] = static_cast<int8_t>(std::clamp(qi, -127, 127));
    }
    return out;
}

float DocQuantizedEmbedding::dotWith(const DocQuantizedEmbedding &other) const noexcept
{
    if (q.empty() || q.size() != other.q.size()) return 0.0f;
    int32_t acc = 0;
    const std::size_t n = q.size();
    const int8_t *a = q.data();
    const int8_t *b = other.q.data();
    for (std::size_t i = 0; i < n; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return static_cast<float>(acc) * (scale * other.scale);
}

std::vector<uint8_t> DocQuantizedEmbedding::serialize() const
{
    std::vector<uint8_t> blob(sizeof(float) + q.size());
    std::memcpy(blob.data(), &scale, sizeof(float));
    if (!q.empty()) {
        std::memcpy(blob.data() + sizeof(float), q.data(), q.size());
    }
    return blob;
}

bool DocQuantizedEmbedding::deserialize(const void *blob, std::size_t bytes, DocQuantizedEmbedding &out)
{
    if (!blob || bytes <= sizeof(float)) return false;
    float s = 0.0f;
    std::memcpy(&s, blob, sizeof(float));
    if (!std::isfinite(s) || s < 0.0f) return false;
    const std::size_t dim = bytes - sizeof(float);
    if (dim < 32 || dim > 4096) return false;
    out.scale = s;
    out.q.resize(dim);
    std::memcpy(out.q.data(), static_cast<const uint8_t *>(blob) + sizeof(float), dim);
    return true;
}

bool XlmRobertaUnigramTokenizer::loadBinaryCache(const fs::path &cachePath, uint64_t srcSize, int64_t srcMtime)
{
    std::ifstream in(cachePath, std::ios::binary);
    if (!in.is_open()) return false;

    uint32_t magic = 0, ver = 0, count = 0, maxPiece = 0;
    uint64_t fSize = 0;
    int64_t fMtime = 0;
    in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char *>(&ver), sizeof(ver));
    in.read(reinterpret_cast<char *>(&fSize), sizeof(fSize));
    in.read(reinterpret_cast<char *>(&fMtime), sizeof(fMtime));
    in.read(reinterpret_cast<char *>(&count), sizeof(count));
    in.read(reinterpret_cast<char *>(&maxPiece), sizeof(maxPiece));
    if (!in.good() || magic != kUnigramCacheMagic || ver != kUnigramCacheVersion
        || fSize != srcSize || fMtime != srcMtime || count == 0 || count > 1'000'000) {
        return false;
    }

    m_pieceToIdScore.clear();
    m_pieceToIdScore.reserve(count);
    m_maxPieceBytes = maxPiece;

    std::string piece;
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t len = 0;
        int32_t id = 0;
        float score = 0.0f;
        in.read(reinterpret_cast<char *>(&len), sizeof(len));
        in.read(reinterpret_cast<char *>(&id), sizeof(id));
        in.read(reinterpret_cast<char *>(&score), sizeof(score));
        if (!in.good() || len > 512) {
            m_pieceToIdScore.clear();
            return false;
        }
        piece.resize(len);
        if (len > 0) {
            in.read(piece.data(), len);
            if (!in.good()) {
                m_pieceToIdScore.clear();
                return false;
            }
            m_pieceToIdScore.emplace(piece, PieceInfo{id, score});
        }
    }
    return !m_pieceToIdScore.empty();
}

void XlmRobertaUnigramTokenizer::saveBinaryCache(const fs::path &cachePath, uint64_t srcSize, int64_t srcMtime) const
{
    if (cachePath.empty() || m_pieceToIdScore.empty()) return;
    std::error_code ec;
    fs::create_directories(cachePath.parent_path(), ec);
    const fs::path tmpPath = cachePath.string() + ".tmp";
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return;

    const uint32_t magic = kUnigramCacheMagic;
    const uint32_t ver = kUnigramCacheVersion;
    const uint32_t count = static_cast<uint32_t>(m_pieceToIdScore.size());
    const uint32_t maxPiece = static_cast<uint32_t>(m_maxPieceBytes);
    out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char *>(&ver), sizeof(ver));
    out.write(reinterpret_cast<const char *>(&srcSize), sizeof(srcSize));
    out.write(reinterpret_cast<const char *>(&srcMtime), sizeof(srcMtime));
    out.write(reinterpret_cast<const char *>(&count), sizeof(count));
    out.write(reinterpret_cast<const char *>(&maxPiece), sizeof(maxPiece));

    for (const auto &[piece, info] : m_pieceToIdScore) {
        const uint16_t len = static_cast<uint16_t>(std::min<std::size_t>(piece.size(), 512));
        out.write(reinterpret_cast<const char *>(&len), sizeof(len));
        out.write(reinterpret_cast<const char *>(&info.id), sizeof(info.id));
        out.write(reinterpret_cast<const char *>(&info.score), sizeof(info.score));
        if (len > 0) {
            out.write(piece.data(), len);
        }
    }
    out.close();
    if (out.good()) {
        fs::rename(tmpPath, cachePath, ec);
    } else {
        fs::remove(tmpPath, ec);
    }
}

bool XlmRobertaUnigramTokenizer::load(const fs::path &tokenizerJsonPath,
                                      const fs::path &cachePath,
                                      std::string *errorOut)
{
    std::error_code ec;
    if (!fs::is_regular_file(tokenizerJsonPath, ec) || ec) {
        if (errorOut) *errorOut = "Tokenizer file not found: " + tokenizerJsonPath.string();
        return false;
    }
    const QFileInfo fi(QString::fromStdString(tokenizerJsonPath.string()));
    const uint64_t srcSize = static_cast<uint64_t>(std::max<qint64>(0, fi.size()));
    const int64_t srcMtime = fi.lastModified().toSecsSinceEpoch();

    if (!cachePath.empty() && loadBinaryCache(cachePath, srcSize, srcMtime)) {
        return true;
    }

    QFile f(QString::fromStdString(tokenizerJsonPath.string()));
    if (!f.open(QIODevice::ReadOnly)) {
        if (errorOut) *errorOut = "Failed opening tokenizer.json";
        return false;
    }
    QJsonParseError parseErr;
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &parseErr);
    if (parseErr.error != QJsonParseError::NoError || !doc.isObject()) {
        if (errorOut) *errorOut = "Invalid tokenizer.json: " + parseErr.errorString().toStdString();
        return false;
    }

    const QJsonObject modelObj = doc.object().value(QStringLiteral("model")).toObject();
    const QJsonArray vocabArr = modelObj.value(QStringLiteral("vocab")).toArray();
    if (vocabArr.isEmpty()) {
        if (errorOut) *errorOut = "tokenizer.json has empty model.vocab";
        return false;
    }

    m_pieceToIdScore.clear();
    m_pieceToIdScore.reserve(static_cast<std::size_t>(vocabArr.size()));
    m_maxPieceBytes = 0;

    for (int i = 0; i < vocabArr.size(); ++i) {
        const QJsonArray pair = vocabArr.at(i).toArray();
        if (pair.size() < 2) continue;
        const QByteArray utf8 = pair.at(0).toString().toUtf8();
        if (utf8.isEmpty()) continue;
        const float score = static_cast<float>(pair.at(1).toDouble(-10.0));
        std::string piece(utf8.constData(), static_cast<std::size_t>(utf8.size()));
        m_maxPieceBytes = std::max(m_maxPieceBytes, piece.size());
        // Keep highest-score entry if duplicates exist
        auto it = m_pieceToIdScore.find(piece);
        if (it == m_pieceToIdScore.end()) {
            m_pieceToIdScore.emplace(std::move(piece), PieceInfo{static_cast<int32_t>(i), score});
        }
    }

    if (m_pieceToIdScore.empty()) {
        if (errorOut) *errorOut = "No Unigram pieces parsed from tokenizer.json";
        return false;
    }

    if (!cachePath.empty()) {
        saveBinaryCache(cachePath, srcSize, srcMtime);
    }
    return true;
}

XlmRobertaUnigramTokenizer::EncodedInput XlmRobertaUnigramTokenizer::encode(const QString &text, std::size_t maxLen) const
{
    EncodedInput out;
    out.inputIds.assign(maxLen, kPadId);
    out.attentionMask.assign(maxLen, 0);
    if (maxLen < 2) return out;

    // SentencePiece Metaspace normalization: collapse whitespace, prepend '▁' (U+2581), replace spaces with '▁'.
    const QString cleaned = text.simplified();
    std::vector<int32_t> tokens;
    tokens.reserve(maxLen);
    tokens.push_back(kBosId);

    if (!cleaned.isEmpty() && !m_pieceToIdScore.empty()) {
        static const std::string kSp = "\xE2\x96\x81"; // U+2581 '▁'
        std::string s = kSp;
        const QByteArray utf8 = cleaned.toUtf8();
        s.reserve(static_cast<std::size_t>(utf8.size()) + 32);
        for (char c : utf8) {
            if (c == ' ') {
                s += kSp;
            } else {
                s.push_back(c);
            }
        }

        // Collect valid UTF-8 codepoint boundaries
        const std::size_t n = s.size();
        std::vector<std::size_t> boundaries;
        boundaries.reserve(n + 1);
        for (std::size_t i = 0; i < n; ++i) {
            if (!isUtf8Continuation(static_cast<unsigned char>(s[i]))) {
                boundaries.push_back(i);
            }
        }
        boundaries.push_back(n);

        const std::size_t m = boundaries.size() - 1;
        const float kNegInf = -1e30f;
        std::vector<float> bestScore(m + 1, kNegInf);
        std::vector<std::size_t> prevNode(m + 1, 0);
        std::vector<int32_t> bestToken(m + 1, kUnkId);
        bestScore[0] = 0.0f;

        for (std::size_t i = 0; i < m; ++i) {
            if (bestScore[i] <= kNegInf * 0.5f) continue;
            const std::size_t startByte = boundaries[i];
            bool matchedAny = false;
            for (std::size_t j = i + 1; j <= m; ++j) {
                const std::size_t endByte = boundaries[j];
                const std::size_t len = endByte - startByte;
                if (len > m_maxPieceBytes) break;
                const auto it = m_pieceToIdScore.find(s.substr(startByte, len));
                if (it != m_pieceToIdScore.end()) {
                    matchedAny = true;
                    const float candScore = bestScore[i] + it->second.score;
                    if (candScore > bestScore[j]) {
                        bestScore[j] = candScore;
                        prevNode[j] = i;
                        bestToken[j] = it->second.id;
                    }
                }
            }
            if (!matchedAny) {
                // Single UTF-8 character fallback -> <unk>
                const float unkScore = bestScore[i] - 25.0f;
                if (unkScore > bestScore[i + 1]) {
                    bestScore[i + 1] = unkScore;
                    prevNode[i + 1] = i;
                    bestToken[i + 1] = kUnkId;
                }
            }
        }

        std::vector<int32_t> rev;
        for (std::size_t cur = m; cur > 0; cur = prevNode[cur]) {
            rev.push_back(bestToken[cur]);
            if (prevNode[cur] >= cur) break;
        }
        std::reverse(rev.begin(), rev.end());

        const std::size_t room = maxLen - 2; // reserve <s> and </s>
        const std::size_t take = std::min(room, rev.size());
        for (std::size_t i = 0; i < take; ++i) {
            // Merge consecutive <unk>
            if (rev[i] == kUnkId && !tokens.empty() && tokens.back() == kUnkId) continue;
            tokens.push_back(rev[i]);
        }
    }

    tokens.push_back(kEosId);
    const std::size_t used = std::min(maxLen, tokens.size());
    for (std::size_t i = 0; i < used; ++i) {
        out.inputIds[i] = static_cast<int64_t>(tokens[i]);
        out.attentionMask[i] = 1;
    }
    return out;
}

QString extractDocumentText(const QString &filePath, std::size_t maxChars)
{
    const QFileInfo fi(filePath);
    if (!fi.exists() || !fi.isFile() || !fi.isReadable()) return {};

    const QString cleanPath = fi.absoluteFilePath();
    const QString ext = fi.suffix().toLower();

    auto clampText = [maxChars](QString s) -> QString {
        if (static_cast<std::size_t>(s.size()) > maxChars) {
            s.truncate(static_cast<qsizetype>(maxChars));
        }
        return s;
    };

    if (ext == QLatin1String("txt") || ext == QLatin1String("md")) {
        QFile f(cleanPath);
        if (!f.open(QIODevice::ReadOnly)) return {};
        const QByteArray raw = f.read(static_cast<qint64>(maxChars * 4));
        return clampText(QString::fromUtf8(raw));
    }

    if (ext == QLatin1String("pdf")) {
        const QString bin = QStandardPaths::findExecutable(QStringLiteral("pdftotext"));
        if (bin.isEmpty()) return {};
        QProcess proc;
        proc.start(bin, {QStringLiteral("-nopgbrk"), QStringLiteral("-enc"), QStringLiteral("UTF-8"),
                         QStringLiteral("--"), cleanPath, QStringLiteral("-")});
        if (!proc.waitForFinished(10'000) || proc.exitStatus() != QProcess::NormalExit || proc.exitCode() != 0) {
            proc.kill();
            proc.waitForFinished(1000);
            return {};
        }
        return clampText(QString::fromUtf8(proc.readAllStandardOutput()));
    }

    if (ext == QLatin1String("docx")) {
        const QString bin = QStandardPaths::findExecutable(QStringLiteral("unzip"));
        if (bin.isEmpty()) return {};
        QProcess proc;
        proc.start(bin, {QStringLiteral("-p"), QStringLiteral("--"), cleanPath, QStringLiteral("word/document.xml")});
        if (!proc.waitForFinished(10'000) || proc.exitStatus() != QProcess::NormalExit || proc.exitCode() != 0) {
            proc.kill();
            proc.waitForFinished(1000);
            return {};
        }
        const QByteArray xmlBytes = proc.readAllStandardOutput();
        if (xmlBytes.isEmpty()) return {};
        QXmlStreamReader xr(xmlBytes);
        QString out;
        out.reserve(std::min<qsizetype>(static_cast<qsizetype>(maxChars), xmlBytes.size() / 2));
        while (!xr.atEnd() && static_cast<std::size_t>(out.size()) < maxChars) {
            const auto tok = xr.readNext();
            if (tok == QXmlStreamReader::Characters) {
                out.append(xr.text());
            } else if (tok == QXmlStreamReader::EndElement
                       && (xr.name() == QLatin1String("p") || xr.name() == QLatin1String("tr")
                           || xr.name() == QLatin1String("br"))) {
                out.append(QLatin1Char('\n'));
            }
        }
        return clampText(out);
    }

    return {};
}

std::vector<DocumentTextChunk> chunkDocumentText(const QString &text,
                                                 int chunkChars,
                                                 int overlapChars,
                                                 int maxChunks)
{
    std::vector<DocumentTextChunk> out;
    const QString clean = text.simplified();
    if (clean.size() < 24 || chunkChars <= 0 || maxChunks <= 0) return out;

    const int safeOverlap = std::clamp(overlapChars, 0, chunkChars / 2);
    const int step = std::max(1, chunkChars - safeOverlap);

    int pos = 0;
    int idx = 0;
    while (pos < clean.size() && idx < maxChunks) {
        int end = std::min<int>(clean.size(), pos + chunkChars);
        // Snap end to nearest space boundary if not at end of string
        if (end < clean.size()) {
            const int sp = clean.lastIndexOf(QLatin1Char(' '), end);
            if (sp > pos + chunkChars / 2) {
                end = sp;
            }
        }
        const QString chunkStr = clean.mid(pos, end - pos).trimmed();
        if (chunkStr.size() >= 20) {
            QString snippet = chunkStr.left(110).trimmed();
            if (chunkStr.size() > 110) {
                const int sp = snippet.lastIndexOf(QLatin1Char(' '));
                if (sp > 60) snippet = snippet.left(sp);
                snippet.append(QStringLiteral("…"));
            }
            out.push_back(DocumentTextChunk{idx++, chunkStr, snippet});
        }
        if (end >= clean.size()) break;
        pos = std::max(pos + 1, end - safeOverlap);
    }
    return out;
}

TextEmbedder::~TextEmbedder()
{
    releaseSession();
}

std::optional<InstalledDocModel> TextEmbedder::resolveInstalledModel(const fs::path &genericDataDir)
{
    const fs::path dataRoot = resolveGenericDataDir(genericDataDir);
    const fs::path modelsRoot = dataRoot / "ai-models";

    // 1. Preferred compact ONNX multilingual-e5-small (384-dim, ~118 MB INT8)
    {
        const fs::path dir = modelsRoot / "embeddings" / "multilingual-e5-small";
        const fs::path tok = dir / "tokenizer.json";
        if (isRegularFile(tok)) {
            for (const char *mn : {"model.onnx", "model_int8.onnx"}) {
                if (isRegularFile(dir / mn)) {
                    return InstalledDocModel{"multilingual-e5-small", dir / mn, tok, true, false};
                }
            }
        }
    }

    // 2. BGE-M3 in shared ai-models/embeddings/bge-m3
    {
        const fs::path dir = modelsRoot / "embeddings" / "bge-m3";
        const fs::path tok = dir / "tokenizer.json";
        if (isRegularFile(tok)) {
            for (const char *mn : {"openvino_model.xml", "model.onnx", "model_int8.onnx"}) {
                if (isRegularFile(dir / mn)) {
                    return InstalledDocModel{"bge-m3", dir / mn, tok, false, true};
                }
            }
        }
    }

    // 3. Existing local OpenVINO BGE-M3 INT8 (when present under XDG_DATA_HOME/npu-ai-server/models)
    {
        const fs::path dir = dataRoot / "npu-ai-server" / "models" / "bge-m3-int8-ov";
        const fs::path tok = dir / "tokenizer.json";
        const fs::path xml = dir / "openvino_model.xml";
        if (isRegularFile(tok) && isRegularFile(xml)) {
            return InstalledDocModel{"bge-m3-int8-ov", xml, tok, false, true};
        }
    }

    return std::nullopt;
}

bool TextEmbedder::ensureLoadedLocked(std::string *errorOut)
{
    if (m_session && m_tokenizer.isLoaded()) return true;

    const auto info = resolveInstalledModel();
    if (!info.has_value()) {
        if (errorOut) *errorOut = "No local document embedding model installed";
        return false;
    }

    const fs::path cacheDir = Engine::defaultCacheDir() / "doc_embed" / info->id;
    if (!m_tokenizer.isLoaded()) {
        if (!m_tokenizer.load(info->tokenizerPath, cacheDir / "tokenizer_unigram_v1.bin", errorOut)) {
            return false;
        }
    }

    SessionOptions opts;
    opts.backendPreference = (info->modelPath.extension() == ".xml") ? "openvino" : "auto";
    opts.devicePreference = DeviceKind::Auto;
    opts.preferFloat32 = true;
    opts.cacheDir = cacheDir;
    opts.staticInputShapes["input_ids"] = {1, static_cast<int64_t>(XlmRobertaUnigramTokenizer::kMaxSeqLen)};
    opts.staticInputShapes["attention_mask"] = {1, static_cast<int64_t>(XlmRobertaUnigramTokenizer::kMaxSeqLen)};

    m_session = Engine::loadModel(info->modelPath, opts);
    m_modelInfo = info;
    m_activeDevice = m_session->activeDeviceLabel();
    return true;
}

std::optional<std::vector<float>> TextEmbedder::encodeInternal(const QString &text,
                                                               bool isQuery,
                                                               std::string *errorOut) noexcept
{
    try {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (!ensureLoadedLocked(errorOut)) return std::nullopt;

        QString prepared = text.simplified();
        if (prepared.isEmpty()) return std::nullopt;
        if (m_modelInfo->useE5Prefix) {
            prepared = (isQuery ? QStringLiteral("query: ") : QStringLiteral("passage: ")) + prepared;
        }

        const auto enc = m_tokenizer.encode(prepared, XlmRobertaUnigramTokenizer::kMaxSeqLen);
        Tensor inputIds = Tensor::makeInt64({1, static_cast<int64_t>(enc.inputIds.size())}, 0);
        Tensor attMask = Tensor::makeInt64({1, static_cast<int64_t>(enc.attentionMask.size())}, 0);
        std::memcpy(inputIds.int64Data(), enc.inputIds.data(), enc.inputIds.size() * sizeof(int64_t));
        std::memcpy(attMask.int64Data(), enc.attentionMask.data(), enc.attentionMask.size() * sizeof(int64_t));

        std::vector<NamedTensor> inputs;
        inputs.emplace_back("input_ids", std::move(inputIds));
        inputs.emplace_back("attention_mask", std::move(attMask));

        // Optional token_type_ids if model expects 3 inputs
        for (const auto &spec : m_session->inputs()) {
            if (spec.name == "token_type_ids") {
                inputs.emplace_back("token_type_ids",
                                    Tensor::makeInt64({1, static_cast<int64_t>(enc.inputIds.size())}, 0));
                break;
            }
        }

        const auto outputs = m_session->run(inputs);
        if (outputs.empty()) {
            if (errorOut) *errorOut = "Document embedding model returned empty outputs";
            return std::nullopt;
        }

        const Tensor *hidden = &outputs[0].second;
        for (const auto &[name, t] : outputs) {
            if (name == "last_hidden_state" || name == "sentence_embedding") {
                hidden = &t;
                break;
            }
        }
        if (hidden->type != ElementType::Float32) {
            if (errorOut) *errorOut = "Unexpected output tensor type";
            return std::nullopt;
        }

        std::vector<float> pooled;
        if (hidden->shape.size() == 2 && hidden->shape[0] == 1 && hidden->shape[1] > 0) {
            const std::size_t dim = static_cast<std::size_t>(hidden->shape[1]);
            pooled.assign(hidden->floatData(), hidden->floatData() + dim);
        } else if (hidden->shape.size() == 3 && hidden->shape[0] == 1 && hidden->shape[1] > 0 && hidden->shape[2] > 0) {
            const std::size_t seqLen = static_cast<std::size_t>(hidden->shape[1]);
            const std::size_t dim = static_cast<std::size_t>(hidden->shape[2]);
            const float *data = hidden->floatData();
            pooled.assign(dim, 0.0f);
            if (m_modelInfo->clsPooling) {
                std::memcpy(pooled.data(), data, dim * sizeof(float));
            } else {
                // Masked mean pooling (standard for multilingual-e5-small)
                float validTokens = 0.0f;
                const std::size_t lim = std::min(seqLen, enc.attentionMask.size());
                for (std::size_t t = 0; t < lim; ++t) {
                    if (enc.attentionMask[t] == 0) continue;
                    validTokens += 1.0f;
                    const float *row = data + t * dim;
                    for (std::size_t d = 0; d < dim; ++d) {
                        pooled[d] += row[d];
                    }
                }
                if (validTokens > 0.0f) {
                    const float inv = 1.0f / validTokens;
                    for (float &v : pooled) v *= inv;
                }
            }
        } else {
            if (errorOut) *errorOut = "Unsupported document embedding output shape";
            return std::nullopt;
        }

        if (!l2NormalizeVec(pooled)) {
            if (errorOut) *errorOut = "Document embedding was zero or non-finite";
            return std::nullopt;
        }
        return pooled;
    } catch (const std::exception &ex) {
        if (errorOut) *errorOut = ex.what();
        return std::nullopt;
    } catch (...) {
        if (errorOut) *errorOut = "Unknown error in TextEmbedder";
        return std::nullopt;
    }
}

std::optional<std::vector<float>> TextEmbedder::encodeQuery(const QString &query, std::string *errorOut) noexcept
{
    return encodeInternal(query, true, errorOut);
}

std::optional<std::vector<float>> TextEmbedder::encodePassage(const QString &passage, std::string *errorOut) noexcept
{
    return encodeInternal(passage, false, errorOut);
}

std::string TextEmbedder::modelId() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_modelInfo.has_value()) return m_modelInfo->id;
    const auto resolved = resolveInstalledModel();
    return resolved.has_value() ? resolved->id : std::string();
}

std::string TextEmbedder::activeDevice() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_activeDevice;
}

void TextEmbedder::releaseSession() noexcept
{
    try {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_session.reset();
        m_activeDevice.clear();
    } catch (...) {
    }
}

} // namespace KdeVisualSearch
