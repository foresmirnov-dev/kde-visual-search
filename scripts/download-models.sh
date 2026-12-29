#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 kde-visual-search contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Explicit user-invoked downloader for local Smart Search models (with SHA-256 verification).
# Nothing in kde-visual-search or kfilemetadata-ai-ocr downloads files automatically.
#
# Usage:
#   ./scripts/download-models.sh            # Download SigLIP2 FP16 (required for visual search)
#   ./scripts/download-models.sh --all      # Download SigLIP2 + TinyASR speech models (video/audio)
#   ./scripts/download-models.sh --vision   # Download SigLIP2 FP16 only
#   ./scripts/download-models.sh --speech   # Download TinyASR speech models only
#   ./scripts/download-models.sh --docs     # Download multilingual-e5-small document embeddings (opt-in)

set -euo pipefail

MODELS_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/ai-models"
WANT_VISION=1
WANT_SPEECH=0
WANT_DOCS=0
EXPLICIT_SELECTION=0

for arg in "$@"; do
    case "$arg" in
        --all)
            WANT_VISION=1; WANT_SPEECH=1; EXPLICIT_SELECTION=1
            ;;
        --all-with-docs)
            WANT_VISION=1; WANT_SPEECH=1; WANT_DOCS=1; EXPLICIT_SELECTION=1
            ;;
        --vision)
            if [[ "$EXPLICIT_SELECTION" -eq 0 ]]; then WANT_VISION=0; WANT_SPEECH=0; WANT_DOCS=0; fi
            WANT_VISION=1; EXPLICIT_SELECTION=1
            ;;
        --speech)
            if [[ "$EXPLICIT_SELECTION" -eq 0 ]]; then WANT_VISION=0; WANT_SPEECH=0; WANT_DOCS=0; fi
            WANT_SPEECH=1; EXPLICIT_SELECTION=1
            ;;
        --docs)
            if [[ "$EXPLICIT_SELECTION" -eq 0 ]]; then WANT_VISION=0; WANT_SPEECH=0; WANT_DOCS=0; fi
            WANT_DOCS=1; EXPLICIT_SELECTION=1
            ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

ACTIVE_TMP_FILES=()
cleanup_tmp() {
    local f
    for f in "${ACTIVE_TMP_FILES[@]:-}"; do
        if [[ -n "$f" && -e "$f" ]]; then
            rm -f "$f"
        fi
    done
}
trap cleanup_tmp EXIT INT TERM

TOTAL_STEPS=0
[[ "$WANT_VISION" -eq 1 ]] && TOTAL_STEPS=$((TOTAL_STEPS + 3))
[[ "$WANT_SPEECH" -eq 1 ]] && TOTAL_STEPS=$((TOTAL_STEPS + 4))
[[ "$WANT_DOCS" -eq 1 ]] && TOTAL_STEPS=$((TOTAL_STEPS + 2))
CURRENT_STEP=0

sha256_of() {
    sha256sum "$1" | awk '{print $1}'
}

run_curl_to_tmp() {
    local url="$1"
    local tmp="$2"
    local label="$3"

    # Use --progress-bar when attached to a TTY; otherwise emit machine-readable curl percentage lines.
    if [[ -t 2 ]]; then
        curl -fL --retry 3 --connect-timeout 15 --progress-bar "$url" -o "$tmp"
    else
        curl -fL --retry 3 --connect-timeout 15 --progress-bar "$url" -o "$tmp" 2>&1 \
            | tr '\r' '\n' \
            | awk -v lbl="$label" '
                {
                    if (match($0, /[0-9]+(\.[0-9]+)?%/)) {
                        pct = substr($0, RSTART, RLENGTH - 1)
                        ipct = int(pct + 0)
                        if (ipct != last) {
                            printf "[PROGRESS] %d %s\n", ipct, lbl
                            fflush()
                            last = ipct
                        }
                    }
                }'
    fi
}

download_verified() {
    local url="$1"
    local dst="$2"
    local expected_sha="$3"
    local base
    base="$(basename "$dst")"

    CURRENT_STEP=$((CURRENT_STEP + 1))
    echo "[STEP ${CURRENT_STEP}/${TOTAL_STEPS}] ${base}"

    mkdir -p "$(dirname "$dst")"
    if [[ -f "$dst" ]]; then
        local cur_sha
        cur_sha="$(sha256_of "$dst")"
        if [[ "$cur_sha" == "$expected_sha" ]]; then
            echo "[PROGRESS] 100 ${base}"
            echo "[OK]   ${base} (cached & SHA-256 verified)"
            return 0
        fi
        echo "[WARN] ${base} checksum mismatch — re-downloading"
    fi

    echo "[GET]  ${base} <- ${url}"
    local tmp="${dst}.part"
    ACTIVE_TMP_FILES+=("$tmp")
    rm -f "$tmp"

    run_curl_to_tmp "$url" "$tmp" "$base"

    local got_sha
    got_sha="$(sha256_of "$tmp")"
    if [[ "$got_sha" != "$expected_sha" ]]; then
        rm -f "$tmp"
        echo "[FAIL] SHA-256 mismatch for ${base}!" >&2
        echo "       expected: ${expected_sha}" >&2
        echo "       got:      ${got_sha}" >&2
        exit 1
    fi
    mv -f "$tmp" "$dst"
    echo "[PROGRESS] 100 ${base}"
    echo "[OK]   ${base} verified"
}

download_verified_gz() {
    local url="$1"
    local dst="$2"
    local expected_gz_sha="$3"
    local expected_raw_sha="$4"
    local base
    base="$(basename "$dst")"

    CURRENT_STEP=$((CURRENT_STEP + 1))
    echo "[STEP ${CURRENT_STEP}/${TOTAL_STEPS}] ${base}"

    mkdir -p "$(dirname "$dst")"
    if [[ -f "$dst" ]]; then
        local cur_sha
        cur_sha="$(sha256_of "$dst")"
        if [[ "$cur_sha" == "$expected_raw_sha" ]]; then
            echo "[PROGRESS] 100 ${base}"
            echo "[OK]   ${base} (cached & SHA-256 verified)"
            return 0
        fi
        echo "[WARN] ${base} checksum mismatch — re-downloading"
    fi

    echo "[GET]  ${base}.gz <- ${url}"
    local tmp_gz="${dst}.gz.part"
    local tmp_raw="${dst}.part"
    ACTIVE_TMP_FILES+=("$tmp_gz" "$tmp_raw")
    rm -f "$tmp_gz" "$tmp_raw"

    run_curl_to_tmp "$url" "$tmp_gz" "$base"

    local got_gz_sha
    got_gz_sha="$(sha256_of "$tmp_gz")"
    if [[ "$got_gz_sha" != "$expected_gz_sha" ]]; then
        rm -f "$tmp_gz"
        echo "[FAIL] SHA-256 mismatch for ${base}.gz!" >&2
        echo "       expected: ${expected_gz_sha}" >&2
        echo "       got:      ${got_gz_sha}" >&2
        exit 1
    fi

    gzip -dc "$tmp_gz" > "$tmp_raw"
    rm -f "$tmp_gz"

    local got_raw_sha
    got_raw_sha="$(sha256_of "$tmp_raw")"
    if [[ "$got_raw_sha" != "$expected_raw_sha" ]]; then
        rm -f "$tmp_raw"
        echo "[FAIL] SHA-256 mismatch after decompression for ${base}!" >&2
        echo "       expected: ${expected_raw_sha}" >&2
        echo "       got:      ${got_raw_sha}" >&2
        exit 1
    fi

    mv -f "$tmp_raw" "$dst"
    echo "[PROGRESS] 100 ${base}"
    echo "[OK]   ${base} verified"
}

if [[ "$WANT_VISION" -eq 1 ]]; then
    echo "=== Downloading SigLIP 2 base-224 FP16 (Apache-2.0) into $MODELS_ROOT/vision/siglip2-base ==="
    HF_BASE="https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main"
    download_verified "$HF_BASE/onnx/vision_model_fp16.onnx" \
        "$MODELS_ROOT/vision/siglip2-base/vision_model_fp16.onnx" \
        "a1959f7bd3993a607e48839f6d01e25b876fe76afda301b028b78eef68aabd95"
    download_verified "$HF_BASE/onnx/text_model_fp16.onnx" \
        "$MODELS_ROOT/vision/siglip2-base/text_model_fp16.onnx" \
        "711da56ada0a4aa11c7dd3320df741081a3cae4f0ae1b5e5c6d5b294738d0eb0"
    download_verified "$HF_BASE/tokenizer.json" \
        "$MODELS_ROOT/vision/siglip2-base/tokenizer.json" \
        "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"
fi

if [[ "$WANT_SPEECH" -eq 1 ]]; then
    echo "=== Downloading TinyASR speech models (Apache-2.0 / MIT) into $MODELS_ROOT/speech/tinyasr ==="
    HF_TINY="https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
    download_verified_gz "$HF_TINY/en-ru-uk.tzf.gz" \
        "$MODELS_ROOT/speech/tinyasr/en-ru-uk.tzf" \
        "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53" \
        "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
    download_verified_gz "$HF_TINY/silero_vad.onnx.gz" \
        "$MODELS_ROOT/speech/tinyasr/silero_vad.onnx" \
        "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13" \
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
    download_verified_gz "$HF_TINY/tinylid.bin.gz" \
        "$MODELS_ROOT/speech/tinyasr/tinylid.bin" \
        "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876" \
        "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc"
    download_verified_gz "$HF_TINY/tinypar.tpar.gz" \
        "$MODELS_ROOT/speech/tinyasr/tinypar.tpar" \
        "cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50" \
        "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"
fi

if [[ "$WANT_DOCS" -eq 1 ]]; then
    echo "=== Downloading multilingual-e5-small INT8 ONNX (MIT) into $MODELS_ROOT/embeddings/multilingual-e5-small ==="
    HF_E5="https://huggingface.co/Xenova/multilingual-e5-small/resolve/main"
    download_verified "$HF_E5/onnx/model_int8.onnx" \
        "$MODELS_ROOT/embeddings/multilingual-e5-small/model.onnx" \
        "4d24e2bc01a447951524466ef533e52944bf48509e6552810bcee1a2711cb02c"
    download_verified "$HF_E5/tokenizer.json" \
        "$MODELS_ROOT/embeddings/multilingual-e5-small/tokenizer.json" \
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
fi

echo ""
echo "[DONE] Models installed in: $MODELS_ROOT"
echo "Restart the daemon if already running: systemctl --user restart kde-visual-searchd.service"
