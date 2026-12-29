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
#   ./scripts/download-models.sh --speech   # Download TinyASR speech models only

set -euo pipefail

MODELS_ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/ai-models"
WANT_VISION=1
WANT_SPEECH=0

for arg in "$@"; do
    case "$arg" in
        --all)    WANT_VISION=1; WANT_SPEECH=1 ;;
        --speech) WANT_VISION=0; WANT_SPEECH=1 ;;
        --vision) WANT_VISION=1; WANT_SPEECH=0 ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

download_verified() {
    local url="$1"
    local dst="$2"
    local expected_sha="$3"

    mkdir -p "$(dirname "$dst")"
    if [[ -f "$dst" ]]; then
        local cur_sha
        cur_sha="$(sha256sum "$dst" | awk '{print $1}')"
        if [[ "$cur_sha" == "$expected_sha" ]]; then
            echo "[OK]   $(basename "$dst") (cached & SHA-256 verified)"
            return 0
        fi
        echo "[WARN] $(basename "$dst") checksum mismatch — re-downloading"
    fi

    echo "[GET]  $(basename "$dst") <- $url"
    local tmp="${dst}.part"
    curl -fL --retry 3 --progress-bar "$url" -o "$tmp"
    local got_sha
    got_sha="$(sha256sum "$tmp" | awk '{print $1}')"
    if [[ "$got_sha" != "$expected_sha" ]]; then
        rm -f "$tmp"
        echo "[FAIL] SHA-256 mismatch for $(basename "$dst")!" >&2
        echo "       expected: $expected_sha" >&2
        echo "       got:      $got_sha" >&2
        exit 1
    fi
    mv "$tmp" "$dst"
    echo "[OK]   $(basename "$dst") verified"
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
    echo "Note: build & install libtinyasr from https://github.com/dkaraush/tinyasr to enable speech indexing."
    GH_TINY="https://github.com/dkaraush/tinyasr/releases/latest/download"
    download_verified "$GH_TINY/en-ru-uk.tzf" \
        "$MODELS_ROOT/speech/tinyasr/en-ru-uk.tzf" \
        "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69" || true
    download_verified "$GH_TINY/silero_vad.onnx" \
        "$MODELS_ROOT/speech/tinyasr/silero_vad.onnx" \
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31" || true
    download_verified "$GH_TINY/tinylid.bin" \
        "$MODELS_ROOT/speech/tinyasr/tinylid.bin" \
        "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc" || true
fi

echo ""
echo "Done! Models installed in: $MODELS_ROOT"
echo "Restart the daemon if already running: systemctl --user restart kde-visual-searchd.service"
