# kde-visual-search

Cross-vendor local semantic photo search (`SigLIP2`) for **KDE Dolphin** (`aisearch:/` KIO worker) and **KRunner** (`org.kde.krunner1`), built on [`libkde-inference`](../kde-inference).

## Features

- **Native Dolphin integration (`aisearch:/`):** type `aisearch:/temples`, `aisearch:/храмы`, `aisearch:/sunset`, or `aisearch:/東京 神社` directly in Dolphin's location bar to browse visually matching photos with real thumbnails, drag-and-drop, and file actions.
- **Native KRunner integration (`Alt+Space`):** search with `photo <query>` / `фото <запрос>` (or directly for high-confidence hits) with live photo thumbnails and 1-click **"Show all photo matches in Dolphin"**.
- **Multilingual out of the box:** uses `google/siglip2-base-patch16-224` (256k Gemma BPE tokenizer in pure C++20 with ~15 ms binary cache) supporting 100+ languages.
- **Zero vendor lock-in:** links only to `libkde-inference.so.0` (verified `0.9994` cosine parity between OpenVINO and ONNX Runtime), respects Baloo folder exclusions, uses pre-scaled JPEG decoding, separate vision/text locks so background indexing never stalls KRunner, and releases vision weights after idle timeout.

## Build & Install

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/.local" -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

## CLI & Usage

```bash
kde-visual-search status
kde-visual-search search "church temple"
kde-visual-search search "храмы церковь"
kioclient ls "aisearch:/храмы"
```

## License

- Sources: `LGPL-2.0-or-later`
- Build scripts: `BSD-3-Clause`
- KIO protocol metadata: `CC0-1.0`
