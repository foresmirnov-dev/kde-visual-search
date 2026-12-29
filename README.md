# kde-visual-search

Cross-vendor local semantic photo search (`SigLIP2`) for **KDE Dolphin** (`aisearch:/` KIO worker) and **KRunner** (`org.kde.krunner1`), built on [`libkde-inference`](../kde-inference).

## Features

- **Native Dolphin integration (`aisearch:/`):** type `aisearch:/temples`, `aisearch:/храмы`, `aisearch:/type:photo церковь`, or `aisearch:/окно интерфейс -документ` directly in Dolphin's location bar to browse visually matching images with real thumbnails, drag-and-drop, and file actions.
- **Native KRunner integration (`Alt+Space`):** search with `photo <query>` / `фото <запрос>` (or directly for high-confidence hits) with live photo thumbnails and 1-click **"Show all photo matches in Dolphin"**.
- **Smart Folder Advisor (`advisor`):** automatically skips `CACHEDIR.TAG` directories, linked Git worktrees, build/cache/venv trees, 3D texture directories (`*_tex`, `textures`, `hdris`), QA contact sheets (`qa_sheet*`, `trim_strips`), duplicate `raw/` originals when `webp/` exists, and RAW+JPEG pairs — and can sync discovered technical excludes to Baloo (`advisor --apply-baloo`).
- **Zero-shot `PhotoKind` classification & noise filtering:** classifies every indexed image into `photo`, `infographic`, `screenshot`, `document`, or `texture` (`TextureNoise`) directly from its stored SigLIP2 embedding (zero extra vision inference), hides 3D/texture noise by default, and auto-skips unknown texture folders after a 5/5 probe.
- **4× compressed vector store (`int8` + scale) & fast pre-hash:** stores quantized `int8[768] + float32 scale` (772 B vs 3072 B) with automatic in-place migration + SQLite `VACUUM`, head+tail SHA-256 pre-hash for instant rename/copy reuse, unmounted-volume protection on prune, adaptive score cutoff, minus-word vector subtraction, inline `type:*` filters, and lightweight filename lexical boost.
- **Multilingual out of the box:** uses `google/siglip2-base-patch16-224` (256k Gemma BPE tokenizer in pure C++20 with ~15 ms binary cache, 100-entry LRU text cache, sRGB color normalization) supporting 100+ languages.
- **Zero vendor lock-in & safe memory limits:** links only to `libkde-inference.so.0` (verified `0.9994` cosine parity between OpenVINO and ONNX Runtime), respects Baloo folder exclusions, uses pre-scaled JPEG decoding, separate vision/text locks so background indexing never stalls KRunner, releases vision weights after idle timeout, and runs under `systemd --user` cgroup limits (`MemoryHigh`/`MemoryMax`, `OOMScoreAdjust=500`).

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
kde-visual-search advisor
kde-visual-search advisor --apply-baloo
kde-visual-search search "church temple"
kde-visual-search search "type:photo церковь купола"
kde-visual-search search "type:infographic пожар огнетушитель"
kde-visual-search search "окно интерфейс -документ"
kioclient ls "aisearch:/type:photo церковь"
```

## License

- Sources: `LGPL-2.0-or-later`
- Build scripts: `BSD-3-Clause`
- KIO protocol metadata: `CC0-1.0`
