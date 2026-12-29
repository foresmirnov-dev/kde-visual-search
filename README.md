# kde-visual-search

Cross-vendor local semantic photo search (`SigLIP2`) for **KDE Dolphin** (`aisearch:/` KIO worker) and **KRunner** (`org.kde.krunner1`), built on [`libkde-inference`](../kde-inference).

## Features

- **Native Dolphin integration (`aisearch:/`):** type `aisearch:/temples`, `aisearch:/храмы`, `aisearch:/type:photo церковь`, or `aisearch:/окно интерфейс -документ` directly in Dolphin's location bar to browse visually matching images with real thumbnails, drag-and-drop, and file actions.
- **Native KRunner integration (`Alt+Space`):** search with `photo <query>` / `фото <запрос>` (or directly for high-confidence hits) with live photo thumbnails and 1-click **"Show all photo matches in Dolphin"**.
- **Smart Folder Advisor (`advisor`):** automatically skips `CACHEDIR.TAG` directories, linked Git worktrees, build/cache/venv trees, 3D texture directories (`*_tex`, `textures`, `hdris`), QA contact sheets (`qa_sheet*`, `trim_strips`), duplicate `raw/` originals when `webp/` exists, and RAW+JPEG pairs — and can sync discovered technical excludes to Baloo (`advisor --apply-baloo`).
- **Zero-shot `PhotoKind` classification & noise filtering:** classifies every indexed image into `photo`, `infographic`, `screenshot`, `document`, or `texture` (`TextureNoise`) directly from its stored SigLIP2 embedding (zero extra vision inference), hides 3D/texture noise by default, and auto-skips unknown texture folders after a 5/5 probe.
- **4× compressed vector store (`int8` + scale) & fast pre-hash:** stores quantized `int8[768] + float32 scale` (772 B vs 3072 B) with automatic in-place migration + SQLite `VACUUM`, head+tail SHA-256 pre-hash for instant rename/copy reuse, unmounted-volume protection on prune, adaptive score cutoff, minus-word vector subtraction, inline `type:*` filters, and lightweight filename lexical boost.
- **Multilingual out of the box:** uses `google/siglip2-base-patch16-224` (256k Gemma BPE tokenizer in pure C++20 with ~15 ms binary cache, 100-entry LRU text cache, sRGB color normalization) supporting 100+ languages.
- **Isolated worker architecture (`kde-visual-search-worker`):** image decoding, EXIF metadata parsing (`libexiv2`), and SigLIP2 vision inference run inside a sandboxed (`PR_SET_NO_NEW_PRIVS`) child worker recycled every 250 images and terminated on idle — reclaiming 100% of GPU/OpenVINO/decoder RAM (~56 MB idle daemon RAM for 15.7k images) and isolating the daemon from corrupt files.
- **Event-driven watching & power awareness:** uses `KDirWatch` (`inotify`) on non-excluded folders instead of constant polling, automatically pauses on battery (`UPower`) and in `power-saver` mode (`PowerProfiles`), and exposes async D-Bus `Pause`, `Resume`, `EstimateJson`, `SimilarJson`, and `AdvisorJson`.
- **Native System Settings KCM (`kcm_smartsearch`):** Kirigami 6 settings page in *System Settings → Search* showing live index stats, category breakdown, OCR toggle, largest folders with 1-click exclusion confirmation, and transparent list of automatically skipped technical directories.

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
kde-visual-search estimate ~/Pictures
kde-visual-search similar ~/Downloads/IMG_20260103_121237.jpg
kde-visual-search pause | resume | reindex
kde-visual-search search "church temple"
kde-visual-search search "type:photo церковь купола"
kde-visual-search search "type:infographic пожар огнетушитель"
kde-visual-search search "окно интерфейс -документ"
kioclient ls "aisearch:/?q=храм&hybrid=0&kind=photo"
kcmshell6 kcm_smartsearch
```

## License

- Sources: `LGPL-2.0-or-later`
- Build scripts: `BSD-3-Clause`
- KIO protocol metadata: `CC0-1.0`
