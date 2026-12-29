# kde-visual-search

Cross-vendor local semantic media search (**SigLIP 2** + optional **TinyASR** + **KDE Baloo**) for **KDE Dolphin** (`aisearch:/` KIO worker), **KRunner** (`org.kde.krunner1`), and **System Settings** (`kcm_smartsearch`), built on [`libkde-inference`](../kde-inference).

All indexing and inference run 100% locally on your machine with no cloud services and no automatic background model downloads.

## Features

- **Photos (`type:photo` / `тип:фото`):** multilingual semantic image search across 100+ languages (`google/siglip2-base-patch16-224`, pure C++20 Gemma BPE tokenizer with binary cache and 100-entry LRU query cache), near-duplicate collapsing for burst/resized copies, `similar` visual lookup, folder-scoped search (`Here`), minus-word vector subtraction (`-screenshot`), and lightweight filename lexical boost.
- **Graphics & Infographics (`type:infographic` / `type:graphics`):** zero-shot `PhotoKind` classification separates charts, diagrams, posters, slides, and visual cards from camera photos and hides 3D/game texture noise (`TextureNoise`) by default.
- **Videos (`type:video` / `тип:видео`):** visual keyframe indexing and search via **FFmpeg** (`libavformat`/`libavcodec`/`libswscale` + SigLIP 2) combined with optional offline spoken-word indexing via **TinyASR** + **SQLite FTS5**, returning exact timestamps and matched quote snippets, with hash- and stem/duration-based deduplication.
- **Audio & Voice Notes (`type:audio` / `type:voice`):** sub-millisecond SQLite FTS5 speech search with timestamps across audio files (`ogg`, `opus`, `m4a`, `mp3`, `wav`, `flac`, `aac`, `amr`, `wma`) when built with FFmpeg + TinyASR.
- **Screenshots (`type:screenshot`):** combines localized screenshot filename & EXIF/XMP metadata detection (English, Russian, German, French, Polish, etc.) with zero-shot visual classification.
- **Documents & Scans (`type:document`):** hybrid `aisearch:/` integration with **KDE Baloo** (when built with `KF6Baloo`) to surface text-indexed documents and OCR-indexed scans (e.g. via [`kfilemetadata-ai-ocr`](../kfilemetadata-ai-ocr)) alongside visually classified document images.
- **Smart Folder Advisor (`advisor`):** fast POSIX directory scanner that automatically skips `CACHEDIR.TAG`, `.nomedia`, `.noindex`, linked Git worktrees, `node_modules`, `.venv`, build trees (`CMakeCache.txt`, `target/`, `build/`, `dist/`), 3D texture packs (`*_tex`, `textures`, `sprites`), QA contact sheets (`qa_sheet*`, `trim_strips`, `cut_strips`), duplicate `raw/` originals alongside `webp/` / `ready/`, and RAW+JPEG pairs — and can sync safe excludes to `baloofilerc` (`advisor --apply-baloo`).
- **Compact `int8` Vector Store & Sandboxed Worker:** stores 4× compressed quantized `int8[768] + float32 scale` embeddings in SQLite (with automatic in-place migration and `0600` permissions), reuses embeddings across renames/copies via head+tail SHA-256 pre-hash, and runs media decoding, EXIF parsing, FFmpeg, TinyASR, and SigLIP 2 vision inference in an isolated (`PR_SET_NO_NEW_PRIVS`) child worker (`kde-visual-search-worker`) that is periodically recycled, bounded by an RSS limit, and terminated on idle to reclaim 100% of decoder/ML memory.
- **Event-Driven Watching, Power Awareness & KCM:** uses `KDirWatch` (`inotify`), automatically pauses indexing on battery (`UPower`) and in `power-saver` mode (`PowerProfiles`), exposes D-Bus `org.kde.KdeVisualSearch1`, and provides a native Kirigami 6 **System Settings** page (`kcm_smartsearch`).

## Model Downloads (Explicit, SHA-256 Verified)

Nothing in `kde-visual-search` downloads models automatically. Use the included script to fetch verified models into `${XDG_DATA_HOME:-$HOME/.local/share}/ai-models/`:

```bash
# Required for visual search (SigLIP 2 base-224 FP16 + Gemma tokenizer, Apache-2.0):
./scripts/download-models.sh

# SigLIP 2 + TinyASR speech-in-video / audio models:
./scripts/download-models.sh --all

# Speech models only:
./scripts/download-models.sh --speech
```

Every downloaded file is verified against its pinned SHA-256 checksum before moving into place.

### Optional Speech Indexing (`libtinyasr`)

Spoken-word indexing for videos and audio files requires both **FFmpeg 5.1+** and **`libtinyasr`**. `libtinyasr` is optional and not yet packaged in most distributions; to enable it, build and install `libtinyasr` (along with `tinyasr.h` and `tinylid.h`) from upstream:

- Upstream repository: <https://github.com/dkaraush/tinyasr>
- Install the library and headers into `~/.local` or `/usr/local` before configuring `kde-visual-search` with CMake, then download the speech models via `./scripts/download-models.sh --speech`.

Without `libtinyasr`, visual photo, infographic, screenshot, document, and video-keyframe search continue to work normally.

## Build Dependencies

**Required:**
- C++20 compiler, CMake >= 3.22, `pkg-config`
- Qt 6 (`Core`, `Gui`, `DBus`)
- KDE Frameworks 6 (`KF6KIO`, `KF6I18n`, `KF6CoreAddons`)
- [`libkde-inference`](../kde-inference) (with OpenVINO and/or ONNX Runtime backend plugin)
- **SQLite 3 built with FTS5** enabled

**Optional (auto-detected by CMake):**
- **Exiv2** (`exiv2`) — camera EXIF / XMP / screenshot metadata classification
- **FFmpeg 5.1+** (`libavformat`, `libavcodec`, `libswscale`, `libswresample`, `libavutil`) — video keyframe & audio decoding
- **TinyASR** (`libtinyasr`, requires FFmpeg) — offline speech-to-text indexing for videos and audio
- **KF6Baloo** — hybrid Baloo document & OCR search inside `aisearch:/`
- **KF6KCMUtils** (+ Qt 6 Quick / Kirigami 6) — native System Settings module (`kcm_smartsearch`)

**Ubuntu / Debian:**
```bash
sudo apt install build-essential cmake pkg-config \
    qt6-base-dev libkf6kio-dev libkf6i18n-dev libkf6coreaddons-dev libsqlite3-dev \
    libexiv2-dev libavformat-dev libavcodec-dev libswscale-dev libswresample-dev libavutil-dev \
    libkf6baloo-dev libkf6kcmutils-dev
```

**Fedora:**
```bash
sudo dnf install gcc-c++ cmake pkgconf-pkg-config \
    qt6-qtbase-devel kf6-kio-devel kf6-ki18n-devel kf6-kcoreaddons-devel sqlite-devel \
    exiv2-devel ffmpeg-free-devel kf6-baloo-devel kf6-kcmutils-devel
```

**Arch Linux / CachyOS:**
```bash
sudo pacman -S base-devel cmake pkgconf \
    qt6-base kio ki18n kcoreaddons sqlite \
    exiv2 ffmpeg baloo kcmutils
```

## Build & Install

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$HOME/.local" \
    -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build
```

> `ctest` always runs the model-free unit tests (Smart Folder Advisor, query parser, gibberish filter, `int8` quantization, EXIF safety, VectorStore, FTS5 speech, and video deduplication) and cleanly skips model/FFmpeg/multi-backend integration checks when those assets are not installed.

## Enabling `systemd`, `D-Bus`, and `QT_PLUGIN_PATH` (Local `~/.local` Install)

`cmake --install` installs:
- Binaries: `~/.local/bin/kde-visual-searchd`, `kde-visual-search-worker`, `kde-visual-search`
- KIO worker & KCM plugins: `~/.local/lib/qt6/plugins/kf6/kio/kio_aisearch.so`, `~/.local/lib/qt6/plugins/plasma/kcms/systemsettings/kcm_smartsearch.so`
- KRunner D-Bus plugin metadata: `~/.local/share/krunner/dbusplugins/plasma-runner-kde-visual-search.desktop`
- D-Bus activation file: `~/.local/share/dbus-1/services/org.kde.KdeVisualSearch1.service`
- User systemd unit: `~/.local/lib/systemd/user/kde-visual-searchd.service`

1. **Expose `~/.local` Qt 6 plugins to your Plasma session** (`~/.config/environment.d/50-kde-inference.conf`):
   ```ini
   # On Fedora / 64-bit lib64 distros, also include /usr/lib64/qt6/plugins
   QT_PLUGIN_PATH=${HOME}/.local/lib/qt6/plugins:/usr/lib/qt6/plugins
   ```
   Log out and back in (or restart `plasma-krunner` / Dolphin) so Plasma picks up the updated `QT_PLUGIN_PATH`.

2. **Enable and start the user daemon via `systemd`:**
   ```bash
   # If your distribution's user systemd does not scan ~/.local/lib/systemd/user, symlink it once:
   mkdir -p ~/.config/systemd/user
   ln -sf ~/.local/lib/systemd/user/kde-visual-searchd.service ~/.config/systemd/user/

   systemctl --user daemon-reload
   systemctl --user enable --now kde-visual-searchd.service
   ```
   Because `org.kde.KdeVisualSearch1.service` is installed under `~/.local/share/dbus-1/services/`, D-Bus can also auto-activate `kde-visual-searchd.service` on demand.

## CLI & Usage

```bash
kde-visual-search status
kde-visual-search advisor
kde-visual-search advisor --apply-baloo
kde-visual-search estimate ~/Pictures
kde-visual-search similar ~/Pictures/sample.jpg
kde-visual-search pause | resume | reindex
kde-visual-search search "church temple"
kde-visual-search search "type:photo cathedral dome"
kde-visual-search search "type:infographic fire safety"
kde-visual-search search "type:video welding sparks"
kde-visual-search search "type:audio meeting notes"
kde-visual-search search "window settings -document"
kioclient ls "aisearch:/?q=cathedral&hybrid=0&kind=photo"
kcmshell6 kcm_smartsearch
```

In **Dolphin**, open `aisearch:/<query>` (for example `aisearch:/type:photo mountain lake`). For native Search Bar category tabs (`All`, `Photos`, `Graphics`, `Videos`, `Audio`, `Screenshots`, `Documents`), an optional Dolphin integration patch is included in [`patches/0001-dolphin-unified-smart-search.patch`](patches/0001-dolphin-unified-smart-search.patch) (zero new library dependencies in Dolphin — communicates purely over KIO + session D-Bus). In **KRunner** (`Alt+Space`), type `photo <query>` / `фото <запрос>` to view matches with thumbnails and open all results in Dolphin.

## Related Repositories

- **[`kde-inference`](https://github.com/foresmirnov-dev/kde-inference)** — Required cross-vendor inference plugin library (`OpenVINO` + `ONNX Runtime`, zero vendor lock-in).
- **[`kfilemetadata-ai-ocr`](https://github.com/foresmirnov-dev/kfilemetadata-ai-ocr)** — Optional Baloo / KFileMetaData OCR extractor for indexing text inside images and scanned PDFs.

## License

- **Source code:** `LGPL-2.0-or-later` (`LICENSES/LGPL-2.0-or-later.txt`)
- **Build scripts:** `BSD-3-Clause` (`LICENSES/BSD-3-Clause.txt`)
- **KIO protocol metadata:** `CC0-1.0` (`LICENSES/CC0-1.0.txt`)
- **Combined / distributed binaries:** when compiled with optional **`Exiv2` (`GPL-2.0-or-later`)**, **`FFmpeg`**, and **`TinyASR` (`Apache-2.0`)**, the resulting binaries are distributed under **`GPL-3.0-or-later`** (see [`LICENSES/GPL-3.0-or-later.txt`](LICENSES/GPL-3.0-or-later.txt)) to satisfy license compatibility across all linked libraries.
