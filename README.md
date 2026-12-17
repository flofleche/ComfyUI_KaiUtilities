# ComfyUI KaiUtilities - KaiCivitaiLoRALoader

A ComfyUI custom node that extends the built-in LoRA Loader to fetch and display Civitai metadata, including trigger words and preview images.

## Features

- **Trigger Words Output**: Automatically outputs comma-separated trigger words from Civitai metadata
- **Full JSON Output**: Exports complete Civitai metadata as JSON string for downstream nodes
- **In-Node Text Preview**: After fetching, trigger words, the model description (rendered Markdown, scrollable), and the full Civitai JSON (collapsed by default, click the JSON header to expand) are shown as text blocks directly on the node
- **Preview Images**: Displays preview images directly on the node with pagination support
- **NSFW Blur**: Automatically blurs NSFW preview images (click to toggle)
- **Local Caching**: Caches Civitai/HuggingFace metadata and preview images locally, keyed by the file's SHA256 — entries never expire; **Refresh** re-fetches on demand, **Clear cache** wipes an entry
- **Concurrent Deduplication**: Multiple requests for the same LoRA are deduplicated automatically

## Installation

1. Clone this repository into your ComfyUI `custom_nodes/` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-username/ComfyUI_KaiUtilities.git
```

2. Install dependencies:

```bash
cd ComfyUI_KaiUtilities
pip install aiohttp
```

3. Restart ComfyUI.

## Usage

1. In ComfyUI, add the node: **KaiUtilities/loaders** → **Kai Civitai LoRA Loader**
2. Select your LoRA file from the dropdown
3. Click **"Fetch Civitai Info"** to fetch metadata (disk cache first, then the API)
4. The button changes to **"Refresh"** after fetching (click to force re-fetch from the source, overwriting the cache entry)
5. **"Clear cache"** deletes the on-disk cache entry (metadata JSON + preview images) of the selected model for the active source; the button label goes back to "Fetch ... Info"
6. **"Clear orphan cache"** (global) scans every existing model file, then deletes cache entries whose hash matches none of them (all sources) and prunes dead `path:mtime` keys from `cache/hashes.json` — use it after deleting or moving model files
7. Trigger words appear as comma-separated clickable words on the node — click one to copy it, or the **Copy** button to copy the whole list — followed by the full JSON text block
8. Preview images render below the text blocks — click left/right arrows to paginate
9. Connect `trigger_words` or `civitai_json` outputs to downstream nodes

## Cache behavior

- Metadata is cached per source in `cache/civitai/<sha256>.json` and `cache/huggingface/<sha256>.json`, with preview media in `cache/<source>/<sha256>/`. One entry per file hash and per source.
- `cache/hashes.json` maps `path:mtime -> SHA256` (shared by both sources) so a file is not re-hashed on every lookup.
- Entries never expire by age; only **Refresh** (`force: true`) re-fetches and overwrites an entry. A 404 from the API is cached as an `error` placeholder; network errors are not cached.
- **Clear cache** removes the JSON + images of the selected model's hash but keeps its SHA256 in `hashes.json`, so the next fetch does not re-hash the file.
- Deleting or moving a model file does **not** clean anything automatically: the cache entry (keyed by content hash) and the `hashes.json` entry (keyed by `path:mtime`) are left as orphans on disk. If a file is modified, its mtime changes, so it gets a new hash and a new cache entry; the old one stays orphaned. **"Clear orphan cache"** (`POST /kai/clear-orphans`) removes exactly those orphans: it hashes every existing model file (fast after the first run, thanks to `hashes.json`), deletes cache entries whose hash matches no existing file, and prunes `hashes.json` keys whose file is gone or whose mtime changed.

## File Structure

```
ComfyUI_KaiUtilities/
├── __init__.py          # Node registration + HTTP routes
├── cache_manager.py     # Local JSON/image cache manager
├── civitai_client.py    # SHA256 hashing + Civitai API client
├── nodes.py             # KaiCivitaiLoRALoader node class
├── frontend/            # Frontend JavaScript extensions
│   ├── kai_civitai_common.js       # Shared panel (fetch/refresh/clear/pre-cache)
│   ├── kai_civitai_lora.js
│   ├── kai_civitai_diffusion.js
│   └── kai_civitai_text_encoder.js
└── tests/               # Unit tests
    ├── test_cache_manager.py
    ├── test_civitai_client.py
    ├── test_config.py
    ├── test_huggingface_client.py
    ├── test_init.py
    ├── test_nodes.py
    └── test_sources.py
```

## Development

Run tests:

```bash
cd ComfyUI/custom_nodes/ComfyUI_KaiUtilities
PYTHONPATH=/path/to/ComfyUI:$PYTHONPATH python -m pytest tests/ -v
```

## License

MIT
