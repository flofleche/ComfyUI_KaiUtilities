# ComfyUI KaiUtilities - KaiCivitaiLoRALoader

A ComfyUI custom node that extends the built-in LoRA Loader to fetch and display Civitai metadata, including trigger words and preview images.

## Features

- **Trigger Words Output**: Automatically outputs comma-separated trigger words from Civitai metadata
- **Full JSON Output**: Exports complete Civitai metadata as JSON string for downstream nodes
- **In-Node Text Preview**: After fetching, trigger words, the model description (rendered Markdown, scrollable), and the full Civitai JSON (collapsed by default, click the JSON header to expand) are shown as text blocks directly on the node
- **Preview Images**: Displays preview images directly on the node with pagination support
- **NSFW Blur**: Automatically blurs NSFW preview images (click to toggle)
- **Local Caching**: Caches Civitai metadata and preview images locally with 7-day TTL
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
3. Click **"Fetch Civitai Info"** to fetch metadata
4. The button changes to **"Refresh"** after fetching (click to force re-fetch)
5. Trigger words appear as comma-separated clickable words on the node — click one to copy it, or the **Copy** button to copy the whole list — followed by the full JSON text block
6. Preview images render below the text blocks — click left/right arrows to paginate
7. Connect `trigger_words` or `civitai_json` outputs to downstream nodes

## File Structure

```
ComfyUI_KaiUtilities/
├── __init__.py          # Node registration + HTTP routes
├── cache_manager.py     # Local JSON/image cache manager
├── civitai_client.py    # SHA256 hashing + Civitai API client
├── nodes.py             # KaiCivitaiLoRALoader node class
├── frontend/            # Frontend JavaScript extension
│   └── kai_civitai_lora.js
└── tests/               # Unit tests
    ├── test_cache_manager.py
    ├── test_civitai_client.py
    ├── test_init.py
    └── test_nodes.py
```

## Development

Run tests:

```bash
cd ComfyUI/custom_nodes/ComfyUI_KaiUtilities
PYTHONPATH=/path/to/ComfyUI:$PYTHONPATH python -m pytest tests/ -v
```

## License

MIT
