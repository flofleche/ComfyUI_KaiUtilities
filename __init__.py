import asyncio
import os
import re
from datetime import datetime, timezone

import aiohttp
import folder_paths
from aiohttp import web

from .civitai_client import compute_file_hash, download_image, prune_disk_hashes
from .cache_manager import SOURCES, cache_manager, get_cache_manager
from .huggingface_client import HFNotFoundError

# Frontend JS directory -- ComfyUI serves all files in this dir to the browser
WEB_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")

# Node exports -- required for ComfyUI to discover this node
from .nodes import (
    KaiCivitaiDiffusionModelLoader,
    KaiCivitaiLoRALoader,
    KaiCivitaiTextEncoderLoader,
    TextLineCount,
    SaveAudioSilent,
)

NODE_CLASS_MAPPINGS = {
    "KaiCivitaiLoRALoader": KaiCivitaiLoRALoader,
    "KaiCivitaiDiffusionModelLoader": KaiCivitaiDiffusionModelLoader,
    "KaiCivitaiTextEncoderLoader": KaiCivitaiTextEncoderLoader,
    "TextLineCount": TextLineCount,
    "SaveAudioSilent": SaveAudioSilent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KaiCivitaiLoRALoader": "Kai Civitai LoRA Loader",
    "KaiCivitaiDiffusionModelLoader": "Kai Civitai Diffusion Model Loader",
    "KaiCivitaiTextEncoderLoader": "Kai Civitai Text Encoder Loader",
    "TextLineCount": "Text Line Count",
    "SaveAudioSilent": "Save Audio (Silent)",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]

# In-flight request lock state
_fetching_locks: dict[str, asyncio.Lock] = {}
_fetching_lock_refcounts: dict[str, int] = {}
_fetching_locks_lock = asyncio.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Bump when the normalized cache schema changes, so old entries are refetched once.
# v4 adds the "source" field ("civitai" | "huggingface") to every entry.
CACHE_SCHEMA = 4


def _manager_for(source: str):
    """Cache manager for a source. Civitai goes through the package-level
    `cache_manager` singleton (kept patchable in tests)."""
    if source == "civitai":
        return cache_manager
    return get_cache_manager(source)

# Civitai NsfwLevel bitmask (src/server/common/enums.ts): PG=1, PG13=2, R=4, X=8,
# XXX=16, Blocked=32, unrated=0. Blur only Mature (R) and above — PG13/"Soft"
# is teen-appropriate, not NSFW.
_NSFW_LEVEL_MIN = 4
_NSFW_LEVEL_STRINGS = {"mature", "r", "x", "xxx", "blocked"}


def _image_nsfw(img: dict) -> bool:
    """Per-image NSFW flag. The model-versions API returns nsfwLevel as an int;
    the images endpoint returns it as a string ("None"/"Soft"/"Mature"/"X").
    Older responses only had the boolean nsfw field, used here as fallback."""
    level = img.get("nsfwLevel")
    if level is not None:
        if isinstance(level, str):
            return level.strip().lower() in _NSFW_LEVEL_STRINGS
        try:
            return int(level) >= _NSFW_LEVEL_MIN
        except (TypeError, ValueError):
            pass
    return bool(img.get("nsfw", False))


_VIDEO_EXT_RE = re.compile(r"\.(mp4|m4v|webm|ogv|mov)(\?|#|$)", re.IGNORECASE)
_VIDEO_CONTENT_TYPES = {
    "mp4": "video/mp4", "m4v": "video/mp4", "webm": "video/webm",
    "ogv": "video/ogg", "mov": "video/quicktime",
}


def _video_info(url: str) -> str | None:
    """Return the video content type if the URL points at a video file, else None."""
    if not url:
        return None
    m = _VIDEO_EXT_RE.search(url)
    return _VIDEO_CONTENT_TYPES.get(m.group(1).lower()) if m else None


def _sniff_image_type(path: str) -> str:
    """Detect the real image content type from magic bytes (extension is unreliable:
    downloads are stored as .jpg regardless of actual format)."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return "application/octet-stream"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def _err_msg(e: Exception) -> str:
    """Return a non-empty error message. Some exceptions (e.g. TimeoutError)
    have an empty str() by default; fall back to repr() in that case."""
    msg = str(e)
    return msg if msg else repr(e)


def _normalize_civitai_response(raw: dict, file_hash: str) -> dict:
    """Convert Civitai API response to our cache schema."""
    model = raw.get("model") or {}
    images = []
    for img in raw.get("images", []):
        images.append({
            "url": img.get("url", ""),
            "local_path": None,
            "type": img.get("type", "image"),
            "nsfw": _image_nsfw(img),
        })

    # Find matching file info for download URL (try uppercase SHA256, then lowercase)
    download_url = ""
    for f in raw.get("files", []):
        hashes = f.get("hashes", {})
        file_hashes = [
            hashes.get("SHA256", "").lower(),
            hashes.get("sha256", "").lower(),
        ]
        if file_hash.lower() in file_hashes:
            download_url = f.get("downloadUrl", "")
            break

    trained_words = raw.get("trainedWords") or []

    return {
        "schema": CACHE_SCHEMA,
        "source": "civitai",
        "hash": file_hash,
        "modelId": raw.get("modelId"),
        "name": raw.get("name", ""),
        "modelName": model.get("name", ""),
        "modelType": model.get("type", ""),
        "nsfw": bool(model.get("nsfw", False)),
        "description": model.get("description") or raw.get("description") or "",
        "triggerWords": trained_words,
        "images": images,
        "baseModel": raw.get("baseModel", ""),
        "downloadUrl": download_url,
        "fetched_at": _now_iso(),
    }


def _strip_yaml_frontmatter(text: str) -> str:
    """Remove the leading --- ... --- YAML block from a model card."""
    if not text:
        return ""
    m = re.match(r"\A---\r?\n.*?\r?\n---\r?\n?", text, re.DOTALL)
    return text[m.end():] if m else text


def _normalize_hf_response(info: dict, match: dict, file_hash: str, description: str, image_entries: list) -> dict:
    """Convert a Hugging Face model-info response to our cache schema.

    HF has no trigger words and no numeric nsfw level: nsfw comes from the
    nsfw / not-for-all-audiences tags, baseModel from the base_model: tag.
    """
    from .huggingface_client import model_base_model, model_nsfw, resolve_file_url

    repo_id = match["repo_id"]
    nsfw = model_nsfw(info)
    card_data = info.get("cardData") or {}
    images = [
        {
            "url": resolve_file_url(repo_id, e.get("path", "")),
            "local_path": None,
            "type": "image",
            "nsfw": nsfw,
        }
        for e in image_entries
    ]
    return {
        "schema": CACHE_SCHEMA,
        "source": "huggingface",
        "hash": file_hash,
        "modelId": repo_id,
        "name": card_data.get("title") or repo_id,
        "modelName": repo_id,
        "modelType": info.get("pipeline_tag", ""),
        "nsfw": nsfw,
        "description": description,
        "triggerWords": [],
        "images": images,
        "baseModel": model_base_model(info),
        "downloadUrl": resolve_file_url(repo_id, match["path"]),
        "fetched_at": _now_iso(),
    }


async def _do_fetch_hf(file_name: str, file_hash: str, force: bool = False) -> dict:
    """Hugging Face fetch: resolve repo by file name + SHA256 (lfs.oid), then
    cache the normalized model card + preview images in the HF cache dir."""
    from . import huggingface_client as hf

    cm = get_cache_manager("huggingface")
    if not force:
        cached = cm.read_cache(file_hash)
        if cached is not None:
            return {"success": True, "data": cached, "cached": True}

    match = await hf.find_repo_for_file(file_name, file_hash)
    if match is None:
        # Only cache a placeholder for not-found, to avoid repeated searches
        placeholder = {
            "schema": CACHE_SCHEMA,
            "source": "huggingface",
            "hash": file_hash,
            "error": "No Hugging Face repo matches this file (name + SHA256)",
            "fetched_at": _now_iso(),
            "triggerWords": [],
            "images": [],
        }
        cm.write_cache(file_hash, placeholder)
        raise HFNotFoundError(placeholder["error"])

    repo_id = match["repo_id"]
    info = await hf.get_model_info(repo_id, full=True)
    description = _strip_yaml_frontmatter(await hf.get_readme_text(repo_id))
    image_entries = hf.pick_preview_images(match.get("entries") or [])
    data = _normalize_hf_response(info, match, file_hash, description, image_entries)

    for i, img in enumerate(data.get("images", [])):
        dest = cm.get_image_path(file_hash, i, "jpg")
        if await hf.download_image(img["url"], dest):
            img["local_path"] = dest
        else:
            img["local_path"] = None

    cm.write_cache(file_hash, data)
    return {"success": True, "data": data, "cached": False}


async def _do_fetch(lora_path: str, file_hash: str, force: bool = False, source: str = "civitai", file_name: str | None = None) -> dict:
    """Core fetch logic. Cache always wins: with force=False any disk cache is
    returned as-is (no age limit, no schema gate). Only force=True — the
    frontend Refresh button — hits the source API and rewrites the cache."""
    if source == "huggingface":
        return await _do_fetch_hf(file_name or os.path.basename(lora_path), file_hash, force=force)

    cm = _manager_for(source)
    if not force:
        cached = cm.read_cache(file_hash)
        if cached is not None:
            return {"success": True, "data": cached, "cached": True}

    # Fetch from Civitai
    from .civitai_client import fetch_model_by_hash

    try:
        raw = await fetch_model_by_hash(file_hash)
    except aiohttp.ClientResponseError as e:
        # Only cache placeholder for 404/not-found to avoid repeated 404s
        if e.status == 404:
            placeholder = {
                "schema": CACHE_SCHEMA,
                "source": "civitai",
                "hash": file_hash,
                "error": _err_msg(e),
                "fetched_at": _now_iso(),
                "triggerWords": [],
                "images": [],
            }
            cm.write_cache(file_hash, placeholder)
        raise
    except Exception:
        # Don't cache for network errors, rate limits, etc. -- let user retry
        raise

    # Normalize Civitai response
    data = _normalize_civitai_response(raw, file_hash)

    # The by-hash response often omits the model description; fetch the model
    # page object as a fallback so the description preview has content
    if not data.get("description") and data.get("modelId"):
        from .civitai_client import fetch_model_by_id
        try:
            model_obj = await fetch_model_by_id(data["modelId"])
            data["description"] = model_obj.get("description") or ""
        except Exception:
            pass

    # Download images (videos keep their real extension so they are served correctly)
    images = data.get("images", [])
    for i, img in enumerate(images):
        ext = "mp4" if _video_info(img.get("url", "")) else "jpg"
        dest = cm.get_image_path(file_hash, i, ext)
        success = await download_image(img["url"], dest)
        if success:
            img["local_path"] = dest
        else:
            img["local_path"] = None

    cm.write_cache(file_hash, data)

    return {"success": True, "data": data, "cached": False}


def _parse_source(body: dict) -> str | None:
    """Read and validate the optional "source" field (default civitai).

    Returns the source name, or None when invalid (caller answers 400).
    """
    source = body.get("source", "civitai")
    if source not in SOURCES:
        return None
    return source


async def _fetch_handler(request, category: str, body_key: str):
    """Generic fetch for a model file category ("loras", "diffusion_models", ...)
    from the requested source ("civitai" by default, or "huggingface")."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "error": "Invalid JSON"}, status=400)

    file_name = body.get(body_key)
    force = body.get("force", False)
    source = _parse_source(body)
    if source is None:
        return web.json_response({"success": False, "error": "Invalid source (expected civitai or huggingface)"}, status=400)

    if not file_name:
        return web.json_response({"success": False, "error": f"Missing {body_key}"}, status=400)

    allowed = folder_paths.get_filename_list(category)
    if file_name not in allowed:
        return web.json_response({"success": False, "error": f"Invalid {body_key}"}, status=400)

    try:
        file_path = folder_paths.get_full_path_or_raise(category, file_name)
    except Exception as e:
        return web.json_response({"success": False, "error": str(e)}, status=400)

    try:
        file_hash = await compute_file_hash(file_path)
    except Exception as e:
        return web.json_response({"success": False, "error": f"Hash failed: {_err_msg(e)}"}, status=500)

    # Get or create lock atomically with refcount
    async with _fetching_locks_lock:
        if file_hash not in _fetching_locks:
            _fetching_locks[file_hash] = asyncio.Lock()
        lock = _fetching_locks[file_hash]
        _fetching_lock_refcounts[file_hash] = _fetching_lock_refcounts.get(file_hash, 0) + 1

    try:
        async with lock:
            try:
                result = await _do_fetch(file_path, file_hash, force=force, source=source, file_name=file_name)
            except HFNotFoundError as e:
                cached = _manager_for(source).read_cache(file_hash)
                if cached and "error" in cached:
                    return web.json_response({
                        "success": False,
                        "error": str(e),
                        "data": cached,
                        "cached": True,
                    }, status=404)
                return web.json_response({"success": False, "error": str(e)}, status=404)
            except aiohttp.ClientResponseError as e:
                if e.status == 404:
                    cached = _manager_for(source).read_cache(file_hash)
                    if cached and "error" in cached:
                        return web.json_response({
                            "success": False,
                            "error": str(e),
                            "data": cached,
                            "cached": True,
                        }, status=404)
                return web.json_response({"success": False, "error": _err_msg(e)}, status=e.status)
            except Exception as e:
                return web.json_response({"success": False, "error": _err_msg(e)}, status=500)
    finally:
        # Clean up lock when refcount reaches zero
        async with _fetching_locks_lock:
            _fetching_lock_refcounts[file_hash] -= 1
            if _fetching_lock_refcounts[file_hash] == 0:
                del _fetching_lock_refcounts[file_hash]
                del _fetching_locks[file_hash]

    return web.json_response(result)


async def _clear_handler(request, category: str, body_key: str):
    """Delete the disk cache entry (metadata JSON + preview images) for one model
    file, in the cache of the requested source (default civitai). The SHA256 stays
    in cache/hashes.json, so the next fetch does not re-hash the file."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "error": "Invalid JSON"}, status=400)

    source = _parse_source(body)
    if source is None:
        return web.json_response({"success": False, "error": "Invalid source (expected civitai or huggingface)"}, status=400)

    file_name = body.get(body_key)
    if not file_name:
        return web.json_response({"success": False, "error": f"Missing {body_key}"}, status=400)

    allowed = folder_paths.get_filename_list(category)
    if file_name not in allowed:
        return web.json_response({"success": False, "error": f"Invalid {body_key}"}, status=400)

    try:
        file_path = folder_paths.get_full_path_or_raise(category, file_name)
        file_hash = await compute_file_hash(file_path)
    except Exception as e:
        return web.json_response({"success": False, "error": f"Hash failed: {_err_msg(e)}"}, status=500)

    cm = _manager_for(source)
    existed = cm.read_cache(file_hash) is not None or os.path.isdir(os.path.join(cm.cache_dir, file_hash))
    cm.clear_cache(file_hash)
    return web.json_response({"success": True, "cleared": existed, "hash": file_hash})


async def _peek_handler(request, category: str, body_key: str):
    """Return cached metadata for a model file WITHOUT any internet call, so the
    frontend can show "Retrieving from cache" before a real fetch starts.
    Reads the cache of the requested source (default civitai)."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"exists": False}, status=400)

    source = _parse_source(body)
    if source is None:
        return web.json_response({"exists": False}, status=400)
    file_name = body.get(body_key)
    if not file_name:
        return web.json_response({"exists": False}, status=400)
    if file_name not in folder_paths.get_filename_list(category):
        return web.json_response({"exists": False}, status=400)
    try:
        file_path = folder_paths.get_full_path_or_raise(category, file_name)
        file_hash = await compute_file_hash(file_path)
    except Exception:
        return web.json_response({"exists": False}, status=400)

    cached = _manager_for(source).read_cache(file_hash)
    if cached is None:
        return web.json_response({"exists": False})
    return web.json_response({"exists": True, "data": cached})


async def _hash_status_handler(request, category: str, body_key: str):
    """Report whether the file's SHA256 is already cached (no hashing). Lets the
    frontend show a dedicated "hashing" hint only when a full hash will run."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"cached": False}, status=400)
    file_name = body.get(body_key)
    if not file_name or file_name not in folder_paths.get_filename_list(category):
        return web.json_response({"cached": False}, status=400)
    try:
        file_path = folder_paths.get_full_path_or_raise(category, file_name)
    except Exception:
        return web.json_response({"cached": False}, status=400)
    from .civitai_client import is_hash_cached
    try:
        return web.json_response({"cached": is_hash_cached(file_path)})
    except OSError:
        return web.json_response({"cached": False}, status=400)


async def hash_status_civitai_info(request):
    """POST /kai/civitai/hash-status — body: {"lora_name": ...}"""
    return await _hash_status_handler(request, "loras", "lora_name")


async def hash_status_civitai_diffusion_info(request):
    """POST /kai/civitai/diffusion/hash-status — body: {"unet_name": ...}"""
    return await _hash_status_handler(request, "diffusion_models", "unet_name")


async def _classes_handler(request, category: str):
    """Per-file base model class (e.g. "Flux.1 D", "SDXL 1.0") for a category,
    from the disk cache of the requested source (no internet). Files without
    cached metadata report "unknown". Hashes come from the disk-persisted hash
    map, so this is fast after the first run."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    source = _parse_source(body) or "civitai"
    cm = _manager_for(source)
    files = []
    for name in folder_paths.get_filename_list(category):
        base = "unknown"
        try:
            path = folder_paths.get_full_path_or_raise(category, name)
            file_hash = await compute_file_hash(path)
            cached = cm.read_cache(file_hash)
            base = (cached or {}).get("baseModel") or "unknown"
        except Exception:
            pass
        files.append({"name": name, "base": base})
    return web.json_response({"files": files})


async def classes_civitai_info(request):
    """POST /kai/civitai/classes — per-file base model class for models/loras"""
    return await _classes_handler(request, "loras")


async def classes_civitai_diffusion_info(request):
    """POST /kai/civitai/diffusion/classes — per-file base model class for diffusion models"""
    return await _classes_handler(request, "diffusion_models")


async def peek_civitai_info(request):
    """POST /kai/civitai/peek — body: {"lora_name": ...}"""
    return await _peek_handler(request, "loras", "lora_name")


async def peek_civitai_diffusion_info(request):
    """POST /kai/civitai/diffusion/peek — body: {"unet_name": ...}"""
    return await _peek_handler(request, "diffusion_models", "unet_name")


async def fetch_civitai_info(request):
    """POST /kai/civitai/fetch — body: {"lora_name": ..., "force": bool}"""
    return await _fetch_handler(request, "loras", "lora_name")


async def fetch_civitai_diffusion_info(request):
    """POST /kai/civitai/diffusion/fetch — body: {"unet_name": ..., "force": bool}"""
    return await _fetch_handler(request, "diffusion_models", "unet_name")


async def hash_status_civitai_text_encoder_info(request):
    """POST /kai/civitai/text_encoder/hash-status — body: {"clip_name": ...}"""
    return await _hash_status_handler(request, "text_encoders", "clip_name")


async def classes_civitai_text_encoder_info(request):
    """POST /kai/civitai/text_encoder/classes — per-file base model class for text encoders"""
    return await _classes_handler(request, "text_encoders")


async def peek_civitai_text_encoder_info(request):
    """POST /kai/civitai/text_encoder/peek — body: {"clip_name": ...}"""
    return await _peek_handler(request, "text_encoders", "clip_name")


async def fetch_civitai_text_encoder_info(request):
    """POST /kai/civitai/text_encoder/fetch — body: {"clip_name": ..., "force": bool}"""
    return await _fetch_handler(request, "text_encoders", "clip_name")


async def clear_civitai_info(request):
    """POST /kai/civitai/clear — body: {"lora_name": ...}"""
    return await _clear_handler(request, "loras", "lora_name")


async def clear_civitai_diffusion_info(request):
    """POST /kai/civitai/diffusion/clear — body: {"unet_name": ...}"""
    return await _clear_handler(request, "diffusion_models", "unet_name")


async def clear_civitai_text_encoder_info(request):
    """POST /kai/civitai/text_encoder/clear — body: {"clip_name": ...}"""
    return await _clear_handler(request, "text_encoders", "clip_name")


# Model categories the Kai panels can fetch metadata for — the only ones whose
# hashes may appear in the disk cache.
CACHE_CATEGORIES = ("loras", "diffusion_models", "text_encoders")


async def _collect_valid_hashes() -> set:
    """SHA256 of every existing model file in CACHE_CATEGORIES. Hash lookups hit
    the disk hash map (path:mtime), so this is fast after the first run."""
    async def _hash_one(category: str, name: str):
        try:
            path = folder_paths.get_full_path_or_raise(category, name)
            return await compute_file_hash(path)
        except Exception:
            return None

    tasks = [
        _hash_one(category, name)
        for category in CACHE_CATEGORIES
        for name in folder_paths.get_filename_list(category)
    ]
    results = await asyncio.gather(*tasks)
    return {h for h in results if h}


async def clear_orphans(request):
    """POST /kai/clear-orphans — body (optional): {"source": "civitai"|"huggingface"}.

    Deletes cache entries (metadata JSON + preview images) whose hash matches no
    existing model file, and prunes stale path:mtime keys from cache/hashes.json.
    Without "source", every source cache is cleaned."""
    try:
        body = await request.json()
    except Exception:
        body = {}

    source = body.get("source")
    if source is not None and source not in SOURCES:
        return web.json_response({"success": False, "error": "Invalid source (expected civitai or huggingface)"}, status=400)
    sources = (source,) if source else SOURCES

    valid_hashes = await _collect_valid_hashes()
    hashes_pruned = await asyncio.to_thread(prune_disk_hashes)

    removed = {}
    for s in sources:
        removed[s] = _manager_for(s).clear_orphans(valid_hashes)

    return web.json_response({
        "success": True,
        "scanned_files": sum(len(folder_paths.get_filename_list(c)) for c in CACHE_CATEGORIES),
        "valid_hashes": len(valid_hashes),
        "removed": removed,
        "hashes_pruned": hashes_pruned,
    })


def _match_source(request) -> str | None:
    """Validated {source} path segment of /kai/{source}/... routes."""
    source = request.match_info.get("source", "civitai")
    return source if source in SOURCES else None


async def get_cache(request):
    source = _match_source(request)
    if source is None:
        return web.json_response({"error": "Invalid source"}, status=400)
    hash_val = request.match_info["hash"]
    cached = _manager_for(source).read_cache(hash_val)
    if cached is None:
        return web.json_response({"exists": False}, status=404)
    return web.json_response({"exists": True, "data": cached})


async def get_image(request):
    """Serve a cached preview image securely (from the source's cache dir)."""
    source = _match_source(request)
    if source is None:
        return web.json_response({"error": "Invalid source"}, status=400)
    cm = _manager_for(source)
    hash_val = request.match_info["hash"]
    try:
        index = int(request.match_info["index"])
    except ValueError:
        return web.json_response({"error": "Invalid index"}, status=400)

    # Validate hash format (hex only, 64 chars) to prevent path traversal
    if len(hash_val) != 64 or not all(c in "0123456789abcdefABCDEF" for c in hash_val):
        return web.json_response({"error": "Invalid hash"}, status=400)

    # Prefer the local_path recorded in the cache entry (videos may use a non-jpg extension)
    info = {}
    cached = cm.read_cache(hash_val)
    if cached:
        imgs = cached.get("images", [])
        if 0 <= index < len(imgs):
            info = imgs[index]
    image_path = info.get("local_path") or cm.get_image_path(hash_val, index)
    cache_dir = os.path.realpath(cm.cache_dir)
    abs_image_path = os.path.realpath(image_path)

    # Security: ensure the resolved path is within the cache directory
    if not abs_image_path.startswith(cache_dir + os.sep):
        return web.json_response({"error": "Forbidden"}, status=403)

    if not os.path.exists(abs_image_path):
        return web.json_response({"error": "Not found"}, status=404)

    resp = web.FileResponse(abs_image_path)
    # A video downloaded into a .jpg-named file (older caches) must still be served as video;
    # images must carry a real image/* type or the browser clipboard will not treat them as images
    video_type = _video_info(info.get("url", "")) or ("video/mp4" if info.get("type") == "video" else None)
    resp.content_type = video_type or _sniff_image_type(abs_image_path)
    return resp


# Register HTTP routes only when ComfyUI server is available
try:
    from server import PromptServer
except Exception:
    PromptServer = None  # type: ignore[misc,assignment]

if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    PromptServer.instance.routes.post("/kai/civitai/fetch")(fetch_civitai_info)
    PromptServer.instance.routes.post("/kai/civitai/diffusion/fetch")(fetch_civitai_diffusion_info)
    PromptServer.instance.routes.post("/kai/civitai/peek")(peek_civitai_info)
    PromptServer.instance.routes.post("/kai/civitai/diffusion/peek")(peek_civitai_diffusion_info)
    PromptServer.instance.routes.post("/kai/civitai/hash-status")(hash_status_civitai_info)
    PromptServer.instance.routes.post("/kai/civitai/diffusion/hash-status")(hash_status_civitai_diffusion_info)
    PromptServer.instance.routes.post("/kai/civitai/classes")(classes_civitai_info)
    PromptServer.instance.routes.post("/kai/civitai/diffusion/classes")(classes_civitai_diffusion_info)
    PromptServer.instance.routes.post("/kai/civitai/text_encoder/fetch")(fetch_civitai_text_encoder_info)
    PromptServer.instance.routes.post("/kai/civitai/clear")(clear_civitai_info)
    PromptServer.instance.routes.post("/kai/civitai/diffusion/clear")(clear_civitai_diffusion_info)
    PromptServer.instance.routes.post("/kai/civitai/text_encoder/clear")(clear_civitai_text_encoder_info)
    PromptServer.instance.routes.post("/kai/clear-orphans")(clear_orphans)
    PromptServer.instance.routes.post("/kai/civitai/text_encoder/peek")(peek_civitai_text_encoder_info)
    PromptServer.instance.routes.post("/kai/civitai/text_encoder/hash-status")(hash_status_civitai_text_encoder_info)
    PromptServer.instance.routes.post("/kai/civitai/text_encoder/classes")(classes_civitai_text_encoder_info)
    PromptServer.instance.routes.get("/kai/{source}/cache/{hash}")(get_cache)
    PromptServer.instance.routes.get("/kai/{source}/image/{hash}/{index}")(get_image)
