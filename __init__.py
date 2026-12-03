import asyncio
import os
import re
from datetime import datetime, timezone

import aiohttp
import folder_paths
from aiohttp import web

from .civitai_client import compute_file_hash, download_image
from .cache_manager import cache_manager

# Frontend JS directory -- ComfyUI serves all files in this dir to the browser
WEB_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")

# Node exports -- required for ComfyUI to discover this node
from .nodes import (
    KaiCivitaiDiffusionModelLoader,
    KaiCivitaiLoRALoader,
    TextLineCount,
    SaveAudioSilent,
)

NODE_CLASS_MAPPINGS = {
    "KaiCivitaiLoRALoader": KaiCivitaiLoRALoader,
    "KaiCivitaiDiffusionModelLoader": KaiCivitaiDiffusionModelLoader,
    "TextLineCount": TextLineCount,
    "SaveAudioSilent": SaveAudioSilent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KaiCivitaiLoRALoader": "Kai Civitai LoRA Loader",
    "KaiCivitaiDiffusionModelLoader": "Kai Civitai Diffusion Model Loader",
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
            "nsfw": bool(img.get("nsfw", False)),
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


async def _do_fetch(lora_path: str, file_hash: str, force: bool = False) -> dict:
    """Core fetch logic: check cache -> fetch Civitai -> download images -> cache."""
    if not force:
        cached = cache_manager.read_cache(file_hash)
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
                "hash": file_hash,
                "error": _err_msg(e),
                "fetched_at": _now_iso(),
                "triggerWords": [],
                "images": [],
            }
            cache_manager.write_cache(file_hash, placeholder)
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
        dest = cache_manager.get_image_path(file_hash, i, ext)
        success = await download_image(img["url"], dest)
        if success:
            img["local_path"] = dest
        else:
            img["local_path"] = None

    cache_manager.write_cache(file_hash, data)

    return {"success": True, "data": data, "cached": False}


async def _fetch_handler(request, category: str, body_key: str):
    """Generic Civitai fetch for a model file category ("loras", "diffusion_models", ...)."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"success": False, "error": "Invalid JSON"}, status=400)

    file_name = body.get(body_key)
    force = body.get("force", False)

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
                result = await _do_fetch(file_path, file_hash, force=force)
            except aiohttp.ClientResponseError as e:
                if e.status == 404:
                    cached = cache_manager.read_cache(file_hash)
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


async def fetch_civitai_info(request):
    """POST /kai/civitai/fetch — body: {"lora_name": ..., "force": bool}"""
    return await _fetch_handler(request, "loras", "lora_name")


async def fetch_civitai_diffusion_info(request):
    """POST /kai/civitai/diffusion/fetch — body: {"unet_name": ..., "force": bool}"""
    return await _fetch_handler(request, "diffusion_models", "unet_name")


async def get_cache(request):
    hash_val = request.match_info["hash"]
    cached = cache_manager.read_cache(hash_val)
    if cached is None:
        return web.json_response({"exists": False}, status=404)
    return web.json_response({"exists": True, "data": cached})


async def get_image(request):
    """Serve a cached preview image securely."""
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
    cached = cache_manager.read_cache(hash_val)
    if cached:
        imgs = cached.get("images", [])
        if 0 <= index < len(imgs):
            info = imgs[index]
    image_path = info.get("local_path") or cache_manager.get_image_path(hash_val, index)
    cache_dir = os.path.realpath(cache_manager.cache_dir)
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
    PromptServer.instance.routes.get("/kai/civitai/cache/{hash}")(get_cache)
    PromptServer.instance.routes.get("/kai/civitai/image/{hash}/{index}")(get_image)
