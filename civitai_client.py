import asyncio
import hashlib
import json
import os
import threading

import aiohttp

from .config import get_proxy_url, get_timeout

# Module-level in-memory hash cache: filepath:mtime -> hash
_hash_cache: dict[str, str] = {}

# Disk-persisted hash map so the first lookup after a restart is also instant
# (hashing a multi-GB checkpoint is the slow part; this avoids repeating it).
_HASH_DISK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "hashes.json")
_disk_hashes: dict[str, str] | None = None
_disk_hashes_lock = threading.Lock()


def _load_disk_hashes() -> dict[str, str]:
    try:
        with open(_HASH_DISK_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_disk_hashes(hashes: dict[str, str]) -> None:
    try:
        os.makedirs(os.path.dirname(_HASH_DISK_PATH), exist_ok=True)
        tmp = _HASH_DISK_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(hashes, f)
        os.replace(tmp, _HASH_DISK_PATH)
    except OSError:
        pass


def _hash_cached(path: str) -> str:
    """SHA256 of a file, cached in memory and on disk (keyed by path:mtime)."""
    global _disk_hashes
    mtime = os.path.getmtime(path)
    key = f"{path}:{mtime}"
    if key in _hash_cache:
        return _hash_cache[key]
    with _disk_hashes_lock:
        if _disk_hashes is None:
            _disk_hashes = _load_disk_hashes()
        if key in _disk_hashes:
            _hash_cache[key] = _disk_hashes[key]
            return _disk_hashes[key]
    file_hash = _hash_file(path)
    _hash_cache[key] = file_hash
    with _disk_hashes_lock:
        if _disk_hashes is None:
            _disk_hashes = _load_disk_hashes()
        if _disk_hashes.get(key) != file_hash:
            _disk_hashes[key] = file_hash
            _save_disk_hashes(_disk_hashes)
    return file_hash

# Shared aiohttp session
_session: aiohttp.ClientSession | None = None

CIVITAI_API_URL = "https://civitai.com/api/v1/model-versions/by-hash"
CIVITAI_MODEL_URL = "https://civitai.com/api/v1/models"


def get_session() -> aiohttp.ClientSession:
    """Get or create a shared aiohttp ClientSession.

    Proxy is read from config.json or environment variables.
    """
    global _session
    if _session is None or _session.closed:
        _session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=get_timeout()),
            trust_env=True,
            headers={"Accept-Encoding": "gzip, deflate"},
        )
    return _session


def _hash_file(path: str) -> str:
    """Shared SHA256 hashing logic (synchronous)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        # 4 MB chunks: large model files (multi-GB checkpoints) must not pay a
        # syscall per 8 KB — that made cache peeks take seconds on first load
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_hash_cached(path: str) -> bool:
    """True if the file's SHA256 is already known (memory or disk map) — i.e. the
    full hash does NOT need to run. Never computes."""
    global _disk_hashes
    mtime = os.path.getmtime(path)
    key = f"{path}:{mtime}"
    if key in _hash_cache:
        return True
    with _disk_hashes_lock:
        if _disk_hashes is None:
            _disk_hashes = _load_disk_hashes()
        return key in _disk_hashes


def compute_file_hash_sync(path: str) -> str:
    """Compute SHA256 synchronously. Used by node execution path (runs in worker thread)."""
    return _hash_cached(path)


async def compute_file_hash(path: str) -> str:
    """Compute SHA256 asynchronously. Uses in-memory + disk cache."""
    return await asyncio.to_thread(_hash_cached, path)


def prune_disk_hashes() -> int:
    """Remove hash-map entries whose file no longer exists or whose mtime changed
    (a key is always looked up with the file's *current* mtime, so an old-mtime
    key can never match again). Returns the number of entries removed."""
    global _disk_hashes
    with _disk_hashes_lock:
        if _disk_hashes is None:
            _disk_hashes = _load_disk_hashes()
        removed = 0
        for key in list(_disk_hashes.keys()):
            # Keys are f"{path}:{mtime}" — split on the LAST colon (Windows drive letters)
            path, _, mtime = key.rpartition(":")
            stale = True
            try:
                stale = not path or os.path.getmtime(path) != float(mtime)
            except (OSError, ValueError):
                pass
            if stale:
                del _disk_hashes[key]
                _hash_cache.pop(key, None)
                removed += 1
        if removed:
            _save_disk_hashes(_disk_hashes)
        return removed


async def fetch_model_by_hash(file_hash: str) -> dict:
    """Fetch model metadata from Civitai API by SHA256 hash.

    Returns:
        dict: The parsed JSON response from Civitai.

    Raises:
        aiohttp.ClientResponseError: On HTTP error (404, 429, etc.)
        aiohttp.ClientError: On network/connection errors
    """
    session = get_session()
    url = f"{CIVITAI_API_URL}/{file_hash}"
    proxy = get_proxy_url()
    kwargs = {}
    if proxy:
        kwargs["proxy"] = proxy
    async with session.get(url, **kwargs) as response:
        response.raise_for_status()
        data = await response.json()
        return data


async def fetch_model_by_id(model_id) -> dict:
    """Fetch the full model object (includes the model-page Markdown description)."""
    session = get_session()
    url = f"{CIVITAI_MODEL_URL}/{model_id}"
    proxy = get_proxy_url()
    kwargs = {}
    if proxy:
        kwargs["proxy"] = proxy
    async with session.get(url, **kwargs) as response:
        response.raise_for_status()
        return await response.json()


async def download_image(url: str, dest_path: str, session=None, proxy: str | None = None) -> bool:
    """Download an image from URL to dest_path.

    Returns True on success, False on failure. By default uses the shared
    Civitai session/proxy; pass session=/proxy= to download from another
    source (e.g. Hugging Face) with its own session and proxy settings.
    """
    if session is None:
        session = get_session()
    if proxy is None:
        proxy = get_proxy_url()
    kwargs = {}
    if proxy:
        kwargs["proxy"] = proxy
    try:
        async with session.get(url, **kwargs) as response:
            if response.status != 200:
                return False
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            with open(dest_path, "wb") as f:
                async for chunk in response.content.iter_chunked(8192):
                    f.write(chunk)
            return True
    except (aiohttp.ClientError, OSError):
        return False
