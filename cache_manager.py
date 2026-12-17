import json
import os


def _import_compute_file_hash_sync():
    """Lazy import to avoid circular deps at import time."""
    from .civitai_client import compute_file_hash_sync
    return compute_file_hash_sync


class CacheManager:
    """Manages local JSON metadata cache and preview image storage."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self._ensure_dir()

    def _ensure_dir(self):
        os.makedirs(self.cache_dir, exist_ok=True)

    def _json_path(self, hash_val: str) -> str:
        return os.path.join(self.cache_dir, f"{hash_val}.json")

    def _ensure_image_dir(self, hash_val: str) -> str:
        """Ensure image directory exists and return its path."""
        d = os.path.join(self.cache_dir, hash_val)
        os.makedirs(d, exist_ok=True)
        return d

    def read_cache(self, hash_val: str) -> dict | None:
        """Read cached metadata. Auto-deletes corrupted JSON files."""
        path = self._json_path(hash_val)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            try:
                os.remove(path)
            except OSError:
                pass
            return None

    def write_cache(self, hash_val: str, data: dict):
        """Write metadata to cache JSON."""
        self._ensure_dir()
        path = self._json_path(hash_val)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def is_stale(self, data: dict) -> bool:
        """Cache entries never expire by age; only a manual Refresh refetches."""
        return False

    def clear_cache(self, hash_val: str):
        """Delete cached metadata and images for a hash."""
        json_path = self._json_path(hash_val)
        if os.path.exists(json_path):
            try:
                os.remove(json_path)
            except OSError:
                pass
        img_dir = os.path.join(self.cache_dir, hash_val)
        if os.path.isdir(img_dir):
            try:
                import shutil
                shutil.rmtree(img_dir)
            except OSError:
                pass

    def clear_orphans(self, valid_hashes: set) -> int:
        """Delete cache entries (metadata JSON + image dir) whose hash is not in
        valid_hashes — i.e. no existing model file hashes to them anymore.
        Returns the number of entries removed."""
        removed_hashes: set = set()
        try:
            entries = os.listdir(self.cache_dir)
        except OSError:
            return 0
        import shutil
        for entry in entries:
            path = os.path.join(self.cache_dir, entry)
            if entry.endswith(".json"):
                hash_val = entry[:-5]
                if hash_val not in valid_hashes:
                    try:
                        os.remove(path)
                        removed_hashes.add(hash_val)
                    except OSError:
                        pass
            elif os.path.isdir(path) and entry not in valid_hashes:
                try:
                    shutil.rmtree(path)
                    removed_hashes.add(entry)
                except OSError:
                    pass
        return len(removed_hashes)

    def get_cache_for_file_sync(self, lora_path: str) -> dict | None:
        """Synchronous version for node execution (runs in worker thread).

        Returns stale cache data if present. Node execution does not auto-fetch;
        staleness is only checked by the frontend "Refresh" button flow.
        """
        compute_file_hash_sync = _import_compute_file_hash_sync()
        try:
            file_hash = compute_file_hash_sync(lora_path)
        except (OSError, FileNotFoundError):
            return None
        cache = self.read_cache(file_hash)
        if cache is None:
            return None
        if "hash" not in cache:
            cache["hash"] = file_hash
        return cache

    def get_image_path(self, hash_val: str, index: int, ext: str = "jpg") -> str:
        """Get path for a cached preview media file."""
        return os.path.join(self.cache_dir, hash_val, f"preview_{index}.{ext}")


# Metadata sources. Each source gets its own cache directory so the same file
# hash can have one entry per source (a file may exist on both Civitai and
# Hugging Face). The hash map (cache/hashes.json) is shared: it is source-agnostic.
SOURCES = ("civitai", "huggingface")

_CACHE_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
_managers: dict[str, "CacheManager"] = {}


def get_cache_manager(source: str = "civitai") -> "CacheManager":
    """Per-source cache manager singleton (one directory per source)."""
    if source not in SOURCES:
        raise ValueError(f"Unknown source {source!r} (expected one of {SOURCES})")
    if source not in _managers:
        _managers[source] = CacheManager(os.path.join(_CACHE_BASE, source))
    return _managers[source]


# Module-level singleton (civitai) — kept for backward compatibility
cache_manager = get_cache_manager("civitai")


def get_cache_for_file_any_source(path: str) -> dict | None:
    """Node-side lookup: civitai cache first, then huggingface (same file hash).

    Returns the first non-None entry, or None. Never raises.
    """
    for source in SOURCES:
        try:
            data = get_cache_manager(source).get_cache_for_file_sync(path)
        except Exception:
            continue
        if data is not None:
            return data
    return None
