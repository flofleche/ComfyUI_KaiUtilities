"""Hugging Face Hub API client.

Hugging Face has no public "by-hash" lookup (unlike Civitai), so a local model
file is resolved to a repo in two steps: search repos by file name, then verify
that the repo's LFS entry for that file name has lfs.oid == local SHA256.
The local SHA256 itself stays the cache key (shared with Civitai, see
civitai_client._hash_cached).
"""

import os
import re

import aiohttp

from .config import get_hf_proxy_url, get_hf_timeout, get_hf_token
from .civitai_client import download_image as _download_image

HF_BASE = "https://huggingface.co"
HF_API_BASE = f"{HF_BASE}/api"

# How many repo candidates to inspect when resolving a file to a repo
MAX_SEARCH_CANDIDATES = 5
# Tree endpoint page size (its documented max)
TREE_PAGE_LIMIT = 1000
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_PREVIEW_IMAGES = 10

# Tags Hugging Face uses to flag adult content (there is no numeric nsfwLevel)
NSFW_TAGS = {"nsfw", "not-for-all-audiences"}


class HFNotFoundError(Exception):
    """No Hugging Face repo matches this file (name + SHA256). Treated like a 404."""

    status = 404


_session: aiohttp.ClientSession | None = None


def get_hf_session() -> aiohttp.ClientSession:
    """Shared aiohttp session for HF requests, with optional Bearer token."""
    global _session
    if _session is None or _session.closed:
        headers = {"Accept-Encoding": "gzip, deflate"}
        token = get_hf_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        _session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=get_hf_timeout()),
            trust_env=True,
            headers=headers,
        )
    return _session


def _request_kwargs() -> dict:
    proxy = get_hf_proxy_url()
    return {"proxy": proxy} if proxy else {}


async def _get_json(url: str, params: dict | None = None) -> tuple[object, dict]:
    """GET JSON, return (parsed_body, response_headers). Raises on HTTP error."""
    session = get_hf_session()
    async with session.get(url, params=params, **_request_kwargs()) as response:
        response.raise_for_status()
        return await response.json(), dict(response.headers)


async def search_models(query: str, limit: int = MAX_SEARCH_CANDIDATES) -> list:
    """Search model repos by id/name, most downloaded first."""
    data, _ = await _get_json(
        f"{HF_API_BASE}/models",
        params={"search": query, "sort": "downloads", "direction": "-1", "limit": limit},
    )
    return data if isinstance(data, list) else []


async def get_model_info(repo_id: str, full: bool = True) -> dict:
    """GET /api/models/{repo_id} — tags, pipeline_tag, cardData, siblings..."""
    params = {"full": "true"} if full else None
    data, _ = await _get_json(f"{HF_API_BASE}/models/{repo_id}", params=params)
    return data if isinstance(data, dict) else {}


async def get_tree(repo_id: str, rev: str = "main", recursive: bool = True) -> list:
    """Full file listing of a repo, paginated via the Link header cursor.

    File entries carry `lfs.oid` = SHA256 of the file content (also for
    Xet-stored files); the top-level `oid` is only the git blob SHA1.
    """
    entries: list = []
    cursor = None
    while True:
        params = {"recursive": "true" if recursive else "false", "limit": TREE_PAGE_LIMIT}
        if cursor:
            params["cursor"] = cursor
        page, headers = await _get_json(f"{HF_API_BASE}/models/{repo_id}/tree/{rev}", params=params)
        if not isinstance(page, list) or not page:
            break
        entries.extend(page)
        link = headers.get("Link", "")
        m = re.search(r'[?&]cursor=([^&>]+)>\s*;\s*rel="next"', link)
        if not m:
            break
        cursor = m.group(1)
    return entries


async def get_readme_text(repo_id: str, rev: str = "main") -> str:
    """Raw model card (README.md). Returns "" when absent or on any error."""
    session = get_hf_session()
    url = f"{HF_BASE}/{repo_id}/raw/{rev}/README.md"
    try:
        async with session.get(url, **_request_kwargs()) as response:
            if response.status != 200:
                return ""
            return await response.text()
    except aiohttp.ClientError:
        return ""


def resolve_file_url(repo_id: str, path: str, rev: str = "main") -> str:
    """Direct download URL for a file in a repo."""
    return f"{HF_BASE}/{repo_id}/resolve/{rev}/{path}"


def find_entry_by_hash(entries: list, file_name: str, file_hash: str) -> dict | None:
    """Find the tree entry whose lfs.oid equals the local SHA256 (same bytes =
    same file, whatever the repo renamed it to). Entries whose basename also
    matches file_name are preferred when several files share the hash."""
    base = os.path.basename(file_name).lower()
    wanted = file_hash.lower()
    fallback = None
    for entry in entries:
        if entry.get("type") != "file":
            continue
        oid = ((entry.get("lfs") or {}).get("oid") or "").lower()
        if oid != wanted:
            continue
        if os.path.basename(entry.get("path", "")).lower() == base:
            return entry
        if fallback is None:
            fallback = entry
    return fallback


async def find_repo_for_file(
    file_name: str, file_hash: str, max_candidates: int = MAX_SEARCH_CANDIDATES
) -> dict | None:
    """Resolve a local file to a HF repo: search by full file name, then by stem,
    verify lfs.oid == file_hash on each candidate (best downloads first).

    Returns {"repo_id", "path", "size", "downloads", "entries"} or None.
    """
    stem = os.path.splitext(file_name)[0]
    # The extension often breaks the search ("foo.safetensors" matches nothing
    # while "foo" does), so query both the full name and the stem and merge.
    queries = [file_name] if stem == file_name else [file_name, stem]
    candidates: list = []
    seen: set = set()
    for query in queries:
        try:
            results = await search_models(query, limit=max_candidates)
        except aiohttp.ClientResponseError:
            results = []
        for m in results:
            rid = m.get("id")
            if rid and rid not in seen:
                seen.add(rid)
                candidates.append(m)
    candidates.sort(key=lambda m: m.get("downloads") or 0, reverse=True)

    for m in candidates[:max_candidates]:
        rid = m["id"]
        try:
            entries = await get_tree(rid)
        except aiohttp.ClientResponseError:
            continue
        entry = find_entry_by_hash(entries, file_name, file_hash)
        if entry is not None:
            return {
                "repo_id": rid,
                "path": entry.get("path", ""),
                "size": entry.get("size", 0),
                "downloads": m.get("downloads", 0),
                "entries": entries,
            }
    return None


def pick_preview_images(entries: list, max_images: int = MAX_PREVIEW_IMAGES) -> list:
    """Image files of a repo, root-level first, capped at max_images."""
    files = [e for e in entries if e.get("type") == "file"]
    images = [
        e for e in files
        if os.path.splitext(e.get("path", ""))[1].lower() in IMAGE_EXTENSIONS
    ]
    images.sort(key=lambda e: ("/" in e.get("path", ""), e.get("path", "")))
    return images[:max_images]


def model_nsfw(info: dict) -> bool:
    """HF flags adult content via tags (nsfw / not-for-all-audiences), optionally
    cardData.nsfw — there is no numeric level like Civitai's."""
    tags = {str(t).lower() for t in (info.get("tags") or [])}
    if tags & NSFW_TAGS:
        return True
    return bool((info.get("cardData") or {}).get("nsfw"))


def model_base_model(info: dict) -> str:
    """base_model:<repo> tag, e.g. base_model:stabilityai/stable-diffusion-xl-base-1.0"""
    for t in info.get("tags") or []:
        if isinstance(t, str) and t.lower().startswith("base_model:"):
            return t.split(":", 1)[1]
    return ""


async def download_image(url: str, dest_path: str) -> bool:
    """Download a preview image using the HF session/proxy settings."""
    return await _download_image(url, dest_path, session=get_hf_session(), proxy=get_hf_proxy_url())
