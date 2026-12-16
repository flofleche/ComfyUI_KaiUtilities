import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from huggingface_client import (
    find_entry_by_hash,
    find_repo_for_file,
    get_model_info,
    get_readme_text,
    get_tree,
    model_base_model,
    model_nsfw,
    pick_preview_images,
    resolve_file_url,
    search_models,
)


class AsyncContextManagerMock:
    """Helper to mock an async context manager (e.g. `async with session.get() as resp:`)."""

    def __init__(self, enter_result):
        self._enter_result = enter_result

    async def __aenter__(self):
        return self._enter_result

    async def __aexit__(self, *args):
        pass


def _mock_session(json_data, headers=None, status_error=None):
    mock_response = MagicMock()
    if status_error is not None:
        mock_response.raise_for_status = MagicMock(side_effect=status_error)
    else:
        mock_response.raise_for_status = MagicMock()
    mock_response.json = AsyncMock(return_value=json_data)
    mock_response.headers = headers or {}
    mock_session = MagicMock()
    mock_session.get = MagicMock(return_value=AsyncContextManagerMock(mock_response))
    return mock_session


class TestSearchModels:
    @pytest.mark.asyncio
    async def test_search_params_and_result(self):
        mock_session = _mock_session([{"id": "user/repo", "downloads": 42}])
        with patch("huggingface_client.get_hf_session", return_value=mock_session):
            result = await search_models("my-lora.safetensors", limit=5)
        assert result == [{"id": "user/repo", "downloads": 42}]
        _, kwargs = mock_session.get.call_args
        assert kwargs["params"]["search"] == "my-lora.safetensors"
        assert kwargs["params"]["sort"] == "downloads"
        assert kwargs["params"]["direction"] == "-1"

    @pytest.mark.asyncio
    async def test_search_non_list_returns_empty(self):
        mock_session = _mock_session({"error": "nope"})
        with patch("huggingface_client.get_hf_session", return_value=mock_session):
            assert await search_models("x") == []


class TestGetTreePagination:
    @pytest.mark.asyncio
    async def test_paginates_via_link_cursor(self):
        page1 = _mock_session(
            [{"type": "file", "path": "a.safetensors"}],
            headers={"Link": '<https://huggingface.co/api/models/u/r/tree/main?cursor=XYZ>; rel="next"'},
        )
        page2 = _mock_session([{"type": "file", "path": "b.safetensors"}], headers={})
        sessions = iter([page1, page2])
        with patch("huggingface_client.get_hf_session", side_effect=lambda: next(sessions)):
            entries = await get_tree("u/r")
        assert [e["path"] for e in entries] == ["a.safetensors", "b.safetensors"]
        # second call must carry the cursor param
        _, kwargs2 = page2.get.call_args
        assert kwargs2["params"]["cursor"] == "XYZ"

    @pytest.mark.asyncio
    async def test_http_error_propagates(self):
        err = aiohttp.ClientResponseError(request_info=MagicMock(), history=(), status=404)
        mock_session = _mock_session(None, status_error=err)
        with patch("huggingface_client.get_hf_session", return_value=mock_session):
            with pytest.raises(aiohttp.ClientResponseError):
                await get_tree("u/missing")


class TestGetModelInfo:
    @pytest.mark.asyncio
    async def test_full_param(self):
        mock_session = _mock_session({"id": "u/r", "pipeline_tag": "text-to-image"})
        with patch("huggingface_client.get_hf_session", return_value=mock_session):
            info = await get_model_info("u/r")
        assert info["id"] == "u/r"
        _, kwargs = mock_session.get.call_args
        assert kwargs["params"] == {"full": "true"}


class TestGetReadme:
    @pytest.mark.asyncio
    async def test_readme_404_returns_empty(self):
        mock_response = MagicMock()
        mock_response.status = 404
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=AsyncContextManagerMock(mock_response))
        with patch("huggingface_client.get_hf_session", return_value=mock_session):
            assert await get_readme_text("u/r") == ""

    @pytest.mark.asyncio
    async def test_readme_ok(self):
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.text = AsyncMock(return_value="---\nlicense: mit\n---\n# Hello")
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=AsyncContextManagerMock(mock_response))
        with patch("huggingface_client.get_hf_session", return_value=mock_session):
            assert await get_readme_text("u/r") == "---\nlicense: mit\n---\n# Hello"


class TestFindEntryByHash:
    def test_matches_lfs_oid_case_insensitive(self):
        entries = [
            {"type": "file", "path": "model.safetensors", "oid": "deadbeef", "lfs": {"oid": "ABC"}},
        ]
        entry = find_entry_by_hash(entries, "MODEL.safetensors", "abc")
        assert entry is not None
        assert entry["path"] == "model.safetensors"

    def test_top_level_oid_is_git_sha1_not_sha256(self):
        # top-level oid is the git blob SHA1 and must NOT be used as content hash
        entries = [
            {"type": "file", "path": "model.safetensors", "oid": "abc", "lfs": {"oid": "different"}},
        ]
        assert find_entry_by_hash(entries, "model.safetensors", "abc") is None

    def test_different_hash_never_matches(self):
        entries = [
            {"type": "file", "path": "model.safetensors", "lfs": {"oid": "def"}},
        ]
        assert find_entry_by_hash(entries, "model.safetensors", "abc") is None

    def test_non_lfs_file_never_matches(self):
        entries = [{"type": "file", "path": "model.safetensors", "oid": "abc"}]
        assert find_entry_by_hash(entries, "model.safetensors", "abc") is None


class TestFindRepoForFile:
    @pytest.mark.asyncio
    async def test_returns_best_matching_candidate(self):
        file_hash = "f" * 64
        search_results = [
            {"id": "a/low", "downloads": 1},
            {"id": "b/high", "downloads": 999},
        ]
        trees = {
            "a/low": [{"type": "file", "path": "x.safetensors", "lfs": {"oid": "0" * 64}}],
            "b/high": [{"type": "file", "path": "x.safetensors", "lfs": {"oid": file_hash}}],
        }
        with patch("huggingface_client.search_models", new=AsyncMock(return_value=search_results)):
            with patch("huggingface_client.get_tree", new=AsyncMock(side_effect=lambda rid: trees[rid])):
                match = await find_repo_for_file("x.safetensors", file_hash)
        assert match is not None
        assert match["repo_id"] == "b/high"
        assert match["path"] == "x.safetensors"
        assert match["entries"] == trees["b/high"]

    @pytest.mark.asyncio
    async def test_queries_full_name_and_stem(self):
        file_hash = "a" * 64
        calls = []

        async def fake_search(query, limit=5):
            calls.append(query)
            if query == "model.safetensors":
                return []
            return [{"id": "u/model", "downloads": 10}]

        async def fake_tree(rid):
            return [{"type": "file", "path": "model.safetensors", "lfs": {"oid": file_hash}}]

        with patch("huggingface_client.search_models", new=fake_search):
            with patch("huggingface_client.get_tree", new=fake_tree):
                match = await find_repo_for_file("model.safetensors", file_hash)
        assert calls == ["model.safetensors", "model"]
        assert match["repo_id"] == "u/model"

    def test_hash_matches_renamed_file(self):
        # HF repos often rename files (model.safetensors): same lfs.oid = same bytes
        entries = [
            {"type": "file", "path": "model.safetensors", "lfs": {"oid": "ABC"}},
        ]
        entry = find_entry_by_hash(entries, "my_lora.safetensors", "abc")
        assert entry is not None
        assert entry["path"] == "model.safetensors"

    def test_basename_preferred_when_several_files_share_hash(self):
        entries = [
            {"type": "file", "path": "model.safetensors", "lfs": {"oid": "abc"}},
            {"type": "file", "path": "my_lora.safetensors", "lfs": {"oid": "ABC"}},
        ]
        entry = find_entry_by_hash(entries, "my_lora.safetensors", "abc")
        assert entry["path"] == "my_lora.safetensors"

    @pytest.mark.asyncio
    async def test_no_match_returns_none(self):
        with patch("huggingface_client.search_models", new=AsyncMock(return_value=[{"id": "u/r", "downloads": 1}])):
            with patch("huggingface_client.get_tree", new=AsyncMock(return_value=[
                {"type": "file", "path": "x.safetensors", "lfs": {"oid": "0" * 64}}
            ])):
                assert await find_repo_for_file("x.safetensors", "f" * 64) is None


class TestPickPreviewImages:
    def test_root_first_and_capped(self):
        entries = [
            {"type": "file", "path": "sub/deep.png"},
            {"type": "file", "path": "preview.png"},
            {"type": "file", "path": "model.safetensors"},
            {"type": "directory", "path": "imgs"},
            {"type": "file", "path": "other.JPG"},
        ]
        picked = pick_preview_images(entries, max_images=2)
        assert [e["path"] for e in picked] == ["other.JPG", "preview.png"]

    def test_ignores_non_images(self):
        entries = [{"type": "file", "path": "README.md"}, {"type": "file", "path": "a.safetensors"}]
        assert pick_preview_images(entries) == []


class TestModelFlags:
    def test_nsfw_via_tags(self):
        assert model_nsfw({"tags": ["nsfw"]}) is True
        assert model_nsfw({"tags": ["Not-For-All-Audiences"]}) is True
        assert model_nsfw({"tags": ["safetensors"]}) is False

    def test_nsfw_via_card_data(self):
        assert model_nsfw({"tags": [], "cardData": {"nsfw": True}}) is True

    def test_base_model_tag(self):
        info = {"tags": ["safetensors", "base_model:stabilityai/sdxl-1.0"]}
        assert model_base_model(info) == "stabilityai/sdxl-1.0"
        assert model_base_model({"tags": []}) == ""


class TestResolveFileUrl:
    def test_url_shape(self):
        assert resolve_file_url("u/r", "sub/f.safetensors") == \
            "https://huggingface.co/u/r/resolve/main/sub/f.safetensors"
