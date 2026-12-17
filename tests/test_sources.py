import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ComfyUI_KaiUtilities import (
    HFNotFoundError,
    _do_fetch_hf,
    _normalize_hf_response,
    _strip_yaml_frontmatter,
    classes_civitai_info,
    clear_civitai_info,
    fetch_civitai_info,
    get_cache,
    get_image,
    peek_civitai_info,
)


def _run_async(coro):
    import asyncio
    return asyncio.run(coro)


class TestStripYamlFrontmatter:
    def test_strips_frontmatter(self):
        assert _strip_yaml_frontmatter("---\nlicense: mit\n---\n# Title\nbody") == "# Title\nbody"

    def test_no_frontmatter(self):
        assert _strip_yaml_frontmatter("# Title") == "# Title"

    def test_empty(self):
        assert _strip_yaml_frontmatter("") == ""


class TestNormalizeHfResponse:
    def test_mapping(self):
        info = {
            "id": "user/my-lora",
            "pipeline_tag": "text-to-image",
            "tags": ["safetensors", "nsfw", "base_model:stabilityai/sdxl"],
            "cardData": {"title": "My LoRA"},
        }
        match = {"repo_id": "user/my-lora", "path": "my-lora.safetensors", "size": 123, "downloads": 5, "entries": []}
        images = [{"path": "preview.png"}, {"path": "sub/other.jpg"}]
        result = _normalize_hf_response(info, match, "h" * 64, "desc text", images)
        assert result["schema"] == 4
        assert result["source"] == "huggingface"
        assert result["hash"] == "h" * 64
        assert result["modelId"] == "user/my-lora"
        assert result["name"] == "My LoRA"
        assert result["modelName"] == "user/my-lora"
        assert result["modelType"] == "text-to-image"
        assert result["nsfw"] is True
        assert result["description"] == "desc text"
        assert result["triggerWords"] == []
        assert result["baseModel"] == "stabilityai/sdxl"
        assert result["downloadUrl"] == "https://huggingface.co/user/my-lora/resolve/main/my-lora.safetensors"
        assert [i["url"] for i in result["images"]] == [
            "https://huggingface.co/user/my-lora/resolve/main/preview.png",
            "https://huggingface.co/user/my-lora/resolve/main/sub/other.jpg",
        ]
        assert all(i["local_path"] is None and i["nsfw"] is True for i in result["images"])

    def test_nsfw_default_false_and_name_fallback(self):
        info = {"id": "u/r", "tags": []}
        match = {"repo_id": "u/r", "path": "f.safetensors"}
        result = _normalize_hf_response(info, match, "h" * 64, "", [])
        assert result["nsfw"] is False
        assert result["name"] == "u/r"
        assert result["baseModel"] == ""
        assert result["images"] == []


class TestSourceParam:
    def test_fetch_invalid_source_rejected(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors", "source": "scam"})
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            response = _run_async(fetch_civitai_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Invalid source" in body["error"]

    def test_fetch_huggingface_dispatches_to_hf(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors", "source": "huggingface"})
        hf_result = {"success": True, "data": {"source": "huggingface", "hash": "h" * 64}, "cached": False}
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value="h" * 64)):
                    with patch("ComfyUI_KaiUtilities._do_fetch_hf", new=AsyncMock(return_value=hf_result)) as mock_hf:
                        response = _run_async(fetch_civitai_info(mock_request))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["data"]["source"] == "huggingface"
        mock_hf.assert_awaited_once()
        assert mock_hf.await_args.args[0] == "test.safetensors"

    def test_fetch_default_source_is_civitai(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors"})
        civ_result = {"success": True, "data": {"source": "civitai"}, "cached": True}
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value="h" * 64)):
                    with patch("ComfyUI_KaiUtilities._do_fetch", new=AsyncMock(return_value=civ_result)) as mock_civ:
                        with patch("ComfyUI_KaiUtilities._do_fetch_hf", new=AsyncMock()) as mock_hf:
                            response = _run_async(fetch_civitai_info(mock_request))
        assert response.status == 200
        mock_civ.assert_awaited_once()
        assert mock_civ.await_args.kwargs["source"] == "civitai"
        mock_hf.assert_not_awaited()

    def test_peek_uses_source_cache_manager(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors", "source": "huggingface"})
        hf_data = {"hash": "h" * 64, "source": "huggingface", "name": "HF Model"}
        hf_manager = MagicMock()
        hf_manager.read_cache = MagicMock(return_value=hf_data)
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value="h" * 64)):
                    with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=hf_manager) as mock_get:
                        response = _run_async(peek_civitai_info(mock_request))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["exists"] is True
        assert body["data"]["source"] == "huggingface"
        mock_get.assert_called_with("huggingface")

    def test_peek_invalid_source(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "x.safetensors", "source": "nope"})
        response = _run_async(peek_civitai_info(mock_request))
        assert response.status == 400

    def test_classes_uses_source_cache_manager(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"source": "huggingface"})
        hf_manager = MagicMock()
        hf_manager.read_cache = MagicMock(return_value={"baseModel": "SDXL"})
        with patch("folder_paths.get_filename_list", return_value=["a.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/a.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value="h" * 64)):
                    with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=hf_manager) as mock_get:
                        response = _run_async(classes_civitai_info(mock_request))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["files"] == [{"name": "a.safetensors", "base": "SDXL"}]
        mock_get.assert_called_with("huggingface")

    def test_get_cache_source_segment(self):
        mock_request = MagicMock()
        mock_request.match_info = {"source": "huggingface", "hash": "a" * 64}
        hf_manager = MagicMock()
        hf_manager.read_cache = MagicMock(return_value={"hash": "a" * 64, "source": "huggingface"})
        with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=hf_manager):
            response = _run_async(get_cache(mock_request))
        assert response.status == 200
        assert json.loads(response.text)["data"]["source"] == "huggingface"

    def test_get_cache_invalid_source(self):
        mock_request = MagicMock()
        mock_request.match_info = {"source": "../../etc", "hash": "a" * 64}
        response = _run_async(get_cache(mock_request))
        assert response.status == 400

    def test_get_image_invalid_source(self):
        mock_request = MagicMock()
        mock_request.match_info = {"source": "evil", "hash": "a" * 64, "index": "0"}
        response = _run_async(get_image(mock_request))
        assert response.status == 400

    def test_clear_uses_source_cache_manager(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors", "source": "huggingface"})
        hf_manager = MagicMock()
        hf_manager.cache_dir = "/nonexistent-cache-dir"
        hf_manager.read_cache = MagicMock(return_value={"hash": "h" * 64, "source": "huggingface"})
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value="h" * 64)):
                    with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=hf_manager) as mock_get:
                        response = _run_async(clear_civitai_info(mock_request))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["success"] is True and body["cleared"] is True
        mock_get.assert_called_with("huggingface")
        hf_manager.clear_cache.assert_called_once_with("h" * 64)

    def test_clear_invalid_source(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "x.safetensors", "source": "nope"})
        response = _run_async(clear_civitai_info(mock_request))
        assert response.status == 400
        assert "Invalid source" in json.loads(response.text)["error"]


class TestDoFetchHf:
    @pytest.mark.asyncio
    async def test_cache_wins_without_network(self):
        cm = MagicMock()
        cm.read_cache = MagicMock(return_value={"hash": "h" * 64, "source": "huggingface"})
        with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=cm):
            with patch("huggingface_client.find_repo_for_file", new=AsyncMock()) as mock_find:
                result = await _do_fetch_hf("x.safetensors", "h" * 64, force=False)
        assert result["cached"] is True
        assert result["data"]["source"] == "huggingface"
        mock_find.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_not_found_writes_placeholder_and_raises(self):
        cm = MagicMock()
        cm.read_cache = MagicMock(return_value=None)
        with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=cm):
            with patch("huggingface_client.find_repo_for_file", new=AsyncMock(return_value=None)):
                with pytest.raises(HFNotFoundError):
                    await _do_fetch_hf("x.safetensors", "h" * 64, force=False)
        cm.write_cache.assert_called_once()
        placeholder = cm.write_cache.call_args.args[1]
        assert placeholder["source"] == "huggingface"
        assert "error" in placeholder

    @pytest.mark.asyncio
    async def test_success_normalizes_and_caches(self):
        file_hash = "h" * 64
        cm = MagicMock()
        cm.read_cache = MagicMock(return_value=None)
        cm.get_image_path = MagicMock(side_effect=lambda h, i, ext="jpg": f"/cache/huggingface/{h}/preview_{i}.{ext}")
        match = {
            "repo_id": "u/r",
            "path": "x.safetensors",
            "size": 1,
            "downloads": 10,
            "entries": [{"type": "file", "path": "preview.png"}],
        }
        info = {"id": "u/r", "pipeline_tag": "text-to-image", "tags": ["base_model:foo/bar"], "cardData": {}}
        with patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=cm):
            with patch("huggingface_client.find_repo_for_file", new=AsyncMock(return_value=match)):
                with patch("huggingface_client.get_model_info", new=AsyncMock(return_value=info)):
                    with patch("huggingface_client.get_readme_text", new=AsyncMock(return_value="---\nt: 1\n---\n# Hi")):
                        with patch("huggingface_client.download_image", new=AsyncMock(return_value=True)):
                            result = await _do_fetch_hf("x.safetensors", file_hash, force=True)
        assert result["success"] is True and result["cached"] is False
        data = result["data"]
        assert data["source"] == "huggingface"
        assert data["modelId"] == "u/r"
        assert data["baseModel"] == "foo/bar"
        assert data["description"] == "# Hi"
        assert data["images"][0]["local_path"] == f"/cache/huggingface/{file_hash}/preview_0.jpg"
        cm.write_cache.assert_called_once_with(file_hash, data)
