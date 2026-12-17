import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ComfyUI_KaiUtilities import (
    _normalize_civitai_response,
    clear_civitai_diffusion_info,
    clear_civitai_info,
    clear_civitai_text_encoder_info,
    clear_orphans,
    fetch_civitai_info,
    fetch_civitai_diffusion_info,
    fetch_civitai_text_encoder_info,
    get_cache,
    get_image,
)


def _run_async(coro):
    return asyncio.run(coro)


class TestGetImage:
    def test_get_image_invalid_hash_format(self):
        mock_request = MagicMock()
        mock_request.match_info = {"hash": "../../../etc/passwd", "index": "0"}
        response = _run_async(get_image(mock_request))
        assert response.status == 400

    def test_get_image_invalid_hash_length(self):
        mock_request = MagicMock()
        mock_request.match_info = {"hash": "abc123", "index": "0"}
        response = _run_async(get_image(mock_request))
        assert response.status == 400

    def test_get_image_invalid_index(self):
        mock_request = MagicMock()
        mock_request.match_info = {"hash": "a" * 64, "index": "notanumber"}
        response = _run_async(get_image(mock_request))
        assert response.status == 400


class TestNormalizeCivitaiResponse:
    def test_basic_fields(self):
        raw = {
            "modelId": 12345,
            "name": "Test Model",
            "baseModel": "SDXL",
            "trainedWords": ["style", "masterpiece"],
            "model": {"description": "A test model"},
            "images": [
                {"url": "https://civitai.com/img1.jpg", "type": "image", "nsfw": True},
                {"url": "https://civitai.com/img2.jpg", "type": "image", "nsfw": False},
            ],
            "files": [
                {"hashes": {"SHA256": "ABC123"}, "downloadUrl": "https://civitai.com/download"}
            ],
        }
        result = _normalize_civitai_response(raw, "abc123")
        assert result["hash"] == "abc123"
        assert result["modelId"] == 12345
        assert result["name"] == "Test Model"
        assert result["baseModel"] == "SDXL"
        assert result["triggerWords"] == ["style", "masterpiece"]
        assert result["description"] == "A test model"
        assert len(result["images"]) == 2
        assert result["images"][0]["nsfw"] is True
        assert result["images"][1]["nsfw"] is False
        assert result["downloadUrl"] == "https://civitai.com/download"

    def test_trained_words_none(self):
        raw = {
            "name": "No Words",
            "trainedWords": None,
            "model": {},
            "images": [],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash123")
        assert result["triggerWords"] == []

    def test_model_is_none(self):
        raw = {
            "name": "No Model",
            "trainedWords": [],
            "model": None,
            "images": [],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash123")
        assert result["description"] == ""

    def test_description_falls_back_to_version_level(self):
        """by-hash responses often omit model.description; use the version description."""
        raw = {
            "name": "Slim Model",
            "trainedWords": [],
            "description": "Version-level description",
            "model": {},
            "images": [],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash123")
        assert result["description"] == "Version-level description"

    def test_nsfw_prefers_nsfw_level(self):
        """nsfwLevel bitmask: PG=1, PG13=2, R=4, X=8, XXX=16, Blocked=32, unrated=0.
        Only Mature (R) and above count as NSFW; PG13/Soft must not be blurred."""
        raw = {
            "name": "NSFW Test",
            "trainedWords": [],
            "model": {},
            "images": [
                {"url": "https://civitai.com/a.jpg", "nsfwLevel": 0},
                {"url": "https://civitai.com/b.jpg", "nsfwLevel": 1},
                {"url": "https://civitai.com/c.jpg", "nsfwLevel": 2},
                {"url": "https://civitai.com/d.jpg", "nsfwLevel": 4},
                {"url": "https://civitai.com/e.jpg", "nsfwLevel": 8},
                {"url": "https://civitai.com/f.jpg", "nsfwLevel": 16},
                {"url": "https://civitai.com/g.jpg", "nsfwLevel": 32},
            ],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash123")
        flags = [im["nsfw"] for im in result["images"]]
        assert flags == [False, False, False, True, True, True, True]

    def test_nsfw_level_string_form(self):
        """The /api/v1/images endpoint returns nsfwLevel as a string."""
        raw = {
            "name": "NSFW Test",
            "trainedWords": [],
            "model": {},
            "images": [
                {"url": "https://civitai.com/a.jpg", "nsfwLevel": "None"},
                {"url": "https://civitai.com/b.jpg", "nsfwLevel": "Soft"},
                {"url": "https://civitai.com/c.jpg", "nsfwLevel": "Mature"},
                {"url": "https://civitai.com/d.jpg", "nsfwLevel": "X"},
            ],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash123")
        flags = [im["nsfw"] for im in result["images"]]
        assert flags == [False, False, True, True]

    def test_nsfw_falls_back_to_boolean_field(self):
        """Legacy responses without nsfwLevel use the boolean nsfw field."""
        raw = {
            "name": "NSFW Test",
            "trainedWords": [],
            "model": {},
            "images": [
                {"url": "https://civitai.com/img.jpg", "nsfw": True},
            ],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash123")
        assert result["images"][0]["nsfw"] is True

    def test_sha256_lowercase_fallback(self):
        raw = {
            "name": "Case Test",
            "trainedWords": [],
            "model": {},
            "images": [],
            "files": [
                {"hashes": {"sha256": "def456"}, "downloadUrl": "https://lowercase.com/dl"}
            ],
        }
        result = _normalize_civitai_response(raw, "def456")
        assert result["downloadUrl"] == "https://lowercase.com/dl"

    def test_checkpoint_fields(self):
        """Diffusion model (Checkpoint) versions expose model.name/type/nsfw."""
        raw = {
            "modelId": 999,
            "name": "v1.0",
            "baseModel": "Flux.1 D",
            "trainedWords": [],
            "model": {
                "name": "My Flux Model",
                "type": "Checkpoint",
                "nsfw": False,
                "description": "A checkpoint",
            },
            "images": [],
            "files": [],
        }
        result = _normalize_civitai_response(raw, "hash999")
        assert result["modelType"] == "Checkpoint"
        assert result["modelName"] == "My Flux Model"
        assert result["nsfw"] is False
        assert result["baseModel"] == "Flux.1 D"
        assert result["triggerWords"] == []

    def test_model_fields_default_when_model_missing(self):
        raw = {"name": "No Model", "trainedWords": [], "model": None, "images": [], "files": []}
        result = _normalize_civitai_response(raw, "hash123")
        assert result["modelType"] == ""
        assert result["modelName"] == ""
        assert result["nsfw"] is False


class TestFetchCivitaiInfo:
    def test_missing_lora_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={})
        response = _run_async(fetch_civitai_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Missing lora_name" in body["error"]

    def test_invalid_lora_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "nonexistent.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["valid_lora.safetensors"]):
            response = _run_async(fetch_civitai_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Invalid lora_name" in body["error"]

    def test_fetch_civitai_info_hash_failure(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", side_effect=RuntimeError("hash failed")):
                    response = _run_async(fetch_civitai_info(mock_request))
        assert response.status == 500
        body = json.loads(response.text)
        assert "Hash failed" in body["error"]


class TestFetchCivitaiDiffusionInfo:
    def test_missing_unet_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={})
        response = _run_async(fetch_civitai_diffusion_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Missing unet_name" in body["error"]

    def test_invalid_unet_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"unet_name": "nonexistent.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["valid.safetensors"]) as mock_list:
            response = _run_async(fetch_civitai_diffusion_info(mock_request))
        mock_list.assert_called_once_with("diffusion_models")
        assert response.status == 400
        body = json.loads(response.text)
        assert "Invalid unet_name" in body["error"]

    def test_resolves_path_in_diffusion_models_category(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"unet_name": "model.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["model.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/model.safetensors") as mock_path:
                with patch("ComfyUI_KaiUtilities.compute_file_hash", side_effect=RuntimeError("hash failed")):
                    response = _run_async(fetch_civitai_diffusion_info(mock_request))
        mock_path.assert_called_once_with("diffusion_models", "model.safetensors")
        assert response.status == 500
        body = json.loads(response.text)
        assert "Hash failed" in body["error"]


class TestFetchCivitaiTextEncoderInfo:
    def test_missing_clip_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={})
        response = _run_async(fetch_civitai_text_encoder_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Missing clip_name" in body["error"]

    def test_invalid_clip_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"clip_name": "nonexistent.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["valid.safetensors"]) as mock_list:
            response = _run_async(fetch_civitai_text_encoder_info(mock_request))

        mock_list.assert_called_once_with("text_encoders")
        assert response.status == 400
        body = json.loads(response.text)
        assert "Invalid clip_name" in body["error"]

    def test_resolves_path_in_text_encoders_category(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"clip_name": "clip_l.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["clip_l.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/clip_l.safetensors") as mock_path:
                with patch("ComfyUI_KaiUtilities.compute_file_hash", side_effect=RuntimeError("hash failed")):
                    response = _run_async(fetch_civitai_text_encoder_info(mock_request))

        mock_path.assert_called_once_with("text_encoders", "clip_l.safetensors")
        assert response.status == 500
        body = json.loads(response.text)
        assert "Hash failed" in body["error"]


class TestClearCivitaiInfo:
    def test_missing_lora_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={})
        response = _run_async(clear_civitai_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Missing lora_name" in body["error"]

    def test_invalid_lora_name(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "nonexistent.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["valid_lora.safetensors"]):
            response = _run_async(clear_civitai_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Invalid lora_name" in body["error"]

    def test_invalid_source(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors", "source": "scam"})
        response = _run_async(clear_civitai_info(mock_request))
        assert response.status == 400
        body = json.loads(response.text)
        assert "Invalid source" in body["error"]

    def test_hash_failure(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", side_effect=RuntimeError("hash failed")):
                    response = _run_async(clear_civitai_info(mock_request))
        assert response.status == 500
        body = json.loads(response.text)
        assert "Hash failed" in body["error"]

    def _run_success(self, read_cache_return):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"lora_name": "test.safetensors"})
        mock_cache = MagicMock()
        mock_cache.cache_dir = "/nonexistent-cache-dir"
        mock_cache.read_cache = MagicMock(return_value=read_cache_return)
        with patch("folder_paths.get_filename_list", return_value=["test.safetensors"]):
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/test.safetensors"):
                with patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value="h" * 64)):
                    with patch("ComfyUI_KaiUtilities.cache_manager", mock_cache):
                        response = _run_async(clear_civitai_info(mock_request))
        return response, mock_cache

    def test_clear_existing_entry(self):
        response, mock_cache = self._run_success({"hash": "h" * 64, "name": "Test"})
        assert response.status == 200
        body = json.loads(response.text)
        assert body["success"] is True
        assert body["cleared"] is True
        assert body["hash"] == "h" * 64
        mock_cache.clear_cache.assert_called_once_with("h" * 64)

    def test_clear_missing_entry_still_succeeds(self):
        response, mock_cache = self._run_success(None)
        assert response.status == 200
        body = json.loads(response.text)
        assert body["success"] is True
        assert body["cleared"] is False
        mock_cache.clear_cache.assert_called_once_with("h" * 64)


class TestClearCivitaiDiffusionInfo:
    def test_resolves_path_in_diffusion_models_category(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"unet_name": "model.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["model.safetensors"]) as mock_list:
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/model.safetensors") as mock_path:
                with patch("ComfyUI_KaiUtilities.compute_file_hash", side_effect=RuntimeError("hash failed")):
                    response = _run_async(clear_civitai_diffusion_info(mock_request))
        mock_list.assert_called_once_with("diffusion_models")
        mock_path.assert_called_once_with("diffusion_models", "model.safetensors")
        assert response.status == 500


class TestClearCivitaiTextEncoderInfo:
    def test_resolves_path_in_text_encoders_category(self):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value={"clip_name": "clip_l.safetensors"})
        with patch("folder_paths.get_filename_list", return_value=["clip_l.safetensors"]) as mock_list:
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/clip_l.safetensors") as mock_path:
                with patch("ComfyUI_KaiUtilities.compute_file_hash", side_effect=RuntimeError("hash failed")):
                    response = _run_async(clear_civitai_text_encoder_info(mock_request))
        mock_list.assert_called_once_with("text_encoders")
        mock_path.assert_called_once_with("text_encoders", "clip_l.safetensors")
        assert response.status == 500


class TestClearOrphansHandler:
    def _request(self, body):
        mock_request = MagicMock()
        mock_request.json = AsyncMock(return_value=body)
        return mock_request

    def _patch_env(self, lists, hash_value="h" * 64, pruned=0):
        """Patch folder_paths + hashing + pruning + both cache managers.
        Returns an ExitStack (enter with `with`) plus the two cache mocks."""
        import contextlib
        stack = contextlib.ExitStack()
        civ_mgr = MagicMock()
        civ_mgr.clear_orphans = MagicMock(return_value=1)
        hf_mgr = MagicMock()
        hf_mgr.clear_orphans = MagicMock(return_value=2)
        stack.enter_context(patch("folder_paths.get_filename_list", side_effect=lambda c: lists.get(c, [])))
        stack.enter_context(patch("folder_paths.get_full_path_or_raise", side_effect=lambda c, n: f"/fake/{c}/{n}"))
        stack.enter_context(patch("ComfyUI_KaiUtilities.compute_file_hash", new=AsyncMock(return_value=hash_value)))
        stack.enter_context(patch("ComfyUI_KaiUtilities.prune_disk_hashes", return_value=pruned))
        stack.enter_context(patch("ComfyUI_KaiUtilities.cache_manager", civ_mgr))
        stack.enter_context(patch("ComfyUI_KaiUtilities.get_cache_manager", return_value=hf_mgr))
        return stack, civ_mgr, hf_mgr

    def test_invalid_source(self):
        response = _run_async(clear_orphans(self._request({"source": "nope"})))
        assert response.status == 400
        assert "Invalid source" in json.loads(response.text)["error"]

    def test_cleans_all_sources_by_default(self):
        lists = {"loras": ["a.safetensors", "b.safetensors"], "diffusion_models": ["u.safetensors"], "text_encoders": []}
        stack, civ_mgr, hf_mgr = self._patch_env(lists, pruned=3)
        with stack:
            response = _run_async(clear_orphans(self._request({})))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["success"] is True
        assert body["scanned_files"] == 3
        assert body["valid_hashes"] == 1  # all mocked to the same hash
        assert body["removed"] == {"civitai": 1, "huggingface": 2}
        assert body["hashes_pruned"] == 3
        civ_mgr.clear_orphans.assert_called_once_with({"h" * 64})
        hf_mgr.clear_orphans.assert_called_once_with({"h" * 64})

    def test_source_limits_cleanup_to_one_cache(self):
        lists = {"loras": ["a.safetensors"], "diffusion_models": [], "text_encoders": []}
        stack, civ_mgr, hf_mgr = self._patch_env(lists)
        with stack:
            response = _run_async(clear_orphans(self._request({"source": "huggingface"})))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["removed"] == {"huggingface": 2}
        civ_mgr.clear_orphans.assert_not_called()
        hf_mgr.clear_orphans.assert_called_once()

    def test_hash_failures_are_skipped(self):
        lists = {"loras": ["ok.safetensors", "bad.safetensors"], "diffusion_models": [], "text_encoders": []}
        stack, civ_mgr, hf_mgr = self._patch_env(lists)
        hashes = {"/fake/loras/ok.safetensors": "h" * 64}

        async def fake_hash(path):
            if path not in hashes:
                raise OSError("gone")
            return hashes[path]

        with stack:
            with patch("ComfyUI_KaiUtilities.compute_file_hash", new=fake_hash):
                response = _run_async(clear_orphans(self._request({})))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["valid_hashes"] == 1
        civ_mgr.clear_orphans.assert_called_once_with({"h" * 64})


class TestGetCache:
    def test_get_cache_missing(self):
        mock_request = MagicMock()
        mock_request.match_info = {"hash": "a" * 64}
        with patch("ComfyUI_KaiUtilities.cache_manager") as mock_cache:
            mock_cache.read_cache = MagicMock(return_value=None)
            response = _run_async(get_cache(mock_request))
        assert response.status == 404
        body = json.loads(response.text)
        assert body["exists"] is False

    def test_get_cache_exists(self):
        mock_request = MagicMock()
        mock_request.match_info = {"hash": "a" * 64}
        cache_data = {"hash": "a" * 64, "name": "Test"}
        with patch("ComfyUI_KaiUtilities.cache_manager") as mock_cache:
            mock_cache.read_cache = MagicMock(return_value=cache_data)
            response = _run_async(get_cache(mock_request))
        assert response.status == 200
        body = json.loads(response.text)
        assert body["exists"] is True
        assert body["data"] == cache_data
