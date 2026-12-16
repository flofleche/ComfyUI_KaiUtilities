import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ComfyUI_KaiUtilities import (
    _normalize_civitai_response,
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
