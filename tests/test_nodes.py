import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ComfyUI_KaiUtilities.nodes import (
    KaiCivitaiDiffusionModelLoader,
    KaiCivitaiLoRALoader,
    KaiCivitaiTextEncoderLoader,
)


class TestKaiCivitaiLoRALoader:
    def test_inherits_lora_loader(self):
        from nodes import LoraLoader
        assert issubclass(KaiCivitaiLoRALoader, LoraLoader)

    def test_input_types_has_required_fields(self):
        inputs = KaiCivitaiLoRALoader.INPUT_TYPES()
        required = inputs.get("required", {})
        assert "model" in required
        assert "clip" in required
        assert "lora_name" in required
        assert "strength_model" in required
        assert "strength_clip" in required

    def test_return_types(self):
        assert KaiCivitaiLoRALoader.RETURN_TYPES == ("MODEL", "CLIP", "STRING", "STRING")

    def test_return_names(self):
        assert KaiCivitaiLoRALoader.RETURN_NAMES == (
            "model", "clip", "trigger_words", "civitai_json"
        )

    def test_function_name(self):
        assert KaiCivitaiLoRALoader.FUNCTION == "load_lora_with_info"

    def test_load_lora_with_info_returns_empty_when_no_cache(self):
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=None)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                result = node.load_lora_with_info(
                    "model", "clip", "test_lora.safetensors", 1.0, 1.0
                )

        assert result == ("model_out", "clip_out", "", "")

    def test_load_lora_with_info_returns_trigger_words_and_json(self):
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        cache_data = {
            "hash": "abc123",
            "name": "Test LoRA",
            "triggerWords": ["style", "masterpiece"],
            "fetched_at": "2026-04-20T10:00:00Z",
        }

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                result = node.load_lora_with_info(
                    "model", "clip", "test_lora.safetensors", 1.0, 1.0
                )

        assert result[0] == "model_out"
        assert result[1] == "clip_out"
        assert result[2] == "style, masterpiece"
        assert json.loads(result[3]) == cache_data

    def test_load_lora_with_info_path_error_returns_empty(self):
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        with patch("folder_paths.get_full_path_or_raise", side_effect=FileNotFoundError("not found")):
            result = node.load_lora_with_info(
                "model", "clip", "missing.safetensors", 1.0, 1.0
            )

        assert result == ("model_out", "clip_out", "", "")

    def test_load_lora_with_info_trained_words_none(self):
        """trainedWords can be None from Civitai API."""
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        cache_data = {
            "hash": "abc123",
            "name": "Test LoRA",
            "triggerWords": None,
            "fetched_at": "2026-04-20T10:00:00Z",
        }

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                result = node.load_lora_with_info(
                    "model", "clip", "test_lora.safetensors", 1.0, 1.0
                )

        assert result[2] == ""

    def test_load_lora_with_info_empty_trigger_words(self):
        """triggerWords can be empty list from Civitai API."""
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        cache_data = {
            "hash": "abc123",
            "name": "Test LoRA",
            "triggerWords": [],
            "fetched_at": "2026-04-20T10:00:00Z",
        }

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                result = node.load_lora_with_info(
                    "model", "clip", "test_lora.safetensors", 1.0, 1.0
                )

        assert result[2] == ""

    def test_load_lora_with_info_nonlist_trigger_words(self):
        """triggerWords can be malformed (non-list)."""
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        cache_data = {
            "hash": "abc123",
            "name": "Test LoRA",
            "triggerWords": "not a list",
            "fetched_at": "2026-04-20T10:00:00Z",
        }

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                result = node.load_lora_with_info(
                    "model", "clip", "test_lora.safetensors", 1.0, 1.0
                )

        assert result[2] == ""

    def test_load_lora_with_info_cache_lookup_error(self):
        """Cache lookup failure should not crash the node."""
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(side_effect=RuntimeError("unexpected"))
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                result = node.load_lora_with_info(
                    "model", "clip", "test_lora.safetensors", 1.0, 1.0
                )

        assert result == ("model_out", "clip_out", "", "")


class TestKaiCivitaiDiffusionModelLoader:
    def test_inherits_unet_loader(self):
        from nodes import UNETLoader
        assert issubclass(KaiCivitaiDiffusionModelLoader, UNETLoader)

    def test_input_types_has_required_fields(self):
        inputs = KaiCivitaiDiffusionModelLoader.INPUT_TYPES()
        required = inputs.get("required", {})
        assert "unet_name" in required
        assert "weight_dtype" in required

    def test_return_types(self):
        assert KaiCivitaiDiffusionModelLoader.RETURN_TYPES == ("MODEL", "STRING", "STRING")

    def test_return_names(self):
        assert KaiCivitaiDiffusionModelLoader.RETURN_NAMES == (
            "model", "trigger_words", "civitai_json"
        )

    def test_function_name(self):
        assert KaiCivitaiDiffusionModelLoader.FUNCTION == "load_unet_with_info"

    def test_load_unet_with_info_returns_empty_when_no_cache(self):
        node = KaiCivitaiDiffusionModelLoader()
        node.load_unet = MagicMock(return_value=("model_out",))

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=None)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/unet.safetensors") as mock_path:
                result = node.load_unet_with_info("model.safetensors", "default")

        mock_path.assert_called_once_with("diffusion_models", "model.safetensors")
        assert result == ("model_out", "", "")

    def test_load_unet_with_info_returns_trigger_words_and_json(self):
        """Checkpoints usually have empty triggerWords; any present are passed through."""
        node = KaiCivitaiDiffusionModelLoader()
        node.load_unet = MagicMock(return_value=("model_out",))

        cache_data = {
            "hash": "abc123",
            "name": "v1.0",
            "triggerWords": ["cinematic"],
            "modelType": "Checkpoint",
        }

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/unet.safetensors"):
                result = node.load_unet_with_info("model.safetensors", "fp8_e4m3fn")

        assert result[0] == "model_out"
        assert result[1] == "cinematic"
        assert json.loads(result[2]) == cache_data

    def test_load_unet_with_info_empty_trigger_words(self):
        """Checkpoint with no trigger words → empty string, model still returned."""
        node = KaiCivitaiDiffusionModelLoader()
        node.load_unet = MagicMock(return_value=("model_out",))

        cache_data = {"hash": "abc123", "name": "v1.0", "triggerWords": []}

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/unet.safetensors"):
                result = node.load_unet_with_info("model.safetensors", "default")

        assert result == ("model_out", "", json.dumps(cache_data))

    def test_load_unet_with_info_path_error_returns_empty(self):
        node = KaiCivitaiDiffusionModelLoader()
        node.load_unet = MagicMock(return_value=("model_out",))

        with patch("folder_paths.get_full_path_or_raise", side_effect=FileNotFoundError("not found")):
            result = node.load_unet_with_info("missing.safetensors", "default")

        assert result == ("model_out", "", "")

    def test_load_unet_with_info_cache_lookup_error(self):
        """Cache lookup failure should not crash the node."""
        node = KaiCivitaiDiffusionModelLoader()
        node.load_unet = MagicMock(return_value=("model_out",))

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(side_effect=RuntimeError("unexpected"))
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/unet.safetensors"):
                result = node.load_unet_with_info("model.safetensors", "default")

        assert result == ("model_out", "", "")


class TestKaiCivitaiTextEncoderLoader:
    def test_inherits_clip_loader(self):
        from nodes import CLIPLoader
        assert issubclass(KaiCivitaiTextEncoderLoader, CLIPLoader)

    def test_input_types_has_required_fields(self):
        inputs = KaiCivitaiTextEncoderLoader.INPUT_TYPES()
        required = inputs.get("required", {})
        assert "clip_name" in required
        assert "type" in required

    def test_return_types(self):
        assert KaiCivitaiTextEncoderLoader.RETURN_TYPES == ("CLIP", "STRING", "STRING")

    def test_return_names(self):
        assert KaiCivitaiTextEncoderLoader.RETURN_NAMES == (
            "clip", "trigger_words", "civitai_json"
        )

    def test_function_name(self):
        assert KaiCivitaiTextEncoderLoader.FUNCTION == "load_clip_with_info"

    def test_load_clip_with_info_returns_empty_when_no_cache(self):
        node = KaiCivitaiTextEncoderLoader()
        node.load_clip = MagicMock(return_value=("clip_out",))

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=None)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/clip.safetensors") as mock_path:
                result = node.load_clip_with_info("clip_l.safetensors", "stable_diffusion", "default")

        mock_path.assert_called_once_with("text_encoders", "clip_l.safetensors")
        assert result == ("clip_out", "", "")

    def test_load_clip_with_info_returns_trigger_words_and_json(self):
        node = KaiCivitaiTextEncoderLoader()
        node.load_clip = MagicMock(return_value=("clip_out",))

        cache_data = {
            "hash": "abc123",
            "name": "t5xxl_fp8",
            "triggerWords": ["t5"],
            "modelType": "TextEncoder",
        }

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/clip.safetensors"):
                result = node.load_clip_with_info("t5xxl.safetensors", "sd3", "cpu")

        node.load_clip.assert_called_once_with("t5xxl.safetensors", type="sd3", device="cpu")
        assert result[0] == "clip_out"
        assert result[1] == "t5"
        assert json.loads(result[2]) == cache_data

    def test_load_clip_with_info_empty_trigger_words(self):
        """Text encoders usually have no trigger words → empty string, CLIP still returned."""
        node = KaiCivitaiTextEncoderLoader()
        node.load_clip = MagicMock(return_value=("clip_out",))

        cache_data = {"hash": "abc123", "name": "clip_l", "triggerWords": []}

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(return_value=cache_data)
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/clip.safetensors"):
                result = node.load_clip_with_info("clip_l.safetensors")

        assert result == ("clip_out", "", json.dumps(cache_data))

    def test_load_clip_with_info_path_error_returns_empty(self):
        node = KaiCivitaiTextEncoderLoader()
        node.load_clip = MagicMock(return_value=("clip_out",))

        with patch("folder_paths.get_full_path_or_raise", side_effect=FileNotFoundError("not found")):
            result = node.load_clip_with_info("missing.safetensors")

        assert result == ("clip_out", "", "")

    def test_load_clip_with_info_cache_lookup_error(self):
        """Cache lookup failure should not crash the node."""
        node = KaiCivitaiTextEncoderLoader()
        node.load_clip = MagicMock(return_value=("clip_out",))

        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_cache:
            mock_cache.get_cache_for_file_sync = MagicMock(side_effect=RuntimeError("unexpected"))
            with patch("folder_paths.get_full_path_or_raise", return_value="/fake/clip.safetensors"):
                result = node.load_clip_with_info("clip_l.safetensors")

        assert result == ("clip_out", "", "")


class TestNodeSourceFallback:
    def test_huggingface_cache_used_when_civitai_miss(self):
        """Node reads the HF cache entry when the civitai cache has none."""
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))
        hf_data = {"hash": "abc123", "source": "huggingface", "triggerWords": ["hfword"]}
        hf_manager = MagicMock()
        hf_manager.get_cache_for_file_sync = MagicMock(return_value=hf_data)
        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_civ:
            mock_civ.get_cache_for_file_sync = MagicMock(return_value=None)
            with patch("ComfyUI_KaiUtilities.nodes.get_cache_manager", return_value=hf_manager) as mock_get:
                with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                    result = node.load_lora_with_info("m", "c", "lora.safetensors", 1.0, 1.0)
        mock_get.assert_called_with("huggingface")
        assert result == ("model_out", "clip_out", "hfword", json.dumps(hf_data))

    def test_civitai_cache_wins_over_huggingface(self):
        """When both sources have an entry, the civitai one is returned."""
        node = KaiCivitaiLoRALoader()
        node.load_lora = MagicMock(return_value=("model_out", "clip_out"))
        civ_data = {"hash": "abc123", "source": "civitai", "triggerWords": ["civword"]}
        with patch("ComfyUI_KaiUtilities.nodes.cache_manager") as mock_civ:
            mock_civ.get_cache_for_file_sync = MagicMock(return_value=civ_data)
            with patch("ComfyUI_KaiUtilities.nodes.get_cache_manager") as mock_get:
                with patch("folder_paths.get_full_path_or_raise", return_value="/fake/lora.safetensors"):
                    result = node.load_lora_with_info("m", "c", "lora.safetensors", 1.0, 1.0)
        mock_get.assert_not_called()
        assert result[2] == "civword"
