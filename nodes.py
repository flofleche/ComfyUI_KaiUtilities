import json
import os

import folder_paths

# Import parent loaders from ComfyUI built-in nodes
from nodes import CLIPLoader, LoraLoader, UNETLoader

from .cache_manager import cache_manager, get_cache_manager


def _model_extras_for_file(file_path: str) -> tuple[str, str]:
    """Look up the metadata cache for a model file. Returns (trigger_words, cache_json).

    Reads the civitai cache first, then falls back to the huggingface cache
    (same file hash, one entry per source). Defensive: any failure returns
    empty extras so the node never crashes.
    """
    # Use sync cache lookup because ComfyUI node FUNCTIONs run synchronously
    # in worker threads (not in the async event loop). The sync hash function
    # is safe here because worker threads can block on file I/O.
    try:
        cache = cache_manager.get_cache_for_file_sync(file_path)
        if cache is None:
            cache = get_cache_manager("huggingface").get_cache_for_file_sync(file_path)
    except Exception:
        return "", ""
    if not cache:
        return "", ""
    words = cache.get("triggerWords")
    trigger_words = ", ".join(str(w) for w in words) if isinstance(words, list) else ""
    return trigger_words, json.dumps(cache)


class KaiCivitaiLoRALoader(LoraLoader):
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL", {}),
                "clip": ("CLIP", {}),
                "lora_name": (folder_paths.get_filename_list("loras"), {}),
                "strength_model": (
                    "FLOAT",
                    {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01},
                ),
                "strength_clip": (
                    "FLOAT",
                    {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "trigger_words", "civitai_json")
    FUNCTION = "load_lora_with_info"
    CATEGORY = "KaiUtilities/loaders"

    def load_lora_with_info(self, model, clip, lora_name, strength_model, strength_clip):
        # Load LoRA using parent logic
        model_out, clip_out = self.load_lora(
            model, clip, lora_name, strength_model, strength_clip
        )

        # Get cached info if available (node does NOT auto-fetch; user must click button)
        try:
            lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        except (FileNotFoundError, KeyError):
            # If path resolution fails, still return LoRA outputs with empty extras
            return (model_out, clip_out, "", "")

        trigger_words, civitai_json = _model_extras_for_file(lora_path)
        return (model_out, clip_out, trigger_words, civitai_json)


class KaiCivitaiDiffusionModelLoader(UNETLoader):
    """UNETLoader for diffusion models (models/unet, models/diffusion_models),
    plus Civitai metadata (trigger words / JSON) when the file was fetched."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"), {}),
                "weight_dtype": (
                    ["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],
                    {"advanced": True},
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING", "STRING")
    RETURN_NAMES = ("model", "trigger_words", "civitai_json")
    FUNCTION = "load_unet_with_info"
    CATEGORY = "KaiUtilities/loaders"

    def load_unet_with_info(self, unet_name, weight_dtype="default"):
        # Load the diffusion model using parent logic
        (model_out,) = self.load_unet(unet_name, weight_dtype)

        # Get cached info if available (node does NOT auto-fetch; user must click button)
        try:
            unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        except (FileNotFoundError, KeyError):
            # If path resolution fails, still return the model with empty extras
            return (model_out, "", "")

        trigger_words, civitai_json = _model_extras_for_file(unet_path)
        return (model_out, trigger_words, civitai_json)


class KaiCivitaiTextEncoderLoader(CLIPLoader):
    """CLIPLoader for text encoders (models/text_encoders, models/clip),
    plus Civitai metadata (trigger words / JSON) when the file was fetched."""

    @classmethod
    def INPUT_TYPES(s):
        # Reuse the built-in CLIPLoader inputs (clip_name, type, device) so the
        # clip-type list stays in sync with the running ComfyUI version.
        return CLIPLoader.INPUT_TYPES()

    RETURN_TYPES = ("CLIP", "STRING", "STRING")
    RETURN_NAMES = ("clip", "trigger_words", "civitai_json")
    FUNCTION = "load_clip_with_info"
    CATEGORY = "KaiUtilities/loaders"

    def load_clip_with_info(self, clip_name, type="stable_diffusion", device="default"):
        # Load the text encoder using parent logic
        (clip_out,) = self.load_clip(clip_name, type=type, device=device)

        # Get cached info if available (node does NOT auto-fetch; user must click button)
        try:
            clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        except (FileNotFoundError, KeyError):
            # If path resolution fails, still return the CLIP with empty extras
            return (clip_out, "", "")

        trigger_words, civitai_json = _model_extras_for_file(clip_path)
        return (clip_out, trigger_words, civitai_json)


class TextLineCount:
    """Count the number of lines in a multiline text input."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "text": ("STRING", {"multiline": True}),
            }
        }

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("count",)
    FUNCTION = "count_lines"
    CATEGORY = "KaiUtilities/text"

    def count_lines(self, text):
        if not text:
            return (0,)
        count = text.count("\n") + 1
        return (count,)


class SaveAudioSilent:
    """Save audio without being a terminal output node. For use inside for-loops."""

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "audio"}),
            },
            "optional": {
                "index": ("INT", {"default": 0, "min": 0, "max": 999999}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "save_audio"
    CATEGORY = "KaiUtilities/audio"

    def save_audio(self, audio, filename_prefix, index=0):
        if audio is None:
            print("[SaveAudioSilent] WARNING: audio input is None, skipping save")
            return (audio,)

        # Extract waveform and sample_rate — handle multiple dict key conventions
        # Use explicit None checks (not "or") because tensors are not bool-safe
        waveform = audio.get("waveform")
        if waveform is None:
            waveform = audio.get("samples")
        if waveform is None:
            waveform = audio.get("data")
        sample_rate = audio.get("sample_rate")
        if sample_rate is None:
            sample_rate = audio.get("sr")
        if sample_rate is None:
            sample_rate = audio.get("sampling_rate")
        if sample_rate is None:
            sample_rate = 44100

        if waveform is None:
            print(f"[SaveAudioSilent] WARNING: no waveform found in audio dict keys={list(audio.keys())}, skipping save")
            return (audio,)

        try:
            import torchaudio

            # Resolve output path with auto-incrementing counter
            full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
                filename_prefix, self.output_dir, 0, 0
            )
            os.makedirs(full_output_folder, exist_ok=True)
            full_path = os.path.join(full_output_folder, f"{filename}_{counter:05d}_.wav")

            # waveform: [batch, channels, samples] -> [channels, samples] for torchaudio
            wav = waveform.cpu()
            if wav.dim() == 3:
                wav = wav.squeeze(0)
            torchaudio.save(full_path, wav, int(sample_rate))

            print(f"[SaveAudioSilent] Saved: {full_path}")
        except Exception as e:
            print(f"[SaveAudioSilent] ERROR saving audio: {e}")
            raise

        return (audio,)
