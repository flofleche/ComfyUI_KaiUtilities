"""Test bootstrap: make the suite runnable without a full ComfyUI checkout.

If ComfyUI's own modules (folder_paths, nodes, server) are importable (e.g. when
this repo lives inside ComfyUI/custom_nodes and ComfyUI is on sys.path), the real
ones are used. Otherwise minimal stubs are installed so the package can be
imported and tested in isolation.
"""

import importlib
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Make the package importable as ComfyUI_KaiUtilities (custom_nodes on sys.path),
# then alias its submodules under their bare names: some test files import them
# top-level (e.g. `from civitai_client import ...`), which would otherwise break
# the relative imports inside those modules.
_pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _pkg_parent not in sys.path:
    sys.path.insert(0, _pkg_parent)
importlib.import_module("ComfyUI_KaiUtilities")
for _sub in ("civitai_client", "huggingface_client", "cache_manager", "config"):
    sys.modules.setdefault(_sub, importlib.import_module(f"ComfyUI_KaiUtilities.{_sub}"))


def _stub_if_missing(name: str, attrs: dict) -> None:
    try:
        __import__(name)
    except Exception:
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod


class _LoraLoader:
    def load_lora(self, *args):
        return ("model_out", "clip_out")


class _UNETLoader:
    def load_unet(self, unet_name, weight_dtype="default"):
        return ("model_out",)


class _CLIPLoader:
    def load_clip(self, clip_name, type="stable_diffusion", device="default"):
        return ("clip_out",)


def _raise_not_found(name):
    raise FileNotFoundError(name)


_stub_if_missing("server", {"PromptServer": None})
_stub_if_missing("nodes", {"LoraLoader": _LoraLoader, "UNETLoader": _UNETLoader, "CLIPLoader": _CLIPLoader})
_stub_if_missing("folder_paths", {
    "get_filename_list": lambda category: [],
    "get_full_path_or_raise": lambda category, name: _raise_not_found(name),
    "get_folder_paths": lambda category: [],
    "get_output_directory": lambda: os.path.join(os.sep, "tmp"),
    "get_save_image_path": lambda *a, **k: (os.path.join(os.sep, "tmp"), "prefix", 0, "", ""),
})
