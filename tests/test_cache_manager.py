import json
import os
import sys
import tempfile
import time
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cache_manager import CacheManager


class TestCacheManager:
    @pytest.fixture
    def tmp_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    @pytest.fixture
    def manager(self, tmp_cache_dir):
        return CacheManager(tmp_cache_dir)

    def test_read_cache_missing_returns_none(self, manager):
        result = manager.read_cache("nonexistent")
        assert result is None

    def test_write_and_read_cache_roundtrip(self, manager):
        data = {"hash": "abc123", "name": "Test Model", "triggerWords": ["style"]}
        manager.write_cache("abc123", data)
        result = manager.read_cache("abc123")
        assert result == data

    def test_read_corrupted_cache_auto_deletes(self, manager):
        cache_path = os.path.join(manager.cache_dir, "bad.json")
        os.makedirs(manager.cache_dir, exist_ok=True)
        with open(cache_path, "w") as f:
            f.write("not json{")
        result = manager.read_cache("bad")
        assert result is None
        assert not os.path.exists(cache_path)

    def test_is_stale_never_expires(self, manager):
        """Cache entries are never stale by age; only a manual Refresh refetches."""
        old_time = time.time() - (365 * 24 * 3600)  # 1 year ago
        data = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(old_time))}
        assert manager.is_stale(data) is False

    def test_is_stale_no_fetched_at(self, manager):
        data = {"name": "No timestamp"}
        assert manager.is_stale(data) is False

    def test_clear_cache_deletes_files(self, manager):
        data = {"hash": "xyz"}
        manager.write_cache("xyz", data)
        manager.clear_cache("xyz")
        assert manager.read_cache("xyz") is None

    def test_get_image_path(self, manager):
        path = manager.get_image_path("abc123", 0)
        assert path.endswith("abc123/preview_0.jpg")
        assert os.path.dirname(path).endswith("abc123")

    def test_clear_cache_deletes_images(self, manager):
        data = {"hash": "xyz"}
        manager.write_cache("xyz", data)
        # Create a fake image file in the image dir
        img_dir = os.path.join(manager.cache_dir, "xyz")
        os.makedirs(img_dir, exist_ok=True)
        img_path = os.path.join(img_dir, "preview_0.jpg")
        with open(img_path, "w") as f:
            f.write("fake image")

        manager.clear_cache("xyz")
        assert manager.read_cache("xyz") is None
        assert not os.path.exists(img_path)
        assert not os.path.exists(img_dir)

    def test_get_cache_for_file_sync_uses_hash(self, manager):
        mock_hash_fn = MagicMock(return_value="mockhash")
        with patch("cache_manager._import_compute_file_hash_sync", return_value=mock_hash_fn):
            with patch.object(manager, "read_cache", return_value={"name": "Cached", "hash": "existing"}):
                result = manager.get_cache_for_file_sync("/fake/path/lora.safetensors")
                assert result == {"name": "Cached", "hash": "existing"}

    def test_get_cache_for_file_sync_injects_hash(self, manager):
        mock_hash_fn = MagicMock(return_value="injected")
        with patch("cache_manager._import_compute_file_hash_sync", return_value=mock_hash_fn):
            with patch.object(manager, "read_cache", return_value={"name": "Cached"}):
                result = manager.get_cache_for_file_sync("/fake/path/lora.safetensors")
                assert result["hash"] == "injected"

    def test_get_cache_for_file_sync_file_not_found(self, manager):
        mock_hash_fn = MagicMock(side_effect=FileNotFoundError())
        with patch("cache_manager._import_compute_file_hash_sync", return_value=mock_hash_fn):
            result = manager.get_cache_for_file_sync("/missing/file.safetensors")
            assert result is None


class TestPerSourceManagers:
    def test_get_cache_manager_returns_per_source_dirs(self):
        from cache_manager import SOURCES, get_cache_manager
        civitai = get_cache_manager("civitai")
        hf = get_cache_manager("huggingface")
        assert civitai is not hf
        assert civitai.cache_dir.endswith(os.path.join("cache", "civitai"))
        assert hf.cache_dir.endswith(os.path.join("cache", "huggingface"))
        assert set(SOURCES) == {"civitai", "huggingface"}

    def test_get_cache_manager_is_singleton_per_source(self):
        from cache_manager import get_cache_manager
        assert get_cache_manager("huggingface") is get_cache_manager("huggingface")

    def test_get_cache_manager_rejects_unknown_source(self):
        from cache_manager import get_cache_manager
        with pytest.raises(ValueError):
            get_cache_manager("scam-site")

    def test_default_singleton_is_civitai(self):
        import cache_manager as cm_mod
        assert cm_mod.cache_manager is cm_mod.get_cache_manager("civitai")

    def test_any_source_fallback_order(self):
        import cache_manager as cm_mod
        hf_data = {"hash": "h", "source": "huggingface"}
        civitai_mgr = MagicMock()
        civitai_mgr.get_cache_for_file_sync = MagicMock(return_value=None)
        hf_mgr = MagicMock()
        hf_mgr.get_cache_for_file_sync = MagicMock(return_value=hf_data)

        def fake_get(source="civitai"):
            return {"civitai": civitai_mgr, "huggingface": hf_mgr}[source]

        with patch.object(cm_mod, "get_cache_manager", side_effect=fake_get):
            assert cm_mod.get_cache_for_file_any_source("/fake/x.safetensors") == hf_data

    def test_any_source_prefers_civitai(self):
        import cache_manager as cm_mod
        civitai_data = {"hash": "h", "source": "civitai"}
        civitai_mgr = MagicMock()
        civitai_mgr.get_cache_for_file_sync = MagicMock(return_value=civitai_data)
        hf_mgr = MagicMock()
        hf_mgr.get_cache_for_file_sync = MagicMock(return_value={"source": "huggingface"})

        def fake_get(source="civitai"):
            return {"civitai": civitai_mgr, "huggingface": hf_mgr}[source]

        with patch.object(cm_mod, "get_cache_manager", side_effect=fake_get):
            assert cm_mod.get_cache_for_file_any_source("/fake/x.safetensors") == civitai_data

    def test_any_source_swallows_errors_and_returns_none(self):
        import cache_manager as cm_mod
        bad_mgr = MagicMock()
        bad_mgr.get_cache_for_file_sync = MagicMock(side_effect=RuntimeError("boom"))
        with patch.object(cm_mod, "get_cache_manager", return_value=bad_mgr):
            assert cm_mod.get_cache_for_file_any_source("/fake/x.safetensors") is None


class TestClearOrphans:
    @pytest.fixture
    def manager(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield CacheManager(tmpdir)

    def _make_image_dir(self, manager, hash_val):
        img_dir = os.path.join(manager.cache_dir, hash_val)
        os.makedirs(img_dir, exist_ok=True)
        with open(os.path.join(img_dir, "preview_0.jpg"), "w") as f:
            f.write("fake image")
        return img_dir

    def test_removes_only_entries_not_in_valid_hashes(self, manager):
        valid = "a" * 64
        orphan_json = "b" * 64
        orphan_dir = "c" * 64
        manager.write_cache(valid, {"hash": valid})
        valid_img_dir = self._make_image_dir(manager, valid)
        manager.write_cache(orphan_json, {"hash": orphan_json})
        orphan_img_dir = self._make_image_dir(manager, orphan_dir)

        removed = manager.clear_orphans({valid})

        assert removed == 2  # orphan json + orphan image dir, counted per hash
        assert manager.read_cache(valid) is not None
        assert os.path.isdir(valid_img_dir)
        assert manager.read_cache(orphan_json) is None
        assert not os.path.exists(orphan_img_dir)

    def test_empty_valid_set_removes_everything(self, manager):
        manager.write_cache("a" * 64, {"hash": "a" * 64})
        self._make_image_dir(manager, "b" * 64)
        assert manager.clear_orphans(set()) == 2
        assert os.listdir(manager.cache_dir) == []

    def test_missing_cache_dir_returns_zero(self, manager):
        import cache_manager as cm_mod
        with patch.object(cm_mod.os, "listdir", side_effect=OSError("no dir")):
            assert manager.clear_orphans({"a" * 64}) == 0
