import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config


class TestHuggingFaceConfig:
    def test_defaults(self):
        with patch.object(config, "load_config", return_value=config.DEFAULT_CONFIG):
            assert config.get_hf_token() is None or isinstance(config.get_hf_token(), str)
            assert config.get_hf_timeout() == config.get_timeout()

    def test_token_from_config(self):
        cfg = {"huggingface": {"token": "hf_abc", "proxy": None, "timeout_seconds": None}}
        with patch.object(config, "load_config", return_value=cfg):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("HF_TOKEN", None)
                assert config.get_hf_token() == "hf_abc"

    def test_token_from_env_fallback(self):
        cfg = {"huggingface": {"token": None, "proxy": None, "timeout_seconds": None}}
        with patch.object(config, "load_config", return_value=cfg):
            with patch.dict(os.environ, {"HF_TOKEN": "hf_env"}):
                assert config.get_hf_token() == "hf_env"

    def test_config_token_beats_env(self):
        cfg = {"huggingface": {"token": "hf_cfg", "proxy": None, "timeout_seconds": None}}
        with patch.object(config, "load_config", return_value=cfg):
            with patch.dict(os.environ, {"HF_TOKEN": "hf_env"}):
                assert config.get_hf_token() == "hf_cfg"

    def test_hf_proxy_falls_back_to_civitai_section(self):
        cfg = {
            "civitai": {"proxy": "http://127.0.0.1:7890", "timeout_seconds": 30},
            "huggingface": {"token": None, "proxy": None, "timeout_seconds": None},
        }
        with patch.object(config, "load_config", return_value=cfg):
            with patch.dict(os.environ, {}, clear=True):
                assert config.get_hf_proxy_url() == "http://127.0.0.1:7890"
                assert config.get_hf_timeout() == 30

    def test_hf_section_overrides_civitai(self):
        cfg = {
            "civitai": {"proxy": "http://civitai-proxy:1", "timeout_seconds": 30},
            "huggingface": {"token": None, "proxy": "http://hf-proxy:2", "timeout_seconds": 60},
        }
        with patch.object(config, "load_config", return_value=cfg):
            with patch.dict(os.environ, {}, clear=True):
                assert config.get_hf_proxy_url() == "http://hf-proxy:2"
                assert config.get_hf_timeout() == 60

    def test_load_config_merges_both_sections(self, tmp_path):
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text('{"huggingface": {"token": "hf_x"}, "civitai": {"timeout_seconds": 12}}')
        with patch.object(config, "CONFIG_PATH", str(cfg_file)):
            loaded = config.load_config()
        assert loaded["huggingface"]["token"] == "hf_x"
        assert loaded["civitai"]["timeout_seconds"] == 12
        # defaults preserved for unset keys
        assert loaded["huggingface"]["proxy"] is None
        # DEFAULT_CONFIG must not be polluted by the merge
        assert config.DEFAULT_CONFIG["huggingface"]["token"] is None
