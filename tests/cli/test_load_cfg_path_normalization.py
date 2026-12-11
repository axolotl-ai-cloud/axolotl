"""Tests that load_cfg normalizes PathLike config inputs to str."""

from unittest.mock import patch

from axolotl.cli.config import load_cfg


def test_load_cfg_normalizes_pathlike_config_path(tmp_path):
    cfg_path = tmp_path / "config.yml"
    cfg_path.write_text("base_model: dummy/model\n", encoding="utf-8")

    with (
        patch("axolotl.cli.config.preload_forkserver_modules"),
        patch("axolotl.cli.config.TELEMETRY_MANAGER.send_event"),
        patch("axolotl.cli.config.validate_config", side_effect=lambda cfg, **_: cfg),
        patch("axolotl.cli.config.prepare_plugins"),
        patch("axolotl.cli.config.normalize_config"),
        patch("axolotl.cli.config.normalize_cfg_datasets"),
        patch("axolotl.cli.config.prepare_debug_log"),
    ):
        cfg = load_cfg(cfg_path)

    assert isinstance(cfg.axolotl_config_path, str)
    assert cfg.axolotl_config_path == str(cfg_path)
