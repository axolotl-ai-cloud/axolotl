"""The sonic-moe hub entry is pinned to the `ep-support` branch."""

import os
import subprocess
import sys
import textwrap
from unittest.mock import Mock

import pytest

pytest.importorskip("kernels")


@pytest.fixture(name="mapping")
def fixture_mapping(monkeypatch):
    from transformers.integrations import hub_kernels

    mapping = {
        name: dict(entry) for name, entry in hub_kernels._HUB_KERNEL_MAPPING.items()
    }
    monkeypatch.setattr(hub_kernels, "_HUB_KERNEL_MAPPING", mapping)
    return mapping


EP_SUPPORT = {"repo_id": "kernels-community/sonic-moe", "revision": "ep-support"}


@pytest.mark.parametrize(
    "entry",
    [
        {"repo_id": "kernels-community/sonic-moe", "revision": 4},
        {"repo_id": "kernels-community/sonic-moe", "version": 4},
    ],
)
def test_entry_is_pinned_to_ep_support(mapping, entry):
    from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version

    mapping["sonic-moe"] = dict(entry)
    assert _fix_sonicmoe_hub_version()
    assert mapping["sonic-moe"] == EP_SUPPORT
    assert not _fix_sonicmoe_hub_version()


def test_pinned_transformers_entry_resolves(mapping):
    """The pinned transformers' own entry ends up as a version `get_kernel` accepts."""
    from kernels._internals._versions import revision_or_version

    from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version

    _fix_sonicmoe_hub_version()
    entry = mapping["sonic-moe"]
    revision_or_version(revision=entry.get("revision"), version=entry.get("version"))
    assert isinstance(entry.get("revision", ""), str)


def test_plugin_fixes_the_entry_before_loading(mapping, monkeypatch):
    from axolotl.integrations.kernels import plugin as kernels_plugin
    from axolotl.utils.dict import DictDefault

    mapping["sonic-moe"] = {"repo_id": "kernels-community/sonic-moe", "revision": 4}

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    monkeypatch.setattr(kernels_plugin, "_check_sonicmoe_gpu_compat", stop)
    with pytest.raises(Stop):
        kernels_plugin.KernelsPlugin().pre_model_load(DictDefault(use_sonicmoe=True))
    assert mapping["sonic-moe"] == EP_SUPPORT


# Without the kernels plugin, `experts_implementation: sonicmoe` reaches transformers'
# sonicmoe forward, which loads the kernel itself. A fresh interpreter keeps
# transformers' mapping as shipped; only the hub is mocked.
_NO_PLUGIN_LOAD = textwrap.dedent(
    """
    import sys
    import types
    from unittest import mock

    from kernels._internals import load
    from transformers.integrations import sonicmoe

    from axolotl.loaders.patch_manager import PatchManager

    assert "axolotl.integrations.kernels.plugin" not in sys.modules
    if sys.argv[1] == "patched":
        PatchManager.apply_pre_model_load_patches(mock.Mock(spec=PatchManager))

    seen = []

    def resolve(*, kernel, **_):
        seen.append(kernel.version)
        enums = types.SimpleNamespace(ActivationType=object)
        return types.SimpleNamespace(enums=enums, moe_general_routing_inputs=object)

    with (
        mock.patch.object(sonicmoe, "is_sonicmoe_loadable", return_value=True),
        mock.patch.object(load, "_get_hf_api"),
        mock.patch.object(load, "get_kernel_with_resolver", side_effect=resolve),
    ):
        try:
            sonicmoe.load_sonicmoe_kernel()
        except TypeError as err:
            print("TypeError", err)
    print(seen)
    """
)


def _no_plugin_load(variant):
    env = {k: v for k, v in os.environ.items() if k != "USE_HUB_KERNELS"}
    return subprocess.run(
        [sys.executable, "-c", _NO_PLUGIN_LOAD, variant],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    ).stdout


def test_model_load_patches_fix_the_entry_without_the_plugin():
    out = _no_plugin_load("patched")
    assert "TypeError" not in out
    assert (
        out.strip().splitlines()[-1]
        == '[KernelVersion.Revision(revision="ep-support")]'
    )


def test_shipped_entry_loads_kernel_version_4_without_the_model_load_patches():
    """Control: the same load on transformers' own entry gets kernel version 4."""
    out = _no_plugin_load("bare")
    assert out.strip().splitlines()[-1] == "[KernelVersion.Version(version=4)]"


def test_model_load_patches_call_the_fix(monkeypatch):
    from axolotl.integrations.kernels import plugin as kernels_plugin
    from axolotl.loaders.patch_manager import PatchManager

    fix = Mock(return_value=False)
    monkeypatch.setattr(kernels_plugin, "_fix_sonicmoe_hub_version", fix)
    PatchManager.apply_pre_model_load_patches(Mock(spec=PatchManager))
    fix.assert_called_once_with()


def test_only_a_replaced_sonicmoe_pin_is_loaded_as_trusted(mapping, monkeypatch):
    from transformers.integrations import hub_kernels

    from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version
    from axolotl.utils.hub_kernels import set_config_pins

    calls = []

    def fake_get_kernel(
        kernel_name, revision=None, version=None, allow_all_kernels=False
    ):
        calls.append((kernel_name, allow_all_kernels))

    monkeypatch.setattr(hub_kernels, "get_kernel", fake_get_kernel)
    try:
        _fix_sonicmoe_hub_version()
        hub_kernels.get_kernel("kernels-community/sonic-moe", revision="ep-support")
        set_config_pins({"sonic-moe": "my-org/sonic-moe@mine"})
        _fix_sonicmoe_hub_version()
        assert mapping["sonic-moe"] == {
            "repo_id": "my-org/sonic-moe",
            "revision": "mine",
        }
        hub_kernels.get_kernel("my-org/sonic-moe", revision="mine")
        hub_kernels.get_kernel("other-org/kernel", version=1)
    finally:
        set_config_pins(None)
    assert calls == [
        ("kernels-community/sonic-moe", False),
        ("my-org/sonic-moe", True),
        ("other-org/kernel", False),
    ]
