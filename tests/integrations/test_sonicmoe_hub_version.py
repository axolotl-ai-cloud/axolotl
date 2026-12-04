"""The sonic-moe hub entry resolves to a kernel version `get_kernel` accepts."""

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


def test_int_revision_becomes_a_version(mapping):
    from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version

    mapping["sonic-moe"] = {"repo_id": "kernels-community/sonic-moe", "revision": 4}
    assert _fix_sonicmoe_hub_version()
    assert mapping["sonic-moe"] == {
        "repo_id": "kernels-community/sonic-moe",
        "version": 4,
    }
    assert not _fix_sonicmoe_hub_version()


@pytest.mark.parametrize(
    "entry",
    [
        {"repo_id": "kernels-community/sonic-moe", "version": 4},
        {"repo_id": "kernels-community/sonic-moe", "revision": "ep-support"},
    ],
)
def test_valid_entries_are_left_alone(mapping, entry):
    from axolotl.integrations.kernels.plugin import _fix_sonicmoe_hub_version

    mapping["sonic-moe"] = dict(entry)
    assert not _fix_sonicmoe_hub_version()
    assert mapping["sonic-moe"] == entry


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
    assert mapping["sonic-moe"]["version"] == 4
