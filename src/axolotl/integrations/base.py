# Copyright 2024 Axolotl AI. All rights reserved.
#
# This software may be used and distributed according to
# the terms of the Axolotl Community License Agreement (the "License");
# you may not use this file except in compliance with the License.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

"""Base class for all plugins.

A plugin is a reusable, modular, and self-contained piece of code that extends the functionality of Axolotl.
Plugins can be used to integrate third-party models, modify the training process, or add new features.

To create a new plugin, you need to inherit from the BasePlugin class and implement the required methods.
"""

from __future__ import annotations

import collections
import importlib
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Callable, OrderedDict, Union

from peft import PeftConfig, PeftMixedModel, PeftModel
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import PreTrainedModel, Trainer
from transformers.trainer_pt_utils import get_parameter_names

from axolotl.utils.dict import DictDefault
from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)

PLUGIN_ENTRY_POINT_GROUP = "axolotl.plugins"
_plugin_entry_points: tuple[str, ...] | None = None
_plugin_entry_points_source = None

# Entry-point registrations are authoritative for installed distributions. This
# fallback keeps the bundled integration available from a source checkout with
# missing or stale package metadata.
BUILTIN_PLUGINS = (
    "axolotl.integrations.context_parallel.ContextParallelPlugin",
    "axolotl.integrations.expert_parallel.ExpertParallelPlugin",
)


def normalize_plugin_name(target: str) -> str:
    """Normalize an entry-point target to the legacy dotted plugin name."""
    module_name, separator, class_name = target.partition(":")
    return f"{module_name}.{class_name}" if separator else target


def reset_plugin_entry_points_cache() -> None:
    """Clear cached plugin entry points, primarily for test isolation."""
    global _plugin_entry_points, _plugin_entry_points_source  # pylint: disable=global-statement
    _plugin_entry_points = None
    _plugin_entry_points_source = None


def get_builtin_plugins() -> tuple[str, ...]:
    """Return bundled and installed plugins without importing their modules."""
    global _plugin_entry_points, _plugin_entry_points_source  # pylint: disable=global-statement
    if _plugin_entry_points is None or _plugin_entry_points_source is not entry_points:
        _plugin_entry_points = tuple(
            normalize_plugin_name(point.value)
            for point in entry_points(group=PLUGIN_ENTRY_POINT_GROUP)
        )
        _plugin_entry_points_source = entry_points
    return tuple(
        dict.fromkeys(
            (
                *BUILTIN_PLUGINS,
                *_plugin_entry_points,
            )
        )
    )


if TYPE_CHECKING:
    from axolotl.common.datasets import TrainDatasetMeta


@dataclass(frozen=True)
class AdapterCapabilities:
    """Capabilities for an adapter contributed by a plugin."""

    name: str
    lora_like: bool = False
    relora: bool = False
    supports_merge: bool = True


class BasePlugin:
    """Base class for all plugins. Defines the interface for plugin methods.

    A plugin is a reusable, modular, and self-contained piece of code that extends
    the functionality of Axolotl. Plugins can be used to integrate third-party models,
    modify the training process, or add new features.

    To create a new plugin, you need to inherit from the BasePlugin class and
    implement the required methods.

    Note:
        Plugin methods include:
        - register(cfg): Registers the plugin with the given configuration.
        - get_distributed_env(cfg): Returns environment variables that must be set
            before the distributed process group is created.
        - load_datasets(cfg): Loads and preprocesses the dataset for training.
        - post_tokenizer_load(cfg, tokenizer): Performs actions after the tokenizer is
            loaded, optionally returning a replacement tokenizer.
        - pre_model_load(cfg): Performs actions before the model is loaded.
        - post_model_build(cfg, model): Performs actions after the model is loaded, but
            before LoRA adapters are applied.
        - pre_lora_load(cfg, model): Performs actions before LoRA weights are loaded.
        - post_lora_load(cfg, model): Performs actions after LoRA weights are loaded.
        - post_model_load(cfg, model): Performs actions after the model is loaded,
            inclusive of any adapters.
        - post_trainer_create(cfg, trainer): Performs actions after the trainer is
            created.
        - create_optimizer(cfg, trainer): Creates and returns an optimizer for training.
        - create_lr_scheduler(cfg, trainer, optimizer, num_training_steps): Creates and
            returns a learning rate scheduler.
        - add_callbacks_pre_trainer(cfg, model): Adds callbacks to the trainer before
            training.
        - add_callbacks_post_trainer(cfg, trainer): Adds callbacks to the trainer after
            training.
    """

    def __init__(self):
        """Initializes the BasePlugin."""

    def register(self, cfg: dict):
        """Registers the plugin with the given configuration as an unparsed dict.

        Args:
            cfg: The configuration for the plugin.
        """

    def on_config_validation_error(self, cfg: dict):
        """Undo any register()-time side effects after the config is rejected."""

    def get_distributed_env(self, cfg: DictDefault) -> dict[str, str]:
        """Returns environment variables that must be present before the process group
        and NCCL communicators are created (e.g. ``NCCL_MAX_CTAS``).

        Called from ``prepare_optim_env`` inside ``load_cfg``, so it runs for every CLI
        command (train, preprocess, inference, merge-lora, ...), after ``register`` and
        config validation and before ``pre_model_load`` and any ``torch.distributed``
        initialization. Values are stringified and applied with
        ``os.environ.setdefault``, so user-set variables win. This hook must be pure
        (no CUDA or ``torch.distributed`` calls): it also runs on a GPU-less Ray
        driver to build the workers' runtime environment.

        Args:
            cfg: The validated configuration.
        """
        return {}

    def get_input_args(self) -> str | None:
        """Returns a pydantic model for the plugin's input arguments."""

    def get_training_args_mixin(self) -> str | None:
        """
        Returns a dataclass model for the plugin's training arguments.
        """

    def get_adapter_capabilities(self) -> list[AdapterCapabilities]:
        """Returns adapter capabilities contributed by the plugin."""
        return []

    def get_lora_config_kwargs(self, cfg: DictDefault) -> dict:
        """Returns extra PEFT LoraConfig kwargs for plugin LoRA-like adapters."""
        return {}

    def load_adapter(
        self,
        model: PreTrainedModel,
        cfg: DictDefault,
        inference: bool = False,
        config_only: bool = False,
    ) -> (
        tuple[PreTrainedModel | PeftModel | PeftMixedModel | None, PeftConfig | None]
        | None
    ):
        """Optionally load a plugin adapter instead of the generic loader."""

    def load_datasets(
        self, cfg: DictDefault, preprocess: bool = False
    ) -> Union["TrainDatasetMeta", None]:
        """Loads and preprocesses the dataset for training.

        Args:
            cfg: The configuration for the plugin.
            preprocess: Whether this is the preprocess step of the datasets.

        Returns:
            dataset_meta: The metadata for the training dataset.
        """

    def post_tokenizer_load(self, cfg: DictDefault, tokenizer):
        """Performs actions after the tokenizer is loaded, optionally returning a
        replacement tokenizer.

        Args:
            cfg: The configuration for the plugin.
            tokenizer: The loaded tokenizer.

        Returns:
            A replacement tokenizer, or `None` to keep the existing one.
        """

    def pre_model_load(self, cfg: DictDefault):
        """Performs actions before the model is loaded.

        Args:
            cfg: The configuration for the plugin.
        """

    def post_model_build(self, cfg: DictDefault, model: PreTrainedModel):
        """Performs actions after the model is built/loaded, but before any adapters are applied.

        Args:
            cfg: The configuration for the plugin.
        """

    def pre_lora_load(self, cfg: DictDefault, model: PreTrainedModel):
        """Performs actions before LoRA weights are loaded.

        Args:
            cfg: The configuration for the plugin.
            model: The loaded model.
        """

    def post_lora_load(self, cfg: DictDefault, model: PreTrainedModel | PeftModel):
        """Performs actions after LoRA weights are loaded.

        Args:
            cfg: The configuration for the plugin.
            model: The loaded model.
        """

    def post_model_load(self, cfg: DictDefault, model: PreTrainedModel | PeftModel):
        """Performs actions after the model is loaded.

        Args:
            cfg: The configuration for the plugin.
            model: The loaded model.
        """

    def pre_train(
        self,
        cfg: DictDefault,
        trainer: Trainer,
        resume_from_checkpoint: str | None = None,
    ):
        """Performs actions right before training starts.

        Args:
            cfg: The configuration for the plugin.
            trainer: The trainer about to run.
            resume_from_checkpoint: Checkpoint being resumed from, if any.
        """

    def post_model_save(
        self,
        cfg: DictDefault,
        model: PreTrainedModel | PeftModel,
        output_dir: str,
    ):
        """Performs actions after the final model is saved.

        Only called on the single-process save path, where `model` is fully
        materialized rather than sharded across ranks.

        Args:
            cfg: The configuration for the plugin.
            model: The model that was just saved.
            output_dir: The directory the model was saved to.
        """

    def get_trainer_cls(self, cfg: DictDefault) -> type[Trainer] | None:
        """Returns a custom class for the trainer.

        Args:
            cfg: The global axolotl configuration.

        Returns:
            The first non-`None` trainer class returned by a plugin.
        """

    def post_trainer_create(self, cfg: DictDefault, trainer: Trainer):
        """Performs actions after the trainer is created.

        Args:
            cfg: The configuration for the plugin.
            trainer: The trainer object for training.
        """

    def get_training_args(self, cfg: DictDefault) -> dict | None:
        """
        Returns custom training arguments to set on TrainingArgs.

        Args:
            cfg: The global axolotl configuration.

        Returns:
            Training argument names mapped to values, or None.
        """

    def get_collator_cls_and_kwargs(
        self, cfg: DictDefault, is_eval: bool = False
    ) -> tuple[type, dict] | None:
        """
        Returns a custom class for the collator.

        Args:
            cfg: The global axolotl configuration.
            is_eval: Whether this is an eval split.

        Returns:
            A `(collator_cls, collator_kwargs)` tuple, or None.
        """

    def create_optimizer(self, cfg: DictDefault, trainer: Trainer) -> Optimizer | None:
        """Creates and returns an optimizer for training.

        Args:
            cfg: The configuration for the plugin.
            trainer: The trainer object for training.

        Returns:
            The created optimizer.
        """

    def create_lr_scheduler(
        self,
        cfg: DictDefault,
        trainer: Trainer,
        optimizer: Optimizer,
        num_training_steps: int,
    ) -> LRScheduler | None:
        """Creates and returns a learning rate scheduler.

        Args:
            cfg: The configuration for the plugin.
            trainer: The trainer object for training.
            optimizer: The optimizer for training.
            num_training_steps: Total number of training steps

        Returns:
            The created learning rate scheduler.
        """

    def add_callbacks_pre_trainer(
        self, cfg: DictDefault, model: PreTrainedModel
    ) -> list[Callable]:
        """Set up callbacks before creating the trainer.

        Args:
            cfg: The configuration for the plugin.
            model: The loaded model.

        Returns:
            A list of callback functions to be added to the `TrainingArgs`.
        """
        return []

    def add_callbacks_post_trainer(
        self, cfg: DictDefault, trainer: Trainer
    ) -> list[Callable]:
        """Adds callbacks to the trainer after creating the trainer. This is useful for
        callbacks that require access to the model or trainer.

        Args:
            cfg: The configuration for the plugin.
            trainer: The trainer object for training.

        Returns:
            A list of callback functions to be added
        """
        return []

    def get_reward_funcs(self, cfg: DictDefault) -> list[Callable] | None:
        """Returns reward functions to add to GRPO training.

        They are passed to the trainer at construction, after those listed in
        `trl.reward_funcs`. Async GRPO scores in a spawned process, so they must be
        picklable: module-level functions or instances of module-level classes.

        Args:
            cfg: The global axolotl configuration.

        Returns:
            A list of reward functions.
        """

    def on_rollouts_scored(
        self,
        cfg: DictDefault,
        trainer: Trainer,
        prompts: list[str],
        completions: list[str],
        rewards: dict[str, list[float]],
        advantages: list[float],
    ):
        """Called after rollouts are scored during online RL (GRPO/PPO).

        Provides access to the full scored rollout data for logging, trace
        storage, or analysis. Called once per scoring step with all samples
        from that step.

        Args:
            cfg: The axolotl configuration.
            trainer: The trainer instance.
            prompts: List of prompt texts (one per sample).
            completions: List of completion texts (one per sample).
            rewards: Dict mapping reward function name to list of reward values.
            advantages: List of advantage values (one per sample).
        """

    def post_train(self, cfg: DictDefault, model: PreTrainedModel | PeftModel):
        """Performs actions after training is complete.

        Args:
            cfg: The axolotl configuration.
            model: The loaded model.
        """

    def post_lora_merge(
        self, cfg: DictDefault, adapter_path: str, output_path: str
    ) -> None:
        """Runs after a LoRA merge has been saved successfully.

        Args:
            cfg: The axolotl configuration.
            adapter_path: Directory containing the source adapter.
            output_path: Directory containing the merged model.
        """

    def post_train_unload(self, cfg: DictDefault):
        """Performs actions after training is complete and the model is unloaded.

        Args:
            cfg: The configuration for the plugin.
        """


def load_plugin(plugin_name: str) -> BasePlugin:
    """Loads a plugin based on the given plugin name.

    The plugin name should be in the format "module_name.class_name". This function
    splits the plugin name into module and class, imports the module, retrieves the
    class from the module, and creates an instance of the class.

    Args:
        plugin_name: The name of the plugin to be loaded. The name should be in the
            format "module_name.class_name".

    Returns:
        An instance of the loaded plugin.

    Raises:
        ImportError: If the plugin module cannot be imported.
    """
    # Accept the entry-point ``module:class`` form as well as the established
    # dotted config value.
    module_name, separator, class_name = plugin_name.partition(":")
    if not separator:
        module_name, class_name = plugin_name.rsplit(".", 1)

    # import the module
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as orig_exc:
        try:
            if not module_name.startswith("axolotl.integrations."):
                module = importlib.import_module("axolotl.integrations." + module_name)
            else:
                raise orig_exc
        except ModuleNotFoundError as exc:
            raise orig_exc from exc

    # instantiate the class
    plugin_class = getattr(module, class_name)
    # create an instance of the class
    plugin = plugin_class()

    return plugin


class PluginManager:
    """The `PluginManager` class is responsible for loading and managing plugins. It
    should be a singleton so it can be accessed from anywhere in the codebase.

    Attributes:
        plugins: A list of loaded plugins.

    Note:
        Key methods include:
        - get_instance(): Static method to get the singleton instance of `PluginManager`.
        - register(plugin_name: str): Registers a new plugin by its name.
        - pre_model_load(cfg): Calls the pre_model_load method of all registered plugins.
        - get_distributed_env(cfg): Merges all plugins' pre-distributed-init env vars;
            the same value from several plugins is fine, conflicting values raise.
    """

    plugins: OrderedDict[str, BasePlugin] = collections.OrderedDict()

    _instance: PluginManager | None = None
    _cfg: DictDefault | None = None

    def __new__(cls):
        """Creates a new instance of PluginManager if it doesn't exist yet."""
        if cls._instance is None:
            cls._instance = super(PluginManager, cls).__new__(cls)
            cls._instance.plugins: OrderedDict[str, BasePlugin] = (
                collections.OrderedDict()
            )
        return cls._instance

    @staticmethod
    def get_instance() -> "PluginManager":
        """Returns the singleton instance of PluginManager. If the instance doesn't
        exist, it creates a new one.
        """
        manager = PluginManager()
        for plugin_name in get_builtin_plugins():
            if plugin_name not in manager.plugins:
                manager.register(plugin_name)
        return manager

    @property
    def cfg(self):
        return self._cfg

    @cfg.setter
    def cfg(self, cfg):
        self._cfg = cfg

    def register(self, plugin_name: str, *, required: bool = False):
        """Registers a new plugin by its name.

        Args:
            plugin_name: The name of the plugin to be registered.
            required: Raise a load failure instead of skipping the plugin.

        Raises:
            Exception: If a required plugin cannot be loaded.
        """
        try:
            LOG.info(f"Attempting to load plugin: {plugin_name}")
            plugin = load_plugin(plugin_name)
            self.plugins[plugin_name] = plugin
            LOG.info(f"Plugin loaded successfully: {plugin_name}")
        except Exception:  # pylint: disable=broad-exception-caught
            if required:
                LOG.warning(
                    "Could not load required plugin '%s'",
                    plugin_name,
                    exc_info=True,
                )
                raise
            LOG.warning(
                "Could not load plugin '%s'; skipping it",
                plugin_name,
                exc_info=True,
            )

    def on_config_validation_error(self, cfg):
        """Lets plugins in the current config undo register()-time side effects."""
        configured_plugins = {
            normalize_plugin_name(name) for name in cfg.get("plugins") or []
        }
        for plugin_name, plugin in self.plugins.items():
            if (
                plugin_name in get_builtin_plugins()
                or plugin_name in configured_plugins
            ):
                plugin.on_config_validation_error(cfg)

    def get_distributed_env(self, cfg: DictDefault) -> dict[str, str]:
        """Merges the pre-distributed-init environment variables of all registered plugins.

        Raises:
            ValueError: If two plugins request different values for the same variable.
        """
        merged: dict[str, str] = {}
        owners: dict[str, str] = {}
        for plugin_name, plugin in self.plugins.items():
            for key, value in (plugin.get_distributed_env(cfg) or {}).items():
                value = str(value)
                if key in merged and merged[key] != value:
                    raise ValueError(
                        f"Plugins '{owners[key]}' and '{plugin_name}' set conflicting "
                        f"values for {key}: {merged[key]!r} vs {value!r}"
                    )
                merged.setdefault(key, value)
                owners.setdefault(key, plugin_name)
        return merged

    def get_input_args(self) -> list[str]:
        """Returns a list of Pydantic classes for all registered plugins' input arguments.'

        Returns:
            A list of Pydantic classes for all registered plugins' input arguments.'
        """
        input_args = []
        for plugin in self.plugins.values():
            input_args_from_plugin = plugin.get_input_args()
            if input_args_from_plugin is not None:
                input_args.append(input_args_from_plugin)
        return input_args

    def get_training_args_mixin(self) -> list[str]:
        """
        Returns the training args mixin dataclasses for all registered plugins.

        Returns:
            Import paths of the plugins' training args mixin dataclasses.
        """
        training_args = []
        for plugin in self.plugins.values():
            training_args_from_plugin = plugin.get_training_args_mixin()
            if training_args_from_plugin is not None:
                training_args.append(training_args_from_plugin)
        return training_args

    def adapter_capabilities(self) -> dict[str, AdapterCapabilities]:
        """Returns adapter capabilities by adapter name."""
        capabilities = {}
        for plugin in self.plugins.values():
            for adapter_capability in plugin.get_adapter_capabilities():
                capabilities[adapter_capability.name] = adapter_capability
        return capabilities

    def get_adapter_capability(self, adapter: str) -> AdapterCapabilities | None:
        """Returns capabilities for a registered plugin adapter."""
        return self.adapter_capabilities().get(adapter)

    def supports_adapter(self, adapter: str) -> bool:
        """Returns whether a plugin has registered the adapter name."""
        return adapter in self.adapter_capabilities()

    def adapter_supports_relora(self, adapter: str) -> bool:
        """Returns whether a plugin adapter supports ReLoRA restart semantics."""
        capability = self.get_adapter_capability(adapter)
        return bool(capability and capability.relora)

    def get_lora_config_kwargs(self, cfg: DictDefault) -> dict:
        """Returns extra LoraConfig kwargs from plugins for the configured adapter."""
        lora_config_kwargs = {}
        for plugin in self.plugins.values():
            plugin_kwargs = plugin.get_lora_config_kwargs(cfg)
            if plugin_kwargs:
                lora_config_kwargs.update(plugin_kwargs)
        return lora_config_kwargs

    def load_adapter(
        self,
        model: PreTrainedModel,
        cfg: DictDefault,
        inference: bool = False,
        config_only: bool = False,
    ) -> (
        tuple[PreTrainedModel | PeftModel | PeftMixedModel | None, PeftConfig | None]
        | None
    ):
        """Returns the first plugin adapter loader result, if any."""
        for plugin in self.plugins.values():
            loaded = plugin.load_adapter(
                model,
                cfg,
                inference=inference,
                config_only=config_only,
            )
            if loaded is not None:
                return loaded
        return None

    def load_datasets(
        self, cfg: DictDefault, preprocess: bool = False
    ) -> Union["TrainDatasetMeta", None]:
        """Calls the load_datasets method of each registered plugin.

        Args:
            cfg: The configuration for the plugins.
            preprocess: Whether this is preprocess step of the datasets.

        Returns:
            The dataset metadata loaded from all registered plugins.
        """
        return_ds_meta = None
        for plugin in self.plugins.values():
            dataset_meta = plugin.load_datasets(cfg, preprocess)
            if dataset_meta is not None:
                if return_ds_meta is None:
                    return_ds_meta = dataset_meta
                else:
                    raise RuntimeError("Multiple plugins loaded datasets")
        return return_ds_meta

    def post_tokenizer_load(self, cfg: DictDefault, tokenizer):
        """Calls the `post_tokenizer_load` method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            tokenizer: The loaded tokenizer.

        Returns:
            The (possibly replaced) tokenizer.
        """
        for plugin in self.plugins.values():
            result = plugin.post_tokenizer_load(cfg, tokenizer)
            if result is not None:
                tokenizer = result
        return tokenizer

    def pre_model_load(self, cfg: DictDefault):
        """Calls the pre_model_load method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
        """
        for plugin in self.plugins.values():
            plugin.pre_model_load(cfg)

    def post_model_build(self, cfg: DictDefault, model: PreTrainedModel):
        """Calls the `post_model_build` method of all registered plugins after the
        model has been built / loaded, but before any adapters have been applied.

        Args:
            cfg: The configuration for the plugins.
            model: The loaded model.
        """
        for plugin in self.plugins.values():
            plugin.post_model_build(cfg, model)

    def pre_lora_load(self, cfg: DictDefault, model: PreTrainedModel):
        """Calls the `pre_lora_load` method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            model: The loaded model.
        """
        for plugin in self.plugins.values():
            plugin.pre_lora_load(cfg, model)

    def post_lora_load(self, cfg: DictDefault, model: PreTrainedModel | PeftModel):
        """Calls the `post_lora_load` method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            model: The loaded model.
        """
        for plugin in self.plugins.values():
            plugin.post_lora_load(cfg, model)

    def post_model_load(self, cfg: DictDefault, model: PreTrainedModel | PeftModel):
        """Calls the `post_model_load` method of all registered plugins after the model
        has been loaded inclusive of any adapters.

        Args:
            cfg: The configuration for the plugins.
            model: The loaded model.
        """
        for plugin in self.plugins.values():
            plugin.post_model_load(cfg, model)

    def is_lora_like(self, adapter: str | None) -> bool:
        """Returns whether an adapter follows LoRA-style loading semantics."""
        if adapter in ("lora", "qlora"):
            return True
        capability = self.get_adapter_capability(adapter) if adapter else None
        return bool(capability and capability.lora_like)

    def adapter_supports_merge(self, adapter: str | None) -> bool:
        """Returns whether a plugin adapter can be merged into the base model."""
        capability = self.get_adapter_capability(adapter) if adapter else None
        return capability.supports_merge if capability else True

    def pre_train(
        self,
        cfg: DictDefault,
        trainer: Trainer,
        resume_from_checkpoint: str | None = None,
    ):
        """Calls the `pre_train` method of each registered plugin."""
        for plugin in self.plugins.values():
            plugin.pre_train(
                cfg, trainer, resume_from_checkpoint=resume_from_checkpoint
            )

    def post_model_save(
        self,
        cfg: DictDefault,
        model: PreTrainedModel | PeftModel,
        output_dir: str,
    ):
        """Calls the `post_model_save` method of each registered plugin."""
        for plugin in self.plugins.values():
            plugin.post_model_save(cfg, model, output_dir)

    def get_trainer_cls(self, cfg: DictDefault) -> type[Trainer] | None:
        """Calls the `get_trainer_cls` method of all registered plugins and returns the
        first non-`None` trainer class.

        Args:
            cfg: The configuration for the plugins.

        Returns:
            The first non-`None` trainer class returned by a plugin.
        """
        for plugin in self.plugins.values():
            trainer_cls = plugin.get_trainer_cls(cfg)
            if trainer_cls is not None:
                return trainer_cls
        return None

    def get_training_args(self, cfg: DictDefault) -> dict:
        """
        Calls the get_training_args method of all registered plugins and returns the combined training arguments.

        Args:
            cfg: The configuration for the plugins.

        Returns:
            Training argument names mapped to values, merged across plugins.
        """
        training_args_kwargs = {}
        for plugin in self.plugins.values():
            training_args = plugin.get_training_args(cfg)
            if training_args is not None:
                training_args_kwargs.update(training_args)

        return training_args_kwargs

    def get_collator_cls_and_kwargs(
        self, cfg: DictDefault, is_eval: bool = False
    ) -> tuple[type, dict] | None:
        """
        Calls the get_collator_cls_and_kwargs method of all registered plugins and returns the first non-None collator class.

        Args:
            cfg: The configuration for the plugins.
            is_eval: Whether this is an eval split.

        Returns:
            The first `(collator_cls, collator_kwargs)` tuple, or None if none was found.
        """
        for plugin in self.plugins.values():
            collator = plugin.get_collator_cls_and_kwargs(cfg, is_eval=is_eval)
            if collator is not None:
                collator_cls, collator_kwargs = collator
                return collator_cls, collator_kwargs
        return None

    def post_trainer_create(self, cfg: DictDefault, trainer: Trainer):
        """Calls the `post_trainer_create` method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            trainer: The trainer object for training.
        """
        for plugin in self.plugins.values():
            plugin.post_trainer_create(cfg, trainer)

    def create_optimizer(self, trainer: Trainer) -> Optimizer | None:
        """Calls the `create_optimizer` method of all registered plugins and returns
        the first non-`None` optimizer.

        Args:
            trainer: The trainer object for training.

        Returns:
            The created optimizer, or `None` if none was found.
        """
        for plugin in self.plugins.values():
            optimizer = plugin.create_optimizer(self.cfg, trainer)
            if optimizer is not None:
                return optimizer
        return None

    def create_lr_scheduler(
        self, trainer: Trainer, optimizer: Optimizer, num_training_steps: int
    ) -> LRScheduler | None:
        """Calls the `create_lr_scheduler` method of all registered plugins and returns
        the first non-`None` scheduler.

        Args:
            trainer: The trainer object for training.
            optimizer: The optimizer for training.

        Returns:
            The created learning rate scheduler, or `None` if not found.
        """
        for plugin in self.plugins.values():
            scheduler: LRScheduler | None = plugin.create_lr_scheduler(
                self.cfg,
                trainer=trainer,
                optimizer=optimizer,
                num_training_steps=num_training_steps,
            )
            if scheduler is not None:
                return scheduler
        return None

    def add_callbacks_pre_trainer(
        self, cfg: DictDefault, model: PreTrainedModel
    ) -> list[Callable]:
        """Calls the add_callbacks_pre_trainer method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            model: The loaded model.

        Returns:
            A list of callback functions to be added to the `TrainingArgs`.
        """
        callbacks = []
        for plugin in self.plugins.values():
            plugin_callbacks = plugin.add_callbacks_pre_trainer(cfg, model)
            if plugin_callbacks:  # if the plugin returned a list of callbacks
                callbacks.extend(plugin_callbacks)
        return callbacks

    def add_callbacks_post_trainer(
        self, cfg: DictDefault, trainer: Trainer
    ) -> list[Callable]:
        """Calls the `add_callbacks_post_trainer` method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            trainer: The trainer object for training.

        Returns:
            A list of callback functions to be added to the `TrainingArgs`.
        """
        callbacks = []
        for plugin in self.plugins.values():
            plugin_callbacks = plugin.add_callbacks_post_trainer(cfg, trainer)
            if plugin_callbacks:
                callbacks.extend(plugin_callbacks)
        return callbacks

    def post_train(self, cfg: DictDefault, model: PreTrainedModel | PeftModel):
        """Calls the post_train method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            model: The loaded model.
        """
        for plugin in self.plugins.values():
            plugin.post_train(cfg, model)

    def post_lora_merge(
        self, cfg: DictDefault, adapter_path: str, output_path: str
    ) -> None:
        """Calls plugins after a LoRA merge has been saved successfully."""
        for plugin in self.plugins.values():
            plugin.post_lora_merge(cfg, adapter_path, output_path)

    def get_reward_funcs(self, cfg: DictDefault) -> list[Callable]:
        """Calls the `get_reward_funcs` method of all registered plugins and returns
        the combined reward functions.

        Args:
            cfg: The configuration for the plugins.

        Returns:
            The reward functions, in plugin registration order.
        """
        reward_funcs: list[Callable] = []
        for plugin in self.plugins.values():
            reward_funcs.extend(plugin.get_reward_funcs(cfg) or [])
        return reward_funcs

    def on_rollouts_scored(
        self,
        cfg: DictDefault,
        trainer: Trainer,
        prompts: list[str],
        completions: list[str],
        rewards: dict[str, list[float]],
        advantages: list[float],
    ):
        """Calls the on_rollouts_scored method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
            trainer: The trainer instance.
            prompts: List of prompt texts.
            completions: List of completion texts.
            rewards: Dict mapping reward function name to list of rewards.
            advantages: List of advantage values.
        """
        for plugin in self.plugins.values():
            try:
                plugin.on_rollouts_scored(
                    cfg, trainer, prompts, completions, rewards, advantages
                )
            except Exception:
                LOG.warning(
                    f"Plugin {plugin.__class__.__name__}.on_rollouts_scored failed",
                    exc_info=True,
                )

    def post_train_unload(self, cfg: DictDefault):
        """Calls the post_train_unload method of all registered plugins.

        Args:
            cfg: The configuration for the plugins.
        """
        for plugin in self.plugins.values():
            plugin.post_train_unload(cfg)


class BaseOptimizerFactory:
    """Base class for factories to create custom optimizers"""

    def __call__(
        self, opt_model, training_args, **optimizer_kwargs
    ) -> Optimizer | None:
        pass

    # duplicated from transformers
    def get_decay_parameter_names(self, model) -> list[str]:
        """
        Get all parameter names that weight decay will be applied to.

        This function filters out parameters in two ways:
        1. By layer type (instances of layers specified in ALL_LAYERNORM_LAYERS)
        2. By parameter name patterns (containing 'bias', or variation of 'norm')
        """
        forbidden_name_patterns = [
            r"bias",
            r"layernorm",
            r"rmsnorm",
            r"(?:^|\.)norm(?:$|\.)",
            r"_norm(?:$|\.)",
        ]
        decay_parameters = get_parameter_names(
            model, [nn.LayerNorm], forbidden_name_patterns
        )
        return decay_parameters
