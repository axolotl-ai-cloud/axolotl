# Finetune Mistral 5 with Axolotl

Mistral 5 is MistralAI's first model generation pretrained jointly with NVIDIA (codename NemoChonk). Both models are multimodal MoEs (text and image in, text out) with a 1M token context:

- Mistral 5 Nano: 95B parameters (6.7B active), [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- Mistral 5 Flash: 422B parameters (24B active), [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)

The architecture is a hybrid: Gated DeltaProduct linear attention layers, interleaved with NoPE multi-query attention that uses a DeepSeek-style sparse attention indexer. These feed a latent MoE with 512 experts, and the layers are joined by 3-stream hyper-connections.

## Getting started

1. Install Axolotl following the [installation guide](https://docs.axolotl.ai/docs/installation.html).

2. Install transformers from the Mistral 5 branch ([transformers#52217](https://github.com/huggingface/transformers/pull/52217), work in progress):

    ```bash
    uv pip install git+https://github.com/vasqu/transformers.git@add-mistral5-nemochonk

    # the branch loads hub kernels by default and needs a newer `kernels` than Axolotl pins
    export USE_HUB_KERNELS=0
    ```

3. Install [Cut Cross Entropy](https://docs.axolotl.ai/docs/custom_integrations.html#cut-cross-entropy) to reduce training VRAM usage.

4. (Optional) For vision only:

    ```bash
    uv pip install 'mistral-common[opencv]>=1.13.0'
    ```

5. Run one of the example configs:

    ```bash
    # text-only
    axolotl train examples/mistral5/nano-lora-text.yml

    # text + vision
    # wget https://huggingface.co/datasets/Nanobit/text-vision-2k-test/resolve/main/African_elephant.jpg
    axolotl train examples/mistral5/nano-lora-vision.yml
    ```

PS: Mistral 5 support is early: the transformers branch is a work in progress and the configs have not yet been run on the full checkpoint, so please let us know if you find any issues!

## Reasoning Effort

Set the reasoning depth with top-level `chat_template_kwargs`: `"low"`, `"high"` (default) or `"max"`.

```yaml
chat_template_kwargs:
  reasoning_effort: max
```

## Thinking Support

An assistant message's `reasoning_content` is rendered as a `[THINK]...[/THINK]` block. Map a different key with `field_thinking` in your dataset config.

```json
{"messages": [
  {"role": "user", "content": "What is 2+2?"},
  {"role": "assistant", "reasoning_content": "2+2=4.", "content": "4"}
]}
```

## Tips

- The Mistral repos only ship the native checkpoint format. The configs load [AntonV/NemoChonk-Nano-95B-A7B-Preview-HF-testing](https://huggingface.co/AntonV/NemoChonk-Nano-95B-A7B-Preview-HF-testing), a transformers-format conversion made with the branch's `convert_mistral5_nemochonk_to_hf.py`. Switch `base_model` to the official repo once it ships a `config.json`.
- Flash is not supported yet: the conversion script only handles Nano so far.
- The MXFP4 experts and FP8 projections are dequantized to bf16 at load (`model_quantization_config_kwargs.dequantize`), because transformers cannot backpropagate through FP4 expert weights yet. That makes the Nano model about 190 GB in memory, so the configs shard it with FSDP2.
- Only `sdpa` and `eager` attention are supported.
- Sample packing needs [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (installed with Axolotl on x86) for the Gated DeltaProduct layers; packed rows raise an error without it. Packed rows are flattened into one sequence, so the sparse attention indexer's memory grows with `micro_batch_size` squared: prefer `micro_batch_size: 1` with gradient accumulation.
- The ScatterMoE and SonicMoE expert kernels (`axolotl.integrations.kernels.KernelsPlugin`) support the softcapped relu² experts on bf16 weights.
- The sparse attention indexer (`self_attn.indexer.*`) only selects the top-k keys and gets no gradient, so leave it out of `lora_target_modules`.
- Read more on how to load your own dataset at [docs](https://docs.axolotl.ai/docs/dataset_loading.html).
- The text dataset format follows the OpenAI Messages format as seen [here](https://docs.axolotl.ai/docs/dataset-formats/conversation.html#chat_template).
- The vision model requires multi-modal dataset format as documented [here](https://docs.axolotl.ai/docs/multimodal.html#dataset-format).

## Optimization Guides

- [Multi-GPU Training](https://docs.axolotl.ai/docs/multi-gpu.html)
- [LoRA Optimizations](https://docs.axolotl.ai/docs/lora_optims.html)

## Related Resources

- [Mistral 5 Nano on HuggingFace](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- [Mistral 5 Flash on HuggingFace](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
- [Axolotl Docs](https://docs.axolotl.ai)
- [Axolotl GitHub](https://github.com/axolotl-ai-cloud/axolotl)
- [Axolotl Discord](https://discord.gg/7m9sfhzaf3)
