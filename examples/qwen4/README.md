# Finetune Qwen4 with Axolotl

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a multimodal MoE model (35B total, 3B active: 256 routed experts, 8 active, plus a shared expert) built on a hybrid attention stack of 30 Gated DeltaNet layers and 10 Qwen Sparse Attention layers, with a 20.5B-parameter n-gram PLE embedding. It loads as `model_type: qwen4_moe`. Axolotl also supports the dense Qwen4 architecture (`model_type: qwen4`), but no dense checkpoint is public yet, so it has only been tested on small models.

This guide shows how to fine-tune it with Axolotl with multi-turn conversations and proper masking.

## Getting started

1. Install Axolotl following the [installation guide](https://docs.axolotl.ai/docs/installation.html).

2. Install `torchvision`, `tiktoken` and `xgrammar`. Qwen4's tokenizer is remote code that needs the latter two, and the model loads a video processor even when your dataset is text-only.

    ```bash
    uv pip install torchvision tiktoken xgrammar
    ```

3. Run the finetuning example:

    ```bash
    # QLoRA (1x96GB @ ~67 GiB w offload, ~47 GiB at micro_batch_size: 1)
    axolotl train examples/qwen4/35b-a3b-moe-qlora.yaml

    # Vision + text QLoRA (1x96GB @ ~34 GiB w offload)
    axolotl train examples/qwen4/35b-a3b-moe-vision-qlora.yaml
    ```

Let us know how it goes. Happy finetuning! 🚀

### Async GRPO (experimental)

This path has not been run end to end yet. Async GRPO (`trl.async_prefetch: true`) packs each rollout as its own sequence, and Axolotl swaps TRL's tree attention for its own on Qwen4: TRL's kernel ignores the indexer's top-k picks, so the QSA layers would train as dense attention. Rollouts come from vLLM, which supports Qwen4-MoE from [vllm-project/vllm#71659](https://github.com/vllm-project/vllm/pull/71659) onward (after v0.34.0), so install a vLLM build that includes it.

1. Create `rewards.py` in your working directory with the GSM8K `accuracy_reward` and `prompt_transform` from the [GRPO guide](https://docs.axolotl.ai/docs/grpo.html). Skip its `format_reward`: it looks for `<think>` in the completion, which Qwen4's generation prompt already holds. Reward functions receive each completion as one decoded string, reasoning included.

2. Start vLLM and train:

    ```bash
    # vLLM on 2 GPUs (tensor parallel), trainer on a third
    CUDA_VISIBLE_DEVICES=0,1 axolotl vllm-serve examples/qwen4/35b-a3b-moe-grpo-async.yaml
    CUDA_VISIBLE_DEVICES=2 axolotl train examples/qwen4/35b-a3b-moe-grpo-async.yaml
    ```

vLLM keeps the n-gram table in host RAM by default, so plan for ~80 GiB of host RAM between vLLM and the trainer. vLLM's LoRA support for Qwen4 is unverified; the LoRA targets leave out the routed experts.

### Gated DeltaNet Linear Attention

30 of the 40 layers are Gated DeltaNet. Its projections are split rather than fused as in Qwen3-Next, so target them via:

```yaml
lora_target_modules:
  - linear_attn.in_proj_qkv
  - linear_attn.in_proj_z
  - linear_attn.in_proj_b
  - linear_attn.in_proj_a
  - linear_attn.out_proj
```

## Limitations

| Feature | Status |
|---|---|
| `attn_implementation` | `sdpa` or `eager`. |
| `lora_target_linear` | Incompatible. It expands to the QSA indexer projection incorrectly. |
| LoRA kernels | Unsupported |
| Liger | Unsupported due to incompatible kernels |
| `sdpa_varlen` | Unsupported |
| Cut Cross Entropy | Not yet supported |
| MTP | Not loaded by transformers, so it is not trained and merged checkpoints omit it. |
| Full finetuning | Untested. The bf16 weights alone are ~106 GiB. |

### TIPS

- Qwen4's tokenizer tokenizes and labels conversations with Qwen's own chat encoder, so `chat_template`, `roles_to_train`, `train_on_eos` and `train_on_inputs` are ignored for text datasets.
- For datasets without reasoning, set `chat_template_kwargs: {reasoning_effort: "off"}` as the text example does. At the default "high", every assistant turn trains an empty think block.
- `ple_cpu_offload: true` saves 38.1 GiB of VRAM by keeping the n-gram table in host RAM for some minor throughput tradeoff. The training process then uses ~41 GiB of host RAM.
- 8-bit LoRA (`adapter: lora`, `load_in_8bit: true`) peaks at ~80 GiB with offload at `micro_batch_size: 1`.
- Read more on how to load your own dataset at [docs](https://docs.axolotl.ai/docs/dataset_loading.html).
- The dataset format follows the OpenAI Messages format as seen [here](https://docs.axolotl.ai/docs/dataset-formats/conversation.html#chat_template).

## Optimization Guides

- [Optimizations Guide](https://docs.axolotl.ai/docs/optimizations.html)

## Related Resources

- [Qwen4-35B-A3B on HuggingFace](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Axolotl Docs](https://docs.axolotl.ai)
- [Axolotl Website](https://axolotl.ai)
- [Axolotl GitHub](https://github.com/axolotl-ai-cloud/axolotl)
- [Axolotl Discord](https://discord.gg/7m9sfhzaf3)
