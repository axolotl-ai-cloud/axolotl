# Finetune Cohere Transcribe 2 with Axolotl

[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) is an automatic speech recognition (ASR) model from Cohere, available in two sizes: Cohere Transcribe 2 (2B) and the lightweight [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M).

It supports 14 languages with automatic language detection, word-level timestamps and a verbatim mode.

This guide shows how to fine-tune it with Axolotl.

Thanks to the Cohere team for providing early access ahead of the release.

## Getting Started

1. Install Axolotl with the `audio` extra:

    ```bash
    uv pip install 'axolotl[audio]'
    ```

2. Install Transformers at the commit that adds Cohere Transcribe 2:

    ```bash
    uv pip install git+https://github.com/huggingface/transformers.git@581cb5576f975c0d36a1d05a23ea41d0b5b7cc16
    ```

3. Run one of the examples:

    ```bash
    # LoRA (no checkpointing): 1x96GB @ 17.1 GiB
    axolotl train examples/cohere-transcribe-2/cohere-transcribe-2-lora.yaml

    # QLoRA (checkpointing): 1x96GB @ 4.0 GiB
    axolotl train examples/cohere-transcribe-2/cohere-transcribe-2-qlora.yaml

    # Full fine-tune (no checkpointing): 1x96GB @ 28.6 GiB
    axolotl train examples/cohere-transcribe-2/cohere-transcribe-2-fft.yaml

    # Nano LoRA (no checkpointing): 1x96GB @ 5.1 GiB
    axolotl train examples/cohere-transcribe-2/cohere-transcribe-2-nano-lora.yaml
    ```

## Dataset format

Each row needs an audio column and a transcript column. Configure them under `asr`:

```yaml
asr:
  audio_column: audio            # a datasets Audio column, or a dict with array/bytes/path
  text_column: raw_transcription
  language: en                   # used when language_column is not set
  language_column:               # optional per-row language code (en, de, ja, ...)
  prompt_options:
    transcript_mode: verbatim    # verbatim (keeps fillers and repetitions) or clean
```

Audio is decoded and resampled to 16 kHz automatically. Write transcripts punctuated and cased, in the style of the `transcript_mode` you train (keep disfluencies for `verbatim`, remove them for `clean`). `transcript_mode` defaults to `verbatim`.

## Tips

- The LoRA, Nano and full fine-tune examples use `torch_compile` with bucketed batch shapes (`pad_to_multiple_of`, `asr.pad_frames_to_multiple_of`) and no activation checkpointing; compiling takes a few minutes at the start. On a smaller GPU, or for a short run, set `torch_compile: false` and `activation_checkpointing: true` (about 6 GiB for the LoRA example), as the QLoRA example does.
- The QLoRA example enables Liger's RMSNorm, SwiGLU and RoPE kernels. Liger cannot be combined with `torch_compile`; when you turn compile off, add the same `plugins` and `liger_*` lines (about 20% faster and 4 GiB less memory without activation checkpointing).
- Use `attn_implementation: sdpa` or `eager`. Flash attention, flex attention, sample packing and Cut Cross Entropy are not supported.
- Clips longer than 35 seconds or shorter than 20 milliseconds are dropped when the dataset loads; split long recordings first.
- `sequence_len` caps the decoder length (prompt plus transcript), up to 4096.
- The word timestamp heads are frozen. With `lora_target_linear: true`, also set `lora_exclude_modules: [encoder_projection]`.
- A merge copies the checkpoint's `fp8_scales.safetensors` unchanged, so its scales no longer match the merged weights; delete it from the merged model if anything downstream reads it.
- Resuming a full fine-tune (no `adapter`) from a checkpoint, or `load_best_model_at_end`, does not restore all weights yet; LoRA and QLoRA resumes are not affected.
- Multi-GPU training has not been validated yet.

## Inference

```python
import torch
from peft import PeftModel
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(model, "./outputs/cohere-transcribe-2-lora")

inputs = processor.apply_transcription_request(
    "sample.wav", language="en", transcript_mode="verbatim"
)
inputs = inputs.to(model.device, dtype=model.dtype)
outputs = model.generate(**inputs)
print(processor.decode(outputs, skip_special_tokens=True)[0])
```

## Related Resources

- [Cohere Transcribe 2 release blog](https://cohere.com/blog/transcribe-2)
- [FLEURS dataset](https://huggingface.co/datasets/google/fleurs)
