"""Pydantic models for speech recognition (ASR) fine-tuning configuration"""

from typing import Any

from pydantic import BaseModel, Field


class AsrConfig(BaseModel):
    """Dataset columns and decoder prompt options for speech seq2seq training"""

    audio_column: str = Field(
        default="audio",
        json_schema_extra={
            "description": "Dataset column holding the audio: a `datasets.Audio` feature, a {'array', 'sampling_rate'} dict, raw bytes, or a file path."
        },
    )
    text_column: str = Field(
        default="text",
        json_schema_extra={"description": "Dataset column holding the transcript."},
    )
    language: str | None = Field(
        default=None,
        json_schema_extra={
            "description": "Language code used in the decoder prompt for rows without a `language_column` value, e.g. 'en'."
        },
    )
    language_column: str | None = Field(
        default=None,
        json_schema_extra={
            "description": "Optional dataset column holding a per-row language code. Falls back to `language` when empty."
        },
    )
    punctuation: bool = Field(
        default=True,
        json_schema_extra={
            "description": "Whether the decoder prompt requests punctuated, cased output. Ignored when the processor has a chat template."
        },
    )
    prompt_options: dict[str, Any] | None = Field(
        default=None,
        json_schema_extra={
            "description": "Extra decoder prompt options for processors with a chat template, added to the user text block next to `language`, e.g. {'transcript_mode': 'clean'}."
        },
    )
    pad_frames_to_multiple_of: int | None = Field(
        default=None,
        ge=1,
        json_schema_extra={
            "description": "Pad each batch's audio features to a multiple of this many frames (with `pad_to_multiple_of` for the decoder), so torch_compile sees a few fixed shapes instead of one per clip length."
        },
    )
