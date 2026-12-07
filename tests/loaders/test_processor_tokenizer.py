"""The processor reuses the loaded tokenizer instead of loading the checkpoint's own."""

from unittest.mock import MagicMock, patch

from transformers import PreTrainedTokenizerBase

from axolotl.loaders.processor import load_processor
from axolotl.utils.dict import DictDefault


@patch("axolotl.loaders.processor.AutoProcessor")
def test_processor_is_built_around_the_loaded_tokenizer(mock_auto_processor):
    processor = MagicMock()
    processor.size = {}
    mock_auto_processor.from_pretrained.return_value = processor
    tokenizer = MagicMock(spec=PreTrainedTokenizerBase)

    load_processor(DictDefault(processor_config="some-model"), tokenizer)

    assert (
        mock_auto_processor.from_pretrained.call_args.kwargs["tokenizer"] is tokenizer
    )
    assert processor.tokenizer is tokenizer
