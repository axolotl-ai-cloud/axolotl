"""Tests for EOS labeling on empty assistant turns under train_on_eos='turn'."""

from tokenizers import Tokenizer, decoders, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from axolotl.prompt_strategies.chat_template import load
from axolotl.utils.dict import DictDefault

_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}"
    "{% endfor %}"
)


def _make_chatml_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "<unk>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "user": 3,
        "assistant": 4,
        "\n": 5,
        "Say": 6,
        "hi": 7,
        "Hi": 8,
        "Reply": 9,
        "empty": 10,
        " ": 11,
        "[[dummy_message]]": 12,
        "zzdummymessagezz": 13,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Split(
        pattern=r"<\|im_start\|>|<\|im_end\|>|\[\[dummy_message\]\]|zzdummymessagezz|\n| ",
        behavior="isolated",
    )
    tok_backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        eos_token="<|im_end|>",
        unk_token="<unk>",
        chat_template=_CHATML_TEMPLATE,
    )


def test_empty_assistant_turn_eos_is_labeled_with_train_on_eos_turn():
    tokenizer = _make_chatml_tokenizer()
    strategy = load(
        tokenizer,
        DictDefault({"train_on_inputs": False, "sequence_len": 512}),
        DictDefault(
            {
                "type": "chat_template",
                "roles_to_train": ["assistant"],
                "train_on_eos": "turn",
            }
        ),
    )

    messages = [
        {"role": "user", "content": "Say hi"},
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "Reply empty"},
        {"role": "assistant", "content": ""},
    ]
    row = strategy.tokenize_prompt({"messages": messages})
    eos_id = tokenizer.eos_token_id
    eos_positions = [i for i, tok in enumerate(row["input_ids"]) if tok == eos_id]
    labeled = [row["labels"][i] != -100 for i in eos_positions]

    assert labeled == [False, True, False, True]
