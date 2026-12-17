import json
import string

import pytest

ARCHS = ("gpt2", "llama", "mistral")

CHAT_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)

SPECIALS = ["<pad>", "<eos>", "<unk>"]
CHARS = list(string.printable.replace("\x0b", "").replace("\x0c", ""))
VOCAB = {tok: i for i, tok in enumerate(SPECIALS + CHARS)}


def build_tiny_model(arch):
    """A randomly initialised model with the real layer layout of the given architecture."""
    import torch
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        MistralConfig,
        MistralForCausalLM,
    )

    torch.manual_seed(0)
    ids = {"bos_token_id": 1, "eos_token_id": 1, "pad_token_id": 0}
    if arch == "gpt2":
        return GPT2LMHeadModel(
            GPT2Config(
                vocab_size=len(VOCAB), n_positions=256, n_embd=32, n_layer=2, n_head=2, **ids
            )
        )
    shared = {
        "vocab_size": len(VOCAB),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 256,
        **ids,
    }
    if arch == "llama":
        return LlamaForCausalLM(LlamaConfig(**shared))
    if arch == "mistral":
        return MistralForCausalLM(MistralConfig(**shared))
    raise ValueError(arch)


@pytest.fixture(scope="session", params=ARCHS)
def arch(request):
    return request.param


@pytest.fixture(scope="session")
def lora_targets(arch):
    return ["c_attn"] if arch == "gpt2" else "all-linear"


@pytest.fixture(scope="session")
def tiny_model_dir(arch, tmp_path_factory):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    path = tmp_path_factory.mktemp(f"tiny-{arch}")
    tok = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    build_tiny_model(arch).save_pretrained(path)
    return str(path)


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def msg(role, content):
    return {"role": role, "content": content}
