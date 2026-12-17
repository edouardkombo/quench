from __future__ import annotations

from typing import Any

import torch

from quench.analysis.learnability import Sampler
from quench.config import RunConfig
from quench.train import builder, precision


def hf_sampler(cfg: RunConfig, temperature: float = 1.0, batch_prompts: int = 4) -> Sampler:
    """Sample from the untouched base model with the settings training will use."""
    builder.seed_everything(cfg.train.seed)
    prec = precision.resolve(cfg.model.precision)
    tokenizer = builder.load_tokenizer(cfg)
    tokenizer.padding_side = "left"
    model: Any = builder.load_model(cfg, prec)
    if torch.cuda.is_available() and cfg.adapter.type != "qlora":
        model = model.to("cuda")
    model.eval()
    device = next(model.parameters()).device

    @torch.no_grad()
    def sample(prompts: list[list[dict[str, str]]], k: int) -> list[list[str]]:
        out: list[list[str]] = []
        for start in range(0, len(prompts), batch_prompts):
            chunk = prompts[start : start + batch_prompts]
            texts = [
                tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                for p in chunk
            ]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
            generated = model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                top_p=1.0,
                top_k=0,
                num_return_sequences=k,
                max_new_tokens=cfg.train.max_completion_length,
                pad_token_id=tokenizer.pad_token_id,
            )
            new = generated[:, enc["input_ids"].shape[1] :]
            decoded = tokenizer.batch_decode(new, skip_special_tokens=True)
            out.extend(decoded[i * k : (i + 1) * k] for i in range(len(chunk)))
        return out

    return sample
