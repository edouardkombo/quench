from __future__ import annotations

import torch


def position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Positions that start at zero on the first real token, so left padding is harmless."""
    return (attention_mask.cumsum(-1) - 1).clamp(min=0)


def gather_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """log p(token_t | tokens_<t) for every position; column 0 has no context and is 0."""
    shifted = logits[:, :-1].float()
    targets = input_ids[:, 1:]
    chosen = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    lp = chosen - shifted.logsumexp(-1)
    return torch.cat([torch.zeros_like(lp[:, :1]), lp], dim=1)


def token_logprobs(
    model: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids(attention_mask),
    ).logits
    return gather_logprobs(logits, input_ids)


@torch.no_grad()
def batched_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    micro_batch: int = 8,
) -> torch.Tensor:
    if micro_batch < 1:
        raise ValueError("micro_batch must be at least 1")
    chunks = [
        token_logprobs(model, input_ids[i : i + micro_batch], attention_mask[i : i + micro_batch])
        for i in range(0, input_ids.shape[0], micro_batch)
    ]
    return (
        torch.cat(chunks)
        if chunks
        else input_ids.new_zeros((0, input_ids.shape[1]), dtype=torch.float)
    )


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum()
    if denom == 0:
        return x.sum() * 0.0
    return (x * mask).sum() / denom
