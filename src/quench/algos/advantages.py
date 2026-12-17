from __future__ import annotations

import torch


def baseline_advantages(rewards: torch.Tensor, baseline: float) -> torch.Tensor:
    return rewards - baseline


def update_baseline(baseline: float, rewards: torch.Tensor, decay: float) -> float:
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in [0, 1)")
    return decay * baseline + (1.0 - decay) * float(rewards.mean())


def group_advantages(
    rewards: torch.Tensor, group_size: int, eps: float = 1e-4, scale: bool = True
) -> tuple[torch.Tensor, float]:
    """Normalise each prompt's samples against their own group.

    ``rewards`` is flat with the samples of one prompt adjacent. Returns the advantages and the
    share of groups whose rewards were all equal (they carry no learning signal).
    """
    if group_size < 2:
        raise ValueError("group_size must be at least 2")
    if rewards.numel() % group_size:
        raise ValueError(f"{rewards.numel()} rewards cannot be split into groups of {group_size}")
    grouped = rewards.float().view(-1, group_size)
    centred = grouped - grouped.mean(1, keepdim=True)
    std = grouped.std(1, unbiased=True, keepdim=True)
    flat_share = float((std == 0).float().mean())
    adv = centred / (std + eps) if scale else centred
    return adv.view(-1), flat_share


def token_rewards(
    sequence_rewards: torch.Tensor,
    logp: torch.Tensor,
    ref_logp: torch.Tensor,
    mask: torch.Tensor,
    kl_coef: float,
) -> torch.Tensor:
    """Per-token KL penalty, with the scalar reward added on each completion's last token."""
    out = -kl_coef * (logp - ref_logp) * mask
    lengths = mask.sum(1).long()
    rows = torch.nonzero(lengths > 0).squeeze(-1)
    if rows.numel():
        positions = mask.shape[1] - 1 - torch.flip(mask, dims=[1]).argmax(1)
        out[rows, positions[rows]] += sequence_rewards.to(out.dtype)[rows]
    return out


def gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation over right-aligned completions.

    ``values[:, t]`` is the critic's estimate before token ``t``. Returns advantages and the
    returns the critic should regress to.
    """
    adv = torch.zeros_like(values)
    running = torch.zeros_like(values[:, 0])
    steps = values.shape[1]
    for t in reversed(range(steps)):
        if t + 1 < steps:
            next_mask = mask[:, t + 1]
            next_value = values[:, t + 1] * next_mask
        else:
            next_mask = torch.zeros_like(mask[:, 0])
            next_value = torch.zeros_like(running)
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        running = (delta + gamma * lam * running * next_mask) * mask[:, t]
        adv[:, t] = running
    return adv, adv + values


def whiten(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    count = mask.sum()
    if count < 2:
        return x * mask
    mean = (x * mask).sum() / count
    var = (((x - mean) ** 2) * mask).sum() / (count - 1)
    return (x - mean) / (var.sqrt() + eps) * mask
