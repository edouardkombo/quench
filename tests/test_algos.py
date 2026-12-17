import math

import pytest
import torch

from quench.algos import (
    batched_logprobs,
    clipped_policy_loss,
    dpo_loss,
    gae,
    gather_logprobs,
    group_advantages,
    kl_k3,
    position_ids,
    reinforce_loss,
    token_logprobs,
    token_rewards,
    value_loss,
    whiten,
)


def test_group_advantages_are_zero_mean_per_group():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 5.0, 1.0, 2.0, 2.0])
    adv, flat = group_advantages(rewards, 4)
    assert adv.view(2, 4).mean(1).abs().max() < 1e-6
    assert flat == 0.0


def test_group_advantages_flag_flat_groups_and_stay_finite():
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    adv, flat = group_advantages(rewards, 4)
    assert flat == 0.5
    assert torch.isfinite(adv).all()
    assert adv[:4].abs().max() == 0


def test_group_advantages_validate_shape():
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(5), 2)
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(4), 1)


def test_group_advantages_match_manual_values():
    adv, _ = group_advantages(torch.tensor([1.0, 3.0]), 2, eps=0.0)
    s = math.sqrt(2.0)
    assert adv.tolist() == pytest.approx([-1 / s, 1 / s])


def test_kl_is_nonnegative_zero_at_equality_and_finite_at_extremes():
    lp = torch.tensor([[-1.0, -2.0, -3.0]])
    assert kl_k3(lp, lp).abs().max() == 0
    extreme = kl_k3(torch.tensor([[-500.0]]), torch.tensor([[0.0]]))
    assert torch.isfinite(extreme).all()
    assert (kl_k3(torch.randn(64, 8), torch.randn(64, 8)) >= 0).all()


def test_clipped_loss_equals_vanilla_inside_the_clip_range():
    logp = torch.tensor([[-1.0, -1.0]])
    old = logp.clone()
    mask = torch.ones_like(logp)
    loss, stats = clipped_policy_loss(logp, old, torch.tensor([2.0]), mask)
    assert loss.item() == pytest.approx(-2.0)
    assert stats["clip_fraction"].item() == 0.0


def test_clipped_loss_blocks_gradient_past_the_clip():
    logp = torch.tensor([[0.0]], requires_grad=True)
    old = torch.tensor([[-1.0]])
    mask = torch.ones_like(logp)
    loss, stats = clipped_policy_loss(logp, old, torch.tensor([1.0]), mask, clip_eps=0.2)
    loss.backward()
    assert logp.grad.item() == 0.0
    assert stats["clip_fraction"].item() == 1.0


def test_clipped_loss_microbatches_sum_to_full_batch():
    torch.manual_seed(0)
    logp, old = torch.randn(4, 5), torch.randn(4, 5)
    adv = torch.randn(4)
    mask = torch.ones(4, 5)
    full, _ = clipped_policy_loss(logp, old, adv, mask)
    total = mask.sum()
    parts = sum(
        clipped_policy_loss(
            logp[i : i + 2], old[i : i + 2], adv[i : i + 2], mask[i : i + 2], denominator=total
        )[0]
        for i in (0, 2)
    )
    assert parts.item() == pytest.approx(full.item(), rel=1e-5)


def test_masked_tokens_do_not_contribute():
    logp = torch.tensor([[-1.0, -1.0]])
    mask = torch.tensor([[1.0, 0.0]])
    full, _ = clipped_policy_loss(logp, logp, torch.tensor([1.0]), mask)
    assert full.item() == pytest.approx(-1.0)


def test_reinforce_loss_pulls_towards_positive_advantage():
    logp = torch.tensor([[-1.0]], requires_grad=True)
    loss, _ = reinforce_loss(
        logp, logp.detach(), torch.tensor([1.0]), torch.ones(1, 1), kl_coef=0.0
    )
    loss.backward()
    assert logp.grad.item() < 0


def test_dpo_loss_at_zero_margin_is_log_two():
    z = torch.zeros(3)
    loss, cr, rr = dpo_loss(z, z, z, z, beta=0.1)
    assert loss.tolist() == pytest.approx([math.log(2)] * 3)
    assert cr.sum() == 0 and rr.sum() == 0


def test_dpo_loss_rewards_preferring_chosen():
    better, _, _ = dpo_loss(
        torch.tensor([2.0]), torch.tensor([-2.0]), torch.zeros(1), torch.zeros(1)
    )
    worse, _, _ = dpo_loss(
        torch.tensor([-2.0]), torch.tensor([2.0]), torch.zeros(1), torch.zeros(1)
    )
    assert better < worse


def test_dpo_label_smoothing_bounds():
    with pytest.raises(ValueError):
        dpo_loss(
            torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), label_smoothing=0.5
        )


def test_gae_with_unit_discount_is_return_to_go_minus_value():
    rewards = torch.tensor([[0.0, 0.0, 3.0]])
    values = torch.tensor([[1.0, 1.0, 1.0]])
    mask = torch.ones(1, 3)
    adv, returns = gae(rewards, values, mask, gamma=1.0, lam=1.0)
    assert adv[0].tolist() == pytest.approx([2.0, 2.0, 2.0])
    assert returns[0].tolist() == pytest.approx([3.0, 3.0, 3.0])


def test_gae_ignores_padding():
    rewards = torch.tensor([[0.0, 2.0, 0.0, 0.0]])
    values = torch.tensor([[0.5, 0.5, 9.0, 9.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    adv, _ = gae(rewards, values, mask, gamma=1.0, lam=1.0)
    assert adv[0, 2:].abs().sum() == 0
    assert adv[0, 0].item() == pytest.approx(1.5)


def test_token_rewards_place_reward_on_last_completion_token():
    mask = torch.tensor([[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    zeros = torch.zeros(2, 4)
    out = token_rewards(torch.tensor([5.0, 7.0]), zeros, zeros, mask, kl_coef=0.1)
    assert out[0].tolist() == [0.0, 0.0, 5.0, 0.0]
    assert out[1].abs().sum() == 0


def test_whiten_handles_tiny_masks():
    x = torch.tensor([[3.0, 4.0]])
    assert torch.isfinite(whiten(x, torch.tensor([[1.0, 0.0]]))).all()
    out = whiten(x, torch.ones(1, 2))
    assert out.mean().abs() < 1e-6


def test_value_loss_zero_when_perfect():
    v = torch.tensor([[1.0, 2.0]])
    assert value_loss(v, v, v, torch.ones(1, 2)).item() == 0.0


def test_position_ids_ignore_left_padding():
    mask = torch.tensor([[0, 0, 1, 1, 1]])
    assert position_ids(mask).tolist() == [[0, 0, 0, 1, 2]]


def test_gather_logprobs_matches_log_softmax():
    torch.manual_seed(1)
    logits = torch.randn(2, 5, 11)
    ids = torch.randint(0, 11, (2, 5))
    got = gather_logprobs(logits, ids)
    ref = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    assert got[:, 0].abs().sum() == 0
    assert torch.allclose(got[:, 1:], ref, atol=1e-5)


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(13, 8)
        self.out = torch.nn.Linear(8, 13)

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        class Out:
            pass

        o = Out()
        o.logits = self.out(self.emb(input_ids))
        return o


def test_token_logprobs_and_batched_agree():
    torch.manual_seed(2)
    model = TinyLM()
    ids = torch.randint(0, 13, (5, 6))
    mask = torch.ones_like(ids)
    full = token_logprobs(model, ids, mask)
    chunked = batched_logprobs(model, ids, mask, micro_batch=2)
    assert torch.allclose(full, chunked, atol=1e-6)
    assert not chunked.requires_grad
