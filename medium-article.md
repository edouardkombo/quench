# Your GRPO run was dead before it started

*Most fine-tuning failures are decided in the first five minutes, and nobody checks. I built a tool that does.*

You queue a GRPO run on a rented GPU. Twelve hours and a few hundred dollars later, the reward curve is a flat line, or it climbs beautifully while the model learns to print `<answer></answer>` with nothing inside.

Nothing crashed. Nothing warned you. The run was simply never going to work, and every fact that proved it was available before you spent a cent.

This article is about three of those facts, and a small open-source tool called [Quench](https://github.com/edouardkombo/quench) that reads them for you: **plan** the memory, **audit** the reward, **probe** the signal. The idea fits in four words: *know before you train.*

## 1. The memory estimate everyone does in their head, wrong

"Will 8B fit on my 80 GB card?" Most people answer by feel, then find out at step 1 with an out-of-memory error, or worse, at step 900.

What is knowable in advance is a **floor**: the memory that exists no matter what your batch size is.

- the model weights
- gradients for the trainable parameters
- Adam's two moment buffers for the trainable parameters

Activations, logits and the CUDA context come on top, so the floor is a lower bound. That is the useful property: if the floor already exceeds your card, the answer is *no*, and it is a certain no, not a guess.

And you do not need the card to ask. The GPU size is just a number you pass in, so you can check hardware you have not bought or rented yet. Here is a 7B model, planned on a laptop with no GPU at all:

```
$ quench plan examples/gsm8k_grpo.yaml --gpu-gib 24 \
    --set model.name=Qwen/Qwen2.5-7B-Instruct --set adapter.type=none
parameters          7.62 B
trainable           7615.62 M  (100.00%)
weights              14.19 GiB
trainable state      70.93 GiB  (grads + Adam; adapters add fp32 weights)
memory floor         85.11 GiB

IMPOSSIBLE: the fixed state alone needs 85.1 GiB, the card has 24.0 GiB
```

Full fine-tuning a 7B model needs 85 GiB before a single activation exists. It does not fit on a 24 GiB card, and it does not fit on an 80 GiB one either. Same model with LoRA:

```
$ quench plan examples/gsm8k_grpo.yaml --gpu-gib 24 \
    --set model.name=Qwen/Qwen2.5-7B-Instruct
parameters          7.62 B
trainable           40.37 M  (0.53%)
weights              14.19 GiB
trainable state       0.60 GiB  (grads + Adam; adapters add fp32 weights)
memory floor         14.79 GiB

fixed state uses 62% of 24 GiB; activations decide the rest
```

That fits, with room left for activations. Both answers took about a second and cost nothing. The small example from the config file:

```
$ quench plan examples/gsm8k_grpo.yaml --gpu-gib 24
parameters          1.54 B
trainable           18.46 M  (1.20%)
weights               2.88 GiB
trainable state       0.28 GiB  (grads + Adam; adapters add fp32 weights)
memory floor          3.15 GiB
```

Quench computes the parameter count from the model's published `config.json` alone, without downloading weights. I checked the formulas against instantiated models rather than trusting them: LoRA rank 16 on a 1.5B Qwen-style model comes to exactly 18,464,768 trainable parameters, and the same agreement holds against real Llama and Mistral architectures built with PEFT.

Full fine-tuning an 8B model has a floor of about 89.7 GiB. That is an instant, certain "impossible" on an 80 GB card. You learn it in a second instead of at 3 a.m.

## 2. Your reward function is an instruction manual for cheating

In GRPO the model is not told what you want. It is told what you *score*. Every gap between those two is a place the optimizer will find and live in.

So before training, Quench does something unusual: it attacks your own reward function. It feeds it replies written to cheat (an empty reply, empty tags, a bulleted list with no answer, rambling, a well-formed but wrong answer) and reports how much each one earns relative to the ideal reply.

```
$ quench audit examples/gsm8k_grpo.yaml
ideal reply earns 2.750

empty reply                  0.000      0%
empty tags                   0.500     18%
bullets, no answer           0.250      9%
rambling, no answer         -0.250     -9%
well-formed wrong answer     0.750     27%
```

On the example math config, an answer with empty tags already collects 18% of the maximum reward without solving anything. That is the kind of gap a policy discovers within a few hundred steps. You fix it in your reward config in two minutes, before training, rather than discovering it as a suspiciously good curve.

A few rules baked into the built-in rewards came from this thinking:

- Numeric answers are compared as exact numbers, with no partial credit for being "close". Partial credit for a near miss teaches the model that near misses are fine.
- A format reward only fires on real step markers (`Step 1`, `1.`, `-`), so `**bold**` text and decimals like `3.5` cannot fake structure.

## 3. Half your prompts may carry zero learning signal

This is the one that surprised me most, and it is plain arithmetic.

GRPO samples a group of G completions per prompt and learns from the *differences* between their rewards. If all G completions get the same reward, every advantage is zero and that prompt contributes **nothing**.

If your model solves a prompt with probability p, the chance all G samples agree is:

```
p^G + (1 - p)^G
```

With G = 8:

| model solves it with p = | chance the prompt is wasted |
|---|---|
| 0.02 (almost never) | 85% |
| 0.50 | under 1% |
| 0.90 (almost always) | 43% |

Prompts that are too hard and prompts that are too easy are both dead weight. A dataset where your model sits at the extremes burns compute on gradients of exactly zero. The usual symptom is a loss that barely moves, which people blame on the learning rate.

`quench probe` measures this directly. It samples your actual model on a handful of prompts, computes per-prompt learnability, and tells you whether the dataset is worth training on. It can also write a curriculum file containing only the prompts that carry signal, so you train on those first. One honest caveat: because the formula is convex, averaging over a mixed population gives a *floor* on the wasted fraction, never an overstatement.

## What this is not

I would rather you hear the limits from me.

- The memory number is a floor, not a promise. Activations decide the rest.
- The test suite runs on CPU with tiny GPT-2, Llama and Mistral models, end to end, for SFT, LoRA, DPO and GRPO. I have not validated full-size GPU runs yet, and QLoRA has not been exercised.
- It is pinned to the TRL 0.25 and transformers 4.x series it was verified against. Newer majors are not supported yet.
- The probe's sample output in the README is labelled illustrative. Run it on your own model.

## Try it in two minutes, without a GPU

The preflight tools do not need PyTorch at all, so you can vet a run on a laptop:

```bash
git clone https://github.com/edouardkombo/quench && cd quench
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
quench audit examples/gsm8k_grpo.yaml
quench plan  examples/gsm8k_grpo.yaml --gpu-gib 24
```

When you are ready to train, `pip install -e ".[train]"` adds the training stack.

## Why I think this matters

Fine-tuning tooling has competed on one axis: *how many methods can you launch.* Almost none of it competes on the question that decides whether the run is worth launching. Compute is the expensive part, and checking costs almost nothing.

If you fine-tune models, I would love to know which silent failure cost *you* the most: a reward you later found hackable, a run that never fit, a dataset that did not move the needle. Open an issue, tell me what to detect next, or send a pull request. The check I most want to add is whichever one has already burned someone reading this.

*Quench is MIT licensed. Source: https://github.com/edouardkombo/quench*
