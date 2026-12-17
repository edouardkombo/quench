<p align="center"><img src="assets/logo.svg" alt="Quench" width="360"></p>

<p align="center"><b>Know before you train.</b><br>
Quench tells you, in seconds and before you rent a GPU, whether a fine-tuning run is impossible, gameable or pointless.<br>
SFT · DPO · ORPO · KTO · GRPO &nbsp;|&nbsp; LoRA · QLoRA · DoRA · prefix / prompt tuning &nbsp;|&nbsp; verifiable rewards</p>

```bash
git clone https://github.com/edouardkombo/quench && cd quench
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
quench check examples/gsm8k_grpo.yaml     # validate everything, preview the data, no GPU needed
quench train examples/gsm8k_grpo.yaml     # train
```

---

## Know before you train

The most expensive fine-tuning failure is not a crash. It is a run that was doomed before it started and only admits it after eight GPU-hours. Quench checks for the three ways a run is doomed, up front:

| Doomed because… | Command | Why you can trust the answer |
|---|---|---|
| **It cannot fit.** | `quench plan` | Computes a *floor*: weights + gradients + optimizer state, from the model's own `config.json`. Activations only add to it, so if the floor exceeds your card the run is impossible. It cannot raise a false alarm. Parameter counts match published sizes within 1% (tested for Qwen2.5-1.5B, Llama-3.2-3B, Llama-3.1-8B). |
| **The reward can be gamed.** | `quench audit` | Scores empty, spammed and well-formed-but-wrong replies with *your* reward config and flags any that earn a large share of the maximum. |
| **GRPO has nothing to learn from.** | `quench probe` | Samples your actual base model and counts the groups where every completion earns the same reward. Those groups have zero advantage and zero gradient. |

```text
$ quench plan my.yaml --gpu-gib 24 --set adapter.type=none
parameters          1.54 B
trainable           1543.71 M  (100.00%)
memory floor         17.25 GiB

IMPOSSIBLE: the fixed state alone needs 17.3 GiB, the card has 8.0 GiB
```

### Why the probe exists

GRPO scores each completion against the others for the same prompt. If all of them are right, or all wrong, the advantage is exactly zero and that prompt's compute is wasted. This is arithmetic, not folklore: with a pass rate *p* and group size *G*, the chance a group is flat is *p^G + (1−p)^G*.

- Base model solves 90% of prompts, groups of 8: **43% of groups are flat**, even if every prompt were equally easy.
- Real datasets mix easy and hard prompts, which only makes it worse (this follows from convexity, and the test suite checks it). So the pooled figure Quench prints is a *floor* on the waste.

`quench probe` measures the real number on your model and your rewards, then writes a **curriculum**: only the prompts where the model sometimes succeeds and sometimes fails.

```bash
quench probe my.yaml --prompts 128 --out curriculum.jsonl
quench train my.yaml --set data.dataset=json:curriculum.jsonl
```

```text
128 prompts x 8 samples, mean reward 1.412
pass rate 61%
groups with zero learning signal: 71%  (poor)
  already solved 66, hopeless 25, learnable 37
even if every prompt were equally hard, at least 2% of groups of 8 would be flat at this pass rate
training on the 37 learnable prompts only would waste no samples on flat groups: use --out to write them
```

(The sample output above illustrates the format; run it on your own model for real numbers.)

`quench preflight my.yaml` runs the config check, the reward audit and the plan in one go, with a non-zero exit code if anything is wrong, so it can gate CI or a job scheduler.

## The problem

Fine-tuning fails in boring ways, and it usually tells you late:

- A typo in a YAML key is ignored, and you train for six hours on the wrong dataset.
- A library upgrade renames one argument, and the run crashes after the model has already loaded.
- A reward function gives partial credit for *wrong* answers, and the model learns to game it.
- `18.0` is scored as wrong because the label says `18`.
- Loss is computed on the prompt as well as the answer, so you train the model to repeat questions.
- Thirty near-identical `train.py` files drift apart until nobody knows which one is right.

Quench is built around one rule: **a bad run should die in the first second, with a message that tells you how to fix it.**

## What you get

| | |
|---|---|
| **One config, five methods** | `method: sft \| dpo \| orpo \| kto \| grpo`. Same file layout for all of them. |
| **Strict configs** | Unknown keys, wrong types and impossible combinations are rejected with a suggestion (`learning_rte` → *did you mean `learning_rate`?*). |
| **Honest rewards** | Numeric answers are compared exactly (`18`, `18.0`, `1,000`, `$1,000`, `1/2`, `50%`). A wrong answer scores 0, never partial credit. |
| **Completion-only loss** | SFT data is prompt/completion, so gradients only flow through the answer. |
| **Fails early** | `quench check` validates the config, builds every reward, and previews formatted rows before touching a GPU. |
| **Drift-proof trainer layer** | Every argument is checked against the installed TRL; a renamed or removed option is a clear error, not a crash mid-run. |
| **Reward audit** | `quench audit` feeds empty, spammed and well-formed-but-wrong replies to your rewards and flags any that earn a real share of the maximum, before you spend GPU hours on a gameable objective. |
| **Reproducible** | Every run writes `quench_run.json`: resolved config, seed, library versions, CUDA. |
| **A tested core** | Advantage, KL, PPO-clip, GAE and DPO math lives in `quench.algos` as small pure-PyTorch functions with unit tests. |

## Quick start

### 1. Install

Quench needs **Python 3.10 or newer**. Always install it into a virtual environment: recent Debian and Ubuntu releases refuse system-wide `pip install` with an `externally-managed-environment` error, and a venv also keeps PyTorch and TRL versions from clashing with your other projects.

```bash
git clone https://github.com/edouardkombo/quench && cd quench

# 1. create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2. install Quench: the preflight tools only (a few MB, no PyTorch)
pip install -e .
quench plan examples/gsm8k_grpo.yaml --gpu-gib 24     # also: audit, rewards, datasets, doctor

# 3. when you want to train: add the training stack (several GB)
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA version at pytorch.org
pip install -e ".[train]"
pip install -e ".[qlora]"            # optional: 4-bit QLoRA (needs a CUDA GPU)
pip install -e ".[math]"             # optional: symbolic answer checking

quench doctor                        # what Quench sees: GPU, bf16, library versions
```

The `train` extra pins TRL to the 0.25 series and transformers to the 4.x series, the versions Quench's trainer layer was written and tested against. TRL 0.25 does not work with transformers 5. Newer TRL majors change trainer arguments; Quench will refuse to start with a clear message rather than fail mid-run, but they are not supported yet.

The split is deliberate: `plan`, `audit`, `rewards` and `datasets` need nothing heavy, so you can vet a run on a laptop or a small server before installing PyTorch anywhere. `check`, `probe`, `preflight` (its trainer check) and `train` need the training stack and tell you so if it is missing.

**`Disk quota exceeded` during install?** The full CUDA build of PyTorch plus its libraries is several GB, and pip also keeps a download cache and unpacks into `/tmp`. Check `df -h . ~ /tmp` and `quota -s`, then either free space or point everything at a bigger disk:

```bash
export TMPDIR=/path/with/space/tmp PIP_CACHE_DIR=/path/with/space/pip-cache HF_HOME=/path/with/space/hf
python3 -m venv /path/with/space/quench-venv && source /path/with/space/quench-venv/bin/activate
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu   # ~200 MB, CPU only
```

Model weights are large too: `HF_HOME` is where Hugging Face stores them. A machine without a GPU can run every preflight command; it cannot realistically train beyond tiny models.

If `python3 -m venv` fails with `ensurepip is not available`, install the venv package first: `sudo apt install python3-venv`. Re-activate the environment (`source .venv/bin/activate`) in every new terminal before running `quench`.

**`quench: command not found`?** The install did not finish, or the venv is not active. Check in this order:

```bash
python3 --version                    # must be 3.10 or newer; Ubuntu 20.04 ships 3.8
which python pip                     # both must point inside .venv/
pip install -e .                     # read the end of the output: any "ERROR" means it failed
pip show quench-llm                  # prints the package if it is installed
python -m quench rewards             # works even when the `quench` command is not on your PATH
```

If Python is too old, install a newer one (for example `sudo apt install python3.11 python3.11-venv`) and create the venv with `python3.11 -m venv .venv`. Delete a broken `.venv` first with `rm -rf .venv`.

Prefer [uv](https://docs.astral.sh/uv/)? `uv venv && source .venv/bin/activate && uv pip install -e .` does the same.

The project is installed from source. The plain name `quench` is already taken on PyPI by an unrelated project, so a future release would be published as `quench-llm`. The import name and the command stay `quench` either way.

Linux with an NVIDIA GPU is the primary target. Install the CUDA build of PyTorch first if `pip` would otherwise pull a CPU wheel, then install Quench. macOS and Windows work for `quench check` and CPU experiments; QLoRA needs Linux or WSL2.

### 2. Write a config

```yaml
method: grpo

model:
  name: Qwen/Qwen2.5-1.5B-Instruct
  max_seq_length: 1024

adapter:
  type: lora
  r: 16

data:
  dataset: gsm8k
  max_samples: 4000

rewards:
  - {name: answer_correctness, weight: 2.0}
  - {name: reasoning_tags,     weight: 0.5}
  - {name: length_cap,         weight: 0.25, params: {max_chars: 1800}}

train:
  output_dir: outputs/gsm8k-grpo
  learning_rate: 5.0e-6
  batch_size: 2
  grad_accum: 4
  num_generations: 8
```

### 3. Check, then train

```bash
quench check my.yaml                       # no model download
quench train my.yaml
quench train my.yaml --set train.learning_rate=1e-5 --set adapter.type=dora
```

The output directory contains the adapter (or full model), the tokenizer and `quench_run.json`.

## Choosing a method

| Method | Use it when | Data |
|---|---|---|
| `sft` | You have examples of the behaviour you want | prompt + completion |
| `dpo` | You have pairs of better and worse answers | prompt + chosen + rejected |
| `orpo` | Same pairs, but you want one stage with no reference model | prompt + chosen + rejected |
| `kto` | You only have thumbs-up / thumbs-down labels | prompt + completion + label |
| `grpo` | You can *check* an answer by code (math, code, formats) | prompt + reference column |

| Adapter | Memory | Notes |
|---|---|---|
| `none` | highest | full fine-tune |
| `lora` | low | the default |
| `dora` | low | magnitude/direction split, often steadier at small rank |
| `qlora` | lowest | 4-bit NF4 base, requires CUDA + bitsandbytes |
| `p_tuning`, `prefix_tuning` | very low | learned virtual tokens |

## Built-in datasets

```bash
quench datasets
```

`arc`, `triviaqa`, `earnings_call`, `popqa`, `factscore` (SFT), `gsm8k` (GRPO), `ultrafeedback` (DPO/ORPO), `kto_mix` (KTO).

Your own data is one line: `dataset: json:path/to/data.jsonl`. Quench checks that the columns match the method before anything loads.

```jsonl
{"prompt": [{"role": "user", "content": "2+2?"}], "completion": [{"role": "assistant", "content": "4"}]}
```

## Rewards

```bash
quench rewards
```

| Reward | Range | What it does |
|---|---|---|
| `answer_correctness` | 0 / 1 | Final answer equals the reference numerically. Reads `<answer>`, `\boxed{}` or `####`; last one wins. |
| `exact_match` | 0 / 1 | String equality after whitespace and case normalisation. |
| `reasoning_tags` | 0 – 1 | Share of `<reasoning>`/`<answer>` tags that appear exactly once. |
| `think_answer_format` | 0 / 1 | Whole reply is `<think>…</think><answer>…</answer>`. |
| `response_structure` | 0 – 1 | Has a reasoning block and an answer block. |
| `step_format` | 0 – 1 | Numbered or bulleted steps, up to `min_steps`. |
| `multiline` | 0 – 1 | Enough non-empty lines, up to `min_lines`. |
| `length_cap` | −1 – 0 | Penalty for replies beyond `max_chars`. |

Weights in the config become TRL `reward_weights`. Write your own in four lines:

```python
from quench import rewards


@rewards.register("contains_citation")
def contains_citation():
    def fn(prompts, completions, **kwargs):
        return [float("[1]" in c[-1]["content"]) for c in completions]

    fn.__name__ = "contains_citation"
    return fn
```

Then use `- {name: contains_citation}` in any GRPO config.

## Audit your rewards before you train

GRPO optimises whatever you reward. If a reply with empty `<reasoning></reasoning><answer></answer>` tags earns a third of the maximum score, the model will learn to emit empty tags.

```bash
$ quench audit examples/gsm8k_grpo.yaml
ideal reply earns 2.750

empty reply                  0.000      0%
empty tags                   0.500     18%
bullets, no answer           0.250      9%
rambling, no answer         -0.250     -9%
well-formed wrong answer     0.750     27%
```

A probe is flagged `exploitable` when it earns more than 25% of the ideal reply's reward (50% for a well-formed wrong answer, which legitimately collects format credit). The command exits non-zero when anything is flagged, so it can gate a CI job. Pass `--answer` to probe with your own reference value.

The rule of thumb it enforces: format rewards should sum to well under the weight of correctness.

## Config reference

| Section | Keys |
|---|---|
| top level | `method`, `model`, `adapter`, `data`, `train`, `rewards` |
| `model` | `name`, `max_seq_length`, `precision` (`auto`/`bf16`/`fp16`/`fp32`), `trust_remote_code`, `attn_implementation` |
| `adapter` | `type`, `r`, `alpha`, `dropout`, `target_modules`, `num_virtual_tokens` |
| `data` | `dataset`, `subset`, `split`, `eval_split`, `max_samples`, `max_eval_samples` |
| `train` | `output_dir`, `epochs`, `max_steps`, `learning_rate`, `batch_size`, `grad_accum`, `warmup_ratio`, `weight_decay`, `lr_scheduler`, `max_grad_norm`, `logging_steps`, `save_strategy`, `eval_strategy`, `seed`, `gradient_checkpointing`, `report_to`, `resume_from`, `beta`, `packing`, `num_generations`, `max_prompt_length`, `max_completion_length` |
| `rewards[]` | `name`, `weight`, `params` |

`precision: auto` picks bf16 on GPUs that support it, fp16 on other GPUs, fp32 on CPU. Asking for a precision the hardware cannot do is an error, not a silent downgrade.

## Use the math directly

If you are writing your own training loop, the building blocks are importable and have no framework dependency:

```python
from quench.algos import group_advantages, clipped_policy_loss, kl_k3, dpo_loss, gae

advantages, flat_share = group_advantages(rewards, group_size=8)
loss, stats = clipped_policy_loss(logp, old_logp, advantages, mask, clip_eps=0.2)
```

`flat_share` is the fraction of prompts where every sample got the same reward. Those prompts teach nothing; if it is high, your task is too easy or too hard.

## How it is built

```
src/quench/
  config.py      typed, strict config; unknown keys and bad combinations fail here
  data/          dataset registry, brace-safe prompt templates, column validation
  rewards/       numeric parsing, built-in rewards, registry
  algos/         log-probs, advantages, GAE, PPO-clip, DPO, KL (pure PyTorch)
  train/         precision, adapters, TRL bridge, run manifest
  analysis/      memory floor (plan), learning-signal probe and curriculum writer
  cli.py         train · check · preflight · plan · audit · probe · doctor · datasets · rewards
```

## Testing

```bash
pip install -e ".[train,dev]"
pytest
```

The suite runs on CPU in a minute or two. It trains a tiny GPT-2 end to end for SFT (with and without LoRA), DPO and GRPO, builds the trainer configuration for all five methods, and checks the math against hand-computed values.

## Honest limits

- Quench wraps Hugging Face TRL and PEFT for training; it does not replace them. It is verified against **TRL 0.25.1**. Other versions work only if they accept the same arguments, and `quench doctor` warns when yours differs.
- The end-to-end tests use a tiny model on CPU. They prove the wiring, not that your 8B run will converge. Start with `max_samples` small.
- Single-node training. Multi-GPU works through `accelerate launch -m quench.cli train …` but is not covered by the test suite.
- PPO with a learned critic is available as math in `quench.algos`, not as a one-line method.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
