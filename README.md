# nano-rlvr

Tons of fun while writing PPO from scratch to experiment with RLVR on LLMs (Qwen family). Training on the Countdown task: given a list of numbers $x_0, \dots, x_n$ and a target $y$, find arithmetic operators $\alpha_0, \dots, \alpha_{n-1} \in \{+, -, \times, \div\}$ (and parentheses) such that $x_{\pi(0)} \,\alpha_0\, x_{\pi(1)} \,\alpha_1 \cdots \alpha_{n-1}\, x_{\pi(n)} = y$ for some ordering $\pi$ of the numbers, using each number exactly once.

## Results

Qwen2.5-Instruct trained with the same hyperparameters (lr 1e-5, 240 steps, 16 prompts × 8 samples per step, curriculum, max 200 tokens). Accuracy on 512 new 3-number problems that are not in any training pool, greedy:

| model | base | trained |
|---|---|---|
| 0.5B | 2.1% | **21.1%** |
| 1.5B | 16.6% | **51.2%** |
| 3B | 28%¹ | **89.5%** |

¹ with a 1024-token limit, measured on 128 problems; the other base figures use a 200-token limit.

The trained 3B adapter is on Hugging Face: [dnumeroso/qwen2.5-3b-rlvr-countdown](https://huggingface.co/dnumeroso/qwen2.5-3b-rlvr-countdown) (non-commercial, Qwen Research License).

![validation accuracy during training](valid_curves.svg)

The 3B model learned to search inside `<think>`. `[20, 14, 18]` → `108`:

    <think>20 * 14 = 280, 280 / 18 = 15.555... which is not 108. 20 + 14 = 34, 34 * 18 = 612 which is too high. 20 - 14 = 6, 6 * 18 = 108</think>
    <answer>(20 - 14) * 18</answer>

The base model writes a long preamble and, given enough tokens, answers `20 * (14 - 18) + 14 * 6`, which reuses the 14 and uses a 6 that is not available.

## Regression test on the 3B model

Does PPO on Countdown hurt anything else? The same 3B model with the LoRA adapter on (trained) and off (base), on subsets of standard benchmarks (`lm-evaluation-harness`):

| benchmark | n | trained | base |
|---|---|---|---|
| MMLU | ~1425 | 66.1% | 66.0% |
| HellaSwag (acc_norm) | 500 | 65.0% | 65.0% |
| ARC-Challenge (acc_norm) | 500 | 47.8% | 45.6% |
| IFEval (prompt-level strict) | 200 | 56.0% | 55.5% |
| GSM8K (flexible-extract) | 400 | 66.0% | 60.0% |

As you can see, there is no detectable regression (thanks, LoRA and KL term!). Strangely enough, training on Countdown also seems to help on GSM8K.

## Usage

```bash
pip install torch transformers peft accelerate numpy

python ppo.py --model Qwen/Qwen2.5-1.5B-Instruct --curriculum --steps 240 \
  --prompts_per_step 16 --samples_per_prompt 8 --lr 1e-5 --max_new_tokens 200 \
  --eval_size 256 --log run.jsonl --out ckpt

python eval.py Qwen/Qwen2.5-1.5B-Instruct ckpt/final evals/eval_1.5b.json
```

The 3B model on 12 GB needs `--micro_bs 2 --fwd_chunk 4` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Files

| file | |
|---|---|
| `ppo.py` | training loop |
| `tasks/countdown.py` | problem generator and reward |
| `eval.py` | evaluation on problems outside the training pools, base vs trained |
| `evals/` | results of `eval.py` for 0.5B, 1.5B and 3B |
| `valid_curves.svg` | the training curves above |
