"""PPO from scratch (RLVR) on Countdown, v2.
LoRA policy + value head; reference = adapters disabled.
New: adaptive curriculum, k samples/prompt, temperature, entropy bonus, checkpoints, saved eval traces.
"""
import argparse
import json
import os
import random
import time
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from tasks import countdown

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--steps", type=int, default=300)
p.add_argument("--prompts_per_step", type=int, default=32)
p.add_argument("--samples_per_prompt", type=int, default=4)
p.add_argument("--max_new_tokens", type=int, default=256)
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--ppo_epochs", type=int, default=2)
p.add_argument("--mini_bs", type=int, default=32)
p.add_argument("--fwd_chunk", type=int, default=16)
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--vf_lr", type=float, default=2e-4)
p.add_argument("--clip", type=float, default=0.2)
p.add_argument("--vf_clip", type=float, default=0.2)
p.add_argument("--vf_coef", type=float, default=0.5)
p.add_argument("--kl_coef", type=float, default=0.01)
p.add_argument("--ent_coef", type=float, default=0.0)
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--lam", type=float, default=0.95)
p.add_argument("--lora_r", type=int, default=32)
p.add_argument("--curriculum", action="store_true", help="adaptive stages (2,10)->(2,20)->(3,10)->(3,20)")
p.add_argument("--adv_acc", type=float, default=0.5, help="train acc (mean of last 8 steps) to advance stage")
p.add_argument("--min_stage_steps", type=int, default=10)
p.add_argument("--replay", type=float, default=0.5, help="prob. of sampling a prompt from an earlier stage")
p.add_argument("--require_think", action="store_true")
p.add_argument("--start_stage", type=int, default=0)
p.add_argument("--n_nums", type=int, default=3, help="used when no curriculum")
p.add_argument("--max_num", type=int, default=20)
p.add_argument("--eval_every", type=int, default=10)
p.add_argument("--eval_size", type=int, default=128)
p.add_argument("--init", default=None, help="adapter dir to resume from")
p.add_argument("--out", default="ckpt")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--log", default="log.jsonl")
args = p.parse_args()

countdown.REQUIRE_THINK = args.require_think
random.seed(args.seed)
torch.manual_seed(args.seed)
dev = "cuda"
os.makedirs(args.out, exist_ok=True)

tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev)
base.gradient_checkpointing_enable()
base.enable_input_require_grads()
if args.init:
    model = PeftModel.from_pretrained(base, args.init, is_trainable=True)
else:
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, cfg)
for n, prm in model.named_parameters():
    if prm.requires_grad:
        prm.data = prm.data.float()
causal = model.base_model.model
backbone, lm_head = causal.model, causal.lm_head
value_head = nn.Linear(base.config.hidden_size, 1).to(dev)
nn.init.zeros_(value_head.weight); nn.init.zeros_(value_head.bias)
if args.init and os.path.exists(os.path.join(args.init, "value_head.pt")):
    value_head.load_state_dict(torch.load(os.path.join(args.init, "value_head.pt")))

lora_params = [q for q in model.parameters() if q.requires_grad]
opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr},
                         {"params": value_head.parameters(), "lr": args.vf_lr}], weight_decay=0.0)


def forward(ids, mask, P, ent=False):
    """logprobs [B,R], values [B,R], entropy [B,R] (zeros unless ent=True)."""
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = backbone(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state
        h = h[:, P - 1:-1]
        logits = lm_head(h).float()
    lsm = F.log_softmax(logits, -1)
    logp = torch.gather(lsm, 2, ids[:, P:, None]).squeeze(-1)
    values = value_head(h.float()).squeeze(-1)
    entropy = -(lsm.exp() * lsm).sum(-1) if ent else torch.zeros_like(logp)
    return logp, values, entropy


def rollout(problems, greedy=False):
    texts = [tok.apply_chat_template(countdown.build_chat(q), tokenize=False, add_generation_prompt=True)
             for q in problems]
    enc = tok(texts, return_tensors="pt", padding=True).to(dev)
    P = enc.input_ids.shape[1]
    model.eval()
    causal.config.use_cache = True
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = causal.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=not greedy,
                              temperature=1.0 if greedy else args.temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
                              pad_token_id=tok.pad_token_id)
    causal.config.use_cache = False
    resp = out[:, P:]
    is_eos = (resp == tok.eos_token_id) | (resp == tok.convert_tokens_to_ids("<|im_end|>"))
    first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full((len(resp),), resp.shape[1] - 1, device=dev))
    rmask = (torch.arange(resp.shape[1], device=dev)[None] <= first[:, None]).float()
    full_mask = torch.cat([enc.attention_mask, rmask.long()], 1)
    return out, full_mask, rmask, P, tok.batch_decode(resp, skip_special_tokens=True)


def evaluate(problems, step=None, tag="", save=0):
    correct = fmt = 0
    for i in range(0, len(problems), 32):
        chunk = problems[i:i + 32]
        *_, comps = rollout(chunk, greedy=True)
        for j, (c, q) in enumerate(zip(comps, chunk)):
            r, info = countdown.reward(c, q)
            correct += info.get("solved", info["correct"]); fmt += info["format"]
            if save and i == 0 and j < save:
                with open(args.log + ".samples.jsonl", "a") as f:
                    f.write(json.dumps({"step": step, "set": tag, "problem": q, "reward": r, "completion": c}) + "\n")
    return correct / len(problems), fmt / len(problems)


STAGES = [(2, 10), (2, 20), (3, 10), (3, 20)] if args.curriculum else [(args.n_nums, args.max_num)]
stage = args.start_stage


def make_train(stage):
    n, mx = STAGES[stage]
    return countdown.make_dataset(20000, seed=1 + stage, n=n, max_num=mx)


pools = {0: make_train(0)}


def pool(k):
    if k not in pools:
        pools[k] = make_train(k)
    return pools[k]


def sample_prompts(n):
    out = []
    for _ in range(n):
        k = stage if (stage == 0 or random.random() >= args.replay) else random.randrange(stage)
        out.append(random.choice(pool(k)))
    return out

valid3 = countdown.make_dataset(args.eval_size, seed=999, n=3, max_num=20)
valid2 = countdown.make_dataset(args.eval_size, seed=998, n=2, max_num=20)
logf = open(args.log, "w")
recent_acc = deque(maxlen=8)
stage_steps = 0
best = -1.0


def log(d):
    """Full record -> JSONL file; compact human-readable line -> stdout."""
    logf.write(json.dumps(d) + "\n"); logf.flush()
    if "reward" in d:
        line = (f"step {d['step']:>4} st{d['stage']} | R {d['reward']:.3f} acc {d['acc']:.2f} fmt {d['fmt']:.2f} "
                f"len {d['resp_len']:>3.0f} | pg {d['pg']:+.4f} vf {d['vf']:.4f} | kl_ref {d['kl_ref']:.3f} "
                f"approx_kl {d['approx_kl']:.4f} clip {d['clipfrac']:.3f} ev {d['explained_var']:+.2f}"
                + (f" ent {d['entropy']:.2f}" if args.ent_coef > 0 else "") + f" | {d['time']:.0f}s")
    else:
        line = f"step {d['step']:>4} st{d['stage']} |"
    if "eval_acc" in d:
        line += (f"  VALID 3-num acc {d['eval_acc']:.3f} fmt {d['eval_fmt']:.2f}"
                 f" | 2-num acc {d['eval2_acc']:.3f}")
    print(line, flush=True)


def save(name):
    d = os.path.join(args.out, name)
    model.save_pretrained(d)
    torch.save(value_head.state_dict(), os.path.join(d, "value_head.pt"))


a3, f3 = evaluate(valid3, 0, "3num", save=4)
a2, f2 = evaluate(valid2, 0, "2num", save=4)
log({"step": 0, "eval_acc": a3, "eval_fmt": f3, "eval2_acc": a2, "eval2_fmt": f2, "stage": stage})

for step in range(1, args.steps + 1):
    t0 = time.time()
    prompts = sample_prompts(args.prompts_per_step)
    problems = [q for q in prompts for _ in range(args.samples_per_prompt)]
    ids, mask, rmask, P, comps = rollout(problems)
    B, R = rmask.shape

    scores, infos = zip(*[countdown.reward(c, q) for c, q in zip(comps, problems)])
    scores = torch.tensor(scores, device=dev)

    model.eval()
    old_lp, old_v, ref_lp = [], [], []
    with torch.no_grad():
        for i in range(0, B, args.fwd_chunk):
            s = slice(i, i + args.fwd_chunk)
            lp, v, _ = forward(ids[s], mask[s], P)
            old_lp.append(lp); old_v.append(v)
            with model.disable_adapter():
                rl, _, _ = forward(ids[s], mask[s], P)
            ref_lp.append(rl)
    old_lp, old_v, ref_lp = torch.cat(old_lp), torch.cat(old_v), torch.cat(ref_lp)

    kl = (old_lp - ref_lp) * rmask
    rew = -args.kl_coef * kl
    last = rmask.sum(1).long() - 1
    rew[torch.arange(B), last] += scores

    adv = torch.zeros_like(rew)
    gae = torch.zeros(B, device=dev)
    for t in reversed(range(R)):
        nv = old_v[:, t + 1] * rmask[:, t + 1] if t + 1 < R else 0.0
        delta = rew[:, t] + args.gamma * nv - old_v[:, t]
        gae = (delta + args.gamma * args.lam * gae) * rmask[:, t]
        adv[:, t] = gae
    ret = adv + old_v
    m = rmask.bool()
    adv_n = (adv - adv[m].mean()) / (adv[m].std() + 1e-8)

    model.train()
    stats = {"pg": [], "vf": [], "clipfrac": [], "approx_kl": [], "entropy": []}
    for _ in range(args.ppo_epochs):
        perm = torch.randperm(B, device=dev)
        for i in range(0, B, args.mini_bs):
            b = perm[i:i + args.mini_bs]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(b), args.micro_bs):
                bb = b[j:j + args.micro_bs]
                lp, v, ent = forward(ids[bb], mask[bb], P, ent=args.ent_coef > 0)
                mk = rmask[bb]
                ratio = torch.exp(lp - old_lp[bb])
                a = adv_n[bb]
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - args.clip, 1 + args.clip))
                pg = (pg * mk).sum() / mk.sum()
                vc = old_v[bb] + (v - old_v[bb]).clamp(-args.vf_clip, args.vf_clip)
                vf = torch.max((v - ret[bb]) ** 2, (vc - ret[bb]) ** 2)
                vf = 0.5 * (vf * mk).sum() / mk.sum()
                entm = (ent * mk).sum() / mk.sum()
                loss = (pg + args.vf_coef * vf - args.ent_coef * entm) * (len(bb) / len(b))
                loss.backward()
                with torch.no_grad():
                    stats["pg"].append(pg.item()); stats["vf"].append(vf.item()); stats["entropy"].append(entm.item())
                    stats["clipfrac"].append((((ratio - 1).abs() > args.clip).float() * mk).sum().item() / mk.sum().item())
                    stats["approx_kl"].append((((ratio - 1) - (lp - old_lp[bb])) * mk).sum().item() / mk.sum().item())
            torch.nn.utils.clip_grad_norm_(lora_params + list(value_head.parameters()), 1.0)
            opt.step()

    mean = lambda x: sum(x) / len(x)
    ev = 1 - ((ret - old_v)[m].var() / (ret[m].var() + 1e-8)).item()
    acc = mean([i["correct"] for i in infos])
    rec = {"step": step, "stage": stage, "reward": scores.mean().item(), "acc": acc,
           "fmt": mean([i["format"] for i in infos]),
           "kl_ref": (kl.sum() / rmask.sum()).item(), "resp_len": rmask.sum(1).mean().item(),
           "explained_var": ev, "time": time.time() - t0, **{k: mean(v) for k, v in stats.items()}}
    if step % args.eval_every == 0:
        rec["eval_acc"], rec["eval_fmt"] = evaluate(valid3, step, "3num", save=4)
        rec["eval2_acc"], rec["eval2_fmt"] = evaluate(valid2, step, "2num", save=4)
        save("last")
        if rec["eval_acc"] > best:
            best = rec["eval_acc"]; save("best")
    log(rec)

    recent_acc.append(acc)
    stage_steps += 1
    if (args.curriculum and stage < len(STAGES) - 1 and stage_steps >= args.min_stage_steps
            and len(recent_acc) == recent_acc.maxlen and mean(recent_acc) >= args.adv_acc):
        stage += 1; stage_steps = 0; recent_acc.clear()
        print(f"### advance to stage {stage}: {STAGES[stage]}", flush=True)

save("final")
