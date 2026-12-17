"""Countdown task: verifiable reward for RLVR.

Given N numbers and a target, the model must write an arithmetic expression that
uses every number exactly once (+ - * / and parentheses) and evaluates to the target.
"""
import random
import re
from collections import Counter

SYSTEM = "You are a helpful assistant. You first think step by step, then give the final answer."

PROMPT = (
    "Using the numbers {nums}, create an equation that equals {target}. "
    "You can use + - * / and parentheses, and each number must be used exactly once. "
    "Show your reasoning in <think> </think> tags, then give only the final equation "
    "in <answer> </answer> tags, for example <answer>(1 + 2) * 3</answer>. "
    "Worked example: numbers [2, 3, 4], target 10 -> <think>2 * 3 = 6, 6 + 4 = 10</think><answer>2 * 3 + 4</answer>. "
    "Write nothing after </answer>."
)

REQUIRE_THINK = False  # if True, reward 1.0 only when a non-trivial <think> block is present
THINK_RE = re.compile(r"<think>(.{20,}?)</think>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
SAFE_RE = re.compile(r"^[\d+\-*/() .]+$")


def make_problem(rng: random.Random, n: int = 3, max_num: int = 20):
    """Build a solvable problem by combining random numbers with random ops."""
    while True:
        nums = [rng.randint(1, max_num) for _ in range(n)]
        val = nums[0]
        ok = True
        for x in nums[1:]:
            op = rng.choice("+-*/")
            if op == "+":
                val += x
            elif op == "-":
                val -= x
            elif op == "*":
                val *= x
            else:
                if val % x:
                    ok = False
                    break
                val //= x
        if ok and 1 <= val <= 200:
            return {"nums": nums, "target": val}


def make_dataset(size: int, seed: int, n: int = 3, max_num: int = 20):
    rng = random.Random(seed)
    return [make_problem(rng, n, max_num) for _ in range(size)]


def build_chat(problem: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": PROMPT.format(nums=problem["nums"], target=problem["target"])},
    ]


def reward(completion: str, problem: dict) -> tuple[float, dict]:
    """1.0 if correct, 0.1 if only well-formed, 0.0 otherwise."""
    info = {"format": False, "correct": False}
    m = ANSWER_RE.findall(completion)
    if not m:
        return 0.0, info
    expr = m[-1].strip()
    info["format"] = True
    if not SAFE_RE.match(expr):
        return 0.1, info
    used = Counter(int(t) for t in re.findall(r"\d+", expr))
    if used != Counter(problem["nums"]):
        return 0.1, info
    try:
        val = eval(expr, {"__builtins__": {}}, {})  # chars restricted by SAFE_RE
    except Exception:
        return 0.1, info
    if abs(val - problem["target"]) < 1e-6:
        info["solved"] = True
        if REQUIRE_THINK and not THINK_RE.search(completion):
            return 0.1, info
        info["correct"] = True
        return 1.0, info
    return 0.1, info
