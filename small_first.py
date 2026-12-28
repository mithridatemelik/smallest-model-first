#!/usr/bin/env python3
"""small_first.py - do a big task with a small model, one checked step at a time.

The idea: any number can be built from the number one. Here, any task is built
from single small steps. A small, cheap model does every step; each step is
asked again until one answer leads by K votes; a large model is run once on the
same task only as the benchmark.

Two ways to run it:

  1) Simulation, no API keys needed (mock models with error rates you choose):
       python small_first.py --simulate --steps 40 --small-error 0.05 --large-error 0.01

  2) Real models (needs the SDKs and your own API keys in the environment):
       pip install anthropic openai
       export ANTHROPIC_API_KEY=...        # and/or OPENAI_API_KEY=...
       python small_first.py --task "..." --small claude-haiku-5-5 --large claude-fable-5-2

The real-model adapters have NOT been run by the author of this file (no keys
were available). The simulation path has been run and exercises the same
planning, voting and joining code.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass, field

# List prices in US dollars per million tokens: (input, output).
# Read from the providers' pricing pages on 28 Dec 2026. Edit when they change.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.3-astra": (8.00, 40.00),
}


@dataclass
class Usage:
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0

    def cost(self, model_name: str) -> float:
        price_in, price_out = PRICES.get(model_name, (0.0, 0.0))
        return (self.tokens_in * price_in + self.tokens_out * price_out) / 1e6


@dataclass
class Model:
    """Base class. A model answers a prompt and keeps count of what it used."""
    name: str
    usage: Usage = field(default_factory=Usage)

    def ask(self, prompt: str, max_tokens: int = 400) -> str:  # pragma: no cover
        raise NotImplementedError

    def _count(self, tokens_in: int, tokens_out: int) -> None:
        self.usage.calls += 1
        self.usage.tokens_in += tokens_in
        self.usage.tokens_out += tokens_out


class AnthropicModel(Model):
    def __init__(self, name: str):
        super().__init__(name)
        import anthropic  # imported here so the simulation needs no SDK
        self._client = anthropic.Anthropic()

    def ask(self, prompt: str, max_tokens: int = 400) -> str:
        reply = self._client.messages.create(
            model=self.name,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        self._count(reply.usage.input_tokens, reply.usage.output_tokens)
        return "".join(b.text for b in reply.content if getattr(b, "type", "") == "text").strip()


class OpenAIModel(Model):
    def __init__(self, name: str):
        super().__init__(name)
        import openai
        self._client = openai.OpenAI()

    def ask(self, prompt: str, max_tokens: int = 400) -> str:
        reply = self._client.chat.completions.create(
            model=self.name,
            max_completion_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        self._count(reply.usage.prompt_tokens, reply.usage.completion_tokens)
        return (reply.choices[0].message.content or "").strip()


def make_model(name: str) -> Model:
    return AnthropicModel(name) if name.startswith("claude") else OpenAIModel(name)


# --------------------------------------------------------------------------
# The wrapper: plan -> vote on every step -> join
# --------------------------------------------------------------------------

PLAN_PROMPT = """Split the task below into the smallest possible steps.
Each step must be doable on its own in one short answer.
Reply with a JSON array of strings and nothing else.

Task:
{task}"""

STEP_PROMPT = """You are doing ONE small step of a larger task.

Task:
{task}

Results of earlier steps:
{so_far}

This step:
{step}

Reply with only the result of this step."""

JOIN_PROMPT = """Join the step results below into the final answer to the task.
Reply with only the final answer.

Task:
{task}

Step results:
{results}"""


def plan(task: str, planner: Model) -> list[str]:
    """Ask a model to split the task. Falls back to one step per line."""
    raw = planner.ask(PLAN_PROMPT.format(task=task), max_tokens=1500)
    match = re.search(r"\[.*\]", raw, re.S)
    if match:
        try:
            steps = [str(s).strip() for s in json.loads(match.group(0))]
            return [s for s in steps if s]
        except json.JSONDecodeError:
            pass
    return [line.strip(" -*0123456789.") for line in raw.splitlines() if line.strip()]


def normalise(answer: str) -> str:
    return re.sub(r"\s+", " ", answer.strip().lower())


def vote(model: Model, prompt: str, lead: int, max_rounds: int = 60,
         max_chars: int = 2000) -> tuple[str, bool]:
    """Ask again and again until one answer leads the runner-up by `lead` votes.

    Returns (answer, settled). Empty or over-long answers are thrown away
    ("red-flagged") because they tend to be the unreliable ones.
    """
    counts: dict[str, int] = {}
    originals: dict[str, str] = {}
    for _ in range(max_rounds):
        answer = model.ask(prompt)
        if not answer or len(answer) > max_chars:
            continue
        key = normalise(answer)
        counts[key] = counts.get(key, 0) + 1
        originals.setdefault(key, answer)
        ranked = sorted(counts.values(), reverse=True)
        runner_up = ranked[1] if len(ranked) > 1 else 0
        if ranked[0] - runner_up >= lead:
            return originals[max(counts, key=counts.get)], True
    if not counts:
        return "", False
    return originals[max(counts, key=counts.get)], False


def run_small_first(task: str, small: Model, lead: int = 3,
                    planner: Model | None = None, steps: list[str] | None = None,
                    join: bool = True) -> dict:
    """The whole wrapper. `steps` can be given directly to skip planning."""
    if steps is None:
        steps = plan(task, planner or small)
    results: list[str] = []
    unsettled = 0
    for step in steps:
        so_far = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(results)) or "(none yet)"
        answer, settled = vote(small, STEP_PROMPT.format(task=task, so_far=so_far, step=step), lead)
        unsettled += 0 if settled else 1
        results.append(answer)
    if join:
        numbered = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(results))
        final, _ = vote(small, JOIN_PROMPT.format(task=task, results=numbered), lead)
    else:
        final = results[-1] if results else ""
    return {"answer": final, "steps": steps, "results": results, "unsettled_steps": unsettled}


def run_large(task: str, large: Model) -> str:
    """The benchmark: the same task, one call, no wrapper."""
    return large.ask(task, max_tokens=4000)


# --------------------------------------------------------------------------
# Simulation: mock models on a task whose right answer is known
# --------------------------------------------------------------------------

class MockStepModel(Model):
    """A pretend small model. Right with probability 1 - error on each step.

    Simulated task: keep a running total while adding numbers one at a time.
    Wrong answers are spread over a few nearby values, as real slips are.
    """
    def __init__(self, name: str, error: float, rng: random.Random):
        super().__init__(name)
        self.error, self.rng = error, rng

    def ask(self, prompt: str, max_tokens: int = 400) -> str:
        total, number = map(int, re.search(r"ADD (-?\d+) \+ (-?\d+)", prompt).groups())
        right = total + number
        self._count(tokens_in=200, tokens_out=20)
        if self.rng.random() < self.error:
            return str(right + self.rng.choice([-10, -1, 1, 10]))
        return str(right)


def simulate(n_steps: int, small_error: float, large_error: float, lead: int,
             trials: int, small_name: str, large_name: str, seed: int = 1) -> dict:
    rng = random.Random(seed)
    small_ok = large_ok = 0
    small_use, large_use = Usage(), Usage()
    for _ in range(trials):
        numbers = [rng.randint(1, 99) for _ in range(n_steps)]
        truth = sum(numbers)

        # Small model through the wrapper, one addition per step.
        small = MockStepModel(small_name, small_error, rng)
        total = 0
        for number in numbers:
            answer, _ = vote(small, f"ADD {total} + {number}", lead)
            total = int(answer)
        small_ok += total == truth
        small_use.calls += small.usage.calls
        small_use.tokens_in += small.usage.tokens_in
        small_use.tokens_out += small.usage.tokens_out

        # Large model, one call for the whole task. It slips silently on a step
        # with probability large_error, and one slip spoils the answer.
        large_ok += all(rng.random() >= large_error for _ in range(n_steps))
        large_use.calls += 1
        large_use.tokens_in += 150 + 10 * n_steps
        large_use.tokens_out += 30 * n_steps

    return {
        "small": {"right": small_ok / trials, "calls": small_use.calls / trials,
                  "cost": small_use.cost(small_name) / trials},
        "large": {"right": large_ok / trials, "calls": 1.0,
                  "cost": large_use.cost(large_name) / trials},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", help="the task text (real-model mode)")
    ap.add_argument("--small", default="claude-haiku-5-5")
    ap.add_argument("--large", default="claude-fable-5-2")
    ap.add_argument("--planner", help="model that splits the task (default: the small model)")
    ap.add_argument("--lead", type=int, default=3, help="votes an answer must lead by")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--small-error", type=float, default=0.05)
    ap.add_argument("--large-error", type=float, default=0.01)
    ap.add_argument("--trials", type=int, default=2000)
    args = ap.parse_args()

    if args.simulate:
        out = simulate(args.steps, args.small_error, args.large_error, args.lead,
                       args.trials, args.small, args.large)
        print(f"Simulated task: {args.steps} steps, {args.trials} trials, lead by {args.lead}")
        print(f"Assumed error per step: small {args.small_error:.1%}, large {args.large_error:.1%}")
        for label, name in (("small", args.small), ("large", args.large)):
            r = out[label]
            how = "step by step with votes" if label == "small" else "one call"
            print(f"  {name:18s} {how:24s} right {r['right']:6.1%}  "
                  f"calls {r['calls']:7.1f}  cost ${r['cost']:.4f}")
        s, l = out["small"]["cost"], out["large"]["cost"]
        print(f"  small-model run costs {s / l:.1%} of the large-model call" if l else "")
        return

    if not args.task:
        ap.error("give --task for real-model mode, or use --simulate")
    small, large = make_model(args.small), make_model(args.large)
    planner = make_model(args.planner) if args.planner else None
    run = run_small_first(args.task, small, args.lead, planner)
    benchmark = run_large(args.task, large)
    print("=== small model, step by step ===")
    print(run["answer"])
    print(f"[{len(run['steps'])} steps, {run['unsettled_steps']} unsettled, "
          f"{small.usage.calls} calls, ${small.usage.cost(small.name):.4f}]")
    if planner:
        print(f"[planner {planner.name}: ${planner.usage.cost(planner.name):.4f}]")
    print("\n=== large model, one call (benchmark) ===")
    print(benchmark)
    print(f"[1 call, ${large.usage.cost(large.name):.4f}]")


if __name__ == "__main__":
    main()
