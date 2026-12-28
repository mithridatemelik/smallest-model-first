#!/usr/bin/env python3
"""claude_code_lp_optimizer.py — Exact Linear Programming model router for Claude Code.

Transforms the multiplicative sprint reliability constraint:
    Prod_{i,m} P_clean(i, m)^(N_i * x_{i,m}) >= T_target
into an exact linear inequality via logarithms:
    Sum_{i,m} N_i * (-ln P_clean(i, m)) * x_{i,m} <= -ln(T_target)

Solves for the minimum-cost routing policy x_{i,m} across December 2026
Anthropic API pricing (Haiku 5.5, Sonnet 5.6, Opus 5.6, Fable 5.2).
"""
from __future__ import annotations
import math

# Official Dec 2026 Anthropic API pricing: ($ input / 1M, $ output / 1M)
TIERS = [
    {"id": "haiku",  "name": "Claude Haiku 5.5",  "pin": 0.10, "pout": 0.50},
    {"id": "sonnet", "name": "Claude Sonnet 5.6", "pin": 2.00, "pout": 10.00},
    {"id": "opus",   "name": "Claude Opus 5.6",   "pin": 4.00, "pout": 20.00},
    {"id": "fable",  "name": "Claude Fable 5.2",  "pin": 8.00, "pout": 40.00},
]

# Typical 100-step Claude Code engineering sprint split into 4 verifiable task classes.
# Each entry lists: (steps, avg_in_tok, avg_out_tok, per-tier (effective_calls, step_clean_prob))
# Note: verifiable steps (search/lint/tests) use deterministic compiler/test checks or k=2 voting on Haiku.
SPRINT_CLASSES = [
    {
        "name": "Search, grep, formatting & translation",
        "steps": 45, "tin": 6000, "tout": 800,
        "perf": {
            "haiku":  (2.05, 0.9997),  # k=2 vote / deterministic schema check
            "sonnet": (1.00, 0.9998),
            "opus":   (1.00, 0.9999),
            "fable":  (1.00, 0.99995),
        },
    },
    {
        "name": "Unit tests, type fixes & scoped edits",
        "steps": 30, "tin": 10000, "tout": 1400,
        "perf": {
            "haiku":  (2.40, 0.9992),  # Haiku + pytest/tsc deterministic gate (retry on fail)
            "sonnet": (1.15, 0.9996),
            "opus":   (1.05, 0.9998),
            "fable":  (1.00, 0.9999),
        },
    },
    {
        "name": "Multi-file refactors & bug triage",
        "steps": 18, "tin": 16000, "tout": 2200,
        "perf": {
            "haiku":  (3.20, 0.9880),  # Too noisy on multi-file ambiguity
            "sonnet": (1.35, 0.9991),
            "opus":   (1.10, 0.9997),
            "fable":  (1.00, 0.9999),
        },
    },
    {
        "name": "Architecture, proofs & hard choke-points",
        "steps": 7, "tin": 24000, "tout": 3200,
        "perf": {
            "haiku":  (4.00, 0.9400),
            "sonnet": (2.10, 0.9910),
            "opus":   (1.25, 0.9985),
            "fable":  (1.05, 0.9996),  # Escalated on LEAD choke-points only
        },
    },
]

def step_cost(cls: dict, tier: dict) -> float:
    calls, _ = cls["perf"][tier["id"]]
    return calls * (cls["tin"] * tier["pin"] + cls["tout"] * tier["pout"]) / 1e6

def solve_lp(target_reliability: float = 0.95):
    from scipy.optimize import linprog
    n_c = len(SPRINT_CLASSES)
    n_m = len(TIERS)
    c_obj = []
    risk_row = []
    A_eq = []
    b_eq = []
    for i, cls in enumerate(SPRINT_CLASSES):
        eq = [0.0] * (n_c * n_m)
        for j, tier in enumerate(TIERS):
            idx = i * n_m + j
            sc = step_cost(cls, tier)
            _, p_clean = cls["perf"][tier["id"]]
            c_obj.append(cls["steps"] * sc)
            risk_row.append(cls["steps"] * (-math.log(p_clean)))
            eq[idx] = 1.0
        A_eq.append(eq)
        b_eq.append(1.0)

    res = linprog(
        c=c_obj,
        A_ub=[risk_row],
        b_ub=[-math.log(target_reliability)],
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0.0, 1.0)] * (n_c * n_m),
        method="highs",
    )
    assert res.success, res.message
    return res

if __name__ == "__main__":
    print("=== CLAUDE CODE 100-STEP SPRINT: SINGLE-MODEL BASELINES (DEC 2026 PRICING) ===")
    baselines = {}
    for tier in TIERS:
        tot_cost = sum(cls["steps"] * step_cost(cls, tier) for cls in SPRINT_CLASSES)
        log_rel = sum(cls["steps"] * math.log(cls["perf"][tier["id"]][1]) for cls in SPRINT_CLASSES)
        rel = math.exp(log_rel)
        baselines[tier["id"]] = (tot_cost, rel)
        print(f"  All {tier['name']:18s}: cost=${tot_cost:6.2f}  sprint_reliability={rel*100:5.2f}%")

    print("\n=== EXACT LINEAR PROGRAMMING OPTIMAL ROUTER (TARGET RELIABILITY >= 95.0%) ===")
    res = solve_lp(0.95)
    lp_cost = float(res.fun)
    lp_rel = math.exp(-sum(
        SPRINT_CLASSES[i]["steps"] * (-math.log(SPRINT_CLASSES[i]["perf"][TIERS[j]["id"]][1])) * res.x[i * len(TIERS) + j]
        for i in range(len(SPRINT_CLASSES)) for j in range(len(TIERS))
    ))
    print(f"  LP-Optimal Mixed Router: cost=${lp_cost:6.2f}  sprint_reliability={lp_rel*100:5.2f}%")
    print(f"  Savings vs All-Fable 5.2: {(1 - lp_cost / baselines['fable'][0]) * 100:.1f}%")
    print(f"  Savings vs All-Opus  5.6: {(1 - lp_cost / baselines['opus'][0]) * 100:.1f}%")
    print(f"  Savings vs All-Sonnet5.6: {(1 - lp_cost / baselines['sonnet'][0]) * 100:.1f}%")
    print("\n  Optimal LP Routing Allocation:")
    for i, cls in enumerate(SPRINT_CLASSES):
        alloc = [f"{TIERS[j]['name']} {res.x[i*len(TIERS)+j]*100:.0f}%" for j in range(len(TIERS)) if res.x[i*len(TIERS)+j] > 0.005]
        print(f"    [{cls['steps']:2d} steps] {cls['name']:42s} -> {', '.join(alloc)}")
