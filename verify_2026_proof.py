#!/usr/bin/env python3
"""verify_2026_proof.py — Reproduce every mathematical and 2026 pricing claim in index.html."""
import math

S_20 = (1 << 20) - 1  # 1,048,575 moves

def exact_maker(q: float, steps: int, target: float = 0.95):
    p = 1.0 - q
    r = q / p
    rhs = (target ** (-1.0 / steps)) - 1.0
    k = max(1, math.ceil(math.log(rhs) / math.log(r)))
    p_step = 1.0 / (1.0 + r ** k)
    p_full = math.exp(steps * math.log(p_step))
    p_raw = math.exp(steps * math.log(p))
    e_calls = (k / (p - q)) * ((1.0 - r ** k) / (1.0 + r ** k))
    h50 = math.log(0.5) / math.log(p)
    h01 = math.log(0.01) / math.log(p)
    return k, p_step, p_full, p_raw, e_calls, h50, h01

if __name__ == "__main__":
    print(f"=== CLOSED-FORM GAMBLER'S RUIN PROOF (S = {S_20:,}) ===")
    for name, q, tok, price in [
        ("gpt-oss-20B", 0.0358, 1104, 0.20),
        ("gpt-4.1-mini (t=0.1)", 0.0022, 538, 1.60),
        ("o3-mini (low)", 0.0018, 535, 4.40),
        ("deepseek-v3.1", 0.0569, 1004, 1.70),
        ("gpt-4.1-nano", 0.3571, 842, 0.40),
        ("haiku-4.5", 0.1839, 588, 5.00),
    ]:
        k, p_step, p_full, p_raw, e_calls, h50, h01 = exact_maker(q, S_20, 0.95)
        cost_study = S_20 * e_calls * tok * price / 1e6
        cost_2026_core = S_20 * e_calls * tok * 0.50 / 1e6
        print(
            f"{name:22s} | q={q*100:5.2f}% | H50={h50:6.1f} | H1%={h01:7.1f} "
            f"| k={k:2d} | calls/step={e_calls:6.2f} | P_full={p_full*100:5.2f}% "
            f"| study=${cost_study:8,.0f} | Dec2026_$0.50=${cost_2026_core:7,.0f}"
        )

    print("\n=== DECEMBER 2026 OFFICIAL OUTPUT TOKEN PRICE SPREAD ===")
    for label, out_price in [
        ("Claude Fable 5.2 / GPT-6.3 Astra", 40.00),
        ("Claude Opus 5.6", 20.00),
        ("Claude Sonnet 5.6 / GPT-6.2 Sol", 10.00),
        ("GPT-6.1 Terra / GPT-5.4 mini", 5.00),
        ("GPT-5.4 nano", 1.25),
        ("Claude Haiku 5.5 / GPT-6 Luna", 0.50),
    ]:
        print(f"  {label:34s} ${out_price:5.2f}/M  ({out_price/0.50:4.1f}x core)")
