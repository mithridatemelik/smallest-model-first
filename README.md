# Smallest Model First — 2026 Proof & Concentric Observatory

Live interactive observatory: **https://mithridatemelik.github.io/smallest-model-first/**

A single-screen, circle-inside-circle visual proof uniting:
1. **Official December 2026 model output-token price geometry** (`$0.50/M` golden core vs. `$40/M` outer frontier ring — an exact **80×** spread).
2. **Peer-reviewed 2025–2026 long-horizon reliability proofs**:
   - Meyerson et al. (`arXiv:2511.09030`, MAKER): `1,048,575` sequential steps, `0` errors via `gpt-4.1-mini` + `k=3` voting.
   - Shojaee et al. (`arXiv:2506.06941`, Apple ML): Monolithic LRM collapse past ~8 disks (~255 moves).
   - Sinha et al. (`arXiv:2509.09677`, ICLR 2026): Self-conditioning degrades long-horizon execution even with plans given (`432` steps Claude-4 Sonnet; `~2,100` steps GPT-5 Thinking); scaling model size alone does not eliminate self-conditioning.
   - Pushkin & Abbé (`arXiv:2603.06870`, EPFL & Apple ML, Mar 2026): LEAD exposes the no-recovery bottleneck on rare hard atomic steps and resolves it via conditional short lookahead.
3. **Reproducible Python proofs**:
   - `verify_2026_proof.py` — Exact closed-form Gambler's Ruin equations & December 2026 cost tables.
   - `small_first.py`, `check_against_study.py`, `vote_simulation.py` — Full wrapper simulation & voting checks.
