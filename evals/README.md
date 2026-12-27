# Evaluation & Benchmark Suite

This directory is reserved for **Phase 8** automated evaluations and load benchmarks:

- `golden_queries.json` — 60-query multi-modal evaluation dataset (15 video-only, 15 visual-only, 15 video+PDF, 15 video+GitHub).
- `run_eval.py` — 5-mode retrieval ablation (`vector_only`, `lexical_only`, `visual_only`, `hybrid_rrf`, `hybrid_rrf_rerank`) persisting Recall@5, Visual Recall@5, MRR@10, and p95 latency into `eval_runs`.
- `run_copilot_eval.py` — 30-prompt Citation-Locked Copilot faithfulness suite (including 5 off-topic trap questions) scored by `nli-deberta-v3-small`.
- `k6_search.js` — 50-VU warm search gateway latency load test verifying p95 < 220 ms with Retrieval X-Ray enabled.
