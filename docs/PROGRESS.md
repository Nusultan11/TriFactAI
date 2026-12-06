# TriFact AI — Progress Log

Read relevant sections before stage work ([AGENTS.md](../AGENTS.md)). Add new entries at the top.

## Current State

| Field | Status |
|---|---|
| **Active stage** | **Stage 7 — Generation: Implemented & Cloud-Validated on Zero-Shot Baselines (`2026-12-06`, `$0` USD; `~0.94 h` Kaggle T4 GPU used, `~25.6 / 30.00 h` remaining).** Implemented all Stage 7 modules (`prompt`, `llm_client`, `claims`, `nli` VER-0, `train_llm`, `eval_generation`, `gate`, `dvc.yaml`), completed SFT/eval audit (`reports/stage7/sft_eval_audit.json`), Step 0 Qwen3.5 compatibility check (discovered all 12 attention + Gated DeltaNet + MLP linear targets), full `GEN-0` across 8 models (`Extractive`, `Qwen3-1.7B`, `Qwen3.5-0.8B/2B/4B/9B`), `GEN-Q` (multilingual `kk`/`ru`/`en` `imatrix`, `Q8_0`/`Q5_K_M`/`Q4_K_M` KL divergence vs `BF16`, `llama-bench`, 4-slot `-kvu`, Stage 6 `bge-reranker-v2-m3` RAG integration), 600-claim (`200/lang`) human faithfulness audit packet (`human_verified: false`), and MLflow Registry (`trifact-llm`). Externally blocked per ROADMAP 7.0 / ADR-0012: `GEN-1`..`GEN-3` bf16 LoRA (requires Ampere+ GPU & approved `cloud.budget_usd > 0`), gated NC baselines (`KazLLM-8B`/`Sherkala-8B`), and human adjudication of `data/review/faithfulness_human/to_label.csv`. **Ready for Stage 8 (Evidence Verification) or Stage 7 bf16 LoRA upon budget approval.** |
| **Last completed stage** | Stages 1–3 (closed 2026-11-25 under ADR-0026); Stage 4 (2026-11-20); Stage 5 (2026-11-26); Stage 6 (2026-11-26); Stage 7 — Generation (implementation, Step 0, `GEN-0`, `GEN-Q`, `VER-0`, serving benchmarks complete 2026-12-06; `GEN-1`..`GEN-3` bf16 LoRA & human faithfulness audit preserved as external blockers) |
| **Remote repository** | `origin` → `https://github.com/Nusultan11/TriFactAI` (`main`) |
| **DVC & Google Drive** | `drive_desktop` default locally ([ADR-0024](architecture/adr/0024-google-drive-storage.md)). All DVC-cached objects across `dvc.lock` (updated `build_eval` frozen outputs pushed 2026-11-25), `data/external.dvc`, `data/review.dvc`, and `data/stage3_teacher.dvc` verified in sync on Drive |
| **Raw layer** | 19 sources: 17 HF + Wikidata `20261116` (122,308,973 entities) + Wikipedia wikitext `20261101`; all 584 shards / 270,766,215 rows passed deep verification in Colab CPU (`stage-01-03-3a88f9d273da/raw-integrity.json`, 0 problems) |

## Open Blockers (User Action, Quota, or Budget Required)

1. **Full-scale 35.4M corpus batch jobs (`embed_corpus`, `index_corpus` 10M/35M, carried-forward `annotate_corpus`) & cloud GPU quota (`$0` USD budget):**
   - Verified `2026-11-26`: Kaggle weekly GPU quota is **`0.00 / 30.00 h` remaining** (resets `2026-11-28 00:00 UTC`), Colab free T4 returned `503 Service Unavailable`, and `params.yaml: cloud.budget_usd: 0`.
   - Full 35.4M `embed_corpus` (`BAAI/bge-m3` fp16 dense+sparse at measured `54.64 chunks/s` T4 → ~180 T4 GPU-h), full 35.4M `annotate_corpus` (~8.2 T4 GPU-h NER-only; higher with 5.62M SQLite KB EL), and 10M/35M Qdrant server builds (66.8 GB fp16 vectors + 50 GB payload) exceed free VM RAM/disk/quota and require quota refresh or approved cloud Serving VM / GPU budget. Retrieval remains 100% functional independently of extraction per ADR-0004.
2. **Stage 5 carry-forward human Entity Linking audit (`data/review/linking_human/to_label.csv`, 150 items = 50/lang):**
   - Automated EL metrics remain strictly marked `human_verified: false`; human adjudication of the 150-item packet is still open and unfabricated.
3. **Synthetic QA/query volume deviation (approved deviation):**
   - Retrieval total (`15.05 M`) and silver NER (`5.17 M`) meet ROADMAP targets; synthetic queries (`101,970` vs `3–5 M`) and synthetic QA (`11,015` / SFT `338,688` vs `1–2 M`) are approved deviations under `$0` budget.
4. **Stage 7 bf16 LoRA (`GEN-1`..`GEN-3`), NC gated baselines, & human faithfulness audit (`$0` USD budget):**
   - `GEN-1` (`Qwen3.5-2B` bf16 LoRA), `GEN-2` (mix ablations), and `GEN-3` (size-sweep LoRA) require an Ampere+ GPU (e.g. Colab L4/A100, `sm80+`) and approved `params.yaml: cloud.budget_usd > 0` per ADR-0012 / ADR-0025; Tesla T4 (`sm75`) lacks native bf16 and QLoRA is prohibited for Qwen3.5.
   - Human adjudication of the 600-claim (`200/lang`) Stage 7 faithfulness audit packet (`data/review/faithfulness_human/to_label.csv`, `human_verified: false`) is open and unfabricated per ADR-0022.
   - Gated non-commercial 8B baselines (`KazLLM-8B`, `Sherkala-8B`) were not run on ephemeral Kaggle runtimes (`HF_TOKEN` not transmitted).
5. **Optional MCP servers:**
   - `github` MCP: invalid `Authorization` header (`GITHUB_PERSONAL_ACCESS_TOKEN`).
   - `mlflow` MCP: `127.0.0.1:5000` unreachable locally; cloud MLflow SQLite snapshots are archived on Drive.

## Downstream Notes (Carry Forward)

- `fineweb2_kk` peaks at 5.2 GB RSS with 4 workers due to large input row groups (within `lake.peak_ram_gb: 10`); use `--workers 2` when sharing RAM.
- `multidomain_kk` CSV has 24,883,808 records (HF card/datasets-server show 15.51 M partial count); verified via full `csv_record_count`. Overlaps with FineWeb-2 (CC100, OSCAR, news) → cross-source dedup mandatory.
- `research_only` sources (WikiANN, NEREL, SberQuAD, WikiNEuRal, XNLI, MS MARCO, mMARCO) are train/eval only and propagate `release: false` ([datasets.md §7](research/datasets.md)); `multidomain_kk` is `allowed` with `release: false`.
- Separate KazParC synthetic configs (`sync`, `sync_raw` → `sync_pairs`, `sync_entries`) from human pairs so synthetic rows never enter eval (ADR-0015).
- **Polars memory trap:** filtered Polars views pin underlying string buffers. Subset large corpora via PyArrow key filter (`task_common.rows_with_keys`), not Polars lazy filter/semi-join.
- **Teacher synthetic throughput (ADR-0015, ADR-0020):** `llama.cpp` on 2× T4 achieved ~3.6 tok/s per slot (~56 tok/s total) at ~1,500-token prompts vs. 740 tok/s in short benchmark. Next run: shorten QA evidence, keep numeric passage IDs, measure prefill vs. decode separately.
- **Synthetic QA NLI filter:** scores each claim over 3-sentence passage windows (max over windows, min over claims). `teacher.filters.min_nli_entail: 0.7` is uncalibrated by humans (pass rate: 0.70 at 0.5, 0.58 at 0.7).
- `mDeBERTa-xnli` was trained on XNLI (validation agreement 1.0); treat its `kk` XNLI consistency score with that caveat until Stage 8 independent evaluation.
- XNLI hypothesis-only baseline: `0.52–0.56` vs. `0.33` chance across all languages; compare Stage 8 NLI models against this baseline.
- **EDA downstream rules (`curation.downstream`, Stages 6–7):** exclude `kk` docs with Kazakh-letter share `< 0.05` (1.06% of curated `kk`: broken encoding or `ru`); mask checksum-valid IIN and emails (do not mask phone regex — fires on 45% of `en` wikitext dates/coordinates).
- **Wikidata `kk` gap:** only `0.38%` of entities have `kk` labels (`en`: `76.4%`); `kk` entity linking must leverage `ru`/`en` labels, aliases, and `kkwiki` sitelinks (`task/kb`).
- **Retrieval `kk-kk` shortage:** ~63k pairs; ~97% of cross-lingual pairs are short KazParC sentences rather than passages. Supplement with teacher synthetic queries (Blocker 3) and reweight sources in Stage 6.
- Keep `HF_TOKEN` only in `.env` (never `.env.example`); required for `dvc repro` on gated sets (KazNERD, KazQAD, KazParC), not `dvc pull`.
- **Qwen3.5 (ADR-0012):** bf16 LoRA only (never QLoRA), `vLLM >= 0.17`; verify PEFT + `llama.cpp` compatibility at Stage 7 start.
- Full 35M Qdrant index likely exceeds 15 GB RAM alongside the serving stack; `RET-S` decides Serving VM (ADR-0013). Build vector collections where served to avoid transferring ~72 GB fp16 vectors (ADR-0014).
- **Document processing (ADR-0021):** worker needs Tesseract 5 binary (`TRIFACT_TESSERACT` on Linux) and ~2.1 GB RAM/parser process with Docling; scans/tables take 2–9 s/page on CPU → separate load-test scenario in Stage 9. Verify synthetic benchmark transfer on `real_docs` (≥50 files, Stage 10).
- `chunking.variants` are chosen in Stage 6; `chunk_corpus` currently chunks flat, while `DocumentChunker` respects sections.
- `dvc.yaml` lists `build_eval` outputs individually (`data/eval/{ner,qa,retrieval,nli,review}`) because `data/eval/docproc` belongs to `build_docproc`.

---

## Stage 7 — Generation · Implemented & Cloud-Validated on Zero-Shot Baselines (2026-12-06)

- **Compute & Cost:** Executed Step 0, `GEN-Q`, `GEN-0` (8 models), `VER-0` 3-sentence-window faithfulness, 600-claim audit export, and Stage 6 RAG integration on Kaggle 2× Tesla T4 (`nurs2005/trifact-stage-7-generation-step0-gen-0-gen-q-gpu`, `3,358.6 s` ≈ **`0.94 GPU-h`**, **`$0` USD**; clean Git SHA `78e3a10`). All reports, per-example JSONL traces, `trifact_stage7.db` (MLflow SQLite, `PRAGMA integrity_check: ok`), and 600-claim human audit packet archived on Drive (`workspace-data/stage-07-generation/`) and in `reports/stage7/`.
- **Core implementation (`c2b7647`, `78e3a10`):** Implemented [prompt.py](../src/trifact/generation/prompt.py) (ADR-0023 spotlighting, near-dup dedup, adjacent chunk merge, Qwen3.5 fertility-aware token budgeting, short-ID citation validation, refusal/repetition/think guards), [llm_client.py](../src/trifact/generation/llm_client.py) (`OpenAICompatibleLLMClient` SSE streaming TTFT + `TransformersGenerator` + `GroundedRAGPipeline` integrated with Stage 6 `Retriever`/`Reranker` + `ExtractiveBaselineGenerator`), [claims.py](../src/trifact/verification/claims.py) & [nli.py](../src/trifact/verification/nli.py) (`VER-0` 3-sentence windows per ADR-0022), [train_llm.py](../src/trifact/training/train_llm.py) (Step 0 compat checker, Ampere+ bf16 & `$0` budget guards, assistant-only loss masking, `GEN-2` ablations, resumable checkpoints, SHA-256 adapter manifests), [eval_generation.py](../src/trifact/evaluation/eval_generation.py) (EM/F1/chrF, `VER-0` faithfulness, citation/refusal P/R, error taxonomy, regression suite, cluster paired & multi-seed bootstrap, 200-claim/lang audit export, multilingual `imatrix` builder), [gate.py](../src/trifact/evaluation/gate.py) (`evaluate_generation_gate`), and `dvc.yaml`.
- **SFT & Frozen QA Eval Audit ([sft_eval_audit.json](../reports/stage7/sft_eval_audit.json)):**
  - Frozen `data/eval/qa` (`32,427` rows, `16,777` unique context clusters, 3/3 SHA-256 verified): `kk` 8,909 answerable / 0 unanswerable, `ru` 4,746 / 1, `en` 12,826 / 5,945. Supplemented `kk`/`ru` refusal evaluation with explicitly tagged `distractor_unanswerable` probes.
  - `data/task/sft` (`338,688` rows, `kk 30.00%`, `release: false`, 0 eval leakage): `100.00%` of answerable/cross-lingual rows (`287,885/287,885`) have valid `[chunk_id]` citations; `100.00%` of unanswerable (`50,803`) have empty gold IDs; `prompt_chars_p99 = 5,991`. **Audit finding:** `ru` unanswerable has only `46` rows (all synthetic) vs `35,517` `en` and `15,240` `kk` → added `balanced_unanswerable` ablation mode in `train_llm.py`.
- **Step 0 Qwen3.5 Compatibility Check ([step0_compat.json](../reports/stage7/step0_compat.json)):**
  - Verified `Qwen/Qwen3.5-0.8B` (`763 M` text params) and `Qwen/Qwen3.5-2B` (`1,899 M` text params) on `transformers 5.26.0`, `peft 0.22.0`, `llama.cpp b12032` (CUDA 12.8): `model_type: qwen3_5_text`, `apply_chat_template(..., enable_thinking=False)` supported, 100% `kk`/`ru`/`en` tokenization round-trip.
  - **Linear layer discovery (`named_modules()`):** found **12** linear targets across 6 attention layers (`q/k/v/o_proj`), **18 Gated DeltaNet layers (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`)**, and 24 MLP layers (`gate/up/down_proj`); updated `params.yaml: llm.lora.target_modules`. PEFT LoRA `r=16, alpha=32` (`16.82 M` trainable = `0.8859%` on 2B) achieved **`merge_greedy_exact_match: true`**.
- **`GEN-Q` Quantization, Multilingual `imatrix` & KL Divergence (`Qwen3.5-2B`, [genq_serving_report.json](../reports/stage7/genq_serving_report.json)):**
  - Built balanced `kk`/`ru`/`en` `imatrix` (`120` SFT dev examples, `440.7k` chars, `113.1 s` on T4, `3.90 MB`).

| Quant (`Qwen3.5-2B`) | Size (MB) | `pp512` (tok/s) | `tg128` (tok/s) | Mean KLD vs `BF16` | Overall F1 / chrF | `kk` F1 / chrF | `VER-0` Faith | Cit F1 | Ref F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` (ref) | `3,600.8` | `1,303.6` | `63.5` | `0.000000` | — | — | — | — | — |
| `Q8_0` | `1,918.8` | `2,871.9` | `100.2` | `0.001088` | `0.1829 / 0.2749` | `0.1111 / 0.1715` | `0.1570` | `0.7639` | `0.5120` |
| **`Q5_K_M_imatrix`** | **`1,345.8`** | **`3,081.2`** | **`122.3`** | **`0.011117`** | **`0.1789 / 0.2736`** | **`0.1067 / 0.1770`** | **`0.1547`** | **`0.7847`** | **`0.6179`** |
| `Q4_K_M_imatrix` | `1,215.4` | `3,057.2` | `131.3` | `0.027457` | `0.1648 / 0.2545` | `0.0844 / 0.1413` | `0.1138` | `0.7569` | `0.5857` |

- **`GEN-0` Zero-Shot RAG Evaluation (`253` items: frozen QA + `kk`/`ru` distractor unanswerables + `kk-en`/`en-kk` cross-lingual + non-Wiki conflict probes; [gen0_report.json](../reports/stage7/gen0_report.json)):**

| Model (`llama.cpp b12032`, `-kvu`, non-thinking) | F1 (`kk / ru / en`) | `kk` chrF | `VER-0` Faith (`kk/ru/en`) | Cit F1 (Inv%) | Ref F1 (FalseRef%) | Lang Acc | TTFT p50 | tok/s | VRAM (MB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `ExtractiveBaseline` | `0.142` (`0.073/0.243/0.129`) | `0.132` | `0.527` (`0.51/0.62/0.44`) | `0.752` (`1.3%`) | `0.485` (`20.3%`) | `98.8%` | `1 ms` | — | `0` |
| `Qwen3-1.7B` (`Q4_K_M`, control) | `0.169` (`0.091/0.279/0.159`) | `0.130` | `0.143` (`0.05/0.31/0.01`) | `0.219` (`31.2%`) | `0.553` (`39.1%`) | `87.8%` | `371 ms` | `59.8` | `3,420` |
| `Qwen3.5-0.8B` (`Q4_K_M`) | `0.178` (`0.084/0.268/0.210`) | `0.164` | `0.068` (`0.09/0.10/0.03`) | `0.287` (`8.3%`) | `0.276` (`7.3%`) | `96.1%` | `220 ms` | `89.0` | `2,102` |
| **`Qwen3.5-2B` (`Q5_K_M_imatrix`, local champion)** | `0.179` (`0.107/0.227/0.225`) | `0.177` | `0.155` (`0.14/0.16/0.17`) | `0.785` (`2.4%`) | `0.618` (`12.5%`) | `96.8%` | `337 ms` | `64.8` | `3,782` |
| `Qwen3.5-4B` (`Q4_K_M`) | `0.224` (`0.135/0.332/0.231`) | `0.205` | `0.345` (`0.23/0.46/0.32`) | `0.557` (`9.3%`) | `0.654` (`22.9%`) | `100.0%` | `923 ms` | `25.1` | `5,768` |
| **`Qwen3.5-9B` (`Q4_K_M`, cloud champion)** | **`0.247`** (`0.163/0.358/0.240`) | **`0.247`** | **`0.654`** (`0.64/0.73/0.60`) | **`0.844`** (`0.4%`) | **`0.748`** (`13.5%`) | **`100.0%`** | `1,334 ms` | `17.3` | `8,126` |

  - **Key findings & error analysis:**
    - `Qwen3.5-2B` beats control `Qwen3-1.7B` dramatically on citation adherence (`0.785` vs `0.219` Cit F1; `2.4%` vs `31.2%` invalid citations), `ru` language fidelity (`91.4%` vs `61.7%`), and false refusal (`12.5%` vs `39.1%`).
    - Scaling to `4B` and `9B` yields statistically significant cluster-paired gains on all 3 languages (`9B` vs `2B`: `kk/ru/en` F1 `+7.9/+10.7/+5.9 pp`, `VER-0` Faithfulness `+53.1/+59.1/+52.4 pp`).
    - **Stage 6 RAG & 4-slot `-kvu` serving (`Qwen3.5-2B_Q4_K_M`):** `BAAI/bge-reranker-v2-m3` achieved `100.0%` `gold_reranked_top1_rate` (15/15, `TTFT 367.6 ms`, generate `1,232 ms`); 4-slot `-kvu` reached `109.17 tok/s` aggregate decode.
    - **Zero-shot ceiling vs gate:** Even `Qwen3.5-9B` (`0.654`) is below `promotion.faithfulness_min: 0.85` under uncalibrated `VER-0` (`mDeBERTa-v3-base-xnli`, no `kk` pretraining) — confirming the need for both Stage 7 `GEN-1` bf16 LoRA (once Ampere+ budget is approved) and Stage 8 human-calibrated NLI verification.
    - **Serving recommendation:** `Qwen/Qwen3.5-2B` **`Q5_K_M_imatrix`** (`1.35 GB`, `KLD 0.0111`, `0%` repetition loops, `100%` `kk` lang accuracy, `TTFT 337 ms`) for local 4 GB VRAM reference host (`params.yaml: llm.serve_quant: Q5_K_M`); **`Qwen/Qwen3.5-9B` `Q4_K_M`** (`5.42 GB`, `8.13 GB` VRAM, `0.654` faith, `0.844` cit F1) for Cloud Serving VM (16–24 GB GPU).
- **Human Faithfulness Audit Packet & MLflow Registry:** Exported **600 claims (`200/lang`)** to `data/review/faithfulness_human/to_label.csv` (`human_verified: false`). Registered `trifact-llm` in `trifact_stage7.db` (`champion = v1 Qwen3.5-2B Q5_K_M_imatrix`, `challenger = v2 Qwen3.5-9B Q4_K_M`, atomic rollback verified).

---

## Stage 6 — Retrieval at Scale · Implemented & Cloud-Validated (2026-11-26)

- **Compute & Cost:** Executed `RET-0`..`RET-5` (`nurs2005/trifact-stage6-gpu`, Kaggle 2× T4, `2.34 h`), `RET-6`/`RET-7`/`RET-C`/GPU `embed_corpus` (`nurs2005/trifact-stage6-phase2b`, Kaggle T4), and `RET-S` real Qdrant v1.13.4 server 100k/1M scale ladder (`nurs2005/trifact-stage-6-ret-s-qdrant-1m-scale-ladder-cpu`, Kaggle CPU 4 cores / 31.3 GB RAM, `0.00 h` GPU) at **`$0` USD**. All JSON reports, `trifact_stage6.db` (MLflow SQLite), and `optuna_ret6.db` archived on Drive (`workspace-data/stage-06-retrieval/`) and in `reports/stage6/`.
- **Evaluation integrity & `cluster_id` audit:** Verified frozen `data/eval/retrieval` SHA-256 (`096b28bc65d92d6474c2a2c8b6c438ef`), `33,250` queries (`30,250` `human_verified` + `3,000` `machine_cross_validated`), `35,237` passages (`en` 14,451, `ru` 12,607, `kk` 8,179), `11,662` unique `cluster_id`s with **0 `mt_query` mismatches** and **0 KazQAD parallel cluster splits**. Verified `ranx` parity (`max_abs_diff = 8.33e-5`; `Recall@5`/`Recall@10` `0.000000` diff).
- **Core implementation (`19d0998`, `0bc22a6`):** Implemented [embedder.py](../src/trifact/retrieval/embedder.py) (BGE-M3 dense+sparse, mE5, Qwen3-Embedding MRL, BM25+`kk` stemming), [hybrid.py](../src/trifact/retrieval/hybrid.py) (RRF, DBSF, weighted, ADR-0004 entity soft-boost, adjacent chunk merge), [reranker.py](../src/trifact/retrieval/reranker.py) (BGE cross-encoder, Qwen3-Reranker, Platt calibration), [store.py](../src/trifact/retrieval/store.py) (ADR-0013 two-tier Qdrant `corpus_chunks`/`workspace_chunks`, tenant isolation, atomic alias swap/rollback), [eval_retrieval.py](../src/trifact/evaluation/eval_retrieval.py) (9-dir metrics, provenance/contamination slices, 7-stage miss attribution), [gate.py](../src/trifact/evaluation/gate.py) (retrieval/reranker gate + atomic MLflow/Qdrant promotion & rollback), [embed_corpus.py](../src/trifact/batch/embed_corpus.py), [index_corpus.py](../src/trifact/batch/index_corpus.py), [train_retriever.py](../src/trifact/training/train_retriever.py), and [train_reranker.py](../src/trifact/training/train_reranker.py).
- **`RET-0`..`RET-4` (Full 33,250 frozen queries / 35,237 passages, 9 directions):**

| Exp | Configuration | Macro nDCG@10 | R@5 | R@10 | MRR | Cand R@100 | Worst Dir (Gap) |
|---|---|---:|---:|---:|---:|---:|---|
| `RET-0` | BM25 (raw) | `0.2340` | `0.2502` | `0.3021` | `0.2288` | `0.3996` | `en-ru` (`0.2145`) |
| `RET-0+` | BM25 + `kk` suffix stemmer | `0.2449` | `0.2625` | `0.3138` | `0.2398` | `0.4133` | `en-ru` (`0.2253`) |
| `RET-1` | `multilingual-e5-large-instruct` | `0.4511` | `0.4862` | `0.5627` | `0.4455` | `0.7369` | `kk-en` (`0.4492`) |
| `RET-2` | **`BAAI/bge-m3` dense (Champion)** | **`0.6961`** | **`0.7734`** | `0.8754` | **`0.6692`** | **`0.9731`** | `en-kk` (`0.2186`) |
| `RET-2s` | `BAAI/bge-m3` sparse-only | `0.2892` | `0.3098` | `0.3701` | `0.2814` | `0.4684` | `en-kk` (`0.2655`) |
| `RET-3` | `Qwen3-Embedding-0.6B` (1024 / 512 / 256) | `0.5490 / 0.5370 / 0.5146` | `0.5933` | `0.6988` | `0.5332` | `0.8545` | `kk-en` (`0.3793`) |
| `RET-4` | BGE-M3 + BM25 RRF(`k=60`) / DBSF | `0.4283 / 0.4642` | `0.4359` | `0.6340` | `0.3957` | `0.9604` | `en-kk` (`0.2670`) |
| `RET-4w` | BGE-M3 + BM25 direction-aware weighted | `0.6936` | `0.7716` | **`0.8759`** | `0.6647` | `0.9716` | `en-kk` (`0.2299`) |

  - **Key finding:** ADR-0003 (`BAAI/bge-m3`) wins overwhelmingly (+24.5 pp over `mE5-large-instruct`, +14.7 pp over `Qwen3-Embedding-0.6B`). Equal-weight RRF/DBSF severely hurts cross-lingual pairs (`-20..-27 pp`) because sparse has near-zero cross-script overlap; direction-aware weighting (downweighting sparse on cross-lingual queries) recovers `0.6936` nDCG@10 / `0.8759` R@10.
- **`RET-5` Rerankers (1,800 stratified queries = 200/dir, top-30):**
  - **`BAAI/bge-reranker-v2-m3` (Champion):** macro nDCG@10 **`0.7400`** (**`+4.32 pp`**, CI `[+3.29, +5.42]` vs `RET-4`), R@10 **`0.9002`**, MRR **`0.7133`**, `12.63 ms/pair` (~253 ms/query at top-20 T4). Per-dir nDCG@10: `en-en 0.9095`, `ru-ru 0.8739`, `en-ru 0.8414`, `kk-kk 0.8199`, `kk-ru 0.8162`, `ru-en 0.7578`, `ru-kk 0.5707`, `en-kk 0.5598`, `kk-en 0.5109`. Provenance: `human_verified 0.7363`, `machine_cross_validated 0.7444`. Contamination slice (ADR-0022): `wikipedia 0.8211`, `non_wikipedia_qa 0.6708`.
  - **`Qwen3-Reranker-0.6B` (Negative result):** `0.4792` (`-21.76 pp`, `44.48 ms/pair`, ~3.5× slower) → rejected.
- **`RET-6` & `RET-7` Fine-Tuning (3 seeds `[42, 43, 44]`, 900 stratified queries / 862 clusters):**
  - **`RET-6` (Negative result):** 64-ex sanity check (`0.0114 → 0.0`), positive-aware hard-neg mining (filtered 319 false negatives), Optuna HPO (`lr=1.62e-5, kazparc_cap=0.5`). 3-seed test: `0.6814 ± 0.0039` vs base `0.6976` (**`-1.62 pp`**, CI `[-3.02, -0.54]`, `ru-en` regressed `-4.31 pp`) → **Rejected; retained zero-shot `BAAI/bge-m3` champion**.
  - **`RET-7` (Significant gain; strict gap cap note):** 3-seed listwise fine-tune (`kazparc_cap=0.15`) + validation Platt calibration (`kk a=0.51, ru a=0.61, en a=0.37`): **`0.7437 ± 0.0007`** vs base `0.7312` (**`+1.26 pp`**, CI `[+0.50, +2.02]`, `p=0.002`, **0/9 directions regressed**, `worst_direction_gap` improved `0.2376 → 0.2013`). Note: strict `worst_direction_max_gap <= 0.10` is structurally exceeded by all models due to KazQAD closed-pool cross-lingual `unjudged_top_results`.
- **7-Stage Miss Attribution (`RET-4`, full 33,250 queries):** overall top-10 miss rate **`10.07%`** (`3,347` misses) → `unjudged_top_results` **`57.90%`**, `representation_miss` **`25.87%`** (concentrated in `kk-en`/`en-kk`), `dropped_by_fusion` **`14.85%`**, `demoted_by_reranker` **`1.37%`**.
- **`RET-C` Chunking Optimization (`10,884` long eval docs) & Target 35.4M Corpus Manifest:**
  - Contextual document/section header gives **`+3.64 pp` nDCG@10** (`s350_header 0.6060` vs `s350_noheader 0.5696`; R@10 `0.7180` vs `0.6728`) at zero extra chunks (`1.21 chunks/doc`). `s200_header` (`0.6173`) adds `+77%` chunks (`2.15/doc`); `s512_header` (`0.6073`, `1.04/doc`) risks `kk` truncation. **Selected: `s350` (`350` tokens, `50` overlap, `sections: true`) + `contextual_header: true`.**
  - Reproducible target corpus manifest ([target_35m_manifest.json](../reports/stage6/target_35m_manifest.json)): **137 shards** (`100% wikipedia` + `100% fineweb2_kk kk`, `100% release: true`), `35,524,920` raw → **`35,401,190` post-filter chunks** (`kk 32.62% >= 30%`, `ru 16.19%`, `en 51.18%`).
- **`RET-S` Scale Ladder (Real Qdrant v1.13.4 server, Kaggle CPU 4c / 31.3 GB RAM) & ADR-0013 Serving VM Decision:**
  - **Measured scales (`100k` & `1M`):** Atomic alias switch & rollback verified (`true`). At `100k` (1024-d): `binary` without rescore collapses (`0.041` ANN-vs-exact R@10); `rescore=true, os=3.0` recovers `0.289` (`8.47 ms` p95); `MRL 512-d` reaches `0.372` (`-21%` disk). At **`1M` (1024-d)**: `binary+rescore(os=3)` = `1,422.8 MB` RSS, `3.27 GB` disk, `0.343` R@10, `180.1 ms` p95; **`scalar` int8+rescore(os=2)** = **`1,931.8 MB` RSS, `3.61 GB` disk, `0.820` R@10 (+47.7 pp!), `181.4 ms` p95, `7.29` QPS**.
  - **Unexecuted scales (`10M`, `35M`) — analytical projection anchored to 1M:** `35M × 1024-d` fp16 disk = `66.8 GB` + payload `~50 GB` + indexes = **`~175 GB` NVMe SSD**; RAM: `scalar` int8 (`33.4 GB` vecs + `4.5 GB` HNSW + `6–8 GB` sparse) ≈ **`48–52 GB` RAM**; `binary` (`4.2 GB` vecs + HNSW + sparse) ≈ **`16–20 GB` RAM**.
  - **ADR-0013 Serving VM Decision:** Local 15 GB RAM host serves **up to 1–2M corpus subset** (`scalar` int8 fits 1M in `1.93 GB` RSS) + full `workspace_chunks`. Full **35.4M corpus** requires a **dedicated Cloud Serving VM (64 GB RAM for `scalar` int8 + rescore, ≥250 GB NVMe SSD, 16–24 GB GPU)**.
- **GPU `embed_corpus` pilot:** `BAAI/bge-m3` fp16 dense+sparse on 1,500 real multilingual chunks = **`54.64 chunks/s`** (`0.93%` truncation > 512 tok), idempotent resume **`1/1` shard skipped**.

---

## Stage 5 — Extraction · Finalization Audit & Canonical KB/EL (2026-11-26)

- **Annotation & DVC hardening (`62384dd`):**
  - Switched `annotate_corpus` default backend from rejected `onnx` to eligible `hf` champion (`params.yaml: ner.backend: hf`); `OnnxNERExtractor` now raises `RuntimeError` on `eligible: false` / failed `ner5_report.json` parity gate unless `--allow-unverified-onnx` is explicitly passed.
  - Prevented silent omission of Entity Linking (`--kb-db` required unless `--no-linking`) and calibration (`calibration.json` required unless `--allow-uncalibrated`); enforced ADR-0025 cloud-only guard in both `train_ner.py` and `annotate_corpus.py`.
  - Implemented cryptographic shard-resume integrity (`compute_shard_fingerprint` binding input SHA-256, model/KB/calibration fingerprints, config, output SHA-256, and row count) and `.PILOT.json` isolation so limited `--limit-chunks` runs never write `.SUCCESS.json` or mark full shards complete. Added regression tests for interrupted `.tmp`, corrupted Parquet, changed model/KB/input, pilot isolation, rejected ONNX refusal, and cloud guard.
  - Fixed `eval_ner` CLI to load `--model models/ner` directly for DVC (`dvc.yaml` updated with full Stage 5 deps/params/outs) and fixed `load_eval_ner_rows` to perform proportional source-stratified sampling (`stratify_by_source=True`), resolving the earlier first-1,000 slice bias (`kk` was 100% `kaznerd`, `ru`/`en` were 100% `wikiann`).
- **Canonical Wikidata SQLite KB (`data/task/kb/kb_index.sqlite`, archived on Drive):**
  - Streamed all 211 canonical `entities-*.parquet` shards (`core_only=True`, `min_sitelinks=2`) + `137,291` `kkwiki` title aliases: **5,618,048** typed PER/ORG/LOC entities, **11,092,797** aliases, built in **129.97 s**, peak RSS **1,307.5 MB**, size **1.35 GB** (`label_kk 2.51%`, `label_ru 26.74%`, `label_en 95.36%`).
- **Independent Realistic Context-Based Entity Linking Benchmark (`reports/stage5/linking_canonical_report.json`, `human_verified: false`):**
  - Extracted **900 naturally occurring Wikipedia-context mentions** (`300/lang`: 80 ambiguous, 80 inflected, 50 tail `≤ 5` sitelinks, 30 general, 60 genuine out-of-KB NIL) from `data/raw/wikipedia_wikitext` and exported a 150-item human review packet (`data/review/linking_human/to_label.csv`):
    - `kk`: `candidate_recall@20 = 0.8375` (**`+16.25 pp`** from Kazakh suffix stripping `0.6042 → 0.7667`), `accuracy@1 = 0.7667` (`ambiguous 0.8016`, `inflected 0.6333`, `tail 0.7500`), `nil_rate = 0.1700` (`P=0.6667 / R=0.5667`), `p50 = 2.12 ms` (`198.6 mentions/s`).
    - `ru`: `candidate_recall@20 = 0.6958`, `accuracy@1 = 0.6600` (`ambiguous 0.7021`, `inflected 0.4605`, `tail 0.4340`), `nil_rate = 0.2900` (`P=0.5057 / R=0.7333`), `p50 = 4.96 ms` (`116.5 mentions/s`).
    - `en`: `candidate_recall@20 = 0.7417`, `accuracy@1 = 0.6833` (`ambiguous 0.6397`, `inflected 0.3902`, `tail 0.6892`), `nil_rate = 0.2300` (`P=0.6232 / R=0.7167`), `p50 = 14.45 ms` (`67.0 mentions/s`).
    - Error analysis: `candidate_miss` (`39 kk / 73 ru / 62 en`, mostly piped paraphrases/demonyms and Russian complex inflections) dominates `disambiguation_error` (`5 kk / 13 ru / 16 en`), confirming candidate generation is the primary bottleneck.
- **Cloud GPU Finalization (`nurs2005/trifact-stage5-final` v2 on Kaggle 2× T4, `1.14 h`, `$0` USD; `3.05 / 30.00 h` remaining):**
  - **Reconciled source-stratified aligned `NER-0` vs `NER-1` (`4,500` frozen test sents = `1,500/lang` across ALL 7 sources):**
    - `kk`: `0.3237 → 0.8283` (**`+50.46 pp`**, CI `[+46.62, +54.29]`, `p=0.001`; `kaznerd 0.2930 → 0.8791`, `wikiann 0.5159 → 0.6426`).
    - `ru`: `0.5633 → 0.8257` (**`+26.23 pp`**, CI `[+23.98, +28.71]`, `p=0.001`; `nerel 0.7258 → 0.8647`, `wikiann 0.4214 → 0.7754`, `wikineural 0.6391 → 0.8589`).
    - `en`: `0.5830 → 0.8184` (**`+23.54 pp`**, CI `[+21.18, +25.95]`, `p=0.001`; `wikiann 0.5286 → 0.7311`, `wikineural 0.6254 → 0.9034`).
    - Promotion gate (`NER-1` vs `NER-0`): **PASSED → `NER-1` confirmed as `trifact-ner@champion`**.
  - **Multi-seed `NER-3` (`xlm-roberta-large`, 3 seeds `[42, 43, 44]`, full `56,985` frozen test):** `kk 0.8502 ± 0.0095`, `ru 0.8509 ± 0.0021`, `en 0.8445 ± 0.0022` (`kk +0.34 pp` vs `NER-1`, fails `+3.0 pp` gate at ~3× compute cost → `NER-1` retained).
  - **Multi-seed `NER-4` (`KazNERD-25`, 3 seeds `[42, 43, 44]`, full `11,307` KazNERD `kk` test, 11,268 clusters):**
    - Full 25-class strict micro F1: **`0.9286 ± 0.0025`** (`[0.9291, 0.9308, 0.9258]`).
    - Core-mapped `PER/ORG/LOC` vs unified `NER-1`: `0.9036 → 0.9177 ± 0.0047` (**`+1.41 pp`**, CI `[+0.13, +2.54]`, `p=0.017`; significant on KazNERD `kk`, but `kk`-only and `< +3.0 pp` gate).
    - Neural `DATE` (`NER-4`) vs `RuleBasedDateExtractor`: `0.4992 → 0.9465 ± 0.0039` (**`+44.72 pp`**, CI `[+42.47, +46.97]`, `p=0.001`).
  - **Champion persistence, DVC sync, & fresh cloud recovery:**
    - Verified all 5 champion files SHA-256 (`models/ner/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,calibration.json}`, `temperatures={kk:1.279,ru:1.267,en:1.285}`, `thresholds={kk:0.50,ru:0.45,en:0.50}`); committed `train_ner` + `eval_ner` to `dvc.lock` and pushed `7` objects to `drive_desktop` (`in sync`).
    - Verified clean recovery & multilingual inference in fresh Kaggle CPU VM (`nurs2005/trifact-stage5-recover`, `0` GPU-hours, `recovery_receipt.json`: `5/5` SHA-256 OK, `calibrated: true`, `10/10` exact `kk`/`ru`/`en` mentions).
  - **End-to-end `annotate_corpus` with eligible champion + calibration + DATE + 5.62M Wikidata KB (`reports/stage5/e2e_annotate_with_kb.json`):** `300` multilingual chunks (`100/lang`) → `349` mentions (`PER 104, LOC 129, ORG 61, DATE 55`), `223/294` linked (`75.85%`, `nil_rate 0.2415`), **`9.83 chunks/s` CPU**, peak RSS `2,070.2 MB`, idempotent resume **`3/3` shards skipped** (verified SHA-256 + fingerprint).

---

## Stage 5 — Extraction: Implemented & Cloud-Validated (2026-11-26)

- **Compute & Cost:** Executed all `NER-0`..`NER-5`, Optuna HPO, validation calibration, MLflow Registry, and sharded `annotate_corpus` pilot on free **Colab Tesla T4 (`15,360 MiB VRAM`, `$0` USD)**; runtime terminated immediately after artifact persistence (`5.25 / 30.00 h` Kaggle GPU quota untouched). Artifacts archived on Drive at `workspace-data/stage-05-extraction/` (`mlflow_stage5.db`, `optuna_ner.db`, JSON reports).
- **5.1 Shared evaluation & gate ([stats.py](../src/trifact/evaluation/stats.py), [eval_ner.py](../src/trifact/evaluation/eval_ner.py), [gate.py](../src/trifact/evaluation/gate.py)):** Extracted `bootstrap_ci` from `eval_docproc` (0 regressions); implemented document-cluster (`doc_key`) paired bootstrap, joint seed+cluster multi-seed bootstrap, Holm–Bonferroni, equal-mass ECE/Brier, precision–coverage selection, per-example JSONL traces, `seqeval` strict IOB2 parity verification, unseen-entity F1, span error taxonomy, frozen-eval SHA-256 guard (`a133ea206a9748f1581904093a0ed4d9`), and MLflow Model Registry `challenger`/`champion` promotion + rollback.
- **5.2 NER experiments (`NER-0`..`NER-4`, Colab Tesla T4, fp16 AMP, clean SHA `393015f`):**
  - **Pre-run sanity check:** 64-example overfit loss `3.1541 → 0.3242` (30 steps).
  - **Optuna HPO (6 trials × 2 ep, 12k/lang pilot, TPE + MedianPruner):** selected `lr=4.45e-5`, `warmup_ratio=0.064`, `weight_decay=0.0126`, `batch_size=32` (best val `kk` F1 `0.8458`, Trial 4 pruned).
  - **Frozen test results (strict IOB2 entity F1; `NER-1..3` on full `56,985` sentences; `NER-0` on `3,000`-sent stratified slice; `NER-4` on `11,307` KazNERD `kk` test):**

| Exp | Model & Regime | `kk` Strict F1 | `ru` Strict F1 | `en` Strict F1 | Notes / Gate |
|---|---|---|---|---|---|
| `NER-0` | GLiNER multi v2.1 (zero-shot, 1k/lang) | `0.2731` | `0.4295` | `0.5644` | `24.94 sents/s` T4; `kk` unsupported zero-shot |
| `NER-1` | XLM-R base gold (15k/lang, 3 seeds `[42,43,44]`) | **`0.8468 ± 0.0056`** | `0.8360 ± 0.0018` | `0.8267 ± 0.0037` | Beats `NER-0` (`kk +61.7 pp`, CI `[+56.1,+67.4]`, `p=0.001`) → **Promoted (`champion` v1)** |
| `NER-2` | XLM-R base silver→gold + `-100` cap mask (3 seeds) | `0.8536 ± 0.0067` | `0.8380 ± 0.0016` | `0.8286 ± 0.0010` | **Negative gate result vs `NER-1`:** `kk +0.68 pp` CI `[-0.96, +2.69]` (`p=0.243`) < `+3.0 pp` → **Rejected (`challenger` v2)** |
| `NER-3` | XLM-R large gold (15k/lang, 2 ep, 13.95 GB VRAM) | `0.8429` `[0.806,0.866]` | **`0.8505`** | **`0.8422`** | Cloud ceiling: `+1.45/+1.55 pp` on `ru`/`en`, `68.5 samp/s` (~3× slower), `kk` unseen `0.6712` |
| `NER-4` | XLM-R base `KazNERD-25` (25k `kk` train) | **25-cls `0.9241`** / core **`0.9116`** | — | — | `PER 0.967 / ORG 0.827 / LOC 0.931 / DATE 0.950`; unseen `0.7588` |

- **5.3 DATE extraction ([dates.py](../src/trifact/extraction/dates.py), `reports/dates.json`):** Multilingual regex + optional `dateparser` ISO normalization with exact char offsets. Frozen KazNERD `kk` test (11,307 sents, 2,611 DATE spans): with relative expressions `strict P=0.7673 / R=0.3700 / F1=0.4992` (`partial F1=0.5605`, `ent_type F1=0.6217`); absolute-only `F1=0.1082` (KazNERD labels relative/spelled-out Kazakh dates; `NER-4` neural DATE achieves `0.9498`). Curated synthetic RU/EN reference cases (10 cases, non-benchmark): `1.000 / 1.000`.
- **5.4 Entity Linking ([linking.py](../src/trifact/extraction/linking.py), `reports/linking.json`):** Built 251,011-entity / 377,525-alias SQLite B-tree KB index (`3.15 s`, `44.8 MB`). On inflected KB title benchmark (`225/lang`, `human_verified: false`): Kazakh morphological suffix stripping raised `kk` exact `recall@20` from `0.655 → 0.990` (**`+33.5 pp`**), full pipeline `recall@20 = 1.000`, `accuracy@1 = 1.000`, `nil_rate = 0.1111`, `tail_accuracy@1 = 1.000`. Human-labeled per-language linking sets remain an open external boundary.
- **5.5 Calibration, `NER-5` optimization & promotion:**
  - Validation-only temperature scaling on champion `NER-1`: `T = {kk: 1.2826, ru: 1.2777, en: 1.2832}`; recommended `min_precision=0.85` thresholds `{kk: 0.0, ru: 0.45, en: 0.50}`.
  - **`NER-5` negative result (vocab trim 250k→65k + ONNX dynamic int8):** `kk` (`0.8974 → 0.9075`, pass) and `ru` (`0.7913 → 0.7944`, pass) satisfied `≤ 0.5 pp`, but **`en` dropped `2.97 pp` (`0.7538 → 0.7241`, FAILED gate)** with `1.2×` CPU speedup. Retained fp16/fp32 champion (`trifact-ner@champion = v1`, rollback to v1 verified in MLflow Registry).
- **5.6 Sharded `annotate_corpus` pilot ([annotate_corpus.py](../src/trifact/batch/annotate_corpus.py)):** 3 shards × 500 multilingual chunks (`1,500` chunks): **GPU fp16 = `1,203.2 chunks/s`** (`1,653` mentions, `0` invalid offsets, `3/3` shards skipped on idempotent rerun); **CPU ONNX int8 = `15.73 chunks/s`**. Full 59.63 M-chunk corpus requires ~13.8 T4 GPU-hours (deferred to Stage 6 `RET-S` 35 M subset / quota refresh).

---

## Stage 1–3 · Formal Closure under ADR-0026 (2026-11-25)

- **Protocol accepted ([ADR-0026](architecture/adr/0026-calibrated-human-audit-validation-protocol.md)):** User approved autonomous dual-signal machine cross-validation with report-level human governance (`2026-11-25T21:33:32+05:00`), preserving strict provenance separation (`human_verified: 0` on machine-validated MT rows; `verification_tier` separates `human_verified` gold from `machine_cross_validated` MT). Full report: [final_validation_report.md](../reports/stage-01-03/final_validation_report.md).
- **Systematic judgment defects resolved (`prelabel.py`):** Overrode **52** rubric-contradictory `list_table` / Wikipedia disambiguation lists (`good → bad`, `en` 23 / `kk` 18 / `ru` 11) and **9** dual-langid wrong-language errors in quality; removed **20** ADR-0006 `kk`/`ru` suffix-stripping & whitespace `wrong_span` false positives in silver NER; normalized **95** no-op/trivial eval fixes; audited all **23** digit-mismatch flags and justified `drop = 0` (all 3,500 sources are valid human-authored gold items).
- **Matched estimators & CIs (`human: false`):**
  - Stage 2 kept weighted precision (stratified bootstrap 95% CI): `kk 88.44% [0.8500, 0.9178]`, `ru 94.30% [0.9174, 0.9661]`, `en 87.91% [0.8389, 0.9160]`; `good_lost`: `en 0.44%`, `ru 1.82%`, `kk 13.38%` (3.54 M intentional `<40`-char drops).
  - Stage 3 silver NER (sentence bootstrap 95% CI): `en` P `80.42%` / R `68.09%`, `ru` P `82.18%` / R `71.09%`, `kk` P `73.75%` / R `58.42%`.
  - Stage 3 eval MT & NLI: `2,165 ok` (61.9%), `1,335 fix` (38.1%), `0 drop`.
- **All 4 evaluation suites frozen & verified (`build_eval freeze --machine-validated`):**
  - `eval/ner` (frozen gold, intact) & `eval/qa` (frozen gold, intact).
  - `eval/retrieval` frozen: **33,250** queries (`30,250` `human_verified` + `3,000` `machine_cross_validated`), `cluster_id` 100% populated, SHA-256 `frozen.json`.
  - `eval/nli` frozen: **10,520** pairs (`10,020` `human_verified` + `500` `machine_cross_validated`), `cluster_id` 100% populated, SHA-256 `frozen.json`.
  - `trifact.lake verify --layer eval`: 4/4 OK; `dvc commit -f build_eval && dvc push build_eval data/review.dvc`: 15 files pushed, `drive_desktop` in sync.
- **DVC dependency chain & post-freeze leakage reconciled (2026-11-25):** Restored all canonical Stage 3 task directories (`split`, `build_ner`, `mt@qa`, `build_nli`, `synthetic`, `build_sft`, `build_pairs` — 74 files) from Drive DVC and reconciled `build_eval`, `eval_leakage`, and `task_eda` in `dvc.lock` with **0 hash mismatches** against upstream outputs. Post-freeze `eval_leakage` caught 1 judge rewrite (`kazqad/kk/kazqad/geo0838geo#12902_1_1/mt/en`: `"What is apartheid:"`) colliding with an MS MARCO training query; reverted to faithful `"Apartheid is:"` (exact match for `"Апартеид ол:"`), updated `dataset.yaml` / `frozen.json` SHA-256 (`f5b400da...`), and re-verified **0 unintended overlaps** across all 7 sets (`ner:sentence` 56,985, `qa:query` 32,427, `qa:passage` 16,777, `retrieval:query` 33,250, `retrieval:miracl_passage` 20,528 [`2,431` allowed shared MIRACL], `retrieval:passage` 14,709, `nli:nli` 10,520). Refreshed `task_eda` (`127 s`), pushed `6` updated DVC objects to `drive_desktop` (`in sync`), and archived `eval_leakage.json` + `task.json` on Drive.
- **Verification & Stage 4 intact:** `ruff check`, `ruff format --check`, `mypy src/trifact/core`, `pytest -q` (**204 passed, 1 skipped**), Stage 4 `data/eval/docproc/manifest.yaml` (**323/323** SHA-256 OK), Drive backup tag `stage-01-03-reconciled`, and `5.75 / 30.00 h` Kaggle GPU quota preserved for Stage 5.

---

## Stage 1–3 · Final QA, Machine-Assisted Review & Closure Audit (2026-11-25)

- **5,600 / 5,600 machine-assisted review completed (`human: false`, `$0` USD):** Upgraded [prelabel.py](../src/trifact/evaluation/prelabel.py) to recover truncated teacher-judge JSONs (`143/143` NER + `95/95` eval), prefer revised JSON blocks, sanitize `366` invalid NER judge entries (non-core `EVENT`/`WORK`/`DATE` types, already-marked `missed`, same-type/same-span no-ops, double-counted spans), normalize `75` eval no-op `fix` verdicts to `ok`, and assign traceable `uncertainty` (`low`/`medium`/`high`) + `uncertainty_reasons` across all 3 packets ([prelabel.json](../reports/prelabel.json), [closure_audit.json](../reports/stage-01-03/closure_audit.json)).
- **Upgraded consolidated review package:** Enhanced [review_app.html](../src/trifact/evaluation/review_app.html) and [review_app.py](../src/trifact/evaluation/review_app.py) with uncertainty badges/filters, 1-key recommendation confirmation (`A`), 25-row quick-review table mode (visible rows only, strict human reviewer name enforcement), and consolidated hub `data/review/index.html` synced to Drive (`workspace-data/human-review/index.html`) and DVC (`data/review.dvc`, 8 files pushed, `drive_desktop` in sync).
- **Stage 2 curation audit (`1,500/1,500`, `human: false`):** Stratum-weighted kept precision `kk 91.52%` (CI `[0.8770, 0.9369]`), `ru 96.63%` (`[0.8705, 0.9321]`), `en 91.60%` (`[0.8010, 0.8772]`); false-accept `8.48% / 3.37% / 8.40%`. Estimated `good_lost`: `en 0.57%`, `ru 1.95%`, `kk 13.60%` — `kk` loss is driven by `3.54 M` `<40`-char `cc100`/`leipzig` `too_short` drops (intentionally excluded for RAG chunk viability). Added `preview_truncated_600c` warning on full-doc drop reasons. Decision: keep current Stage 2 thresholds pending human confirmation.
- **Stage 3 silver NER audit (`600/600`, `human: false`):** `en` P `80.42%` `[0.7564, 0.8496]` / R `68.26%` `[0.6347, 0.7263]` (`missed=94`), `ru` P `81.44%` `[0.7625, 0.8622]` / R `70.45%` `[0.6547, 0.7519]` (`missed=97`), `kk` P `68.44%` `[0.6265, 0.7374]` / R `54.21%` `[0.4908, 0.5964]` (`missed=99`, `wrong_span=59` vs `12` en / `16` ru due to Kazakh agglutinative case suffixes on Wikipedia links). Stage 5 recommendations: keep silver→gold curriculum (`NER-2`), apply partial-annotation `-100` masking on unlabeled capitalized tokens, and filter punctuation-only silver spans (`[.|LOC]` artifact detected in `ru`).
- **Stage 3 eval MT & NLI audit (`3,500/3,500`, `human: false`):** Sanitized verdicts: `2,145 ok` (`61.3%`), `1,355 fix` (`38.7%`, all pre-populated), `0 drop`; NLI `nli_kk_given_en_match = 0.9977`. `eval/ner` and `eval/qa` remain frozen & intact (`trifact.lake verify --layer eval`: 4/4 OK); `eval/retrieval` and `eval/nli` remain `candidate` (`0/3,500` human-verified) awaiting human confirmation and `build_eval freeze`. `eval_leakage` = 0 unintended overlaps (`2,431` allowed shared MIRACL passages).
- **Synthetic volume & cloud quota audit:** Reconciled `docs/research/datasets.md §6` to verified counts (`5.17 M` silver NER, `15.05 M` retrieval pairs, `338.7k` SFT, `102.0k` synthetic queries, `11.0k` synthetic QA). Remaining Kaggle GPU quota (`5.75 / 30.00 h`, resets `2026-11-28 00:00 UTC`) is preserved for Stage 5 rather than spent on a `<1%` incremental synthetic run.
- **Stage 4 & repo verification:** `data/eval/docproc/manifest.yaml` passed **323 / 323** SHA-256 checks (`0` mismatches); `ruff check`, `ruff format --check`, `mypy src/trifact/core`, and `pytest -q` (**203 passed, 1 skipped**, including new `tests/evaluation/test_prelabel_and_review.py`) all passed.

---

## Stage 1–3 · Cloud Reconciliation (2026-11-23)

- **NLI QA v4:** `kaggle kernels status nurs2005/trifact-nli-score-qa` reported `COMPLETE`. The explicit version-4 output contained two successful T4 workers and **218,451** scored windows (109,226 in 377.8 s and 109,225 in 411.1 s, $0). An independent recovery matched every score and log SHA-256 against Drive. The staged NLI input had **0 missing IDs, 0 extra IDs, 0 duplicate score IDs, and 0 invalid probabilities**. Input Parquet SHA-256 is `f2aa3aa725bb938ba974738ae89e21195dc8b06660c4d5fae485cd3e14e28c56`.
- **Pinned teacher inputs:** verified second-run receipts (12 query artifacts and 4 QA artifacts), with no ID overlaps across the original and second runs. Raw generations were 12,624 + 20,642 for queries (second run includes judge prompts) and 4,554 + 5,629 for QA. Added `data/stage3_teacher.dvc` (30 files, 94,445,420 bytes, `3b87db61e0dbc7a1b6086b0dc7598db8.dir`), pushed 31 DVC objects to private Drive and confirmed `dvc status --cloud --json` returned `{}`. Canonical synthesis now requires both teacher runs and the exact scored claim windows and model config. These counts describe the input runs.
- **CPU access:** existing Colab `trifact-s13` reported 12,975 MiB RAM and 101 GiB free disk. The approved private Drive DVC store was reachable from the VM over the official Colab SSH relay with a loopback-only DVC endpoint. Colab's interactive Drive mount was still waiting for OAuth when the private relay was qualified. No paid resources were requested.
- **Wikipedia part 4 integrated and recovered:** appended the three Parquet shards produced by Colab to canonical `wikipedia_wikitext` via Drive Desktop and DVC. The updated manifest verifies **24 shards, 2,218,447 rows and 5,376,569,566 bytes of Parquet** under the existing CC BY-SA 4.0/GFDL decision. After copying the finished shards, Windows DVC protected the original manifest from atomic replacement. Unprotecting the working copy allowed the verified append. DVC pushed five objects and checked remote status. A fresh checkout with an empty cache recovered all 25 tracked files from Drive in 34.3 s. Every Parquet SHA-256 and row count passed. The [run and recovery report](../reports/stage-01-03/wikitext.json) records the DVC digest, manifest hash, and saved MLflow run.
- **Cloud staging failure recovered:** the earlier `trifact-s13` Wikipedia run fetched the baseline snapshot but rejected the temporary part 4 copy by SHA-256. The remaining two part 4 files were absent from that temporary VM directory. Canonical Drive artifacts passed the independent recovery above. The NER runtime switched to the published canonical DVC input and retained the failed Colab log separately.
- **Synthetic execution attempt:** `trifact-synth-reconcile` restored the verified language-ID model and the versioned teacher bundle. Over the HTTP remote, the combined DVC pull omitted the older external bundle and the granular chunk manifest, so `synthetic_queries` exited before building. Its failed summary was retained on Drive in `workspace-data/stage-01-03-reconcile/2026-11-23-cloud`. Pulling the granular manifest on its own recovered that file. The runner now restores these three targets separately.
- **Synthetic datasets rebuilt on Colab CPU (`6bbf6db`, 153.6 s, $0):** kept **101,970 queries** (kk 34,123, ru 33,954, en 33,893) and **11,015 QA** (kk 7,385, ru 1,908, en 1,722). Exact NLI input content and model config matched the scored run, and QA dropped 5,889 of 16,904 pre-NLI candidates at the configured threshold. Both datasets passed deep shard and duplicate-ID verification. DVC pushed and verified 9 objects per dataset. Both datasets have `release: false` through the corpus license lineage. The [run report](../reports/stage-01-03/synthetic.json) records all drops. Drive holds the checked MLflow SQLite snapshot with three `FINISHED` runs and the two dataset manifests. Synthetic volumes remain below ROADMAP targets.
- **NER isolation audit:** the historical gold set has 36 Russian training rows and 6 Russian validation rows whose normalized sentences also occur in frozen NER eval. Kazakh and English had zero overlaps. The gold builder now quarantines matching training and validation sentences against its test split and reports the drops by language and source.
- **SFT execution attempt:** the standard DVC command reached manifest creation after producing the examples, then failed because the relative `--synthetic` path was compared against the absolute lake root. The shared task manifest helper now records workspace-relative dependencies correctly for both retrieval and SFT. The failed attempt produced no published SFT pointer.
- **SFT rebuilt on Colab CPU (`e8ac61f`, 395.5 s, 8,687 MiB peak RSS, $0):** **338,688** examples (kk 101,604, ru 72,707, en 164,377), including 8,852 from the finalized synthetic QA input. The builder dropped 57 exact eval-query matches and 1,554 examples with matching eval evidence. A separate scan of every SFT example found zero remaining exact normalized query or evidence overlaps with QA and retrieval eval. The dataset passed deep validation and DVC synchronization (`9179c88d01b9d538b4049af6d164f655.dir`); it has `release: false`. The [run report](../reports/stage-01-03/sft.json) records the actual distribution. The Drive MLflow snapshot contains the `FINISHED` run `a5442b9292664dfaa483a0eb50b6a434`.
- **NER rebuilt on Colab CPU (`e436a12`, 16,538.3 s, 5,250.6 MiB peak RSS, $0):** **5,165,148** silver train sentences (`kk`: 229,625, `ru`: 2,808,079, `en`: 2,127,444 — exceeds 5M Stage 3 target) + **323,391** gold train + **55,534** gold validation (dropped 42 Russian gold test copies: 34 `nerel` train, 6 `nerel` val, 2 `wikineural` train). Independent audit verified **0** exact eval overlaps across all splits vs. 56,985 frozen eval rows; `release: false`. Pushed & verified on Drive (`cf5eb51`); [run report](../reports/stage-01-03/ner.json).
- **Retrieval, leakage check, and task EDA rebuilt on Colab CPU (`3cf9cb4`, 3,458.0 s total, $0):**
  - `build_pairs`: **15,052,287** retrieval pairs across all 9 directions (`kk-kk`: 86,566, `en-en`: 705,105, `ru-ru`: 959,683, cross-lingual `en-kk`: 2,232,370, `en-ru`: 2,190,526, `kk-en`: 2,271,958, `kk-ru`: 2,192,479, `ru-en`: 2,227,924, `ru-kk`: 2,185,676), dropping 237 eval-query overlaps (`ms_marco`: 85, `mmarco_ru`: 56, `miracl`: 22, `qa`: 64, `kazparc`: 8, `synthetic`: 2). Prior concurrent run OOM-killed (`-9`) during `kazparc` while sharing RAM with `build_ner` and MLflow Huey workers; running sequentially with `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` succeeded cleanly.
  - `eval_leakage`: **0 unintended overlaps** across all 7 required sets (`ner:sentence` 56,985, `qa:query` 32,427, `qa:passage` 16,777, `retrieval:query` 38,640, `retrieval:passage` 14,709, `retrieval:miracl_passage` 20,528 [2,431 allowed shared MIRACL], `nli:nli` 12,670; 431.8 s, 2,327 MiB peak RSS).
  - `task_eda`: passed in 323.1 s at **3,158.0 MiB** peak RSS (<10 GiB ceiling). All 61 DVC objects across `build_ner`, `build_pairs`, `build_sft`, `task_eda` verified on Drive (`cf5eb51`); [run report](../reports/stage-01-03/train_and_eval.json).
- **Full-scale cloud EDA completed on Colab CPU (`88c6897`, `bc0df99`, `$0` USD, 2026-11-25):**
  - Added resumable per-shard Drive checkpointing (`TRIFACT_EDA_SHARD_CACHE`, `88c6897`), bounded `vocab_sample` n-gram Counter memory + streaming `n_unique` in `finalize()` (`bc0df99`, fixing `-9` OOM during `eda@raw` finalize), `MPLBACKEND=Agg` before `matplotlib` import in `eda_report.py`, and manifest pull before `corpus_stats` in `--eda-free-disk`.
  - All 4 layers passed under the **10 GiB (`10,240 MiB`)** ceiling and pushed to Drive DVC:
    - `eda@entities`: 1 profile, 140.5 s, **4,043.1 MiB** peak RSS
    - `eda@raw`: 41 profiles (376/376 shards), 569.3 s (cached resume), **5,668.4 MiB** peak RSS (down from 10,513 MiB)
    - `eda@clean`: 14 profiles (359/359 shards), 340.2 s (cached resume), **3,098.9 MiB** peak RSS
    - `eda@curated`: 12 profiles (804/804 shards), 2,233.9 s (195 cached + 609 scanned), **10,190.5 MiB** peak RSS (down from 11,200 MiB)
  - `corpus_stats`: completed on full `curated/corpus` (22,226.5 s, `partial: false`, fertility for `xlmr`/`qwen3`/`qwen3_5`, `textdetox/bert-multilingual-toxicity-classifier` at 1.1 docs/s; note: `chars`/`words` sums in `by_lang` overflow `Int32` — use `eda@curated` for exact 64-bit sums).
  - `eda_report`: generated `reports/eda/report.md`, **89 findings**, and **43 figures**, pushed to Drive DVC, logged to MLflow & snapshotted (`57706a564d31-1795614037401597895.db`). Terminated `trifact-eda5` immediately after verification. Full Drive audit confirmed **3,307 / 3,307 (100%)** DVC-cached objects intact; [run report](../reports/stage-01-03/eda.json).
- **Human review:** reused the existing Drive packets in `workspace-data/human-review`. They contain machine suggestions for 1,500/1,500 curation, 457/600 silver NER and 3,403/3,500 eval items, respectively. Human verification remains required as described above.

## Stage 1–4 · Storage Repair, EDA Fix & Verification (2026-11-23)

- **Stage 1 & 4 Drive DVC cache repair:** Discovered that Google Drive had appended a spurious `.pdf` extension to **105** extensionless DVC cache files under `TrifactAI/dvc/files/md5/`, causing `dvc pull data/eval/docproc` to fail on 105 files (`[WinError 2]`). Stripped the `.pdf` suffix from all 105 objects and audited **3,274 / 3,274 (100%)** DVC-cached objects referenced by `dvc.lock`, `data/external.dvc`, and `data/review.dvc` on Drive (the 4 uncached outputs are `{cache: false}` JSON reports archived in `workspace-data/files/reports/`).
- **Stage 1 cloud integrity confirmed:** Audited Colab CPU verification log `workspace-data/colab-validation/stage-01-03-3a88f9d273da/raw-integrity.json` — all **19 raw sources, 584 shards, 270,766,215 rows** passed deep verification with **0 problems** (2,457.2 s). `ruwiki` part 4 (added to `params.yaml` in `febc68c`) remains queued for cloud CPU `wikitext` execution once Colab Drive OAuth is authorized.
- **Stage 2 EDA memory ceiling fixed (`7d9a4f6`):** Updated [eda.py](../src/trifact/data/eda.py) to merge shard profiles incrementally (`accumulate()`) instead of buffering all shard dicts in driver RAM, reduced `BATCH_BYTES` (`32 MiB → 16 MiB`), added `gc.collect()` per shard, and capped default workers to `min(curation.workers, 2)` to stay within `lake.peak_ram_gb: 10` and 12.67 GB Colab CPU RAM. Added regression test in [test_eda.py](../tests/data/test_eda.py).
- **Stage 3 eval & synthetic QA NLI:** Verified `data/eval/{ner,qa,retrieval,nli}` via `trifact.lake verify --layer eval` (4/4 OK) and `build_eval status` (`ner` and `qa` frozen & intact; `retrieval` 8,390 and `nli` 2,650 `needs_review` intact as `candidate`; `sheet-01.csv` `0 / 3,500` human-verified). Queued Kaggle 2× T4 job `nurs2005/trifact-nli-score-qa` v4 (`$0` USD, within `7.76 / 30.00 h` free quota) to score claim pairs of the combined 16,904 synthetic QA candidates (`stage-01-03-2026d1dadd71/candidate-qa/nli-input`).
- **Stage 1 `ruwiki` part 4 acquired on Colab CPU (`trifact-wt4`, `$0` USD):** Downloaded `ruwiki-20261101-pages-articles4.xml-p2198270p3698269.bz2` (774.2 MB, Wikimedia SHA-1 verified) and parsed **322,989 articles + 265,322 redirects** into 3 Parquet shards (`ru/part-004-00.parquet` 540.6 MB, `ru/part-004-01.parquet` 367.8 MB, `ru/redirects-004-00.parquet` 7.6 MB) in **699.9 s** at **612.8 MB peak RSS**. Verified SHA-256 on Drive (`workspace-data/wikitext-part4/`) and terminated `trifact-wt4`.
- **Turnkey cloud CPU runner (`40e5b70`):** Added [cloud_run_stages_1_3.py](../scripts/cloud_run_stages_1_3.py) to execute `wikitext_merge` → `build_ner` (>5M silver NER) → `synthetic` (combined queries2 + qa2/NLI) → `train_and_eval` (`build_pairs`, `build_sft`, `eval_leakage`, `task_eda`) → `eda_rss_check` (`entities` + `curated` <10 GiB RSS) with automatic Drive DVC push and atomic MLflow SQLite snapshots once Colab Drive OAuth is authorized.
- **Human-review workflow verified (`workspace-data/human-review/`):** All 3 packets have standalone interactive `review.html` UIs + `machine_labels.csv` with Qwen3.5-35B-A3B judge suggestions, independent signals, and disagreement triage (`stage-2-quality`: 1,500 rows, 1,428 agree, 420 priority-1; `stage-3-silver-ner`: 600 rows, 335 agree, 549 priority-1; `stage-3-eval`: 3,500 rows, 2,220 agree, 1,716 priority-1).
- **Stage 4 verified end-to-end:** Clean `dvc pull data/eval/docproc` restored all **324 files**; **323 / 323** SHA-256 hashes in `data/eval/docproc/manifest.yaml` passed (`0` mismatches); **57 / 57** `tests/ingestion` + `tests/evaluation/test_eval_docproc.py` passed (1 skipped); **17 / 17** live hostile-file robustness checks passed through `SafeParser` (`restarts=0`).

---

## Stage 1–3 · Cloud Requalification (2026-11-22)

- **Colab CPU verification:** Restored `data/review.dvc` (9 files), `data/external.dvc` (242 files), `lid.176` with SHA-256 check, and Git bundle (`32bc2a6`) from Drive in a clean VM. Clean `dvc status` (local + remote). Receipt: `workspace-data/colab-recovery/02a36f308d6d4126b9c1ca9e6f567ce3.json` (174.5 s).
- **Stage 2–3 pilots (`workspace-data/colab-validation/stage-01-03-2026d1dadd71`):** raw EDA on NEREL (3 profiles, 0.7 s, peak RSS 312.4 MiB); QA import of both teacher runs yielded 16,904 pre-NLI candidates; MLflow snapshot contains 2 runs. Fixed retrieval import Polars expression context bug and added regression test for both query types.
- Added [notebooks/cloud_stages.ipynb](../notebooks/cloud_stages.ipynb) for pinned Git checkout, verified Drive DVC mount, CPU/GPU stages, and MLflow snapshots. Colab L4 and full independent cloud restore remain open; no stored datasets or DVC pointers were altered.
- **Stage 1 audit:** Verified 19 `source.yaml` manifests + MD5s, licenses, row checks, and 584 Parquet shard sizes on mounted Drive; HF confirmed 17 pinned revisions; Wikimedia returned HTTP 200 on dump/checksum/mirror/9 wikitext HEADs. Full shard re-hashing in an independent cloud VM remains open. `lid.176` reconstructed from 2 parts with exact SHA-256 match.
- **Stage 2 audit:** Located raw/clean/curated/entities EDA outputs on Drive (41/14/12/1 profiles); recorded raw/curated peak RSS 10,513 / 11,200 MiB (>10 GiB). Updated `dvc.yaml` so each EDA layer receives only its input. Cloud rerun and human review remain open.
- **Stage 3 audit:** Duplicate verdicts block eval freeze; leakage check fails on non-zero overlap outside shared MIRACL passage pool; historical 198 retrieval query overlaps require re-check after train rebuild.
- **Kaggle 2× T4 outputs archived on Drive (`workspace-data/kaggle`):** v1 `trifact-teacher-queries2` (15,042 retrieval + 5,600 judge outputs / 65,600 prompts, 0.524 req/s, 270 length-truncated) and `trifact-teacher-qa2` (5,629 QA outputs / 24,000 prompts, 0.142 req/s, 210 length-truncated). Parquet row counts and IDs verified; raw outputs awaiting import/filtering. Separate NLI pilot (512 pairs) submitted as v1 (`nurs2005/trifact-cloud-nli-pilot`).
- **Assisted review packets:** Private Drive folder holds raw sheets, `review.html`, and `machine_labels.csv` (judge v1 suggestions: 1,500/1,500 docs, 3,403/3,500 eval items, 457/600 silver NER). No accepted human verdicts yet.
- Uploading prompt metadata as a new private Kaggle dataset was blocked by automated permissions check; import bundles remain available on Drive for Colab.

---

## Architecture & Stage Alignment Review (2026-11-21)

Audited docs against `.agents/skills`; Stage 1–4 code, data, and `dvc status` unchanged.

| Gap | Resolution |
|---|---|
| `faithfulness` in LLM gate undefined | [ADR-0022](architecture/adr/0022-evaluation-protocol.md): verifier-supported claim share + human audit (`verification.faithfulness_audit_claims`) |
| Example-level bootstrap on dependent items | ADR-0022: cluster paired bootstrap with joint seed resampling |
| No LLM-judge or contamination rules | ADR-0022: human-calibrated judge only; non-Wikipedia & `real_docs` slices |
| Prompt injection unspecified/unmeasured | [ADR-0023](architecture/adr/0023-untrusted-evidence-in-prompts.md): spotlighting, independent output checks, attack suite, `promotion.e2e_injection_no_worse` |
| Missing Verification gate thresholds | Added `verification_contradicted_precision_min`, `verification_ece_max` (starter values) |
| Gate numbers duplicated in `01-architecture.md §10` | Replaced with `params.yaml: promotion` key references |
| Stages 5–10 lacked per-stage diagnostics | Added candidate recall, ANN vs. exact (`RET-S`), `RET-C`, adapter regressions, system-answer verifier test, e2e traces, drift, `real_docs` |
| bf16 LoRA incompatible with Kaggle T4 at $0 budget | Added ROADMAP 7.0 precondition and `01-architecture.md §17` risk |
| VLM-OCR & claim-verifier facts lived in skills | Moved to `models.md §5, §6.4` and `datasets.md §8` |

C4 model (`workspace.dsl`) unchanged.

---

## Agent Skills Library (2026-11-21; modernized 2026-11-23)

- Built 11 domain skills under [.agents/skills/](../.agents/skills/README.md) (`trifact-{data-pipeline,eda,document-processing,ner-linking,training-hpo,retrieval,rag-pipeline,llm-finetuning,verification,evaluation,mlops}`) following `agentskills.io`.
- Historical note: initially mirrored to `.claude/skills/` via `scripts/sync_skills.py` and verified in Codex (`codex-cli 0.144.0`, 18/18 routing accuracy) and Claude Code desktop. On 2026-11-23 (`4bc2093`), `CLAUDE.md`, `.claude/skills/`, and `scripts/sync_skills.py` were removed so `.agents/skills/` is the single canonical directory.
- Fixed stale docstrings in `train_llm`, `llm_client` (ADR-0012), and `retrieval.store` (ADR-0013).

---

## Stage 3 — Task Datasets: Stopped (2026-11-21)

All work independent of human labels and Kaggle quota is built, verified, and logged in DVC/MLflow. Stopped on Blockers 1 & 3 (`retrieval`/`nli` eval unfrozen, 600 silver NER sentences unreviewed, teacher synthetic below target).

**Completed**
- **3.1 NER** ([build_ner.py](../src/trifact/data/build_ner.py), [build_kb.py](../src/trifact/data/build_kb.py)): mapped KazNERD, WikiANN, WikiNEuRal, NEREL to PER/ORG/LOC (ADR-0006); fixed 16 KazNERD BIO errors; built silver via wikitext links → redirects → KB titles → Wikidata type (3-pass, 200k-sentence chunks). Switched KB typing from label-priority (`PER > ORG > LOC`, which misclassified countries/cities as ORG via "sovereign state") to closest `P279` class → ORG agreement with gold jumped: `kk 0.32 → 0.93`, `ru 0.49 → 0.79`, `en 0.60 → 0.82`.
- **3.2 Retrieval** ([build_pairs.py](../src/trifact/data/build_pairs.py)): MS MARCO, mMARCO-ru, MIRACL, ru-HNP, QA pairs (incl. MT queries, NQ `kk↔en`), KazParC (human + `synthetic_mt`-tagged sync), teacher queries; source + BM25 hard negatives; isolated process per builder.
- **3.3 SFT** ([build_sft.py](../src/trifact/data/build_sft.py)): `0.60/0.25/0.15` mix, `kk >= 0.30`, frozen QA eval questions excluded.
- **Synthetic teacher** ([synthetic.py](../src/trifact/data/synthetic.py), ADR-0015, ADR-0020): Qwen3.5-35B-A3B (`UD-IQ4_XS`) via `llama.cpp` on Kaggle 2× T4. Query filters: parse, length, language, copy, BM25 round-trip, duplicate. QA filters: parse, language, citation, refusal, 3-sentence-window NLI.
- **3.4 NLI** ([build_nli.py](../src/trifact/data/build_nli.py)): XNLI `ru`/`en` + NLLB-200-distilled-1.3B `kk` MT (`chrF >= 30`, langid, `mDeBERTa-xnli` label consistency).
- **3.5 Eval** ([build_eval.py](../src/trifact/data/build_eval.py), ADR-0007): `ner` and `qa` frozen (`frozen.json`, SHA-256); `retrieval` and `nli` candidate.
- **3.6 Budget:** `$0` cloud spend (`cloud.budget_usd: 0`), ~29 / 30 free Kaggle GPU-hours used.
- **3.7 Task EDA** ([task_eda.py](../src/trifact/data/task_eda.py)) → `reports/eda/task.json`, MLflow `eda/eda-task`.
- **Corpus chunks** ([chunk_corpus.py](../src/trifact/data/chunk_corpus.py)): ≤350 XLM-R tokens, overlap 50, exact offsets.

**Results**

| Dataset | kk | ru | en | Total | Target (`datasets.md §6`) |
|---|---|---|---|---|---|
| NER gold sentences (`train/val/test`) | 90,135 / 11,948 / 12,307 | 121,262 / 22,216 / 23,081 | 112,030 / 21,376 / 21,597 | 435,952 | ~1.3 M (all public gold < target) |
| NER silver (train) | 239,225 | 2,006,149 | 2,274,843 | 4,520,217 | 5–10 M (below; expandable via ru/en dump parts) |
| Retrieval pairs | see directions | — | — | 14,984,724 | 10–20 M ✓ |
| SFT | 0.30 share | — | — | 307,966 | 1–2 M (below; Blocker 3) |
| NLI train | 210,255 | 392,645 | 392,645 | 995,545 | ~1.2 M |
| Corpus chunks | 29.59 M | 11.78 M | 18.25 M | 59.63 M | ~35 M (subset selected in Stage 6 `RET-S`) |
| Synthetic queries / QA | 11,161 / 947 | 11,150 / 583 | 11,160 / 294 | 33,471 / 1,824 | Below (Blocker 3) |
| KB entities | `kk` labels 0.38% | — | — | 105.6 M | — |

- Retrieval directions: `en-en` 705,382; `ru-ru` 959,945; `kk-kk` 63,547; cross-lingual 2.16–2.27 M each (6 directions).
- Eval sets: `ner` (gold test, frozen), `qa` (32,427, frozen), `retrieval` (38,640 queries, 94,105 qrels, 35,237 docs, candidate), `nli` (12,670, candidate), human review sheet (3,500 items).
- Leakage check: `retrieval` queries 198/38,640; `retrieval` passages 2,573/35,237 (shared MIRACL corpus negatives); NLI 0.
- Silver NER noise vs. gold: type agreement on shared surfaces PER `0.92–0.99`, LOC `0.92–0.96`, ORG `0.79–0.93`; gazetteer lower bound F1 `0.12` (KazNERD) – `0.31` (WikiANN `kk`).
- Teacher synthetic (6 h on 2× T4): 12,624/30,000 queries (~56 tok/s total); 4,554/10,000 QA → 1,824 after NLI (pass rate 0.58 at 0.7 threshold).
- NLI `kk`: 418,122 / 528,819 translated sentences passed QC; label consistency on test: `en 0.873`, `kk 0.768`.

**Experiments & Fixes**
- NLI QA filter pass rate: full answer vs. 2 passages `0.44`; per-claim vs. full passage `0.40`; **per-claim vs. 3-sentence windows `0.58` (adopted)** — full-passage NLI scored verbatim-supported claims at `0.24` and `0.001`.
- Numeric citations `[n]` adopted over long `chunk_id` (753/4,554 = 16.5% truncated at `max_tokens`).
- **KazQAD leakage:** shared contexts across IDs put 2,257 `en` and 1,206 `kk` test contexts in train; added `ctx_key` split guard → dropped 13,787 train/val rows, frozen QA eval clean.
- **SberQuAD:** excluded unlabeled official test (12 IDs overlapped train).
- **MIRACL:** namespaced `doc_id = miracl/<lang>/<docid>` (1.06 M Wikipedia page IDs overlapped between `ru` and `en`).
- **OOM fixes:** chunked streaming silver NER, per-builder process + PyArrow `rows_with_keys` + UInt32 mMARCO IDs in `build_pairs`, hashed `train_keys` in `build_eval`, single-pass review sampling, one scan/language in `scan_raw`.
- Switched default `scale.profile` from `pilot` to `full` and rebuilt sets. Excluded 4.2% mojibake passages in mMARCO-ru. Added `-kvu` in `llama.cpp` (305 → 740 tok/s batched) and used prebuilt CUDA binary with `--list-devices` check.

---

## Stage 2 — Data Quality & Curation: Stopped (2026-11-21)

Full `curated` layer and full EDA complete; stopped on Blocker 2 (human review of ≥500 docs/language pending; prior review was LLM-labeled).

**Completed & Results**
- **2.1 Normalization** ([normalize.py](../src/trifact/ingestion/normalize.py)): vectorized with edge-case tests.
- **2.2 Language ID** (`eval_langid`, `reports/langid.json`): 1,800 paragraphs (`kk`/`ru`/`en`/`ky`/`tt`, 550 LLM-audited). `lid.176` beat `GlotLID` by `+0.028` macro-F1 (95% CI `[0.016, 0.039]`), 5.7× faster; at `min_score: 0.65`, macro-F1 `0.945`, `kk` F1 `0.981`.
- **2.3 Quality filters** ([quality.py](../src/trifact/data/quality.py), `reports/clean.json`): kept Wikipedia `99.0%`, FineWeb-2 `kk` `98.2%`, `multidomain_kk` `84.2%` (2.89 M were `ru`, 3.6 M too short).
- **2.4 Dedup** ([dedup.py](../src/trifact/data/dedup.py)): `32,770,131 → 30,879,083` docs (`-5.77%`; 87,416 exact, 1,803,632 near MinHash-LSH; sampled LSH median Jaccard `0.83`, 96% ≥ `0.5`).
- **2.5 Decontamination** ([decontaminate.py](../src/trifact/data/decontaminate.py)): dropped 31,361 docs, edited `0.54%`; re-scan = 0 leaks. Final `curated`: **30,847,722 docs** (`kk` 19.86 M, `ru` 4.62 M, `en` 6.37 M).
- **2.6 Full streaming EDA** ([eda.py](../src/trifact/data/eda.py), [eda_report.py](../src/trifact/data/eda_report.py)): `raw` (41 profiles, 57 min), `clean` (14 profiles, 37 min, 8.7 GB peak RSS), `curated` (12 profiles, 70 min), `entities` (1 profile, 0.6 min) → `reports/eda/report.md`, 88 findings, 43 figures, MLflow `eda`.
- **Tokenizer fertility (tokens/word):** Qwen3.5 `kk 3.64 / ru 2.44 / en 1.49` vs. Qwen3 `kk 4.85 / ru 3.06 / en 1.51` (`kk` 25% cheaper on Qwen3.5, still 2.4× `en`).
- **2.7 Data cards:** `card.md` alongside every `dataset.yaml`; human review sheet `data/review/quality_human/to_label.csv` (1,500 stratified docs).

**Key EDA Findings → Decisions (`reports/eda/findings.json`)**
- Duplicate IDs in KazParC, MIRACL qrels, mMARCO, MS MARCO, NEREL → composite keys / dedup by `qid`.
- SberQuAD 12 test/train ID overlaps → unlabeled test excluded (Stage 3).
- mMARCO-ru 4.2% mojibake → excluded from retrieval pairs.
- PII: mask checksum-valid IIN (0.02% `kk`) and emails (`curation.downstream.pii_mask: [iin, email]`); skip phone regex (45% false positives on `en` wikitext).
- `kk` docs with <5% Kazakh letters (1.06% curated `kk`) → excluded via `curation.downstream.kk_min_kk_letter_share: 0.05` and queued for human review.
- FineWeb-2 `kk` `ru`-labeled docs with 5.1% Kazakh letters (~4.7k docs, 0.02%) and 6–7% Latin in `kk`/`ru` Wikipedia titles → retained.
- Missing `title`/`url`/`date` in `multidomain`/`FineWeb`/`Wikipedia` → documented in data cards.
- Wikidata `kk` labels 0.38% (72% no sitelinks) → rely on `ru`/`en` labels, aliases, `kkwiki` titles.
- XNLI hypothesis-only accuracy `0.52–0.56` → retained; compared as baseline in Stage 8.
- 5 SFT/eval question overlaps (MT SQuAD) → excluded from SFT.
- Langid `min_score: 0.65` (macro-F1 `0.945`) kept over `0.30` (`0.970`) to limit `ky`/`tt` false accepts (`2.7%`/`5.2%`); revisit after human langid labels.
- **Fixes:** bounded EDA batch size to ~32 MB (fixed 6.5 GB/worker wikitext OOM), capped vocab scan to first 200k chars, sanitized `>` in MLflow metric keys.

---

## Stage 1 — Data Platform & Acquisition: Completed (2026-11-20)

Closed by completing Wikidata `20261116` and `wikipedia_wikitext` `20261101` (rest of Stage 1 logged below on 2026-11-18).

- **Wikidata `20261116`** ([wikidata.py](../src/trifact/data/wikidata.py)): 103.9 GB bz2 dump downloaded with SHA-1 match; parsed in 194 × 512 MB bz2 block ranges across 8 workers (1 h 56 min, 14.25 MB/s compressed) using magic `0x314159265359` + 64-bit tail feed, stopping at EOS + 64 bits. Verified by [test_wikidata.py](../tests/data/test_wikidata.py). Result: **122,308,973 entities**, 5.29 GB Parquet, 211 shards, `entity_count` ✓, 17,588 rows/s, 3,190 MB peak RSS.
- **`wikipedia_wikitext` `20261101`** ([wikitext.py](../src/trifact/data/wikitext.py)): full `kk`, `ru` parts 1–3, `en` parts 1–4 + redirects: `en` 336,391, `kk` 296,389, `ru` 997,356, 4.46 GB Parquet, 21 shards, `xml_page_count` ✓, 593 rows/s, 1,306 MB peak RSS (2 workers).
- **Total raw layer:** 19 sources, 270.7 M rows (146.8 M HF + 122.3 M Wikidata + 1.63 M wikitext), 48.5 GB Parquet.
- **Fixes:** replaced `indexed_bzip2` (OOM on 100 GB stream) with custom bz2 block-range parser; fixed 69-entity boundary drop (+64-bit feed) and EOS `Invalid data stream`. Manifests recorded `-dirty` SHA; parser code committed unchanged in `5037d41`, `9c6c0bf`.

---

## Stage 4 — Document Processing Engine: Completed (2026-11-20)

- **4.1 Frozen benchmark** ([build_docproc.py](../src/trifact/data/build_docproc.py), `data/eval/docproc`, SHA-256 `manifest.yaml`): 150 docs (18 per kind × 8 kinds: `pdf_text`, `pdf_columns`, `pdf_tables`, `pdf_scan`, `pdf_word`, `docx`, `html`, `txt` — 6 per `kk`/`ru`/`en` + 6 mixed `kk`/`ru`/`en`, 239 PDF pages) built from `clean/wikipedia` + 3 × 300-page PDFs + 17 hostile files.
- **Parsers & Sandbox** ([parser.py](../src/trifact/ingestion/parser.py), [pdf.py](../src/trifact/ingestion/pdf.py), [docling_backend.py](../src/trifact/ingestion/docling_backend.py), [ocr.py](../src/trifact/ingestion/ocr.py), [engines.py](../src/trifact/ingestion/engines.py), [sandbox.py](../src/trifact/ingestion/sandbox.py)): unified `ParsedDoc`, content-sniffed format detection, PyMuPDF fast path + Docling (Heron/TableFormer/Tesseract CLI `kaz+rus+eng`, tessdata_best 4.1.0 SHA-256 pinned), `DOC-3` per-page router, isolated `SafeParser` (timeout + RSS cap + auto-restart).
- **4.3 Chunking** ([chunker.py](../src/trifact/ingestion/chunker.py)): `DocumentChunker` with `s350`, `s200`, `s512`, `flat350` variants.
- **4.2 Benchmark** ([eval_docproc.py](../src/trifact/evaluation/eval_docproc.py), `reports/docproc.json`, MLflow `docproc`, 12 `status=final` runs, isolated process/config, CPU 8 threads):

| Kind | DOC-0 PyMuPDF (CER/WER%, order, hdg F1, cell F1, p/s) | DOC-1 Docling | DOC-3 Router (Champion) |
|---|---|---|---|
| `pdf_text` | `0.35 / 1.8`, `0.999`, `1.00`, —, **80** | `0.38 / 2.6`, `0.999`, `1.00`, —, `0.64` | `0.35 / 1.8`, `0.999`, `1.00`, —, **79** |
| `pdf_columns` | `0.36 / 1.6`, `1.000`, `0.98`, —, `72` | `0.41 / 2.5`, `1.000`, `1.00`, —, `0.63` | `0.36 / 1.6`, `1.000`, `0.98`, —, `73` |
| `pdf_tables` | `6.01 / 9.8`, `1.000`, `1.00`, **0.00**, `99` | `0.75 / 3.1`, `1.000`, `1.00`, `0.99`, `0.39` | `0.79 / 2.8`, `1.000`, `1.00`, `0.99`, `0.43` |
| `pdf_scan` | `100` (no text) | `100` (no text) | `0.59 / 2.7`, `0.999`, `0.99`, `0.84`, `0.12` |
| `pdf_word` | `3.40 / 5.0`, `1.000`, `1.00`, `0.00`, `103` | `0.19 / 1.0`, `1.000`, `1.00`, `0.97`, `0.41` | `0.16 / 0.9`, `1.000`, `1.00`, `0.97`, `0.47` |
| `mixed` (`kk+ru+en`, 1 scan) | `43.7` | `43.9` | `0.39 / 2.1`, `1.000`, `1.00`, —, `0.28` |
| **All PDFs** | `23.4` | `21.8` | **0.45 [0.35, 0.56]** |

- **DOC-3 by language (all PDFs):** CER `kk 0.70%`, `ru 0.34%`, `en 0.31%`; page acc `0.994 / 0.995 / 0.986`; heading F1 `0.99 / 0.99 / 0.99`; cell F1 `0.94 / 0.97 / 0.98`.
- **DOC-2 OCR (`pdf_scan` CER `kk/ru/en`%, `s/p`):** Docling+Tesseract `0.74/0.54/0.50` (`8.6`), PyMuPDF+Tesseract `3.5/3.0/3.6` (`5.4`), RapidOCR `20.9/19.3/10.3` (`10.1`), EasyOCR `36.1/5.4/5.4` (`27.0`).
- **Office/Text:** native DOCX/HTML/TXT give CER `0`, order `1.0`, heading & cell F1 `1.0` at `97 / 143 / 342 docs/s` (beat Docling DOCX heading F1 `0.86`, HTML CER `0.55%`, `59 / 25 docs/s`).
- **NFRs & Robustness:** 3 × 300-page PDFs → DOC-3 `165 p/s`, `1.05 GB` RSS (80× above ≥2 p/s target); peak RSS: DOC-0 `129 MB`, DOC-1 `1.7 GB`, DOC-3 `2.1 GB`, EasyOCR `4.1 GB` (all <10 GB); 17/17 hostile files + sandbox crash/hang/OOM tests passed.
- **Chunking (150 DOC-3 docs):** `s350` 1,157 chunks (avg 235 tok, 11.4% page-crossing, 0 offset errors, 99.6% lang acc); `s200` 1,799/152/7.2%; `s512` 942/287/13.8%; `flat350` 914/310/22.0%.
- **Key decisions ([ADR-0021](architecture/adr/0021-document-processing-router.md)):** `router.columns: false` (PyMuPDF 100× faster, equal quality), `router.scans: docling`, `table_mode: fast` (cell F1 `0.993` vs. `1.000`, 1.4× faster). Negative results: EasyOCR/RapidOCR drop Kazakh letters; Docling DOCX/HTML slower and worse; DOC-1 120× slower on text PDFs with no significant CER gain.
- **Fixes:** `tessdata_dir` creates `configs/tsv` (fixed `KeyError: 'text'`), `DoclingEngine.warmup`, table-header false-heading filter, sequential block-search for reading order, per-config process isolation (superseded earlier MLflow runs), explicit HTML encoding + `huge_tree` + `RecursionError` fallback.
- **Commits & Backup:** from `0ef610a`; backup tag `stage-04` in `C:\Users\nurs\TrifactAI_backups\`.

---

## Stage 1 — Data Platform & Acquisition: Stopped (2026-11-18)

Paused on Wikidata dump download (subsequently completed 2026-11-20 above).

- **Completed:** `uv.lock` (Python 3.12), pre-commit, healthy [docker-compose](../infra/docker-compose.yml) + `s3-init`, `trifact.lake` (atomic `.tmp → fsync → rename` Parquet zstd shards, `source.yaml`, `verify`/`report`), streaming resumable HF loader ([acquire.py](../src/trifact/data/acquire.py), [ADR-0017](architecture/adr/0017-raw-layer-acquisition-protocol.md)), 17/17 HF sources acquired with verified row counts and licenses ([datasets.md §7](research/datasets.md)), MLflow `data` experiment.
- **HF acquisition summary (`python -m trifact.lake report`, ~37 GB input → 38.76 GB Parquet, 146.8 M rows, 352 shards, ~9 MB/s net-bound, peak RSS ≤5.2 GB, `lake verify` 42 s):**
  - `fineweb2_kk`: `kk` 3,375,998 (6.84 GB, 14 shards, 5,215 MB RSS, ODC-By-1.0)
  - `kaznerd`: `kk` 112,702 (0.01 GB, 3 shards, CC-BY-4.0)
  - `kazparc`: `multi` 15,103,193 (2.26 GB, 39 shards, CC-BY-4.0)
  - `kazqad`: `en` 68,770, `kk` 68,246 (0.05 GB, 5 shards, CC-BY-SA-4.0)
  - `miracl`: `en` 43,952, `ru` 54,585 (0.00 GB, 12 shards, Apache-2.0)
  - `miracl_corpus`: `en` 32,893,221, `ru` 9,543,918 (7.32 GB, 86 shards, Apache-2.0)
  - `mmarco_ru`: `multi` 39,780,811, `ru` 9,758,627 (2.14 GB, 52 shards, `research_only`)
  - `ms_marco`: `en` 1,112,939 (1.64 GB, 12 shards, `research_only`)
  - `multidomain_kk`: `kk` 24,883,808 (6.97 GB, 32 shards, 3,626 MB RSS, Apache-2.0 / `release: false`)
  - `nerel`: `ru` 1,011 (0.00 GB, 5 shards, `research_only`)
  - `ru_hnp`: `ru` 102,590 (0.06 GB, 3 shards, Apache-2.0)
  - `sberquad`: `ru` 74,300 (0.01 GB, 3 shards, `research_only`)
  - `squad_v2`: `en` 142,192 (0.01 GB, 2 shards, CC-BY-SA-4.0)
  - `wikiann`: `en` 40,000, `kk` 3,000, `ru` 40,000 (0.00 GB, 9 shards, `research_only`)
  - `wikineural`: `en` 115,907, `ru` 115,440 (0.02 GB, 6 shards, `research_only`)
  - `wikipedia`: `en` 6,407,814, `kk` 238,615, `ru` 1,945,063 (11.38 GB, 63 shards, CC-BY-SA-3.0 + GFDL)
  - `xnli`: `en` 400,202, `ru` 400,202 (0.08 GB, 6 shards, `research_only`)
- **DVC & fault tolerance verified:** `dvc push -r local` (386 objects in 4 m 51 s), clean-clone `dvc pull` (3 sources in 24 s, `verify` OK), SIGKILL resume on `xnli`, CSV field-limit resume on `multidomain_kk`, Wikidata resume (1,534/1,549 chunks), 32 automated tests.
- **Fixes:** MLflow `/health` pre-check, batch-wide JSONL schema union, lifted CSV field limit, normalized CRLF → LF with `test_dvc_dependencies_use_lf_line_endings` in [tests/test_architecture.py](../tests/test_architecture.py).

---

## Stage 0 — Project Foundation: Completed (2026-11-18)

- Scaled architecture from 267k MVP to tens-of-millions design: [01-architecture.md](architecture/docs/01-architecture.md), [workspace.dsl](architecture/workspace.dsl) (15 views, 0 Structurizr inspector errors), exported [diagrams/](architecture/diagrams/) via [scripts/export_diagrams.py](../scripts/export_diagrams.py), ADRs `0011`–`0016` (+ ADR-0009 significance amendment), `params.yaml`, `dvc.yaml` (29 stages), code skeletons, and [tests/test_architecture.py](../tests/test_architecture.py).
- Deduplicated single-owner docs (`AGENTS.md`, `ROADMAP.md`, `models.md`, `datasets.md`, `README.md`), fixed `dvc.yaml` quoting and Structurizr links, connected GitHub `origin`, pushed `main`, and created initial backup.
