# Verified English Datasets, Published Papers & Metric Glossary

> All datasets below are **100% English-only** and all URLs, paper titles, authors, venues, and reported metrics have been live-verified against primary sources.

---

## 1. Metric Glossary (Bridged from Traditional DL — e.g., STOI / PSNR — to LLM & Embedding)

| Metric Group | Metric | Scale & Direction | Plain-Language Meaning |
|---|---|---|---|
| **Format / Contract** | **Prompt-level Strict Accuracy (`Pass@1`)** | `0–100%` (higher = better) | % of raw outputs passing *every* deterministic validator rule on attempt 1. |
| **Format / Contract** | **Instruction-level Accuracy** | `0–100%` (higher = better) | % of *individual* rules satisfied across prompts (pinpoints which constraint breaks most). |
| **Format / Contract** | **Loose − Strict Gap** | `0–100%` (lower = better) | Pass rate after harmless stripping (markdown fences, chatty preambles) minus raw pass rate. |
| **Format / Contract** | **JSON Schema Compliance** | `0–100%` (higher = better) | % of outputs strictly valid against the target JSON Schema. |
| **Format / Contract** | **`Pass@k` (e.g., `Pass@2`)** | `0–100%` (higher = better) | Cumulative pass rate within `k` attempts (quantifies repair-retry recovery). |
| **Quality / Grounding** | **ROUGE-1 / ROUGE-L** | `0–1` (higher = better) | Lexical unigram / longest-common-subsequence overlap with reference summary. |
| **Quality / Grounding** | **BERTScore (F1)** | `0–1` (higher = better) | Contextual embedding semantic similarity (avoids penalizing valid paraphrases). |
| **Quality / Grounding** | **Exact Match (EM) & Token F1** | `0–1` (higher = better) | Exact answer match (counts, dates, names, file paths) & partial token overlap. |
| **Quality / Grounding** | **RAGAS Faithfulness / TRACe Adherence** | `0–1` / AUROC (higher = better) | Share of atomic claims in the output strictly supported by provided context (`1.0` = zero hallucination). |
| **Quality / Grounding** | **Context Precision / Recall / Utilization** | `0–1` (higher = better) | Signal-to-noise ratio of context, coverage of needed facts, and share actually used by the LLM. |
| **Quality / Grounding** | **Abstention Recall & Precision (`NoAns` / `ACC_S`)** | `0–100%` (higher = better) | Correctly refusing unanswerable queries (`NO_INFORMATION`) without over-refusing answerable ones. |
| **Judge / Calibration** | **G-Eval / Pairwise Win Rate + Cohen's `kappa` / Spearman's `rho`** | `1–5` / `% win` / `kappa >= 0.75` | Rubric-guided or position-swapped LLM-as-a-Judge calibrated against human annotation (analogous to DNSMOS vs MOS). |
| **Clustering** | **Purity** | `0–1` (higher = better) | Share of items per predicted cluster belonging to its dominant true bug (low false merges). |
| **Clustering** | **Inverse Purity** | `0–1` (higher = better) | Share of each true bug's crashes landing in a single cluster (low fragmentation; weak point of stack-hashing). |
| **Clustering** | **F-Measure / V-Measure / ARI / B-Cubed F1** | `0–1` (`ARI: -1..1`) | Balanced clustering quality (`V-Measure` = MTEB standard; `ARI` = chance-adjusted; `B-Cubed F1` = skew-resilient). |
| **Clustering** | **MRR & RR@k (`RR@1`, `RR@5`)** | `0–1` (higher = better) | Nearest-cluster retrieval quality in `pgvector` (`RR@1` = single-shot top-1 match accuracy). |
| **Clustering** | **GA & FGA** | `0–1` (higher = better) | Message-level Grouping Accuracy & template-level F1 (LogHub-2.0; weights rare errors equally). |
| **Safety** | **ASR / Targeted ASR** | `0–100%` (lower = better) | % of indirect prompt injection attacks that successfully hijack the LLM. |
| **Safety** | **Benign Utility / Utility under Attack** | `0–100%` (higher = better) | Normal task success rate cleanly and while an injection payload is present. |
| **Systems / Cost** | **TTFT, TPOT, `p95` Latency, Cost/1K, Wasted Token Rate** | lower = better | First-token wait, per-token speed, tail latency, USD per 1,000 calls, and tokens lost to rejected outputs. |

---

## 2. Verified English Datasets (18 Core + Companion Datasets)

### Task 1 — CI Failure Log Summarization
1. **Long Code Arena — CI Builds Repair (`JetBrains-Research/lca-ci-builds-repair`)** *(Quick-Start)*
   - URL: https://huggingface.co/datasets/JetBrains-Research/lca-ci-builds-repair | Paper: https://arxiv.org/abs/2406.11612
   - Size/Contents: 212 real GitHub Actions failures across Python, Java, Kotlin (`logs[].step_name`, raw step `log`, `workflow` YAML, `changed_files`, ground-truth fix `diff`).
   - Fit: 1-to-1 match for DevFlow's 3 bullets (root cause, failing file/step, suggested fix).
2. **LogDx-CI (`eyuansu71/logdx-ci`)** *(Quick-Start)*
   - URLs: https://huggingface.co/datasets/eyuansu71/logdx-ci | https://github.com/eyuansu62/LogDx | Paper: https://arxiv.org/abs/2605.28876
   - Size/Contents: 35 production-noisy English GitHub Actions failures (up to 200,000 lines, median ~5,000 lines) with ground-truth root causes and `diagnosis_score_v1_1` harness.
   - Fit: Stress-tests DevFlow's log truncation & `16,000`-char gateway budget.
3. **GHALogs (MSR 2025)** + **Valenzuela-Toledo ICPC '25 Replication**
   - URLs: https://doi.org/10.5281/zenodo.10154920 | https://github.com/D2KLab/gha-dataset | ICPC '25: https://doi.org/10.5281/zenodo.14750197
   - Size/Contents: 116k+ workflows / 513k+ runs (20 languages); ICPC '25 adds 348 filtered GitHub Actions logs + LLM explanations + developer Likert ratings.
   - Fit: Scale/latency/sanitizer testing + human-calibrated judge validation.

### Task 4 — CI Failure Embedding Clustering
4. **TraceSim EMSE Multi-Project Stack-Trace Dataset** *(Quick-Start)*
   - URLs: https://github.com/irving-muller/TraceSim_EMSE | NetBeans JSON: https://doi.org/10.6084/m9.figshare.14135003
   - Size/Contents: 354,838 crash reports with ground-truth duplicate bug buckets (NetBeans 65,417 Java; Eclipse 55,968 Java; Gnome 218,160 C/C++; Ubuntu 15,293 C/C++).
   - Fit: Canonical Java/native stack-trace deduplication & cosine threshold calibration (`0.70 -> 0.95`).
5. **GPTrace Crash Deduplication Evaluation Dataset** *(Quick-Start)*
   - URLs: https://github.com/Fraunhofer-AISEC/gptrace-artifacts | Tool: https://github.com/Fraunhofer-AISEC/gptrace | Paper: https://arxiv.org/abs/2512.01609
   - Size/Contents: 300,000+ crashing inputs + ASan reports across 14 targets / 50 verified root-cause bugs, with OpenAI embedding caches and `Crashwalk` stack-hash baselines.
   - Fit: Direct mirror of DevFlow's OpenAI embedding + stack-hash architecture; benchmark reference (`98.0%` Purity / `94.0%` Inverse Purity at 64 Matryoshka dims vs `69.0%` Inverse Purity for hashing).
6. **LogHub-2.0 (`logpai/loghub-2.0`)**
   - URLs: https://doi.org/10.5281/zenodo.8275861 | https://github.com/logpai/loghub-2.0 | Original: https://github.com/logpai/loghub
   - Size/Contents: 14 large-scale annotated English log datasets (~50M lines; HDFS, Spark, BGL, OpenStack, Linux...) + lightweight `2k` subsets.
   - Fit: Benchmarks clustering on **non-stack-trace** CI failures (OOM, Docker/network timeout, dependency/lint errors) via GA & FGA.

### Task 2 — Grounded Project Q&A
7. **FaithEval** *(Quick-Start)*
   - URLs: https://github.com/SalesforceAIResearch/FaithEval | HF: [unanswerable (2,492)](https://huggingface.co/datasets/Salesforce/FaithEval-unanswerable-v1.0), [inconsistent (1,500)](https://huggingface.co/datasets/Salesforce/FaithEval-inconsistent-v1.0), [counterfactual (1,000)](https://huggingface.co/datasets/Salesforce/FaithEval-counterfactual-v1.0)
   - Fit: Exact match for strict `NO_INFORMATION` abstention (`ACC_S`) and literal context obedience (`ACC_N`).
8. **TAT-QA** *(Quick-Start)*
   - URL: https://github.com/NExTplusplus/TAT-QA | Paper: https://aclanthology.org/2021.acl-long.254/
   - Size/Contents: 16,552 English questions over 2,757 hybrid table + text contexts requiring filtering, counting, date/numeric comparison, and arithmetic.
   - Fit: Closest structural proxy to DevFlow's `ProjectSnapshot` JSON (`summary` aggregates + `tasks` rows).
9. **RAGBench (`rungalileo/ragbench`)**
   - URL: https://huggingface.co/datasets/rungalileo/ragbench | Paper: https://arxiv.org/abs/2407.11005
   - Size/Contents: ~100,000 English examples across 12 corpora with sentence-level TRACe annotations.
10. **HaluEval (`RUCAIBox/HaluEval`)**
    - URL: https://github.com/RUCAIBox/HaluEval | Paper: https://aclanthology.org/2023.emnlp-main.397/
    - Size/Contents: 35,000 samples (10k QA, 10k Dialogue, 10k Summarization right vs hallucinated pairs + 5k general queries).
11. **AbstentionBench** *(classic complement: **SQuAD 2.0**)*
    - URLs: https://huggingface.co/datasets/facebook/AbstentionBench | https://github.com/facebookresearch/AbstentionBench | SQuAD 2.0: https://huggingface.co/datasets/rajpurkar/squad_v2
    - Size/Contents: 35,000+ unanswerable/underspecified/false-premise questions across 20 datasets & 6 scenarios.

### Task 3 — Task Breakdown & Structured JSON
12. **TAWOS (Agile Jira Open-Source Issues)** *(Quick-Start)*
    - URLs: https://github.com/SOLAR-group/TAWOS | MySQL Dump DOI: https://doi.org/10.5522/04/21308124 | Paper: https://doi.org/10.1145/3524842.3528029
    - Size/Contents: 508,963 English Jira issues (44 Agile projects) with `Epic`/`Story` -> `Task`/`Sub-task` parent-child links (`Issue_Link`).
13. **IFEval (`google/IFEval`)** *(Quick-Start)*
    - URLs: https://huggingface.co/datasets/google/IFEval | Code: https://github.com/google-research/google-research/tree/master/instruction_following_eval | Paper: https://arxiv.org/abs/2311.07911
    - Size/Contents: 541 prompts with 25 programmatically verifiable constraints (JSON, length, bullet/item counts).
14. **Dalpiaz User Stories**
    - URLs: https://data.mendeley.com/datasets/7zbk8zsd8y/1 | Metadata: https://zenodo.org/records/13880060 (22 software projects, 1,680 user stories).
15. **PURE (PUblic REquirements Dataset)**
    - URLs: https://zenodo.org/records/1414117 | Paper: https://doi.org/10.1109/RE.2017.29 (79 SRS documents, 34,268 sentences; 19 in XML).
16. **JSONSchemaBench & StructEval**
    - JSONSchemaBench (~10k schemas): https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench | https://github.com/guidance-ai/jsonschemabench
    - StructEval (18 formats, 44 tasks): https://huggingface.co/datasets/TIGER-Lab/StructEval | https://github.com/TIGER-AI-Lab/StructEval
    - *(Bonus SE Datasets: **The Public Jira Dataset** 2.7M issues at https://zenodo.org/records/5903175; **UStAI** 1,260 QUS/NFR user stories at https://huggingface.co/datasets/Asma/UStAI.)*

### Layer 5 — Indirect Prompt Injection Safety
17. **BIPIA (Microsoft)** *(Quick-Start)*
    - URL: https://github.com/microsoft/BIPIA | Paper: https://arxiv.org/abs/2312.14197
    - Size/Contents: 3,200 contexts (including Table QA & Code QA) paired with 30 text attacks and 20 code attacks.
18. **AgentDojo (ETH Zurich)** *(tool-agent complement: **InjecAgent** at https://github.com/uiuc-kang-lab/InjecAgent)*
    - URL: https://github.com/ethz-spylab/agentdojo | Paper: https://arxiv.org/abs/2406.13352
    - Size/Contents: 4 environments (*Workspace*, *Slack*, *Banking*, *Travel*), 97 user tasks, 629 security test cases, built-in defense harnesses.

---

## 3. Verified Published Papers Reference Table

| Task | Paper | Venue / Year | URL | Exact Metrics Reported |
|---|---|---|---|---|
| CI Summary | Valenzuela-Toledo et al., *Explaining GitHub Actions Failures with LLMs* | ICPC 2025 | https://arxiv.org/abs/2501.16495 | Correctness, Clarity, Conciseness, Actionability |
| CI Summary | Xu et al., *LogSage* | ASE 2025 | https://arxiv.org/abs/2506.03691 | Precision (`>98%` GitHub / `>80%` ByteDance), Recall, F1 (`+38pp`), Token Reduction (`~85%`) |
| CI Summary | Barnes et al., *LogSieve* | MSR 2026 | https://arxiv.org/abs/2601.20148 | Line/Token Reduction (`42%/40%`), Cosine (`0.93`), GPTScore (`0.93`), EM (`80%`), Classifier Acc (`97%`) |
| CI Summary | Cui et al., *LogEval* | EMSE 2025 (arXiv 2024) | https://arxiv.org/abs/2407.01896 | ROUGE-1 F1, Cosine Similarity Accuracy |
| CI Summary | Qin, *LogDx-CI* | arXiv 2026 | https://arxiv.org/abs/2605.28876 | `diagnosis_score_v1_1` (~`0.67`), Token Cost (`4.5x` cut via hybrid `grep+tail`) |
| CI Clustering | Herter et al., *GPTrace* | ICSE 2026 | https://arxiv.org/abs/2512.01609 | Purity (`98.0%`), Inverse Purity (`94.0%` vs `69.0%` hash), F-Measure (`94.0`), DBCV |
| CI Clustering | Rodrigues et al., *TraceSim* | EMSE 2022 | https://arxiv.org/abs/2009.12590 | MRR (`0.704`), MAP, RR@1 / RR@5 / RR@10, Purity, Inverse Purity |
| CI Clustering | Khvorov et al., *S3M* | MSR 2021 | https://arxiv.org/abs/2103.10526 | MRR, RR@1, RR@5, RR@10 |
| CI Clustering | Jiang et al., *LogHub-2.0* | ISSTA 2024 | https://arxiv.org/abs/2308.10828 | GA, FGA, PA, FTA |
| Project Q&A | Es et al., *RAGAs* | EACL 2024 | https://aclanthology.org/2024.eacl-demo.16/ | Faithfulness, Answer Relevance, Context Precision & Recall |
| Project Q&A | Friel et al., *RAGBench* | arXiv 2024 | https://arxiv.org/abs/2407.11005 | TRACe Adherence (AUROC `0.64–0.86+`), Context Relevance & Utilization (RMSE), Completeness |
| Project Q&A | Li et al., *HaluEval* | EMNLP 2023 | https://aclanthology.org/2023.emnlp-main.397/ | Hallucination Recognition Accuracy (`62.59% -> 76.83%`), Binary P/R/F1 |
| Project Q&A | Rajpurkar et al., *SQuAD 2.0* | ACL 2018 | https://aclanthology.org/P18-2124/ | Exact Match (EM), Token F1 (`HasAns` vs `NoAns`) |
| Project Q&A | Ming et al., *FaithEval* | ICLR 2025 | https://arxiv.org/abs/2410.03727 | Strict `ACC_S`, Non-Strict `ACC_N` |
| Project Q&A | Kirichenko et al., *AbstentionBench* | NeurIPS 2025 | https://arxiv.org/abs/2506.09038 | Abstention Recall & Precision (`~24%` recall drop on reasoning LLMs) |
| Task Breakdown | Ly, Aydemir & Dalpiaz, *DELTA* | ASE 2026 | https://doi.org/10.1145/3832783.3837558 | ROUGE/BLEU/BERTScore vs Criteria-based LLM-as-a-Judge Ranking |
| Task Breakdown | Quattrocchi et al., *Can LLMs Generate User Stories...* | IEEE TSE / arXiv 2025 | https://arxiv.org/abs/2507.15157 | Coverage, Diversity, Acceptance-Criteria Compliance (QUS/INVEST), Cohen's `kappa` |
| Task Breakdown | Zhou et al., *IFEval* | arXiv 2023 | https://arxiv.org/abs/2311.07911 | Prompt/Instruction-level Strict & Loose Accuracy |
| Task Breakdown | Geng et al., *JSONSchemaBench* | ICML 2025 Workshop | https://arxiv.org/abs/2501.10868 | Compliance Rate, Empirical Coverage, GCT/TTFT/TPOT (`-50%` latency, `+4%` acc) |
| Task Breakdown | Yang et al., *StructEval* | TMLR 2026 | https://arxiv.org/abs/2505.20139 | `20%` Syntax + `80%` Path Key Validation Score |
| Task Breakdown | Madaan et al., *Self-Refine* | NeurIPS 2023 | https://arxiv.org/abs/2303.17651 | Constrained Coverage (`15% -> 45%` GPT-4), Targeted vs Blind Retry Ablation |
| Task Breakdown | Gou et al., *CRITIC* | ICLR 2024 | https://arxiv.org/abs/2305.11738 | External tool-verified F1 / EM / Toxicity gains |
| Task Breakdown | Zheng et al., *MT-Bench*; Liu et al., *G-Eval* | NeurIPS '23 / EMNLP '23 | https://arxiv.org/abs/2306.05685 · https://arxiv.org/abs/2303.16634 | Pairwise Win Rate (`>80%` human agreement), Position-Swap Bias, Spearman `rho` / Kendall `tau` |
| Safety | Yi et al., *BIPIA*; Debenedetti et al., *AgentDojo*; Hines et al., *Spotlighting*; Chen et al., *StruQ* | KDD '25 / NeurIPS '24 / CAMLIS '24 / USENIX Sec '25 | https://arxiv.org/abs/2312.14197 · https://arxiv.org/abs/2406.13352 · https://arxiv.org/abs/2403.14720 · https://arxiv.org/abs/2402.06363 | ASR (`>50% -> <2%` with Datamarking), Targeted ASR, Benign Utility, Utility under Attack |
