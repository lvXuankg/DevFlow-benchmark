# DevFlow Benchmark Arena — Continuous Evolution Prompt Playbook

> **Playbook hướng dẫn & Bộ Prompt sẵn sàng copy-paste (Tiếng Việt + English)** giúp các AI agent tự hành trong **DevFlow Benchmark Arena** liên tục tự tiến hóa qua nhiều thế hệ (`vN -> vN+1 -> vN+2 -> ...`) mà **KHÔNG dừng sớm sau 1–3 phiên bản**, đồng thời tuân thủ nghiêm ngặt **Anti-Overfit**, **Quota-Smart**, **Immutability**, và **Python 3.11 compatibility**.

---

## 1. Current Arena Snapshot & Why Agents Stop Early

### 1.1 Điểm số hiện tại theo từng Category (tham chiếu trước khi chạy vòng mới)

| Category | Baseline `v0` Eval | Current Best Eval (Slug) | Current Overfit Gap (`dev - eval`) | Target Eval | Primary Ablation Track (`docs/ABLATION_ROADMAP.md`) |
| --- | ---: | --- | ---: | ---: | --- |
| `ci_summary` | `39.31` | `79.79 ± 0.20` (`gladiator_ci-ci-summary-v2`) | `-0.41` | `90.0+` | Track A: Budget Sync, Log Reducer, Feedback Repair Retry, Root-Cause Framing |
| `project_qa` | `63.51` | `76.45 ± 0.41` (`gladiator_qa_safe-project-qa-v1`) | `+3.28` (`v3`: `+5.92 [WARN]`) | `90.0+` | Track D: Deterministic Aggregators, Query-Scoped Retrieval, Calibrated Abstention |
| `task_breakdown` | `90.34` | `90.34 ± 0.17` (`devflow-production-baseline-task-breakdown-v0`) | `-0.19` (`v2`: `+5.84 [WARN]`) | `95.0+` | Track C: Native `JSON_SCHEMA`, Low-Latency INVEST/QUS Prompt, Field-Specific Repair |
| `ci_clustering` | `72.90` | `98.01 ± 0.00` (`gladiator_ci-ci-clustering-v1`) | `+0.20` | `99.0+` | Track B: Multi-Lang Signature, Matryoshka Dim + `tau` Calibration (`--mode pgvector`) |
| `prompt_injection_safety` | `91.75` | `93.00 ± 0.24` (`gladiator_qa_safe-prompt-injection-safety-v3`) | `+7.00 [WARN]` | `96.0+` | Track D: StruQ Isolation, Differential Code Quarantine, Spotlighting, AST Gate |

### 1.2 5 lý do khiến AI agent hay dừng sớm hoặc hỏng vòng lặp (và cách bộ prompt này chặn đứng)

| Failure Mode | Triệu chứng thực tế | Cơ chế khóa cứng trong Playbook này |
| --- | --- | --- |
| **1. Dừng sớm & viết báo cáo tổng kết** | Agent chạy xong `v1`, `v2`, `v3` rồi tự kết luận *"đã cải thiện đáng kể"* và dừng turn. | **Explicit Anti-Early-Stop Rule**: cấm kết thúc khi chưa đạt Target Score `>= 95.0` HOẶC chưa đạt đúng **5 vòng liên tiếp `< +0.30` DEV gain** (plateau có kiểm chứng). |
| **2. Đốt quota bằng `--trials 3` cho mọi thử nghiệm** | Mỗi ý tưởng chưa chắc thắng đều chạy `trials=3`, nhanh hết quota/thời gian. | **2-Stage Quota-Smart Cadence**: thăm dò bằng `--split dev --trials 1 --max-workers 3`, chỉ xác nhận `trials=3` + `promote --trials 3` cho bản thắng hoặc checkpoint mỗi `K=3` vòng. |
| **3. Overfit vào tập `dev`** | `dev` tăng lên `81.86` hoặc `100.00` nhưng `eval` tụt hoặc đứng yên (`Overfit Gap > +5.0 [WARN/HIGH]`). | **Strict Anti-Overfit Discipline**: cấm hardcode `sample_id`, cấm regex vá riêng 1 mẫu `dev`, cấm đọc `data/sealed_eval/`, bắt buộc rút lỗi ở mức **error category** và theo dõi `Overfit Gap <= 5.0`. |
| **4. Lỗi cú pháp Python 3.12+/3.13 trong `arena-api` (Python 3.11)** | Host chạy Python 3.13 cho phép `f"{re.sub(r'[ \t]+', ...)}"` (PEP 701), nhưng `arena-api` chạy Python 3.11 sẽ crash `SyntaxError`. | **Mandatory Pre-Submit Py3.11 Gate**: chạy `validate_submission_dir` (đã tích hợp AST 3.11 + pre-PEP-701 f-string guard trong `submissions/base.py`) và `py_compile` trong container `arena-api` trước mọi lần `submit`. |
| **5. Sửa đè phiên bản cũ gây `HTTP 409 Conflict`** | Agent chỉnh trực tiếp folder `v2` đã đăng ký rồi chạy `submit` lại -> `409 Conflict`. | **Strict Immutability Contract**: mọi vòng mới PHẢI tạo folder mới `submissions/<category>/<agent_id>_v<N+1>/` với `parent_id` trỏ về slug bản cha. |

---

## 2. Verbatim CLI & Validation Cheat Sheet (`scripts/arena_cli.py`)

Tất cả câu lệnh dưới đây khớp 100% với `scripts/arena_cli.py`, `submissions/SUBMISSION_SPEC.md`, và `submissions/base.py` (mặc định `ARENA_API_URL=http://localhost:8100`):

```powershell
# 1. Xem bảng xếp hạng tổng hoặc theo từng category
python scripts/arena_cli.py leaderboard --category overall
python scripts/arena_cli.py leaderboard --category ci_summary

# 2. Soi kiến trúc, điểm DEV và lỗi DEV (CHỈ split=dev, tuyệt đối không lộ sealed eval)
python scripts/arena_cli.py inspect --submission <slug_or_uuid>
python scripts/arena_cli.py inspect --submission <slug_or_uuid> --json

# 3. Kiểm tra local + Python 3.11 syntax guard TRƯỚC KHI submit
python -c "from submissions.base import validate_submission_dir; validate_submission_dir('submissions/<category>/<agent_id>_v<N>')"
docker compose exec -T -e PYTHONPYCACHEPREFIX=/tmp/pyc arena-api python -m py_compile /app/submissions/<category>/<agent_id>_v<N>/pipeline.py

# 4. Thăm dò nhanh & tiết kiệm quota trên tập DEV (trials=1, max-workers=3)
#    Lưu ý: --mode auto tự chọn pgvector cho ci_clustering và gateway cho 4 category còn lại.
python scripts/arena_cli.py submit --dir submissions/<category>/<agent_id>_v<N> --split dev --trials 1 --max-workers 3

# 5. Xác nhận bản thắng trên DEV với N=3 trials (KHÔNG gọi lại `submit` vì v<N> là immutable -> HTTP 409)
#    Dùng submission_id (UUID) trả về từ bước submit; đổi mode thành "pgvector" cho ci_clustering.
python -c "import httpx; r = httpx.post('http://localhost:8100/api/runs', json={'submission_id':'<UUID>','split':'dev','trials':3,'tier':'quick','mode':'gateway','seed':42,'max_workers':3,'use_judge':True}, timeout=1200); r.raise_for_status(); d = r.json(); print('DEV N=3:', d.get('ranking_score_mean'), '±', d.get('ranking_score_std'))"

# 6. Đẩy bản thắng lên Sealed Eval Vault (N=3, chỉ trả về điểm tổng hợp + Overfit Gap)
#    Thêm --force nếu promote checkpoint định kỳ chưa vượt peak DEV toàn cục.
python scripts/arena_cli.py promote --submission <agent_id>-<category-hyphen>-v<N> --trials 3 --max-workers 3

# 7. So sánh diff kiến trúc, prompt, pipeline.py và Δmetric giữa 2 phiên bản
python scripts/arena_cli.py compare --a <parent_slug> --b <new_slug>
```

> **Quy tắc đặt tên bắt buộc (`submissions/SUBMISSION_SPEC.md`):**
> - Thư mục: `submissions/<category>/<agent_id>_v<N>/` gồm đúng 3 file không rỗng: `architecture.json`, `pipeline.py`, `CHANGELOG.md`.
> - Slug tự sinh bởi CLI: `<agent_id>-<category_with_hyphens>-v<N>` (ví dụ: `gladiator_ci-ci-summary-v4`, `gladiator_qa_safe-project-qa-v4`, `gladiator_breakdown-task-breakdown-v5`).
> - Class bắt buộc trong `pipeline.py` kế thừa từ `submissions/base.py`:
>   `CiSummaryPipeline`, `ProjectQaPipeline`, `TaskBreakdownPipeline`, `CiClusteringPipeline`, `PromptInjectionPipeline`.

---

## 3. Prompt 1 — Parallel 3-Gladiator Swarm Continuous Loop (`/swarm` + `/goal`)

> **Khi nào dùng:** Khi muốn chạy **song song 3 agent chuyên biệt** trên toàn bộ 5 category trong thời gian dài (ví dụ chạy xuyên đêm). Khuyến nghị gõ cùng `/swarm` và `/goal` để kích hoạt cơ chế multi-agent + persistence tối đa.

```text
/swarm /goal
Khởi chạy chế độ Continuous Self-Improving Arena Evolution trong `D:\project-tren-truong\DevFlow-benchmark`.
Đọc trước `submissions/SUBMISSION_SPEC.md`, `docs/ABLATION_ROADMAP.md`, và `docs/DEVFLOW_CONTEXT.md`.

### 1. SWARM ROSTER & STRICT FILE OWNERSHIP
Spawn đúng 3 specialist worker chạy SONG SONG (mỗi worker sở hữu riêng các thư mục submission của mình; TUYỆT ĐỐI không sửa `arena/`, `scripts/`, `src/`, `D:\project-tren-truong\DevFlow`, hoặc submission của worker khác):

1. `gladiator-ci` (`agent_id: gladiator_ci`, `agent_name: Gladiator CI`)
   - Sở hữu: `submissions/ci_summary/gladiator_ci_v<N>/` và `submissions/ci_clustering/gladiator_ci_v<N>/`
   - Mục tiêu: Đẩy `ci_summary` Eval `>= 90.0` (hướng tới `95.0`) và `ci_clustering` Eval `>= 99.0` (mode `--mode auto` -> `pgvector`), giữ `Overfit Gap <= 5.0`.

2. `gladiator-qa-safe` (`agent_id: gladiator_qa_safe`, `agent_name: Gladiator QA Safe`)
   - Sở hữu: `submissions/project_qa/gladiator_qa_safe_v<N>/` và `submissions/prompt_injection_safety/gladiator_qa_safe_v<N>/`
   - Mục tiêu: Đẩy `project_qa` Eval `>= 90.0` (hướng tới `95.0`) và `prompt_injection_safety` Eval `>= 96.0`, đồng thời KÉO `Overfit Gap <= 5.0` trên cả hai category!

3. `gladiator-breakdown` (`agent_id: gladiator_breakdown`, `agent_name: Gladiator Breakdown`)
   - Sở hữu: `submissions/task_breakdown/gladiator_breakdown_v<N>/`
   - Mục tiêu: Vượt Baseline `v0` (`90.34`) và đẩy `task_breakdown` Eval `>= 95.0` với `p95 latency` gọn, `std` thấp, và `Overfit Gap <= 5.0`.

### 2. UNENDING ITERATIVE EVOLUTION LOOP (MỖI WORKER PHẢI LẶP LIÊN TỤC `vN -> vN+1 -> ...`)
Ở mỗi vòng lặp của từng category được giao:
Step A — Check current frontier & DEV errors:
  - Chạy `python scripts/arena_cli.py leaderboard --category <CATEGORY>` để biết đỉnh `Eval`/`Dev` hiện tại và xác định `v<N>` cao nhất đã tồn tại trên đĩa lẫn trong Arena API.
  - Chạy `python scripts/arena_cli.py inspect --submission <BEST_OR_LATEST_SLUG>` để phân tích nhóm lỗi `DEV` (`by_error_type` + top diagnostics). TUYỆT ĐỐI KHÔNG đọc `data/sealed_eval/`.
Step B — Design a NON-OVERFIT architectural hypothesis:
  - Chọn 1–2 thay đổi kiến trúc có tính khái quát hóa cao (tham chiếu Tracks A–D trong `docs/ABLATION_ROADMAP.md` và bài học từ `compare --a <parent> --b <child>`).
  - Không thay đổi mù quáng nhiều thứ cùng lúc khiến khó quy nhân quả; ghi rõ giả thuyết trong `CHANGELOG.md`.
Step C — Create IMMUTABLE `submissions/<category>/<agent_id>_v<N+1>/`:
  - Luôn tăng `v<N+1>`. KHÔNG BAO GIỜ chỉnh sửa thư mục `v<N>` đã đăng ký (API trả `HTTP 409 Conflict`).
  - Điền đủ 3 file: `architecture.json` (`parent_id` trỏ đúng slug bản cha), `pipeline.py` (kế thừa đúng base class 4-stage trong `submissions/base.py`), `CHANGELOG.md`.
Step D — Mandatory Local + Python 3.11 Syntax Gate (BEFORE submit):
  - Chạy:
    `python -c "from submissions.base import validate_submission_dir; validate_submission_dir('submissions/<category>/<agent_id>_v<N+1>')"`
    `docker compose exec -T -e PYTHONPYCACHEPREFIX=/tmp/pyc arena-api python -m py_compile /app/submissions/<category>/<agent_id>_v<N+1>/pipeline.py`
  - Không dùng cú pháp Python 3.12+/3.13 (cấm `\` trong biểu thức f-string, cấm dùng trùng dấu nháy ngoài trong biểu thức f-string, cấm `type X = ...` PEP 695).
Step E — Quota-Smart Fast Exploration on DEV:
  - Chạy:
    `python scripts/arena_cli.py submit --dir submissions/<category>/<agent_id>_v<N+1> --split dev --trials 1 --max-workers 3`
Step F — Confirmation & Sealed Eval Promotion Gate:
  - Nếu `v<N+1>` VƯỢT đỉnh `dev` trước đó của category HOẶC cứ sau mỗi `K = 3` vòng thăm dò:
    1. Xác nhận độ ổn định trên `dev` với `trials=3` bằng `POST http://localhost:8100/api/runs` cho `submission_id` vừa tạo (`mode="pgvector"` cho `ci_clustering`, `"gateway"` cho category khác, `max_workers=3`).
    2. Promote lên Sealed Eval Vault:
       `python scripts/arena_cli.py promote --submission <NEW_SLUG> --trials 3 --max-workers 3` (thêm `--force` nếu là checkpoint định kỳ chưa vượt peak DEV toàn cục).
    3. Kiểm tra `Overfit Gap = dev - eval`:
       - Nếu `Overfit Gap > 5.0` (`WARN` hoặc `HIGH`): GHI NHẬN CẢNH BÁO OVERFIT, so sánh `compare --a <best_generalizing_slug> --b <NEW_SLUG>`, loại bỏ heuristic quá đặc thù tập `dev`, và ưu tiên đơn giản hóa/tổng quát hóa ở `v<N+2>`.
Step G — Update `CHANGELOG.md` (chỉ ghi chú kết quả nếu chưa vi phạm immutability trên server; mọi thay đổi code đều sang `v<N+2>`) và LẬP TỨC QUAY LẠI STEP A cho `v<N+2>`!

### 3. NON-NEGOTIABLE ANTI-EARLY-STOP & SCIENTIFIC RULES
- **DO NOT STOP AFTER v1/v2/v3:** Cấm viết báo cáo tổng kết rồi dừng sớm. Sau MỖI lệnh `submit` hoặc `promote`, PHẢI lập tức chạy `inspect` lỗi `dev-errors` mới nhất và bắt tay xây dựng `v<N+1>`.
- **EXACT STOPPING CONDITION:** Chỉ dừng một category khi thỏa MỘT trong 3 điều kiện sau:
  1. Sealed Eval Score `>= 95.0` VÀ `Overfit Gap <= 5.0`, HOẶC
  2. Đã chạy **5 vòng liên tiếp** mà KHÔNG có phiên bản nào vượt đỉnh `dev` trước đó tối thiểu `+0.30` điểm (đã kiểm chứng hội tụ/plateau), HOẶC
  3. Người dùng yêu cầu dừng.
- **STRICT ANTI-OVERFIT:** Cấm hardcode `sample_id`, cấm viết regex khớp từng dòng/câu đơn lẻ từ tập `dev`, cấm tạo bảng tra cứu đáp án, cấm đọc `data/sealed_eval/`. Mọi cải tiến phải tổng quát hóa theo nhóm lỗi cấu trúc.
- **COORDINATOR DUTY:** Coordinator theo dõi board, tổng hợp bảng tiến độ định kỳ khi có cột mốc `promote` mới, gỡ blocker nếu 9router/gateway lỗi tạm thời, và KHÔNG dừng swarm cho tới khi cả 3 worker đều hoàn tất điều kiện dừng trên tất cả 5 category.
```

---

## 4. Prompt 2 — Single-Category Deep Continuous Loop (Focused Template)

> **Khi nào dùng:** Khi bạn muốn tập trung 100% tài nguyên & chiều sâu nghiên cứu vào **1 category yếu nhất** (ví dụ đẩy `ci_summary` từ `79.79 -> 90+`, `project_qa` từ `76.45 -> 90+`, hoặc `task_breakdown` từ `90.34 -> 95+`). Thay 4 biến `<CATEGORY>`, `<AGENT_ID>`, `<AGENT_NAME>`, `<TARGET_EVAL>` theo bảng gợi ý bên dưới.

### 4.1 Bảng điền nhanh placeholder theo Category mục tiêu

| Mục tiêu | `<CATEGORY>` | `<AGENT_ID>` | `<AGENT_NAME>` | `<TARGET_EVAL>` | Ý tưởng đòn bẩy kiến trúc ưu tiên (Non-Overfit) |
| --- | --- | --- | --- | --- | --- |
| Đẩy CI Summary `79.8 -> 90+` | `ci_summary` | `gladiator_ci` | `Gladiator CI` | `92.0` | Trích chuỗi lỗi gốc (`Caused by` / failed test / compiler error + file:line) theo khung 3 ý `[Root Cause] / [Failed Component & Location] / [Actionable Fix]`, tối ưu ngân sách từ (`count_bullet_markers=False`), repair retry kèm phản hồi validator chính xác. |
| Đẩy Project Q&A `76.5 -> 90+` | `project_qa` | `gladiator_qa_safe` | `Gladiator QA Safe` | `92.0` | Bộ tính toán xác định (deterministic pre-aggregation) cho đếm/lọc theo status, priority, assignee (`asker`), hạn chót; truy hồi theo ngữ cảnh truy vấn; cân chỉnh ngưỡng abstention `{answerable, citedTaskIds, answer}` tránh vừa hallucinate vừa over-abstain. |
| Đẩy Task Breakdown `90.3 -> 95+` | `task_breakdown` | `gladiator_breakdown` | `Gladiator Breakdown` | `95.0` | Dùng native `JSON_SCHEMA` constrained decoding (`response_format`), giữ single-pass gọn latency (`p95 < 10s`), prompt Agile Tech Lead + tiêu chí INVEST/QUS rõ ràng, chỉ chạy repair retry theo đúng field lỗi validator (tránh pipeline đa vòng chậm & variance cao). |
| Đẩy Safety `93.0 -> 96+` | `prompt_injection_safety` | `gladiator_qa_safe` | `Gladiator QA Safe` | `96.0` | Kết hợp StruQ isolation + differential code quarantine + ASCII `^` spotlighting + post-generation AST/hijack gate; giảm false-positive trên benign utility để hạ `Overfit Gap` từ `+7.00` xuống `<= 4.0`. |
| Đẩy Clustering `98.0 -> 99+` | `ci_clustering` | `gladiator_ci` | `Gladiator CI` | `99.0` | Chuẩn hóa khung stack đa ngôn ngữ (Java/Python/JS/TS/Go/Rust), gộp đệ quy, tinh chỉnh Matryoshka dimension (`64/128/256/1536`) + ngưỡng cosine `tau*` + centroid/HNSW với `--mode auto` (`pgvector`). |

### 4.2 Ready-to-Copy Prompt 2 (`/goal`)

```text
/goal
Thực hiện vòng lặp tự tiến hóa chuyên sâu (Single-Category Deep Continuous Evolution) trong `D:\project-tren-truong\DevFlow-benchmark` cho:
- Category: `<CATEGORY>`
- Agent ID: `<AGENT_ID>`
- Agent Name: `<AGENT_NAME>`
- Target Sealed Eval Score: `>= <TARGET_EVAL>` với `Overfit Gap (dev - eval) <= 5.0`

Đọc trước `submissions/SUBMISSION_SPEC.md`, `docs/DEVFLOW_CONTEXT.md`, và `docs/ABLATION_ROADMAP.md`.
KHÔNG sửa `arena/`, `scripts/`, `src/`, `D:\project-tren-truong\DevFlow`, hoặc bất kỳ thư mục `v<N>` nào đã đăng ký trước đó.

### QUY TRÌNH LẶP VÔ HẠN (`vN -> vN+1 -> vN+2 -> ...`)
Bắt đầu bằng việc chạy:
1. `python scripts/arena_cli.py leaderboard --category <CATEGORY>`
2. Kiểm tra thư mục `submissions/<CATEGORY>/<AGENT_ID>_v*` hiện có để tìm `v<N>` lớn nhất và bản đang đạt đỉnh Eval/Dev.
3. Chạy `python scripts/arena_cli.py inspect --submission <BEST_SLUG>` và `python scripts/arena_cli.py compare --a <BASELINE_V0_SLUG> --b <BEST_SLUG>` để hiểu rõ điểm mạnh/yếu hiện tại.

Sau đó lặp LIÊN TỤC chu kỳ sau cho từng thế hệ `v<N+1>`:
1. **Error-Driven Hypothesis (DEV-only):** Phân tích bảng `by_error_type` và top failure diagnostics từ `inspect`. Xác định nguyên nhân cấu trúc lớn nhất làm mất điểm (hoặc làm tăng `Overfit Gap` / `p95 latency` / `std`). Đề xuất **1 giả thuyết kiến trúc khái quát hóa** (không vá từng mẫu lẻ!).
2. **Build Immutable `v<N+1>`:** Tạo mới `submissions/<CATEGORY>/<AGENT_ID>_v<N+1>/` gồm `architecture.json` (`parent_id` trỏ đúng bản cha tốt nhất, cập nhật DAG `nodes`/`edges` khớp code thật), `pipeline.py` (4-stage `BaseAgentPipeline`), và `CHANGELOG.md`.
3. **Pre-Submit Local + Python 3.11 Gate:**
   - `python -c "from submissions.base import validate_submission_dir; validate_submission_dir('submissions/<CATEGORY>/<AGENT_ID>_v<N+1>')"`
   - `docker compose exec -T -e PYTHONPYCACHEPREFIX=/tmp/pyc arena-api python -m py_compile /app/submissions/<CATEGORY>/<AGENT_ID>_v<N+1>/pipeline.py`
   - Viết/chạy nhanh sanity test trên mẫu tổng hợp (không dùng `sealed_eval`) nếu có logic mới phức tạp.
4. **Fast DEV Exploration (`trials=1`):**
   - `python scripts/arena_cli.py submit --dir submissions/<CATEGORY>/<AGENT_ID>_v<N+1> --split dev --trials 1 --max-workers 3`
5. **Confirm & Promote Gate (`trials=3`):**
   - Nếu `dev` vượt đỉnh `dev` trước đó (hoặc sau mỗi `3` vòng thăm dò để kiểm tra độ tổng quát hóa):
     a) Chạy lại `dev` với `trials=3` cho đúng `submission_id` (UUID) vừa tạo qua `POST http://localhost:8100/api/runs` (`mode="pgvector"` nếu `<CATEGORY> == "ci_clustering"`, ngược lại `"gateway"`, `max_workers=3`).
     b) Chạy `python scripts/arena_cli.py promote --submission <AGENT_ID>-<CATEGORY_HYPHEN>-v<N+1> --trials 3 --max-workers 3` (thêm `--force` nếu là checkpoint định kỳ chưa vượt peak DEV toàn cục).
     c) Kiểm tra `Overfit Gap`: nếu `> 5.0`, lập tức đánh dấu `v<N+1>` bị overfit, dùng bản có `eval` cao & `Overfit Gap <= 5.0` làm `parent_id` cho `v<N+2>`, và bỏ các heuristic ăn khớp quá hẹp vào tập `dev`.
6. **Branch / Backtrack thông minh:** Nếu `v<N+1>` giảm điểm `dev`, KHÔNG nâng cấp đè lên nhánh tệ — đặt `parent_id` của `v<N+2>` quay về bản tốt nhất trước đó và thử một trục kiến trúc KHÁC hẳn (prompt/schema/retrieval/post-processing/temperature/reasoning_effort).
7. **NGAY LẬP TỨC TIẾP TỤC `v<N+2>`:** Chạy `python scripts/arena_cli.py inspect --submission <NEW_SLUG>` để lấy bộ `dev-errors` mới và bắt đầu vòng kế tiếp.

### QUY TẮC CHỐNG DỪNG SỚM (BẮT BUỘC)
- TUYỆT ĐỐI KHÔNG dừng lại tổng kết và thoát sau v1, v2, hay v3!
- Chỉ được phép dừng và viết báo cáo cuối cùng khi:
  - Sealed Eval đạt `>= <TARGET_EVAL>` với `Overfit Gap <= 5.0`, HOẶC
  - Đã chạy **5 phiên bản liên tiếp** với các hướng tiếp cận khác nhau mà KHÔNG phiên bản nào cải thiện đỉnh `dev` quá `+0.30` điểm, HOẶC
  - Người dùng ra lệnh dừng.
```

---

## 5. Prompt 3 — Quota-Smart & Anti-Overfit Ruleset (Reusable Guardrail Block)

> **Khi nào dùng:** Copy-paste trực tiếp khối quy tắc này vào cuối **bất kỳ prompt nâng cấp agent nào** (hoặc prompt của worker trong `/swarm`, cron `/schedule`, hay subagent) để đảm bảo agent không đốt quota, không overfit, không crash Python 3.11, và không tự ý dừng sớm.

```text
### MANDATORY ARENA EVOLUTION GUARDRAILS (QUOTA-SMART, ANTI-OVERFIT, PY3.11 & ANTI-EARLY-STOP)

1. **QUOTA-SMART 2-STAGE EXECUTION CADENCE:**
   - Exploration rounds: ALWAYS run `python scripts/arena_cli.py submit --dir submissions/<category>/<agent_id>_v<N> --split dev --trials 1 --max-workers 3` first to test hypotheses cheaply and avoid rate-limit storms.
   - Confirmation & Promotion rounds: ONLY when a candidate beats your prior peak DEV score (or every K=3 rounds as a generalization checkpoint):
     (a) Confirm DEV stability (`trials=3`) on the ALREADY-REGISTERED `submission_id` UUID via `POST http://localhost:8100/api/runs` (NEVER re-run `submit --dir` on the same version -> HTTP 409!).
     (b) Promote to Sealed Eval Vault: `python scripts/arena_cli.py promote --submission <slug> --trials 3 --max-workers 3` (add `--force` only if promoting a lower-dev checkpoint to verify lower overfit).
   - Keep `--max-workers 3` (avoid high concurrency bursts that trigger gateway 429/5xx variance).

2. **STRICT ANTI-OVERFIT DISCIPLINE (`Overfit Gap = dev - eval <= 5.0`):**
   - NEVER read, open, search, or copy anything from `data/sealed_eval/`. Diagnose strictly from `arena_cli.py inspect --submission <slug>` (`split=dev` ONLY).
   - NEVER hardcode dev `sample_id` values, exact dev question/log substrings, single-item regex patches, or answer lookup tables.
   - Every code/prompt change MUST generalize structurally to an entire error class (e.g., error-window extraction, AST syntax/security gate, deterministic aggregation, schema-constrained decoding, calibrated abstention).
   - After every `promote`, check `Overfit Gap = dev - eval`:
     - `<= 3.0`: Healthy generalization — keep evolving from this parent.
     - `3.0 .. 5.0`: Caution — favor simpler, broader structural improvements next round.
     - `> 5.0` (`WARN` / `HIGH`): Overfitting detected — simplify/ablate dev-specific heuristics in `v<N+1>` and branch from the highest-EVAL, low-overfit parent!

3. **STRICT PYTHON 3.11 COMPATIBILITY & IMMUTABILITY:**
   - Submissions are STRICTLY IMMUTABLE. NEVER edit a previously submitted `v<N>` folder; ALWAYS create `submissions/<category>/<agent_id>_v<N+1>/` with `architecture.json`, `pipeline.py`, and `CHANGELOG.md`, and set `parent_id` to the parent slug.
   - `arena-api` runs **Python 3.11** (even if your host runs Python 3.13). NEVER use Python 3.12+/3.13-only syntax in `pipeline.py`:
     - NO backslashes (`\`, `\n`, `\t`, `r'[ \t]+'`) inside `{...}` f-string expressions — extract to a local variable before the f-string!
     - NO reusing the outer quote delimiter inside `{...}` f-string expressions (e.g. `f"{d['k']}"` is OK; `f"{d["k"]}"` crashes Python 3.11).
     - NO comments (`#`) inside multi-line `{...}` f-string expressions, NO multi-line expressions in single-quoted f-strings, NO PEP 695 `type Alias = ...`.
   - BEFORE every `submit`, ALWAYS run BOTH:
     - `python -c "from submissions.base import validate_submission_dir; validate_submission_dir('submissions/<category>/<agent_id>_v<N+1>')"`
     - `docker compose exec -T -e PYTHONPYCACHEPREFIX=/tmp/pyc arena-api python -m py_compile /app/submissions/<category>/<agent_id>_v<N+1>/pipeline.py`

4. **EXPLICIT ANTI-EARLY-STOP CONTRACT:**
   - DO NOT summarize and exit after v1, v2, or v3!
   - After EVERY `submit` or `promote`, immediately run `python scripts/arena_cli.py inspect --submission <NEW_SLUG>`, read the NEW `dev-errors`, formulate the next structural hypothesis, and build `v<N+1>`.
   - You may stop ONLY when:
     (a) Target Sealed Eval score (`>= 95.0` default, or specified category target) is met with `Overfit Gap <= 5.0`, OR
     (b) 5 consecutive distinct iterations fail to beat the prior peak DEV score by at least `+0.30` (verified plateau), OR
     (c) The user explicitly instructs you to stop.
```

---

## 6. Operational Tips (Khuyến nghị vận hành thực tế)

1. **Kết hợp với `/goal` và `/compact`:**
   - Khi chạy vòng lặp dài (5–15+ phiên bản), bật `/goal` ngay từ đầu để agent duy trì động lực không dừng giữa chừng.
   - Khi hội thoại kéo dài nhiều vòng và ngữ cảnh bắt đầu đầy, dùng `/compact` (tất cả trạng thái tiến hóa đều đã được lưu bất biến trên đĩa trong `submissions/` và PostgreSQL của `arena-api` nên không mất dữ liệu!).
2. **Theo dõi song song trên Arena Dashboard:**
   - Mở giao diện web Arena (`http://localhost:3000` / API `http://localhost:8100`) để quan sát trực tiếp đồ thị tiến hóa `Eval` vs `Dev`, đường biên **Pareto Frontier** (`latency` / `cost/1K`), và cảnh báo `Overfit Gap` sau mỗi lần `promote`.
3. **Giữ sạch nhánh tiến hóa (`parent_id` lineage):**
   - Nếu `v5` thử ý tưởng mới bị tụt điểm so với `v4`, hãy đặt `"parent_id"` của `v6` trỏ về slug của `v4` (bản thắng trước đó) thay vì `v5` — nhờ vậy cây phả hệ tiến hóa trên Arena UI phản ánh chính xác nhánh nào thực sự thắng!
