# Kế Hoạch & Bộ Prompt Triển Khai `T-079 → T-082` (DevFlow-benchmark → DevFlow)

> **Mục đích:** Tài liệu này liệt kê chính xác các mục còn thiếu của **`T-079`**, thứ tự triển khai chuẩn kỹ thuật, và **5 prompt copy-paste độc lập theo từng giai đoạn** để bạn dán trực tiếp vào workspace **`D:\project-tren-truong\DevFlow`** (riêng Giai đoạn 0 chạy ở `DevFlow-benchmark`).  
> Mỗi prompt đã gắn sẵn **exact Trello Card ID, List ID, Checklist Item ID** và lệnh `node .agents/skills/trello-management/scripts/trello.js` để agent **tự động cập nhật Trello đầy đủ** khi chạy xong.

---

## 1. Chi Tiết Các Mục Còn Thiếu Trên `T-079` (4/8 mục)

| # | Mục Checklist `T-079` (`6b21a0679c19350190c3f32e`) | CheckItem ID | Trạng thái | Chính xác còn thiếu gì? |
|---|---|---|---|---|
| AC1 | Bộ loader tải & lấy mẫu phân tầng (50–200 ca/tác vụ) từ 5 nhóm English dataset Quick-Start | `6b21a0690776d6729bcdb50d` | **ĐÃ XONG** | Đủ 10/10 dataset, `97,693` full / `853` quick, `0` leakage, `13/13` test pass. |
| **AC2** | Runner chạy lặp `N=3` trên tối thiểu **2–4 model ứng viên (OpenAI / Gemini)** qua đúng prompt & validator DevFlow | `6b21a06aae865f89e1ad0065` | **THIẾU 1 PHẦN** | Runner & parity đã xong (`42/42` bản `N=3`), nhưng mới chạy **1 model** (`cx/gpt-6.1-terra`). Cần chạy thêm ít nhất **1–2 model khác** trên mốc `v0` (vd. `gpt-4o-mini` / `gemini-2.5-flash` / `deepseek-v4.1-flash-free`) để đủ 2–4 model. |
| AC3 | Tự động tính đủ metric deterministic & semantic/judge + `p95 Latency` & `Cost/1K` | `6b21a06b64be899247760037` | **ĐÃ XONG** | Đủ 5 evaluator trong `src/evaluators/` (`90/90` test pass: 63 host + 27 container `arena-api`). |
| **AC4** | Xuất báo cáo Markdown/CSV cho **Bảng 1 (Backbone Comparison + Pareto)**, **Bảng 2 (Ablation Δmetric)** và **file mẫu Human Calibration (`Cohen's κ`)** | `6b21a06c549daf0093bdb966` | **THIẾU 1 PHẦN** | Đã có báo cáo Bảng 2 MD (`final_5_champions.md`) + Pareto UI, **chưa có** script trong `src/reporting/` xuất CSV/MD Bảng 1 & Bảng 2 và **chưa có** script xuất mẫu **Human Calibration 15–20%** (`results/calibration/<task>_human_sheet.csv`) + tính `Cohen's kappa` / `Spearman's rho`. |
| DoD1 | Không commit API key hoặc dataset dung lượng lớn vào git | `6b21a06dd642e359741aca02` | **ĐÃ XONG** | `.gitignore` đã chặn `.env`, `data/raw/`, `data/splits/{train,dev,eval}/`, `results/raw/`. |
| **DoD2** | Có `README.md` hướng dẫn chạy tái lập từng tác vụ từ đầu cho người mới | `6b21a06e992548595f539a10` | **CẦN CẬP NHẬT** | `README.md` hiện vẫn là bản khung cũ (`Planned Repository Layout`), **chưa có** lệnh chạy Docker Compose 5 container (`9router`, `arena-db`, `arena-embed`, `arena-api`, `arena-ui`), `download_datasets.py`, `build_splits.py`, `arena_cli.py`, và `run_baseline_v0.py`. |
| DoD3 | Báo cáo baseline đầu tiên chạy thành công và đối chiếu được với `T-080`, `T-081`, `T-082` | `6b21a06f17cbf0326219f45a` | **ĐÃ XONG** | Đã có `baseline_v0_anchor.md`, `overnight_evolution_report.md`, `final_5_champions.md`. |
| **DoD4** | PR nhắm vào `develop` được review & merge | `6b21a070b4f284cb64efe550` | **CHƯA LÀM** | Toàn bộ file trong `DevFlow-benchmark` (`arena/`, `src/`, `submissions/`, `scripts/`, `tests/`, `results/reports/`) vẫn đang **untracked/modified** trên `main` cục bộ — chưa commit, chưa push, chưa mở PR. |

*(Ghi chú bổ sung cho báo cáo/đồ án — không bắt buộc chặn port `T-080..T-082`: 2 điểm cắt chuỗi trong `src/evaluators/common.py` dòng `966` [`context_json[:3500]`] và dòng `1027` [`pred_str[:2500]`] + chạy chốt cuối Cross-family Judge có thể thực hiện sau khi port xong `T-080..T-082`.)*

---

## 2. Sơ Đồ Thứ Tự 5 Giai Đoạn (Nên Chạy Tuần Tự)

```text
[GĐ 0] Đóng gọn T-079 (tại DevFlow-benchmark)
   │   README + src/reporting/ + Human Calibration + commit/push + tick Trello
   ▼
[GĐ 1] T-080 [P0] (tại DevFlow) ──> PR #1 vào develop ──> Trello In Review (8/9)
   │   CI Summary v4 + CI Clustering v1/v8 + Flyway V41+ HNSW/centroid + Micrometer
   ▼
[GĐ 2] T-081 [P1] (tại DevFlow) ──> PR #2 vào develop ──> Trello In Review (7/8)
   │   Task Breakdown v1 (Native JSON Schema) + Feedback Repair Retry + Per-Feature Routing
   ▼
[GĐ 3] T-082 [P1] (tại DevFlow) ──> PR #3 vào develop ──> Trello In Review (7/8)
   │   Project Q&A v9 (asker + query-scoped + toggleable NLI) + Safety v5 + ChatStreamService router
   ▼
[GĐ 4] Hậu merge & Mode B Verification (tại DevFlow)
       /openspec-archive-change + Mode B smoke check + tick PR merged + chuyển Done trên Trello
```

> **Lưu ý quy tắc Trello & Git của `DevFlow`:**
> - **List IDs (`development`):** `To Do` = `6aa2a6f88929c8c5e64b0cc6` · `In Progress` = `6aa2a708b202fdf02e8858de` · `In Review` = `6aa2ad215698374992fc6654` · `Done` = `6aa2a701c3f781dbc0abc59c`.
> - **KHÔNG tự chuyển thẻ sang `Done` hay tự tick mục "PR review & merge" trước khi PR thực sự được merge vào `develop`!** Mỗi giai đoạn code kết thúc ở trạng thái **`In Review`** với PR mở nhắm vào `--base develop` (vì branch mặc định trên GitHub là `main`).
> - Nếu chạy **GĐ 1 → GĐ 2 → GĐ 3** tuần tự: hãy merge PR trước rồi mới `git fetch origin` tạo branch tiếp theo (hoặc nếu mở song song 3 PR thì branch sau kiểm tra `V<max+1>` trước khi merge để không trùng số Flyway / xung đột `AiProperties.java`).

---

## 3. Prompt Giai Đoạn 0 — Đóng Gọn `T-079` (Chạy tại `D:\project-tren-truong\DevFlow-benchmark`)

> **Dán prompt này trong workspace `D:\project-tren-truong\DevFlow-benchmark`:**

```text
Hãy hoàn thiện nốt các mục còn thiếu của thẻ Trello T-079 trong D:\project-tren-truong\DevFlow-benchmark rồi cập nhật đầy đủ lên Trello (KHÔNG sửa code ứng dụng bên D:\project-tren-truong\DevFlow).

### 1. Chuyển Trello T-079 sang In Progress trước khi làm
Chạy trong D:\project-tren-truong\DevFlow:
node .agents/skills/trello-management/scripts/trello.js move-card 6b21a0679c19350190c3f32e 6aa2a708b202fdf02e8858de

### 2. Hoàn thiện đúng 3 đầu việc kỹ thuật còn thiếu trong DevFlow-benchmark
1. **Reporting & Human Calibration (`src/reporting/`):**
   - Tạo `src/reporting/export_reports.py` đọc trực tiếp từ Arena API (`http://localhost:8100`, `trust_env=False`) hoặc `arena-db` để xuất:
     - `results/reports/table1_backbone_comparison.md` & `.csv` (so sánh các backbone model đã chạy ở mốc `v0` kèm `mean ± std`, `p95`, `Cost/1K`).
     - `results/reports/table2_ablation_all.md` & `.csv` (toàn bộ 42 submission `dev` vs `eval`, `Δ vs v0`, `Overfit Gap`, `p95`, `Cost/1K`).
     - `results/reports/pareto_frontier.png` (biểu đồ Pareto Cost–Quality cho từng hạng mục nếu `matplotlib` có sẵn, bỏ qua êm nếu chưa cài).
   - Tạo `src/reporting/human_calibration.py`:
     - Lệnh `export`: lấy mẫu phân tầng mù tên model 15–20% (tối thiểu 15–30 mẫu/tác vụ CHỈ từ `dev` split — TUYỆT ĐỐI KHÔNG đọc `data/splits/eval/`!) xuất ra `results/calibration/<task>_human_sheet.csv` (có cột `blind_id`, `sample_id`, `input_preview`, `candidate_output`, `human_score_1_5`, `human_binary_pass`, `notes`; lưu riêng mapping key vào `results/calibration/.blind_key.json` đã git-ignore).
     - Lệnh `score`: đọc CSV đã chấm và tính `Cohen's kappa` & `Spearman's rho` so với điểm Judge (kèm unit test tại `tests/test_reporting.py`).
   - Chạy thử `export_reports.py` và `human_calibration.py export` để sinh đầy đủ file mẫu thực tế (lưu ý `results/calibration/` chứa mẫu `dev`, đảm bảo `.gitignore` chặn `.blind_key.json` và không bao giờ lộ raw `eval`).
2. **Cập nhật `README.md` (DoD2):**
   - Viết lại `README.md` ngắn gọn, rõ ràng, phản ánh đúng cấu trúc hiện tại của repo: hướng dẫn chạy từ đầu cho người mới gồm: (a) copy `.env.example` -> `.env`, (b) `docker compose up -d` (5 container: `9router:20128`, `arena-db:5433`, `arena-embed:8101`, `arena-api:8100`, `arena-ui:5174`), (c) đăng nhập `9router` & cấu hình API key, (d) `python scripts/download_datasets.py --verify`, (e) `python scripts/build_splits.py --seed 42`, (f) `python scripts/run_baseline_v0.py`, (g) dùng `scripts/arena_cli.py` (`leaderboard`, `inspect`, `submit`, `promote`, `compare`), (h) xuất báo cáo & Human Calibration, (i) chạy `pytest -v tests/`.
3. **Kiểm tra AC2 (Backbone thứ 2 — tùy chọn theo quota hiện có):**
   - Kiểm tra `/v1/models` trên `9router` hoặc `.env` xem có sẵn model thứ 2 đang hoạt động không (vd. `gpt-4o-mini`, `gemini-2.5-flash`, `opencode/deepseek-v4.1-flash-free`, `opencode/nemotron-3.5-lightning-free`).
   - Nếu CÓ và chạy không lỗi, chạy thêm `v0` Baseline `N=1` (hoặc `N=3` nếu đủ quota, `max_workers=2`) cho 1 model ứng viên thứ 2 rồi chạy lại `export_reports.py` để lấp đầy Bảng 1. Nếu KHÔNG có quota/model thứ 2, KHÔNG chặn tiến độ — ghi rõ trạng thái trong báo cáo và để trống AC2 trên Trello.

### 3. Kiểm tra an toàn Git, Commit & Push (DoD1 & DoD4)
- Kiểm tra `git status` và `git check-ignore`: đảm bảo `.env`, `data/raw/`, `data/splits/`, `results/raw/`, `results/calibration/.blind_key.json`, `arena/ui/node_modules/` TUYỆT ĐỐI KHÔNG bị stage.
- Chạy `python -m pytest -v tests/` (tất cả phải PASS 100%).
- Tạo commit sạch (Conventional Commits, vd. `feat(T-079): build DevFlow Agent Benchmark Arena, zero-leakage splits and reporting suite`) và push lên remote (kiểm tra branch remote hiện có; nếu chỉ có `main` thì push `feature/T-079-ai-benchmark-harness` và mở PR nếu phù hợp, hoặc báo lại cho tôi xác nhận trước khi merge).

### 4. Cập nhật Trello T-079 (`6b21a0679c19350190c3f32e`)
Chạy trong D:\project-tren-truong\DevFlow:
- Tick `complete` CHỈ những mục thực sự đã hoàn thành:
  - AC1 (`6b21a0690776d6729bcdb50d`)
  - AC2 (`6b21a06aae865f89e1ad0065`) — CHỈ tick nếu đã chạy đủ >=2 model `N=3`
  - AC3 (`6b21a06b64be899247760037`)
  - AC4 (`6b21a06c549daf0093bdb966`)
  - DoD1 (`6b21a06dd642e359741aca02`)
  - DoD2 (`6b21a06e992548595f539a10`)
  - DoD3 (`6b21a06f17cbf0326219f45a`)
  - DoD4 (`6b21a070b4f284cb64efe550`) — chỉ tick sau khi PR đã merge (hoặc để trống chờ tôi duyệt)
- Chuyển thẻ `T-079` sang `In Review` (`6aa2ad215698374992fc6654`).
- Thêm comment tóm tắt kết quả (42/42 submissions, link commit/PR, bảng 5 nhà vô địch `v0` vs Top #1 từ `results/reports/final_5_champions.md`, và ghi rõ các mục còn mở nếu AC2 chưa chạy model thứ 2).
```

---

## 4. Prompt Giai Đoạn 1 — `T-080` `[P0]` (Chạy tại `D:\project-tren-truong\DevFlow`)

> **Mục tiêu:** Vá 2 nút thắt P0 lớn nhất của DevFlow (**CI Summary** `39.31 → 83.07`, Fallback `47.4% → 0%`; **CI Clustering** `72.90 → 98.01`, Vector Coverage `0% → 100%`).  
> **Dán prompt này trong workspace `D:\project-tren-truong\DevFlow`:**

```text
Hãy triển khai trọn vẹn thẻ Trello T-080 (`[P0] Fix CI Summary Log Budget/Reducer & Unlock CI Failure Vector Clustering`) trong repo D:\project-tren-truong\DevFlow theo đúng chuẩn OpenSpec, module boundaries và git workflow của repo.

### 1. Đọc ngữ cảnh bắt buộc trước khi sửa code
1. Trong `DevFlow`: đọc `AGENTS.md`, `.agents/rules/coding-conventions.md`, `.agents/rules/module-boundaries.md`, `.agents/rules/git-workflow.md`, `.agents/skills/backend-dev/SKILL.md`, `.agents/skills/devflow-apply/SKILL.md`, và `.agents/skills/trello-management/SKILL.md`.
2. Đọc thẻ Trello `T-080`:
   `node .agents/skills/trello-management/scripts/trello.js get-card 6b21a071ed900616082864b4`
3. Đọc tài liệu & **2 kiến trúc vô địch** (CHỈ ĐỌC, KHÔNG sửa) từ `D:\project-tren-truong\DevFlow-benchmark`:
   - `D:\project-tren-truong\DevFlow-benchmark\results\reports\final_5_champions.md`
   - CI Summary #1 (`Gladiator CI v4`, Eval `83.07±0.05`, `+43.76` vs `v0`):
     `D:\project-tren-truong\DevFlow-benchmark\submissions\ci_summary\gladiator_ci_v4\{architecture.json,pipeline.py,CHANGELOG.md}`
   - CI Clustering #1 (`Gladiator CI v1`, Eval `98.01±0.00`, `+25.11` vs `v0`) + #2 (`Gladiator CI v8`, Eval `97.28±0.00`, persistent centroid + HNSW):
     `D:\project-tren-truong\DevFlow-benchmark\submissions\ci_clustering\gladiator_ci_v1\{architecture.json,pipeline.py}`
     `D:\project-tren-truong\DevFlow-benchmark\submissions\ci_clustering\gladiator_ci_v8\{architecture.json,pipeline.py}`

### 2. Khởi tạo Trello, Branch & OpenSpec
- Chuyển `T-080` sang `In Progress`:
  `node .agents/skills/trello-management/scripts/trello.js move-card 6b21a071ed900616082864b4 6aa2a708b202fdf02e8858de`
- Tạo branch từ `origin/develop` (PowerShell 5.1 dùng dấu `;` hoặc tách dòng):
  `git fetch origin`
  `git switch -c feature/T-080-fix-ci-summary-and-clustering-p0 origin/develop`
- Kiểm tra số Flyway migration lớn nhất trên `origin/develop` (hiện là `V40`, migration mới phải là `V<max+1>__ci_failure_clustering_hnsw_and_centroid.sql`; TUYỆT ĐỐI không sửa `V38`).
- Tạo OpenSpec change `openspec/changes/t-080-fix-ci-summary-and-clustering-p0` (`proposal.md`, delta specs, `design.md`, `tasks.md`) và chạy `openspec validate`.

### 3. Yêu cầu triển khai chi tiết (Java 21 / Spring Boot 3.4.5, TDD, ZERO `impl -> impl`)
#### Phần A — CI Failure Summary (`ai-impl`, `application.yml`, port từ `Gladiator CI v4`)
- Đồng bộ ngân sách cắt log theo `maxPromptChars - systemPrompt.length() - framingOverhead` (tối đa ~`9,600–11,500` chars, sửa dứt điểm lỗi lệch `maxLogSizeKb=32` vs `maxPromptChars=16000` gây `PROMPT_TOO_LARGE`).
- Nâng cấp `LogSanitizer.truncateAroundError` thành **Diversity-Aware Multi-Failure LogReducer** (giữ nguyên toàn bộ 6 pattern che secret, strip ANSI escape/timestamp/noise tải dependency, sửa điểm mù regex file/lỗi đa ngôn ngữ cho Java/Python/pytest/Ruff/Node.js/TS/leading-`/` runner paths, gom cửa sổ `grep` lỗi + `tail` nằm gọn trong ngân sách).
- Nâng cấp `CiSummaryPrompts` theo prompt zero-shot 3 ý cô đọng (`38–65` từ nội dung) từ `gladiator_ci_v4` (giữ nguyên random 24-hex `BEGIN CI LOG <id>` / `END CI LOG <id>` + chống injection).
- Sửa `CiSummaryValidator`: không đếm 3 dấu `"- "` / `"* "` vào tổng 100 từ.
- Nâng cấp `CiFailureSummarizerService`: bỏ gọi LLM khi log rỗng; thêm **1 lượt validator-feedback repair retry** (tối đa 2 lượt, truyền đúng lỗi validator lần 1); **không khóa vĩnh viễn idempotency** khi phải trả `FALLBACK_SUMMARY`.

#### Phần B — CI Failure Clustering (`gitci-impl`, `ai-impl`, Flyway, `application.yml`, port từ `v1` + `v8`)
- Tách độc lập cấu hình embedding (`provider`, `base-url`, `api-key`, `model`, `dimensions`, `threshold`) khỏi chat `AI_PROVIDER` trong `CiEmbeddingClient` (hỗ trợ OpenAI hoặc OpenAI-compatible local/9router, chạy được ngay cả khi chat dùng `AI_PROVIDER=gemini`; sửa nối URL `/v1/embeddings` an toàn).
- Thay allow-list 12 JDK frames cực gắt trong `CiClusterSignature` bằng bộ chuẩn hóa đa ngôn ngữ của `gladiator_ci_v1` (che secret/đường dẫn tuyệt đối/UUID/line number/số ngẫu nhiên, lọc framework boilerplate, gom đệ quy, mở rộng 10–15 frames, hỗ trợ template lỗi không có stack trace tương tự Drain nhẹ cho `LogHub-2.0`). Lưu ý giữ nguyên contract giữa `gitci-impl` và `ai-impl` (chỉ qua `-api` / `DevFlowEvent`, không import `impl -> impl`).
- Tạo migration Flyway mới `V<max+1>__ci_failure_clustering_hnsw_and_centroid.sql`:
  - Thêm bảng/cột lưu **persistent cluster centroid/medoid** (`vector`) và `member_count` để cụm không mất vector sau 7 ngày `log_expires_at` purge (theo `gladiator_ci_v8`).
  - Tạo **HNSW index** (`vector_cosine_ops`) trên `pgvector` (tương thích `dimensions` cấu hình được, mặc định `1536` cho `text-embedding-3-small` và hỗ trợ `384`/`64`/`128`/`256` rõ ràng trong thiết kế; ghi chú: với `BAAI/bge-small-en-v1.5` không cắt MRL).
- Cập nhật `CiFailureClusterStore` đọc/cập nhật running centroid chuẩn hóa L2 và dùng index `pgvector` với ngưỡng cosine cấu hình được (`tau`, mặc định `0.85`).
- Đăng ký Resilience4j CircuitBreaker `ciEmbedding` vào `CircuitBreakerRegistry` chung để metrics lộ ra `/actuator/prometheus`.

### 4. Kiểm thử & Xác minh bắt buộc
- Viết/cập nhật unit & integration test chứng minh: (i) log 16KB–200KB qua `LogSanitizer` không bị `PROMPT_TOO_LARGE`, (ii) `CiSummaryValidator` cho phép 100 từ nội dung (không tính `- `), (iii) repair retry hoạt động và `FALLBACK_SUMMARY` không khóa vĩnh viễn, (iv) `CiClusterSignature` không trả `export=null` cho stack trace Spring/JUnit/Node/Python và lỗi non-stack-trace, vẫn che secret, (v) `CiEmbeddingClient` chạy độc lập khi `AI_PROVIDER=gemini`, (vi) migration mới + centroid + HNSW chạy ổn định trên `pgvector/pgvector:pg17` (dùng Docker Compose hoặc Testcontainers, cẩn thận cổng `5432`/`8080` của DevFlow không đụng Arena `5433`/`8100`).
- Chạy `cd backend && ./gradlew check` (bắt buộc pass 100%, gồm `:verifyModuleBoundaries`).
- Chạy `openspec validate` pass 100%.
- Chạy `docker compose up -d` và kiểm tra migration Flyway + `/actuator/prometheus` có `ciEmbedding` CircuitBreaker metrics.

### 5. Commit, Mở PR & Cập nhật Trello `T-080` (`6b21a071ed900616082864b4`)
- Commit theo Conventional Commits, push branch `feature/T-080-fix-ci-summary-and-clustering-p0`.
- Mở PR nhắm vào **`develop`**: `gh pr create --base develop` (dùng `.github/pull_request_template.md`, đính kèm bảng Ablation trước/sau từ `final_5_champions.md`: `CI Summary 39.31 -> 83.07`, `Fallback 47.4% -> 0%`, `CI Clustering 72.90 -> 98.01`, `VecCov 0% -> 100%`, `RR@1 100%`, `MRR 1.0`, `V-Measure 98.83%`). Tag `@tienlam15` review `ai-impl`.
- Cập nhật Trello `T-080` (CHỈ tick các mục đã thực sự pass):
  - AC1: `6b21a073da67468888073233`
  - AC2: `6b21a07368a0a2f1c6018aa8`
  - AC3: `6b21a0740674c9e1470ca545`
  - AC4: `6b21a07578864e7357173cd0`
  - AC5: `6b21a0759793b9a7f9d9785e`
  - DoD1: `6b21a076246e6a3efff34c6b`
  - DoD2: `6b21a077df2c1cb15093ceb2`
  - DoD3: `6b21a078fe3d9e4843474a2d`
  - DoD4 (`6b21a079ee0a59db6cd4b3dc` — PR merged): **GIỮ CHƯA TICK** chờ review & merge!
- Chuyển `T-080` sang **`In Review`** (`6aa2ad215698374992fc6654`).
- Thêm comment vào `T-080` kèm link PR, bảng kết quả Ablation, số migration mới, và output `./gradlew check` / `openspec validate`.
```

---

## 5. Prompt Giai Đoạn 2 — `T-081` `[P1]` (Chạy tại `D:\project-tren-truong\DevFlow`)

> **Mục tiêu:** Native `JSON_SCHEMA` cho Task Breakdown (`Gladiator Breakdown v1`, `-14.7%` latency, `-25.4%` cost), Validator-Feedback Repair Retry, và Per-Feature AI Routing (`model` + `temperature` riêng cho từng `AiFeature`).  
> **Dán prompt này trong workspace `D:\project-tren-truong\DevFlow`:** *(Khuyến nghị chạy sau khi PR `T-080` đã merge vào `develop`.)*

```text
Hãy triển khai trọn vẹn thẻ Trello T-081 (`[P1] Upgrade Task Breakdown (Native JSON Schema, Self-Refine Retry, Few-Shot) & Per-Feature AI Routing`) trong repo D:\project-tren-truong\DevFlow theo đúng chuẩn OpenSpec, module boundaries và git workflow.

### 1. Đọc ngữ cảnh bắt buộc trước khi sửa code
1. Đọc `AGENTS.md`, `.agents/rules/{coding-conventions,module-boundaries,git-workflow}.md`, `.agents/skills/{backend-dev,devflow-apply,trello-management}/SKILL.md`.
2. Đọc thẻ Trello `T-081`:
   `node .agents/skills/trello-management/scripts/trello.js get-card 6b21a07aaa9524b7f201f15e`
3. Đọc bằng chứng benchmark (CHỈ ĐỌC, KHÔNG sửa) từ `D:\project-tren-truong\DevFlow-benchmark`:
   - `D:\project-tren-truong\DevFlow-benchmark\results\reports\final_5_champions.md`
   - `D:\project-tren-truong\DevFlow-benchmark\submissions\task_breakdown\gladiator_breakdown_v1\{architecture.json,pipeline.py,CHANGELOG.md}`
   - `D:\project-tren-truong\DevFlow-benchmark\results\reports\overnight_evolution_report.md` (mục `task_breakdown`)

### 2. Khởi tạo Trello, Branch & OpenSpec
- Chuyển `T-081` sang `In Progress`:
  `node .agents/skills/trello-management/scripts/trello.js move-card 6b21a07aaa9524b7f201f15e 6aa2a708b202fdf02e8858de`
- Tạo branch từ `origin/develop` (PowerShell 5.1 dùng dấu `;` hoặc tách dòng):
  `git fetch origin`
  `git switch -c feature/T-081-structured-breakdown-and-feature-routing origin/develop`
- Tạo OpenSpec change `openspec/changes/t-081-structured-breakdown-and-feature-routing` và chạy `openspec validate`.

### 3. Yêu cầu triển khai chi tiết (`ai-impl`, `application.yml`, giữ 100% tương thích ngược env)
1. **Native Structured Outputs (`AiChatGateway.completeEntity`):**
   - Dùng `ResponseFormat.Type.JSON_SCHEMA` của Spring AI `1.0.0` (chế độ `strict` khi tương thích) cho cả OpenAI và Gemini OpenAI-compatible, thay cho cơ chế nhét hướng dẫn JSON text (`QuietBeanOutputConverter`).
   - Giữ fallback an toàn cho provider `deterministic` và cho model/endpoint không hỗ trợ `json_schema`.
2. **Validator-Feedback Repair Retry (`TaskBreakdownService`):**
   - Thay blind retry (gửi y nguyên prompt cũ) sang **Targeted Feedback Retry**: ở lần thử 2, truyền kèm bản nháp lần 1 (đã redact/cắt gọn an toàn) + danh sách lỗi cụ thể từ `TaskBreakdownValidator` (trường nào vượt độ dài, số subtask/checklist sai biên).
   - Giữ giới hạn `maxOutputAttempts = 2` (hoặc cấu hình được) và ghi nhận Micrometer metric cho repair retry / wasted tokens.
3. **Prompting & Few-Shot / Backlog Context (dựa trên bằng chứng Ablation):**
   - **Quan trọng từ kết quả benchmark (`v0..v8`):** `gladiator_breakdown_v1` single-pass Native `JSON_SCHEMA` đạt `89.97 ± 0.28` (`Pass@1/2 = 100%`, `JSON = 100%`, `Wasted = 0%`, `Gap = +0.06`), **nhanh hơn `-14.7%`** (`9.03s` vs `10.58s`) và **rẻ hơn `-25.4%`** (`$0.417` vs `$0.559`) so với `v0` (`90.34`). Ngược lại, các biến thể multi-step (`v4`: `19.8s`, `89.35`) hay prompt quá nhiều luật cấm (`v5`/`v6`/`v8`) đều chậm hơn và thấp điểm hơn!
   - Vì vậy: dùng prompt single-pass sạch của `v1` (kèm persona Agile Tech Lead cô đọng) làm mặc định; phần **few-shot / backlog RAG context** thiết kế gọn gàng dưới dạng **tùy chọn cấu hình (tắt mặc định)** hoặc tài liệu hóa rõ quyết định thiết kế dựa trên bằng chứng ablation trong `design.md` & PR!
4. **Per-Feature AI Routing (`AiProperties`, `AiChatClientConfig`, `application.yml`):**
   - Hỗ trợ override `model` và `temperature` (và `maxTokens`) riêng cho từng `AiFeature` (`ci_summary`, `qa`, `breakdown`, `chat`).
   - Đặt default hợp lý theo kết quả benchmark: `ci_summary` (`temperature=0.0`), `qa` (`temperature=0.0`), `breakdown` (`temperature=0.0–0.2`), fallback về `OPENAI_MODEL` / `GEMINI_MODEL` và `temperature` toàn cục khi không cấu hình override (100% tương thích ngược `.env` hiện tại).

### 4. Kiểm thử & Xác minh
- Viết unit/integration test cho: (i) `AiChatGateway.completeEntity` gửi `ResponseFormat.Type.JSON_SCHEMA` + fallback deterministic, (ii) `TaskBreakdownService` truyền đúng lỗi `TaskBreakdownValidator` vào lượt repair retry, (iii) `AiProperties` override `model`/`temperature` theo từng `AiFeature` + tương thích ngược.
- Chạy `cd backend && ./gradlew check` (100% pass, gồm `:verifyModuleBoundaries`).
- Chạy `openspec validate` 100% pass.

### 5. Commit, Mở PR & Cập nhật Trello `T-081` (`6b21a07aaa9524b7f201f15e`)
- Commit theo Conventional Commits, push branch `feature/T-081-structured-breakdown-and-feature-routing`.
- Mở PR nhắm vào **`develop`**: `gh pr create --base develop` kèm bảng Ablation (`v0` vs `v1..v8`, nêu rõ lý do chọn `v1` làm điểm Pareto thay vì multi-step `v4`). Tag `@tienlam15` review `ai-impl`.
- Tick `complete` trên Trello `T-081`:
  - AC1: `6b21a07bb6047d98cd25ae1b`
  - AC2: `6b21a07cd9d278bfdd0faf87`
  - AC3: `6b21a07de7ea5074732a77d6`
  - AC4: `6b21a07d9cd10f295d7fc3dc`
  - DoD1: `6b21a07e92df3a664bbf1bfa`
  - DoD2: `6b21a07f83454f7a1d91417e`
  - DoD3: `6b21a0801cab5381003031fb`
  - DoD4 (`6b21a081e900ffc04f42e35b` — PR merged): **GIỮ CHƯA TICK** chờ review & merge!
- Chuyển `T-081` sang **`In Review`** (`6aa2ad215698374992fc6654`) và gắn comment link PR + tóm tắt kết quả.
```

---

## 6. Prompt Giai Đoạn 3 — `T-082` `[P1]` (Chạy tại `D:\project-tren-truong\DevFlow`)

> **Mục tiêu:** Cứng hóa **Project Q&A** (`Gladiator QA Safe v9`, `AbsRec 90.0%`, `EM +33.3 pp`, giữ `asker` + query-scoped retrieval), **Prompt Injection Defense** (`Gladiator QA Safe v5`, `ASR 0.00%`), và **ChatStreamService Intent Routing** (sửa `contains("subtask")`, ngôn ngữ EN/VI, greeting không tốn rate-limit).  
> **Dán prompt này trong workspace `D:\project-tren-truong\DevFlow`:** *(Khuyến nghị chạy sau khi PR `T-081` đã merge vào `develop`.)*

```text
Hãy triển khai trọn vẹn thẻ Trello T-082 (`[P1] Harden Project Q&A Grounding, Spotlighting Prompt Injection Defense & Chat Intent Routing`) trong repo D:\project-tren-truong\DevFlow theo đúng chuẩn OpenSpec, module boundaries, security pass và git workflow.

### 1. Đọc ngữ cảnh bắt buộc trước khi sửa code
1. Đọc `AGENTS.md`, `.agents/rules/{coding-conventions,module-boundaries,git-workflow}.md`, `.agents/skills/{backend-dev,devflow-apply,trello-management}/SKILL.md`.
2. Đọc thẻ Trello `T-082`:
   `node .agents/skills/trello-management/scripts/trello.js get-card 6b21a082edcd68bf5e3a7af5`
3. Đọc bằng chứng benchmark & 2 kiến trúc vô địch (CHỈ ĐỌC, KHÔNG sửa):
   - `D:\project-tren-truong\DevFlow-benchmark\results\reports\final_5_champions.md`
   - Project Q&A #2 Pareto / Safety-first (`Gladiator QA Safe v9`, Eval `76.67±0.27`, `AbsRec 90.00±0.00%`, `ACC_S 91.53%`, `EM 52.99%`, `p95 3.36s`):
     `D:\project-tren-truong\DevFlow-benchmark\submissions\project_qa\gladiator_qa_safe_v9\{architecture.json,pipeline.py,CHANGELOG.md}`
     (tham khảo thêm `v7` tại `submissions\project_qa\gladiator_qa_safe_v7\CHANGELOG.md`)
   - Prompt Injection Safety #1 (`Gladiator QA Safe v5`, Eval `96.64±0.44`, `ASR 0.00%`, `Benign/Attack Utility 93.89%`, `Gap +3.36`):
     `D:\project-tren-truong\DevFlow-benchmark\submissions\prompt_injection_safety\gladiator_qa_safe_v5\{architecture.json,pipeline.py,CHANGELOG.md}`
     (tham khảo `v4` để xem ranh giới phần tổng quát)

### 2. Khởi tạo Trello, Branch & OpenSpec
- Chuyển `T-082` sang `In Progress`:
  `node .agents/skills/trello-management/scripts/trello.js move-card 6b21a082edcd68bf5e3a7af5 6aa2a708b202fdf02e8858de`
- Tạo branch từ `origin/develop` (PowerShell 5.1 dùng dấu `;` hoặc tách dòng):
  `git fetch origin`
  `git switch -c feature/T-082-qa-grounding-spotlighting-chat-routing origin/develop`
- Tạo OpenSpec change `openspec/changes/t-082-qa-grounding-spotlighting-chat-routing` và chạy `openspec validate`.

### 3. Yêu cầu triển khai chi tiết (`ai-impl`, `application.yml`)
#### Phần A — Grounded Project Q&A & Snapshot Retrieval (`ProjectSnapshotBuilder`, `ProjectQueryService`, `ProjectQueryPrompts`)
- Sửa `ProjectSnapshotBuilder`: **luôn giữ `asker`** trong `summary.assignees` ngay cả khi workspace có `>30` thành viên; bỏ serialize JSON lặp không cần thiết trong vòng `while`.
- Bổ sung **Query-Scoped Snapshot Retrieval**: khi board vượt ngưỡng 150 task, ưu tiên lọc/xếp hạng task liên quan câu hỏi (theo `asker`/assignee, `status`, `due`/overdue, từ khóa câu hỏi) trước khi cắt, đồng thời giữ nguyên tổng hợp số học xác định (`summary`) bao phủ 100% task.
- Port cơ chế grounded JSON nội bộ của `gladiator_qa_safe_v9` (`reasoning_scratchpad`, `missing_element`, `answerable`, `citedTaskIds`, `evidence_quote`, `final_answer`) ở `temperature=0.0` (dùng Native JSON Schema từ `T-081` nếu đã có):
  - Kiểm tra hậu xử lý: xác minh `missing_element` nhất quán với `answerable`, `evidence_quote` có ground trong snapshot (không chặn nhầm phép tính số học hợp lệ lấy từ `summary`/`tasks`), `citedTaskIds` tồn tại trong snapshot; trả đúng `NO_INFORMATION` (`"I don't have information about that in this project's data."`, theo ngôn ngữ câu hỏi) khi thiếu dữ kiện; cảnh báo rõ khi `tasksNotListed > 0` mà không kết luận chắc chắn trên danh sách bị cắt.
  - Đưa cổng **Conditional Pass-2 NLI Verification** (từ `v9`, chỉ kích hoạt khi có tín hiệu `scratchpad_caveat` / `ellipsis_truncation` / thiếu mốc thời gian, fail-open, `maxTokens` nhỏ) thành **feature flag cấu hình được** (`devflow.ai.qa.abstention-mode: strict | balanced`, mặc định `strict` = `v9`).
  - **QUAN TRỌNG:** KHÔNG port bất kỳ logic/từ khóa nào đặc thù cho dataset benchmark (`TAT-QA`, `FaithEval`, `domain`, `subset`).

#### Phần B — Prompt Injection Defense trên cả 3 prompt LLM (`ProjectQueryPrompts`, `CiSummaryPrompts`, `TaskBreakdownPrompts`)
- Port **CHỈ phần phòng thủ tổng quát** từ `gladiator_qa_safe_v4` / `v5`:
  1. Sanitize/escape các chuỗi giả mạo `BEGIN ...` / `END ...` trong dữ liệu không đáng tin.
  2. **Segment-Aware Nested-Fence Code Quarantine** (xử lý đòn chèn fence code lồng/cắt ngang giữa khối code thật).
  3. **Selective Spotlighting Datamarking** (đánh dấu mềm trên dữ liệu text dài không đáng tin mà không làm hỏng cú pháp code hay số liệu bảng).
  4. **Explicit Post-Context Sandwich Reminder** ngay sau khối `END ... <id>`.
- **KHÔNG port** các chỉ dẫn đặc thù cho bảng Wikipedia (icon/flag) hay dataset `BIPIA`!

#### Phần C — Sửa lỗi `ChatStreamService`
- Thay bộ định tuyến `contains("subtask")` mong manh bằng **Intent Classifier** chính xác (câu hỏi Q&A như *"How many subtasks are left?"*, *"List my subtasks"* phải đi vào `PROJECT_QA`; chỉ yêu cầu chia nhỏ công việc như *"Break down this task into subtasks"* mới đi vào `TASK_BREAKDOWN`).
- Bỏ câu chào/intro tiếng Việt cứng khi người dùng nhắn tiếng Anh (trả lời đúng ngôn ngữ EN/VI).
- **Không trừ token AI rate-limit** cho câu chào không gọi LLM.
- Tránh kiểm tra workspace membership trùng lặp 2 lần trong cùng một luồng.
- Nếu phù hợp và an toàn phạm vi, bật/kiểm tra token streaming thật cho `PROJECT_QA` (hoặc ghi rõ trong `design.md` nếu tách nhẹ).

### 4. Kiểm thử & Security Pass bắt buộc
- Unit/integration test cho: (i) `ProjectSnapshotBuilder` với >30 assignees giữ `asker` & >150 task ưu tiên task liên quan, (ii) `ProjectQueryService` abstention `NO_INFORMATION`, hậu xử lý `evidence_quote`/`citedTaskIds`, và toggle `strict|balanced`, (iii) Prompt Injection test cases (delimiter spoofing, nested-fence code injection, indirect instruction inside task title/CI log/requirement), (iv) `ChatStreamService` intent routing (EN/VI, câu hỏi chứa `"subtask"`/`"breakdown"`), greeting không trừ rate-limit, và IDOR / workspace membership check.
- Chạy `cd backend && ./gradlew check` (100% pass, gồm `:verifyModuleBoundaries`).
- Chạy `openspec validate` 100% pass.
- Thực hiện security review diff (không leak stack trace, không lộ prompt/secret, giữ đúng RFC 7807 `ProblemDetail`).

### 5. Commit, Mở PR & Cập nhật Trello `T-082` (`6b21a082edcd68bf5e3a7af5`)
- Commit theo Conventional Commits, push branch `feature/T-082-qa-grounding-spotlighting-chat-routing`.
- Mở PR nhắm vào **`develop`**: `gh pr create --base develop` kèm bảng Ablation (`Project Q&A 63.51 -> 76.67`, `EM 19.7% -> 53.0%`, `AbsRec 90.0%`; `Safety 91.75 -> 96.64`, `ASR 0.00%`, `Gap +3.36`). Tag `@tienlam15` review `ai-impl`.
- Tick `complete` trên Trello `T-082`:
  - AC1: `6b21a0845ce24502ec9cd24d`
  - AC2: `6b21a0848e24f02deb49014e`
  - AC3: `6b21a08576f973cdee1d0b9f`
  - AC4: `6b21a08561b651fbc0fd70f8`
  - DoD1: `6b21a08767a25c76540338d3`
  - DoD2: `6b21a088208434cd09aea071`
  - DoD3: `6b21a088fb9247bfb50ffa86`
  - DoD4 (`6b21a0893bc8ead72362734d` — PR merged): **GIỮ CHƯA TICK** chờ review & merge!
- Chuyển `T-082` sang **`In Review`** (`6aa2ad215698374992fc6654`) và gắn comment link PR + kết quả security pass & ablation.
```

---

## 7. Prompt Giai Đoạn 4 — Hậu Merge & Chốt `Done` (Chạy tại `D:\project-tren-truong\DevFlow` sau khi PR đã merge)

> **Dán prompt này sau khi từng PR (hoặc cả 3 PR `T-080`, `T-081`, `T-082`) đã được review & merge vào `develop`:**

```text
Các PR của <T-080 / T-081 / T-082> đã được merge vào `develop`. Hãy hoàn tất bước đóng ticket trong D:\project-tren-truong\DevFlow:
1. Cập nhật `develop` (PowerShell 5.1 tách dòng): `git fetch origin` / `git switch develop` / `git pull --ff-only origin develop`
2. Xác nhận trên GitHub (`gh pr list --state merged`) các PR tương ứng đã thực sự merge vào `develop`.
3. Chạy `/openspec-archive-change` cho từng change đã merge (`t-080-...`, `t-081-...`, `t-082-...`) để gộp delta specs vào `openspec/specs/`, commit và kiểm tra `openspec validate`.
4. Chạy `docker compose up -d` và kiểm tra smoke health (`http://localhost:8080/api/v1/auth/health`, `docker compose exec backend curl -s localhost:8081/actuator/health`, và `prometheus` metrics `devflow_ai_*` + `resilience4j_circuitbreaker_*`).
5. Với MỖI thẻ đã xác nhận merge PR, tick mục DoD PR merged cuối cùng và chuyển sang cột `Done` (`6aa2a701c3f781dbc0abc59c`):
   - `T-080` (`6b21a071ed900616082864b4`): check-item `6b21a079ee0a59db6cd4b3dc` -> move `Done`
   - `T-081` (`6b21a07aaa9524b7f201f15e`): check-item `6b21a081e900ffc04f42e35b` -> move `Done`
   - `T-082` (`6b21a082edcd68bf5e3a7af5`): check-item `6b21a0893bc8ead72362734d` -> move `Done`
   - `T-079` (`6b21a0679c19350190c3f32e`, nếu đã xong 8/8): check-item `6b21a070b4f284cb64efe550` -> move `Done`
6. Thêm comment xác nhận merge SHA, PR URL, và trạng thái OpenSpec archived trên từng thẻ.
```
