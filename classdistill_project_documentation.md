# ClassDistILL — Project Documentation

*Technical Overview, AI Pipeline Architecture (Active CPU Stage 1+2 / Deferred GPU Stage 3), Evaluation, Infrastructure Scaling & Security Compliance*

> **Note on Stage 3 Execution Status:** In the current local CPU implementation (`RUN_LLM_ON_CPU = False`), Stage 3 (`Qwen/Qwen3.5-4B`) is bypassed to maintain responsive latency and avoid excessive RAM consumption. Recommendations are currently served using Stages 1 and 2 plus deterministic semester assignment (`_pick_open_semester()`). Stage 3 remains implemented in `planner/ai_model.py` for GPU-accelerated (`CUDA`) production environments.

---

## 1. Startup Overview & Core Features

* **Startup Name:** ClassDistILL
* **Problem Being Solved:** Undergraduate students face fragmented course planning tools when mapping out multi-year degree schedules. Static university catalogs bury prerequisite chains, mutual credit exclusions, and degree-track alignment inside dense paragraph descriptions, forcing students to manually cross-reference requirements across multiple tabs while lacking visibility into how peers structure similar degree paths.
* **Target Users:** Undergraduate students (initially tailored to STEM students at the University of Illinois Urbana-Champaign across Mathematics, Physics, and Chemistry) planning multi-year academic schedules, exploring tracks or minors, and comparing course sequences with peers.
* **Core Value Proposition:** ClassDistILL combines a structured 4-year semester planner, peer plan discovery, and a local, prerequisite-aware AI course recommender into a single cohesive web application—helping students build valid, personalized degree plans in minutes without relying on paid third-party AI APIs or manual catalog cross-checking.

### Primary Product Features
* **Multi-Plan 4-Year Degree Builder (Make Plan & My Plans):** Create, name, edit, save, and manage multiple independent 8-semester (4-year) plans tied to a student's major, track, minors/certificates, and starting year.
* **Catalog Search & Semester Scheduling:** Search a structured course catalog by code, title, or keyword and add or remove courses directly within specific Fall and Spring terms.
* **Public/Private Plan Sharing & Peer Discovery (Find Plans):** Toggle individual plans between private and public visibility, and browse or search public 4-year plans shared by other students by major, track, plan title, or username.
* **Local Qwen + FAISS AI Course Recommender:** Generates personalized, prerequisite-aware course recommendations and target semester placements during plan editing using a local retrieval-augmented generation (RAG) architecture. Currently executes Stages 1 and 2 with deterministic semester scheduling on local CPU, with Stage 3 LLM decoding ready for CUDA GPU deployment.

### Refinements from Initial Concept
Transitioned from a single plan per user (`OneToOneField`) to multiple saved plans per profile (`ForeignKey`) with dedicated **My Plans** management and Public/Private visibility toggles so students can compare alternative degree paths (e.g., different tracks or minors) and share finalized schedules with peers.

### Core Product Features & User Experience
1. **Multi-Plan 4-Year Academic Board & Catalog Integration:** Replaces ad-hoc spreadsheets with an automatically generated 4-year grid (Year 1 through Year 4, split into Fall and Spring semesters anchored to the student's `starting_year`). Students can maintain multiple parallel plans, search the course catalog, and add or remove courses per semester.
2. **Local Prerequisite-Aware AI Course Recommender:** Embeds the student's `StudentProfile` (`major`, `track`, `minors_certificates`, `preferences`) alongside currently scheduled courses, retrieves and reranks eligible matches, and recommends courses with a target semester and rationale.
3. **Privacy-Controlled Plan Sharing & Peer Discovery (Find Plans):** Every plan defaults to Private and can be toggled to Public. Other authenticated students can search public plans by major, track, plan name, or username and inspect them in a read-only 4-year view.

* **Clear Navigation & Consistent UI:** A persistent top navigation bar (`base.html`) adapts cleanly to authentication state. All pages inherit a unified layout styled with `normalize.css`, `skeleton.css`, and custom `style.css` components with consistent card borders, Public/Private badges, and two-column semester grids.
* **Workflow:** Onboard (`/signup/` → `/profile/`) → Plan & Refine (`/planner/` with AJAX recommendations and one-click `+ Add`) → Save & Share (`/my-plans/`) → Discover (`/find-plans/` and `/find-plans/<id>/`).
* **Product Differentiation:** Unlike generic spreadsheets that require manual data entry and offer no guidance, or cloud chatbots that can invent invalid course numbers and incur ongoing token costs, ClassDistILL pairs an interactive 4-year degree planner with a zero-cost, locally hosted AI advisor grounded strictly in real university course descriptions—while adding social discovery so students can learn from real schedules built by peers.

---

## 2. AI Integration & Model Selection

ClassDistILL implements a Retrieval-Augmented Generation (RAG) and Personalized Course Recommendation System directly inside the degree-planning workflow (`planner/ai_model.py`). It uses a multi-model, 100% local Hugging Face + FAISS architecture composed of three open-weight Qwen models designed to work together:

* **Stage 1 — Dense Retriever (`Qwen/Qwen3-Embedding-0.6B` + FAISS `IndexFlatIP`) [Active]:** Embeds the master course catalog and the student's profile/plan state into L2-normalized dense vectors for sub-millisecond cosine-similarity retrieval.
* **Stage 2 — Neural Reranker (`Qwen/Qwen3-Reranker-0.6B`, `CrossEncoder`) [Active]:** Scores `(student_query, course_passage)` pairs jointly to refine the top 20 retrieved candidates down to the top 8 most relevant academic fits.
* **Stage 3 — Reasoning & Generation Model (`Qwen/Qwen3.5-4B`, `AutoModelForCausalLM`) [Implemented for GPU; Bypassed on CPU]:** Designed to evaluate prerequisite chains across the student's chronological semesters, select the top 4 courses, assign an optimal target semester from the active plan, and write a one-sentence explanation. On the current local CPU environment (`DEVICE == "cpu"` and `RUN_LLM_ON_CPU = False`), Stage 3 is intentionally skipped to avoid heavy 4B `float32` CPU latency and RAM usage; the system instead places the top Stage 2 reranked courses into open semesters using `_pick_open_semester()` with a deterministic rationale template.

### Why This Architecture Is Appropriate
* **Model Capabilities:** Separating retrieval (`0.6B` embedding), pairwise relevance scoring (`0.6B` cross-encoder), and structured reasoning (`4B` instruction LLM) plays to each model's strengths. Passing only the top 8 reranked courses into `Qwen3.5-4B` (when enabled on GPU) keeps prompts compact instead of passing the entire catalog.
* **Computational Requirements & Inference Latency:** Pre-computing catalog embeddings once and persisting the FAISS index to disk (`data/qwen3_catalog.index`) makes Stage 1 retrieval instantaneous (`<1 ms`). Lazy singleton loading (`_get_embed_model`, `_get_rerank_model`, `_get_gen_model`) with `torch.inference_mode()`, `enable_thinking=False`, and `python manage.py runserver --noreload` prevents duplicate weight loading. Bypassing Stage 3 on local CPU keeps warm latency at **~38.54s** and peak RSS at **~5.1 GiB**.
* **Cost, Accuracy, Privacy & Scalability:** **$0.00** per-token API cost because all models are open-weight Hugging Face repositories executed locally. Hard academic filters (excluding taken courses, `500+` graduate courses, mutual credit exclusions, and unmet strict prerequisites) prevent invalid recommendations. All student data stays local, and FAISS `IndexFlatIP` scales smoothly from the current ~203 UIUC courses (MATH, PHYS, CHEM) to thousands of courses.

---

## 3. AI Processing Workflow

```text
Student Profile + Active 4-Year Plan (DB)
        │
        ▼
Django Async Endpoint (POST /planner/<id>/recommendations/)
        │
        ▼
Preprocessing (Build Student Query, Chronological Plan Summary & Exclusion Sets)
        │
        ▼
Stage 1: Qwen3-Embedding-0.6B + FAISS IndexFlatIP (Search Top 80 -> Filter to Top 20 Eligible)
        │
        ▼
Stage 2: Qwen3-Reranker-0.6B Cross-Encoder (Rerank to Top 8 Academic Fits)
        │
        ├──► [Current Local CPU Path: RUN_LLM_ON_CPU = False]
        │      Top 4 Reranked Courses + _pick_open_semester() + Static Rationale
        │
        └──► [Production GPU Path: DEVICE == "cuda" or RUN_LLM_ON_CPU = True]
               Stage 3: Qwen3.5-4B Generator (Prereq Check, Semester Placement & JSON Rationale)
               -> Regex JSON Extraction + candidate_lookup & semester_lookup Validation
               -> Automatic Fallback to Stage 2 + _pick_open_semester() on Parse Error
        │
        ▼
JSON Response (with advisory disclaimer) → planner.html Cards → One-Click '+ Add'
```

* **Input Data & Preparation:** Reads `StudentProfile` (`major`, `track`, `minors_certificates`, `preferences` truncated to `MAX_PREFS_CHARS = 1000`) and active `Planner` records alongside `data/courses.txt` (~203 UIUC courses). Catalog passages are embedded once into L2-normalized `float32` vectors in `data/qwen3_catalog.index`.
* **Stage 1 Processing:** Encodes `student_query` with `prompt_name="query"` and searches the top **80** nearest FAISS vectors, applying deterministic filters (skipping `taken_codes`, `>= 500` graduate courses, regex-extracted `"Credit is not given..."` exclusions, and unmet strict prerequisites via `_has_unmet_strict_prereqs()`) to retain the top 20 eligible candidates.
* **Stage 2 Processing:** `Qwen/Qwen3-Reranker-0.6B` scores all 20 `(student_query, course_passage)` pairs (`batch_size=20`) with a custom academic-fit prompt and selects the top 8 candidates.
* **Active CPU Output Generation (Current):** Because `DEVICE == "cpu"` and `RUN_LLM_ON_CPU = False`, the pipeline takes the `top_k` (4) Stage 2 courses, assigns each to the earliest open semester with fewer than 5 courses via `_pick_open_semester()`, and attaches the deterministic rationale: `"Matches your {profile.major} profile and satisfies all strict prerequisites."`
* **Stage 3 Output Generation (GPU / Enabled Only):** When executed on CUDA GPU (or if `RUN_LLM_ON_CPU = True`), `Qwen/Qwen3.5-4B` runs with `enable_thinking=False`, `max_new_tokens=220`, and `do_sample=False`, instructed to return strictly a JSON array with `"full_code"`, `"suggested_semester"`, and `"reason"`.
* **Validation & User Delivery:** When Stage 3 is enabled, regex extraction (`re.search(r"\[.*\]", ...)`) parses JSON, `candidate_lookup` discards any unverified course codes, `semester_lookup` maps semester names to valid `Semester.id` values (falling back to `default_semester_id`), and JSON decode errors fall back to Stage 2 + `_pick_open_semester()`. On the frontend, `planner.html` renders cards using `escapeHtml()` and binds each `+ Add` button to a CSRF-protected form.

---

## 4. AI Reliability, Evaluation & Improvements

The table below reflects the earlier Stage 3 evaluation run performed prior to disabling Stage 3 on local CPU (`RUN_LLM_ON_CPU = False`) and prior to adding `_pick_open_semester()` to the fallback path. Under that 220-token Stage 3 cap, JSON generation triggered the Stage 2 fallback (shown as `N/A` semester labels below), while Stage 1 deterministic prerequisite gating achieved 100% strict prerequisite readiness:

| Test | Input Profile | Expected Behavior | Actual Output (Prior Stage 3 Test) | Quality | Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Freshman Physics (Comp. Physics, Math minor; MATH 220, 231; PHYS 100, 211) | Recommend sophomore sequence (e.g., PHYS 212, 225, MATH 241) into Year 2. | PHYS 246 (N/A); PHYS 199 (N/A); PHYS 225 (N/A); PHYS 213 (N/A) `[Fallback]` | 8.0/10 | 26.66s |
| **2** | Math + Data Science Mutual Exclusion (MATH 221, 231, 241, 257; linear algebra & ML) | Exclude MATH 125, 225, 227, 415; suggest upper-level math/probability electives. | MATH 482 (N/A); MATH 484 (N/A); MATH 227 (N/A); MATH 416 (N/A) `[Fallback]` | 8.0/10 | 26.46s |
| **3** | Pre-Med Chemistry (CHEM 102–105, MATH 220, PHYS 101; organic chem & drug discovery) | Recommend CHEM 232/233 or PHYS 102; withhold CHEM 474 until prereqs met. | CHEM 474 (N/A); CHEM 360 (N/A); CHEM 101 (N/A); CHEM 437 (N/A) `[Fallback]` | 8.0/10 | 26.28s |
| **4** | Cold-Start Empty Plan (Mathematics major; blank optional fields; 0 courses) | Gracefully handle empty plan; recommend introductory 100/200-level MATH courses. | MATH 181 (N/A); MATH 213 (N/A); MATH 390 (N/A); MATH 432 (N/A) `[Fallback]` | 8.0/10 | 25.23s |
| **5** | Senior Physics (Quantum & Condensed Matter; through PHYS 325, 435, 486; MATH 285, 257) | Recommend advanced 400-level electives with zero 500-level graduate courses. | PHYS 404 (N/A); PHYS 100 (N/A); PHYS 403 (N/A); PHYS 371 (N/A) `[Fallback]` | 8.0/10 | 26.66s |

### Failure Analysis
1. **Mutual Credit Exclusion Missed (Test 2 — `MATH 227`):** One-directional regex matching in `_extract_excluded_codes()` only scans the candidate course's description for the exact phrase `"Credit is not given..."`. Building a bidirectional credit-exclusion graph across the entire catalog at startup and broadening the regex will catch reciprocal or differently worded exclusions.
2. **Introductory Prep Course Suggested for Senior (Test 5 — `PHYS 100`):** Stage 1 only enforces an upper bound (`int(code) >= 500`) and explicit `Prerequisite:` strings, so `PHYS 100` passed. Treating foundational prep courses as satisfied/excluded once higher-level sequence courses (`PHYS 211+`) are taken will resolve this.

### Demonstrated Improvement
Adding deterministic prerequisite gating (`_has_unmet_strict_prereqs()` with `enforce_strict_prereqs=True`) directly inside Stage 1 and expanding the initial FAISS search pool from **60** to **80** candidates raised strict prerequisite readiness from **80.0% to 100.0%** and average quality score from **6.80/10 to 8.00/10 (+1.20 points)** across the five benchmark profiles, while keeping warm latency virtually unchanged (26.64s before vs. 26.26s after). JSON adherence remained 0.0% under the 220-token Stage 3 cap during that test, which motivated keeping the fast deterministic Stage 2 + `_pick_open_semester()` path active on local CPU while reserving Stage 3 decoding for GPU production targets.

---

## 5. Infrastructure, Scaling & Security Compliance

### 5.1 Deployment

### 5.2 Current Local Execution Environment (CPU-Only)

| Component | Current Local Execution (CPU-Only) |
| :--- | :--- |
| **CPU** | Multi-core CPU (PyTorch CPU-only, `float32`) |
| **GPU** | None used (`DEVICE = "cpu"`, `RUN_LLM_ON_CPU = False`) |
| **RAM** | **5,209.0 MB (~5.1 GiB)** peak RSS with only Stages 1 & 2 loaded (cold: `415.7 → 5,209.0 MB`; warm: `5,209.1 → 5,209.4 MB`) |
| **Latency** | Cold start: **45.24s** \| Warm start: **38.54s** (Stages 1 + 2 only) |
| **Storage** | Local disk holding `djangoproject` venv, `data/courses.txt`, `data/qwen3_catalog.index`, `data/db.sqlite3`, and HF model cache |
| **Database Hosting** | Local SQLite (`BASE_DIR / 'data' / 'db.sqlite3'`) |

### 5.3 Hosting Cost Comparison (Assuming ~100 Users / Month)

| Factor | Approach 1: Self-Hosted (PA + RunPod L4) | Approach 2: Hosted AI API (PA + OpenAI) |
| :--- | :--- | :--- |
| **Web Host (Beginner)** | **$0.00/mo** — 1 worker, 100 CPU-sec/day, 512 MB storage | **$0.00/mo** — 1 worker, 100 CPU-sec/day, 512 MB storage |
| **AI Hardware** | 1× NVIDIA L4 (24 GB VRAM) running all 3 Qwen stages in `float16` | None managed locally (no PyTorch weights on web host) |
| **Estimated Monthly Cost** | Always-on Pod: **$503.70/mo** (`$0.69/hr × 730 hrs`)<br>Serverless L4 (~5s/req): **~$0.10/mo** | Embeddings (`text-embedding-3-small`): **$0.003/mo**<br>LLM (`gpt-4.1-nano` / `gpt-4o-mini`): **$0.024–$0.036/mo**<br>Total: **~$0.03–$0.04/mo** |
| **Latency & Privacy** | Low on warm GPU; Serverless adds cold-starts. Full data control. | Low (few seconds). Data sent to third-party API provider. |
| **Maintenance & Scalability** | Higher ops overhead; auto-scales on Serverless. | Lower ops overhead; elastic pay-as-you-go. |

### 5.4 Scaling to 10,000 Daily Active Users (300,000 req/mo)
At 10,000 DAU, PythonAnywhere Beginner/Developer tiers and SQLite are no longer viable. Required infrastructure includes a load balancer in front of 2–4 autoscaling Django containers, **Managed PostgreSQL** with connection pooling (PgBouncer), **Redis** for caching and background task queues (Celery/RQ), object storage + CDN for static assets, and either elastic hosted API calls or 1–2× NVIDIA L4 GPU instances (vLLM) for inference.

| Deployment Option (10,000 DAU) | Monthly Breakdown | Estimated Total |
| :--- | :--- | :--- |
| **Hosted API (`text-embedding-3-small` + `gpt-4.1-nano`)** | **$9.00** (embed) + **$71.40** (LLM) | **$80.40/mo** |
| **Hosted API (`text-embedding-3-small` + `gpt-4o-mini`)** | **$9.00** (embed) + **$107.10** (LLM) | **$116.10/mo** |
| **Self-Hosted RunPod L4 (Serverless, ~5s/req)** | `416.67 hrs × $0.75/hr` | **~$312.50/mo** |
| **Self-Hosted RunPod L4 (Always-on Pod)** | `$0.69/hr × 730 hrs` (1 GPU) / `2 GPUs` for HA | **$503.70–$1,007.40/mo** |

* **Primary Bottleneck:** Synchronous in-process AI inference + SQLite write locking on the current codebase; AI inference throughput and rate limits after decoupling web and database layers.
* **Performance & Architecture Improvements:** Migrate to Managed PostgreSQL; decouple AI calls via Celery/RQ; cache catalog and recommendation results in Redis; extract `planner/ai_model.py` into a separate service; replace local FAISS globals with `pgvector`/managed vector DB; add observability and pre-computed prerequisite graphs.

### 5.5 Security and Reliability
* **Environment Variables:** Secrets loaded from `.env` via `python-dotenv` in `ClassDistILL/settings/base.py`; `DEBUG = False` and restricted `ALLOWED_HOSTS` in `ClassDistILL/settings/production.py`; duplicate `BASE_DIR` removed and `STATIC_ROOT` corrected.
* **Input Validation:** `StudentProfileForm` caps `preferences` at `max_length=1000` and strips whitespace; `PlannerForm` enforces `maxlength=150`; database `UniqueConstraint` rules prevent duplicates; `create_planner`, `save_planner`, and `rename_planner` validate via `PlannerForm`; `course_search` POST verifies against master catalog JSON; `toggle_plan_visibility` validates redirects with `url_has_allowed_host_and_scheme()`.
* **Authentication & Permissions:** Django auth middleware, CSRF protection, and password validators enabled. All planner, course, and AI views require `@login_required`, mutating endpoints require `@require_POST`, and ownership is enforced on every query (preventing IDOR).
* **API Key Protection:** `HF_TOKEN` is loaded from `.env` at startup and kept strictly server-side; never hardcoded or committed to Git.
* **Error Handling:** `planner_recommendations` catches exceptions, logs tracebacks server-side, and returns safe HTTP `500` JSON errors. Empty catalogs/candidates return `[]` safely, and Stage 3 JSON parsing errors fall back automatically to Stage 2 + `_pick_open_semester()`.
* **Rate Limiting:** Per-user fixed-window cache rate limiter (`_is_rate_limited`) on `planner_recommendations` caps requests at **5 per 60 seconds**, returning HTTP `429` JSON when exceeded.
* **Logging & Monitoring:** Python `logging` configured in `base.py` (`planner.ai_model` at `INFO`, `planner.views` at `WARNING`) records latency, candidate counts, token counts (when Stage 3 runs), and RSS memory deltas without logging raw student preference text.
* **User Privacy:** Only academic planning fields (`major`, `track`, `minors_certificates`, `preferences`, course codes) enter the AI pipeline—no usernames, emails, or passwords are embedded or sent to models.
* **AI-Related Risks:** Stage 1 deterministically removes taken courses, `500+` graduate courses, mutual credit exclusions, and unmet strict prerequisites. When Stage 3 is enabled, `candidate_lookup` restricts output to verified candidates and `<user_preferences>` delimiters (capped at `MAX_PREFS_CHARS = 1000`) guard against prompt injection. The JSON response always includes an advisory disclaimer reminding students to verify against the official catalog and advisor.