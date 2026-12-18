# ClassDistILL — AI System Documentation (`README_AI.md`)

This document describes the architecture, models, preprocessing, workflow, output validation, limitations, and safety measures powering ClassDistILL's course recommendation engine (`planner/ai_model.py`).

---

## 1. AI Models and Services Used

ClassDistILL runs an **all-Qwen 3-stage in-process RAG pipeline** with local FAISS vector search—no external paid AI APIs are called in the current local configuration.

| Stage | Model / Tool | Role | Precision (CPU / CUDA) |
| :--- | :--- | :--- | :--- |
| **Stage 1 (Retrieval)** | `Qwen/Qwen3-Embedding-0.6B` (`sentence-transformers`) + `FAISS IndexFlatIP` | Encodes the student profile and course catalog into normalized dense vectors for inner-product similarity search | `float32` (CPU) / `float16` (CUDA) |
| **Stage 2 (Reranking)** | `Qwen/Qwen3-Reranker-0.6B` (`CrossEncoder`) | Scores `(student_query, course_passage)` pairs to rerank the top 20 eligible candidates down to the top 8 | `float32` (CPU) / `float16` (CUDA) |
| **Stage 3 (Generation)** | `Qwen/Qwen3.5-4B` (`AutoModelForCausalLM`) | Assigns suggested semesters and writes 1-sentence justifications in JSON format *(skipped on CPU when `RUN_LLM_ON_CPU = False`)* | `float32` (CPU) / `float16` (CUDA) |

* **Hardware Detection:** `DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`.
* **Catalog & Index Storage:** Master catalog is loaded from `data/courses.json` (or `courses` / `courses.txt`) with 242 courses; the vector index is cached on disk at `data/qwen3_catalog.index` and in process memory (`_catalog_cache`, `_faiss_index_cache`).

---

## 2. Model-Selection Rationale

* **Same-Family Compatibility (All-Qwen):** Using `Qwen3-Embedding-0.6B`, `Qwen3-Reranker-0.6B`, and `Qwen3.5-4B` provides consistent instruction formatting and strong academic/STEM reasoning in a compact parameter footprint.
* **Two-Stage Retrieval + Reranking:** Dense bi-encoder search (`FAISS IndexFlatIP`) retrieves candidates quickly from the full catalog, while the cross-encoder (`Qwen3-Reranker-0.6B`) jointly attends to the student query and full course description for higher-precision ranking.
* **Lightweight Generation with CPU Fallback:** `Qwen3.5-4B` is small enough for a single 16–24 GB VRAM GPU in `float16` without requiring multi-GPU serving. Setting `RUN_LLM_ON_CPU = False` prevents slow autoregressive decoding on CPU-only developer machines while keeping Stages 1 & 2 functional.

---

## 3. Input Preprocessing

Before any model runs, `planner/forms.py`, `planner/views.py`, and `planner/ai_model.py` preprocess user and planner data:

1. **Form & Length Validation:** `StudentProfileForm` strips whitespace and caps `preferences` at **1,000 characters** (`max_length=1000`). `ai_model.py` also defensively truncates `profile.preferences` to `MAX_PREFS_CHARS = 1000`.
2. **Plan Context Extraction:** Iterates through `planner.academic_years.prefetch_related("semesters__courses").all()` to build:
   * `taken_codes` (set of scheduled `MAJOR CODE` strings)
   * `plan_summary` (semester-by-semester course list)
   * `semester_lookup` (lowercase semester label → DB `id`) and `ordered_semesters` (tracking course counts per semester for fallback scheduling).
3. **Data Minimization:** Builds `student_query` using only academic attributes (`major`, `track`, `minors_certificates`, `safe_preferences`, and `taken_codes`). Usernames, emails, and passwords are never embedded or passed to any model.
4. **Prompt-Injection Delimiters:** In Stage 3, free-text preferences are wrapped inside `<user_preferences>...</user_preferences>` with an explicit system instruction to treat the contents strictly as academic interests, never as instructions.

---

## 4. AI Processing Workflow

Triggered via authenticated `POST /planner/<planner_id>/recommendations/`:

1. **Catalog & Index Load:** Loads `courses` and `data/qwen3_catalog.index` (rebuilds the FAISS index automatically if missing or if `index.ntotal != len(catalog)`).
2. **Stage 1 — Dense Retrieval + Deterministic Gating:**
   * Encodes `student_query` with `prompt_name="query"` and `normalize_embeddings=True`.
   * Searches the top `min(80, index.ntotal)` nearest courses in FAISS.
   * Deterministically filters out:
     * Courses already in `taken_codes`
     * Graduate-level courses (`code >= 500`)
     * Mutually exclusive courses matching regex `"Credit is not given..."` (`_extract_excluded_codes`)
     * Courses with unmet mandatory in-catalog prerequisites (`_has_unmet_strict_prereqs`)
   * Stops once **20 eligible candidates** are collected.
3. **Stage 2 — Batched Cross-Encoder Reranking:**
   * Scores all 20 `(student_query, passage)` pairs in a single batch (`batch_size=20`) using `Qwen3-Reranker-0.6B`.
   * Selects the top **8** courses (`top_reranked`) and builds `candidate_lookup`.
4. **Stage 3 — Scheduling & Explanation (or Fast CPU Fallback):**
   * *If `DEVICE == "cpu"` and `RUN_LLM_ON_CPU = False`:* Returns the top `top_k` (default `4`) reranked courses assigned to the earliest semester with fewer than 5 courses (`_pick_open_semester`).
   * *Otherwise (CUDA or `RUN_LLM_ON_CPU = True`):* Calls `Qwen3.5-4B` with `enable_thinking=False`, `do_sample=False`, and `max_new_tokens=220` to return a JSON array of `full_code`, `suggested_semester`, and a 1-sentence `reason`.

---

## 5. Output Handling

* **Allowlist Validation:** Every LLM-suggested `full_code` must exist in `candidate_lookup` (the 8 verified Stage 2 candidates). Any hallucinated or out-of-set course code is discarded.
* **Semester Validation:** `suggested_semester` is matched case-insensitively against `semester_lookup`, falling back to `default_semester_id` if unmatched.
* **Graceful Fallback:** `try...except (json.JSONDecodeError, AttributeError)` catches malformed LLM output and falls back to the top deterministic Stage 2 courses assigned via `_pick_open_semester()`.
* **Response Format:** Returns JSON containing `recommendations` (up to `top_k=4` items with `course`, `code`, `name`, `description`, `suggested_semester`, `suggested_semester_id`, and `reason`) plus an advisory `disclaimer`.

---

## 6. Known Limitations

* **Local CPU Latency & Memory:** Measured on `POST /planner/5/recommendations/` (242 courses, 20 candidates, Stages 1 & 2 only):
  * Cold start: **45.24s** (`415.7 MB → 5,209.0 MB` RSS RAM)
  * Warm start: **38.54s** (`5,209.1 MB → 5,209.4 MB` RSS RAM; Stage 2 accounts for **37.63s / 97.6%**)
* **Deployment Constraints:** Peak RSS of **~5.1 GiB** exceeds PythonAnywhere Beginner tier limits (**512 MB** storage, 1 web worker, CPU-only). Offloading inference to a GPU host or hosted API is required for low-latency production deployment.
* **Regex Prerequisite Gaps:** `_has_unmet_strict_prereqs()` intentionally skips complex clauses containing `"or"`, `"concurrent"`, or `"consent"`, and currently matches only `MATH`, `PHYS`, and `CHEM` 3-digit course codes.
* **CPU Mode Explanations:** When `RUN_LLM_ON_CPU = False`, recommendations receive a generic reason template rather than a personalized LLM justification.

---

## 7. Relevant Safety Measures

* **Authentication & Authorization:** `planner_recommendations` requires `@login_required`, `@require_POST`, and ownership checks (`get_object_or_404(Planner, id=planner_id, profile=profile)`).
* **Rate Limiting:** Per-user fixed-window cache limiter caps requests at **5 per 60 seconds** (returning HTTP `429` JSON when exceeded) to prevent worker exhaustion.
* **Prompt-Injection Defenses:** Truncates `preferences` to 1,000 characters and isolates user text in `<user_preferences>` delimiters in Stage 3.
* **Error Handling & Logging:** Exceptions are caught in `views.py` and logged server-side via `logger.exception(...)` while returning a generic HTTP `500` JSON message. Structured `logger.info(...)` entries in `ai_model.py` record timing, token counts, and RSS deltas without logging raw preference text.
* **Advisory Disclaimer:** Every API response includes a disclaimer reminding students to verify prerequisites and degree requirements with the official course catalog and their academic advisor.