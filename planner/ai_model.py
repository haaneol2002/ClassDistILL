import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from django.conf import settings

# Default is "local" so your laptop keeps running the exact Qwen/FAISS pipeline.
# Set AI_BACKEND=api in .env on PythonAnywhere to use the Gemini API fallback.
AI_BACKEND = os.environ.get("AI_BACKEND", "local").strip().lower()
USE_GEMINI_API = AI_BACKEND == "api"

if not USE_GEMINI_API:
    try:
        import faiss
        import numpy as np
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        ML_AVAILABLE = True
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
    except ImportError:
        faiss = None
        np = None
        torch = None
        CrossEncoder = None
        SentenceTransformer = None
        AutoModelForCausalLM = None
        AutoTokenizer = None
        ML_AVAILABLE = False
        DEVICE = "cpu"
        DTYPE = None
else:
    faiss = None
    np = None
    torch = None
    CrossEncoder = None
    SentenceTransformer = None
    AutoModelForCausalLM = None
    AutoTokenizer = None
    ML_AVAILABLE = False
    DEVICE = "cpu"
    DTYPE = None


def _get_rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except ImportError:
        return None


EMBED_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
GEN_MODEL_NAME = "Qwen/Qwen3.5-4B"

# Set to True if you want Qwen3.5-4B to run on CPU (slower: ~20-45s per click).
# When False on CPU, Stage 1 (FAISS + Prereq Gating) + Stage 2 (Reranker) run in ~1-2s.
RUN_LLM_ON_CPU = False

_embed_model = None
_rerank_model = None
_gen_tokenizer = None
_gen_model = None
_catalog_cache = None
_catalog_codes_cache = None
_faiss_index_cache = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(
            EMBED_MODEL_NAME,
            device=DEVICE,
            model_kwargs={"dtype": DTYPE},
        )
    return _embed_model


def _get_rerank_model():
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = CrossEncoder(
            RERANK_MODEL_NAME,
            device=DEVICE,
            model_kwargs={"dtype": DTYPE},
            prompts={
                "course_rec": (
                    "Judge whether this university course is a strong next academic fit "
                    "for the student's profile, interests, and current 4-year course plan."
                )
            },
            default_prompt_name="course_rec",
        )
    return _rerank_model


def _get_gen_model():
    global _gen_tokenizer, _gen_model
    if _gen_model is None:
        _gen_tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
        _gen_model = AutoModelForCausalLM.from_pretrained(
            GEN_MODEL_NAME,
            dtype=DTYPE,
            device_map="auto" if DEVICE == "cuda" else None,
        )
        if DEVICE == "cpu":
            _gen_model = _gen_model.to("cpu")
        _gen_model.eval()
    return _gen_tokenizer, _gen_model


def _load_catalog_only():
    """Loads and caches the course catalog without requiring FAISS or torch."""
    global _catalog_cache, _catalog_codes_cache
    if _catalog_cache is not None and _catalog_codes_cache is not None:
        return _catalog_cache, _catalog_codes_cache

    data_dir = Path(settings.BASE_DIR) / "data"
    catalog = []
    for filename in ("courses.json", "courses", "courses.txt"):
        file_path = data_dir / filename
        if file_path.exists():
            with file_path.open("r", encoding="utf-8") as f:
                catalog = json.load(f)
            break

    all_codes = {
        f"{str(c.get('course', '')).upper()} {c.get('code', '')}" for c in catalog
    }
    _catalog_cache = catalog
    _catalog_codes_cache = all_codes
    return catalog, all_codes


def _load_catalog_and_faiss_index():
    global _faiss_index_cache
    catalog, all_codes = _load_catalog_only()
    if _faiss_index_cache is not None:
        return catalog, all_codes, _faiss_index_cache

    data_dir = Path(settings.BASE_DIR) / "data"
    index_path = data_dir / "qwen3_catalog.index"
    if index_path.exists():
        index = faiss.read_index(str(index_path))
        if index.ntotal == len(catalog):
            _faiss_index_cache = index
            return catalog, all_codes, index

    embed_model = _get_embed_model()
    passages = [
        f"{c.get('course', '')} {c.get('code', '')}: {c.get('name', '')}. {c.get('description', '')}"
        for c in catalog
    ]
    embeddings = embed_model.encode(
        passages,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(index_path))

    _faiss_index_cache = index
    return catalog, all_codes, index


def _extract_excluded_codes(description: str) -> set[str]:
    match = re.search(r"Credit is not given[^.]*\.", description, flags=re.IGNORECASE)
    if not match:
        return set()
    return set(re.findall(r"\b(?:MATH|PHYS|CHEM)\s+\d{3}\b", match.group(0)))


def _has_unmet_strict_prereqs(
    description: str, taken_codes: set[str], all_catalog_codes: set[str]
) -> bool:
    """Deterministic Stage 1 prerequisite gate for mandatory in-catalog courses."""
    match = re.search(r"Prerequisite:\s*([^.]+)\.", description, flags=re.IGNORECASE)
    if not match:
        return False
    prereq_text = match.group(1)
    for clause in prereq_text.split(";"):
        clause_lower = clause.lower()
        if " or " in clause_lower or "concurrent" in clause_lower or "consent" in clause_lower:
            continue
        required = set(re.findall(r"\b(?:MATH|PHYS|CHEM)\s+\d{3}\b", clause))
        in_catalog_required = required & all_catalog_codes
        if in_catalog_required and not in_catalog_required.issubset(taken_codes):
            return True
    return False


def _pick_open_semester(ordered_semesters: list[dict], fallback_id: int | None):
    """Assigns the earliest semester with fewer than 5 courses for fast fallback."""
    for sem in ordered_semesters:
        if sem["count"] < 5:
            sem["count"] += 1
            return sem["label"], sem["id"]
    if ordered_semesters:
        return ordered_semesters[0]["label"], ordered_semesters[0]["id"]
    return "", fallback_id


def _build_student_context(profile, planner):
    plan_summary = []
    taken_codes = set()
    semester_lookup = {}
    ordered_semesters = []
    default_semester_id = None

    for ay in planner.academic_years.prefetch_related("semesters__courses").all():
        for sem in ay.semesters.all():
            sem_label = str(sem)
            semester_lookup[sem_label.lower()] = sem.id
            if default_semester_id is None:
                default_semester_id = sem.id

            sem_courses = [f"{c.course_major.upper()} {c.course_code}" for c in sem.courses.all()]
            taken_codes.update(sem_courses)
            ordered_semesters.append({
                "id": sem.id,
                "label": sem_label,
                "count": len(sem_courses),
            })
            plan_summary.append(
                f"{sem_label}: {', '.join(sem_courses) if sem_courses else 'Empty'}"
            )

    student_query = (
        f"Undergraduate student majoring in {profile.major}. "
        f"Track: {profile.track or 'None'}. "
        f"Minors/Certificates: {profile.minors_certificates or 'None'}. "
        f"Academic interests and preferences: {profile.preferences or 'None'}. "
        f"Courses already scheduled in plan: {', '.join(sorted(taken_codes)) or 'None'}."
    )
    return plan_summary, taken_codes, semester_lookup, ordered_semesters, default_semester_id, student_query


def _parse_llm_recommendations(
    raw_output: str,
    candidate_lookup: dict,
    fallback_candidates: list[dict],
    semester_lookup: dict,
    ordered_semesters: list[dict],
    default_semester_id: int | None,
    top_k: int,
):
    results = []
    try:
        json_match = re.search(r"\[.*\]", raw_output, flags=re.DOTALL)
        parsed = json.loads(json_match.group(0) if json_match else raw_output)
        for entry in parsed:
            code_key = str(entry.get("full_code", "")).upper().strip()
            if code_key in candidate_lookup:
                base = candidate_lookup[code_key]
                sug_sem = str(entry.get("suggested_semester", "")).strip()
                sem_id = semester_lookup.get(sug_sem.lower(), default_semester_id)
                results.append({
                    "course": base["course"],
                    "code": base["code"],
                    "name": base["name"],
                    "description": base["description"],
                    "suggested_semester": sug_sem,
                    "suggested_semester_id": sem_id,
                    "reason": entry.get("reason", ""),
                })
    except (json.JSONDecodeError, AttributeError, TypeError):
        results = []

    if not results:
        for base in fallback_candidates[:top_k]:
            sug_sem, sem_id = _pick_open_semester(ordered_semesters, default_semester_id)
            results.append({
                "course": base["course"],
                "code": base["code"],
                "name": base["name"],
                "description": base["description"],
                "suggested_semester": sug_sem,
                "suggested_semester_id": sem_id,
                "reason": "Top match for your major, preferences, and current plan.",
            })

    return results[:top_k]


def _lexical_retrieve_candidates(
    catalog: list[dict],
    all_catalog_codes: set[str],
    taken_codes: set[str],
    profile,
    enforce_strict_prereqs: bool,
    limit: int = 20,
) -> list[dict]:
    """Lightweight pure-Python RAG retrieval for the hosted API fallback."""
    profile_text = " ".join([
        str(profile.major or ""),
        str(profile.track or ""),
        str(profile.minors_certificates or ""),
        str(profile.preferences or ""),
    ]).lower()
    stopwords = {"the", "and", "for", "with", "into", "from", "that", "this", "none", "want", "like"}
    keywords = {
        tok for tok in re.findall(r"[a-z]{3,}", profile_text) if tok not in stopwords
    }
    major_lower = str(profile.major or "").lower()

    scored = []
    for course in catalog:
        major = str(course.get("course", "")).upper()
        code = str(course.get("code", ""))
        full_code = f"{major} {code}"
        desc = str(course.get("description", ""))
        name = str(course.get("name", full_code))

        if full_code in taken_codes:
            continue
        if code.isdigit() and int(code) >= 500:
            continue
        if _extract_excluded_codes(desc) & taken_codes:
            continue
        if enforce_strict_prereqs and _has_unmet_strict_prereqs(desc, taken_codes, all_catalog_codes):
            continue

        haystack = f"{full_code} {name} {desc}".lower()
        score = sum(2 if kw in name.lower() else 1 for kw in keywords if kw in haystack)
        if major.lower() in major_lower or (
            major == "PHYS" and "physics" in major_lower
        ) or (
            major == "MATH" and "math" in major_lower
        ) or (
            major == "CHEM" and "chem" in major_lower
        ):
            score += 3

        scored.append((
            score,
            {
                "course": major,
                "code": code,
                "full_code": full_code,
                "name": name,
                "description": desc,
                "passage": f"{full_code} ({name}): {desc}",
            },
        ))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:limit]]


def _call_gemini_api(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Gemini API error ({e.code}): {detail}") from e


def _recommend_via_gemini(profile, planner, top_k: int = 4, enforce_strict_prereqs: bool = True):
    t_start = time.perf_counter()
    catalog, all_catalog_codes = _load_catalog_only()
    if not catalog:
        return []

    (
        plan_summary,
        taken_codes,
        semester_lookup,
        ordered_semesters,
        default_semester_id,
        _,
    ) = _build_student_context(profile, planner)

    candidates = _lexical_retrieve_candidates(
        catalog,
        all_catalog_codes,
        taken_codes,
        profile,
        enforce_strict_prereqs,
        limit=20,
    )
    if not candidates:
        return []

    candidate_lookup = {c["full_code"]: c for c in candidates}
    context_block = "\n".join(f"- {c['passage']}" for c in candidates)
    valid_semesters = ", ".join(semester_lookup.keys())

    prompt = (
        f"You are an academic advisor for UIUC undergraduate students.\n\n"
        f"STUDENT PROFILE:\n"
        f"- Major: {profile.major}\n"
        f"- Track: {profile.track or 'None'}\n"
        f"- Minors/Certificates: {profile.minors_certificates or 'None'}\n"
        f"- Preferences: {profile.preferences or 'None'}\n\n"
        f"CURRENT 4-YEAR PLAN:\n" + "\n".join(plan_summary) + "\n\n"
        f"ELIGIBLE CANDIDATE COURSES:\n{context_block}\n\n"
        f"Select the best {top_k} courses from the Eligible Candidate Courses above that satisfy "
        f"prerequisites based on earlier semesters in the student's plan and fit their remaining empty semesters. "
        f'For "suggested_semester", pick strictly from: [{valid_semesters}]. '
        f"Return ONLY a valid JSON array of objects, each with exact keys: "
        f'"full_code" (e.g. "PHYS 325"), "suggested_semester" (e.g. "Fall 2027"), and "reason" (1 concise sentence).'
    )

    raw_output = _call_gemini_api(prompt)
    t_total = time.perf_counter() - t_start
    print(f"\n[AI RUN - Gemini API Fallback] total={t_total:.2f}s | candidates={len(candidates)}\n")

    return _parse_llm_recommendations(
        raw_output,
        candidate_lookup,
        candidates,
        semester_lookup,
        ordered_semesters,
        default_semester_id,
        top_k,
    )


def recommend_courses(profile, planner, top_k: int = 4, enforce_strict_prereqs: bool = True):
    """
    Runs the local 3-Stage All-Qwen RAG pipeline when ML libraries are available
    and AI_BACKEND != "api". Automatically uses the Gemini API fallback on the
    lightweight deployed web host.
    """
    if USE_GEMINI_API or not ML_AVAILABLE:
        return _recommend_via_gemini(profile, planner, top_k, enforce_strict_prereqs)

    t_start = time.perf_counter()
    ram_start = _get_rss_mb()

    catalog, all_catalog_codes, index = _load_catalog_and_faiss_index()
    if not catalog or index.ntotal == 0:
        return []
    t_catalog = time.perf_counter() - t_start

    (
        plan_summary,
        taken_codes,
        semester_lookup,
        ordered_semesters,
        default_semester_id,
        student_query,
    ) = _build_student_context(profile, planner)

    # --- STAGE 1: Dense Retrieval + Deterministic Filtering ---
    t1 = time.perf_counter()
    embed_model = _get_embed_model()
    query_vec = embed_model.encode(
        [student_query],
        prompt_name="query",
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vec = np.ascontiguousarray(query_vec, dtype="float32")

    search_k = min(80, index.ntotal)
    _, indices = index.search(query_vec, search_k)

    stage1_candidates = []
    for idx in indices[0]:
        if idx < 0:
            continue
        course = catalog[int(idx)]
        major = str(course.get("course", "")).upper()
        code = str(course.get("code", ""))
        full_code = f"{major} {code}"
        desc = str(course.get("description", ""))

        if full_code in taken_codes:
            continue
        if code.isdigit() and int(code) >= 500:
            continue
        if _extract_excluded_codes(desc) & taken_codes:
            continue
        if enforce_strict_prereqs and _has_unmet_strict_prereqs(desc, taken_codes, all_catalog_codes):
            continue

        stage1_candidates.append({
            "course": major,
            "code": code,
            "full_code": full_code,
            "name": course.get("name", full_code),
            "description": desc,
            "passage": f"{full_code} ({course.get('name', full_code)}): {desc}",
        })
        if len(stage1_candidates) >= 20:
            break
    t_stage1 = time.perf_counter() - t1

    if not stage1_candidates:
        return []

    # --- STAGE 2: Batched Cross-Encoder Reranking ---
    t2 = time.perf_counter()
    reranker = _get_rerank_model()
    pairs = [(student_query, c["passage"]) for c in stage1_candidates]
    rerank_scores = reranker.predict(pairs, batch_size=20, show_progress_bar=False)

    reranked_order = np.argsort(rerank_scores)[::-1]
    top_reranked = [stage1_candidates[i] for i in reranked_order[:8]]
    candidate_lookup = {c["full_code"]: c for c in top_reranked}
    t_stage2 = time.perf_counter() - t2

    # Fast path for local CPU execution (skips 4B autoregressive decoding)
    if DEVICE == "cpu" and not RUN_LLM_ON_CPU:
        fast_results = []
        for base in top_reranked[:top_k]:
            sug_sem, sem_id = _pick_open_semester(ordered_semesters, default_semester_id)
            fast_results.append({
                "course": base["course"],
                "code": base["code"],
                "name": base["name"],
                "description": base["description"],
                "suggested_semester": sug_sem,
                "suggested_semester_id": sem_id,
                "reason": f"Matches your {profile.major} profile and satisfies all strict prerequisites.",
            })

        t_total = time.perf_counter() - t_start
        ram_end = _get_rss_mb()
        ram_str = (
            f" | ram={ram_start:.1f}->{ram_end:.1f} MB"
            if ram_start is not None and ram_end is not None
            else ""
        )
        print(
            f"\n[AI RUN - CPU Stage 1+2] total={t_total:.2f}s | "
            f"catalog={t_catalog:.2f}s | stage1={t_stage1:.2f}s | stage2={t_stage2:.2f}s | "
            f"courses={len(catalog)} | candidates={len(stage1_candidates)}{ram_str}\n"
        )
        return fast_results

    # --- STAGE 3: Qwen3.5-4B Prerequisite Reasoning & Generation ---
    t3 = time.perf_counter()
    context_block = "\n".join(f"- {c['passage']}" for c in top_reranked)
    valid_semesters = ", ".join(semester_lookup.keys())
    prompt = (
        f"You are an academic advisor for UIUC undergraduate students.\n\n"
        f"STUDENT PROFILE:\n"
        f"- Major: {profile.major}\n"
        f"- Track: {profile.track or 'None'}\n"
        f"- Minors/Certificates: {profile.minors_certificates or 'None'}\n"
        f"- Preferences: {profile.preferences or 'None'}\n\n"
        f"CURRENT 4-YEAR PLAN:\n" + "\n".join(plan_summary) + "\n\n"
        f"TOP RERANKED CANDIDATE COURSES:\n{context_block}\n\n"
        f"Select the best {top_k} courses from the Top Reranked Candidate Courses above that satisfy "
        f"prerequisites based on earlier semesters in the student's plan and fit their remaining empty semesters. "
        f'For "suggested_semester", pick strictly from: [{valid_semesters}]. '
        f"Return ONLY a valid JSON array of objects, each with exact keys: "
        f'"full_code" (e.g. "PHYS 325"), "suggested_semester" (e.g. "Fall 2027"), and "reason" (1 concise sentence).'
    )

    tokenizer, gen_model = _get_gen_model()
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([text], return_tensors="pt").to(gen_model.device)

    with torch.inference_mode():
        generated_ids = gen_model.generate(
            **inputs,
            max_new_tokens=220,
            do_sample=False,
        )

    output_ids = generated_ids[0][len(inputs.input_ids[0]):]
    raw_output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    t_stage3 = time.perf_counter() - t3
    t_total = time.perf_counter() - t_start
    in_tok = int(inputs.input_ids.shape[1])
    out_tok = int(output_ids.shape[0])
    ram_end = _get_rss_mb()
    ram_str = (
        f" | ram={ram_start:.1f}->{ram_end:.1f} MB"
        if ram_start is not None and ram_end is not None
        else ""
    )
    print(
        f"\n[AI RUN - Full 3-Stage] total={t_total:.2f}s | "
        f"catalog={t_catalog:.2f}s | stage1={t_stage1:.2f}s | stage2={t_stage2:.2f}s | "
        f"stage3={t_stage3:.2f}s | tokens={in_tok} in / {out_tok} out | "
        f"courses={len(catalog)} | candidates={len(stage1_candidates)}{ram_str}\n"
    )

    return _parse_llm_recommendations(
        raw_output,
        candidate_lookup,
        top_reranked,
        semester_lookup,
        ordered_semesters,
        default_semester_id,
        top_k,
    )