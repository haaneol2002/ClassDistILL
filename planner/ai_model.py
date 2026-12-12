import json
import re
from pathlib import Path

import faiss
import numpy as np
import torch
from django.conf import settings
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

EMBED_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
GEN_MODEL_NAME = "Qwen/Qwen3.5-4B"

_embed_model = None
_rerank_model = None
_gen_tokenizer = None
_gen_model = None
_catalog_cache = None
_faiss_index_cache = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_rerank_model():
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = CrossEncoder(
            RERANK_MODEL_NAME,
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
            torch_dtype="auto",
            device_map="auto",
        )
    return _gen_tokenizer, _gen_model


def _load_catalog_and_faiss_index():
    global _catalog_cache, _faiss_index_cache
    if _catalog_cache is not None and _faiss_index_cache is not None:
        return _catalog_cache, _faiss_index_cache

    data_dir = Path(settings.BASE_DIR) / "data"
    catalog = []
    for filename in ("courses.json", "courses", "courses.txt"):
        file_path = data_dir / filename
        if file_path.exists():
            with file_path.open("r", encoding="utf-8") as f:
                catalog = json.load(f)
            break

    index_path = data_dir / "qwen3_catalog.index"
    if index_path.exists():
        index = faiss.read_index(str(index_path))
        if index.ntotal == len(catalog):
            _catalog_cache, _faiss_index_cache = catalog, index
            return catalog, index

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

    _catalog_cache, _faiss_index_cache = catalog, index
    return catalog, index


def _extract_excluded_codes(description: str) -> set[str]:
    match = re.search(r"Credit is not given[^.]*\.", description, flags=re.IGNORECASE)
    if not match:
        return set()
    return set(re.findall(r"\b(?:MATH|PHYS|CHEM)\s+\d{3}\b", match.group(0)))


def recommend_courses(profile, planner, top_k: int = 4):
    """
    3-Stage All-Qwen RAG Pipeline with FAISS:
      1. Retrieve top 20 candidates via Qwen/Qwen3-Embedding-0.6B + FAISS IndexFlatIP
      2. Rerank down to top 8 via Qwen/Qwen3-Reranker-0.6B
      3. Filter prerequisites & generate explanations via Qwen/Qwen3.5-4B
    """
    catalog, index = _load_catalog_and_faiss_index()
    if not catalog or index.ntotal == 0:
        return []

    # Collect current plan context & map semester labels to IDs
    plan_summary = []
    taken_codes = set()
    semester_lookup = {}
    default_semester_id = None

    for ay in planner.academic_years.prefetch_related("semesters__courses").all():
        for sem in ay.semesters.all():
            sem_label = str(sem)  # e.g., "Fall 2026"
            semester_lookup[sem_label.lower()] = sem.id
            if default_semester_id is None:
                default_semester_id = sem.id

            sem_courses = [f"{c.course_major.upper()} {c.course_code}" for c in sem.courses.all()]
            taken_codes.update(sem_courses)
            plan_summary.append(f"{sem_label}: {', '.join(sem_courses) if sem_courses else 'Empty'}")

    student_query = (
        f"Undergraduate student majoring in {profile.major}. "
        f"Track: {profile.track or 'None'}. "
        f"Minors/Certificates: {profile.minors_certificates or 'None'}. "
        f"Academic interests and preferences: {profile.preferences or 'None'}. "
        f"Courses already scheduled in plan: {', '.join(sorted(taken_codes)) or 'None'}."
    )

    # --- STAGE 1: Dense Retrieval via FAISS (Qwen3-Embedding-0.6B) ---
    embed_model = _get_embed_model()
    query_vec = embed_model.encode(
        [student_query],
        prompt_name="query",
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_vec = np.ascontiguousarray(query_vec, dtype="float32")

    search_k = min(60, index.ntotal)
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

    if not stage1_candidates:
        return []

    # --- STAGE 2: Cross-Encoder Reranking (Qwen3-Reranker-0.6B) ---
    reranker = _get_rerank_model()
    pairs = [(student_query, c["passage"]) for c in stage1_candidates]
    rerank_scores = reranker.predict(pairs, show_progress_bar=False)

    reranked_order = np.argsort(rerank_scores)[::-1]
    top_reranked = [stage1_candidates[i] for i in reranked_order[:8]]
    candidate_lookup = {c["full_code"]: c for c in top_reranked}

    # --- STAGE 3: Prerequisite Reasoning & Generation (Qwen3.5-4B) ---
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
        f"For \"suggested_semester\", pick strictly from: [{valid_semesters}]. "
        f"Return ONLY a valid JSON array of objects, each with exact keys: "
        f"\"full_code\" (e.g. \"PHYS 325\"), \"suggested_semester\" (e.g. \"Fall 2027\"), and \"reason\" (1 concise sentence)."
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

    with torch.no_grad():
        generated_ids = gen_model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
        )

    output_ids = generated_ids[0][len(inputs.input_ids[0]):]
    raw_output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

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
    except (json.JSONDecodeError, AttributeError):
        for base in top_reranked[:top_k]:
            results.append({
                "course": base["course"],
                "code": base["code"],
                "name": base["name"],
                "description": base["description"],
                "suggested_semester": "",
                "suggested_semester_id": default_semester_id,
                "reason": "Top semantic match for your major, preferences, and current plan.",
            })

    return results[:top_k]