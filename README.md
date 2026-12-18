# ClassDistILL

**ClassDistILL** is an AI-assisted 4-year academic course planner built with Django for undergraduate students (currently seeded with a 242-course catalog covering MATH, PHYS, and CHEM). It helps students organize their degree timeline, discover peer plans, and receive prerequisite-aware course recommendations powered by a 3-stage RAG pipeline.

---

## Main Features

* **User Accounts & Profiles:** Secure signup, login, and profile setup capturing major, track/concentration, minors/certificates, starting year, and free-text course preferences.
* **4-Year Course Planner:** Automatically generates 4 academic years (Fall & Spring semesters) per plan with support for multiple named plans, course search/add/remove, and duplicate prevention.
* **Plan Sharing & Discovery:** Toggle plans between private and public visibility, browse public plans from other students (`find_plans`), and view read-only degree roadmaps.
* **3-Stage AI Course Recommendations:**
  1. **Stage 1 (Dense Retrieval + Deterministic Gating):** Encodes the student profile and scheduled courses via `Qwen/Qwen3-Embedding-0.6B` + FAISS `IndexFlatIP`, then filters out already-taken courses, `500+` graduate courses, mutually exclusive courses, and courses with unmet mandatory in-catalog prerequisites.
  2. **Stage 2 (Cross-Encoder Reranking):** Reranks the top 20 eligible candidates down to the top 8 using `Qwen/Qwen3-Reranker-0.6B`.
  3. **Stage 3 (Schedule & Explain):** Uses `Qwen/Qwen3.5-4B` to assign suggested semesters and 1-sentence justifications (automatically skipped on CPU-only machines when `RUN_LLM_ON_CPU = False`, falling back to fast deterministic open-semester assignment).
* **Built-In Security & Reliability:** CSRF protection, per-user ownership checks, catalog verification on course adds, structured logging, per-user rate limiting (5 recommendation requests / 60s), prompt-injection delimiters, and advisory disclaimers.

---

## Installation Instructions

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd ClassDistILL
```

### 2. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Dependency Installation

Install the required Python packages into your active virtual environment:

```bash
pip install -r requirements.txt
```

If you have not created `requirements.txt` yet, create one in the project root (next to `manage.py`) with:

```text
Django>=6.0,<6.1
django-cors-headers>=4.4
python-dotenv>=1.0
psutil>=5.9
numpy>=1.26
faiss-cpu>=1.8
torch>=2.3
transformers>=4.45
sentence-transformers>=3.0
```

> **Note:** Running the local Qwen models in `float32` on CPU consumes **~5.1 GB of RAM** and requires several gigabytes of disk space for the Hugging Face model cache.

---

## Environment-Variable Configuration

Create a `.env` file in the project root (next to `manage.py`). **Do not commit `.env` to Git.**

```env
SECRET_KEY=your-django-secret-key-here
HF_TOKEN=your-huggingface-access-token-here
```

* **`SECRET_KEY`** *(required)*: Django secret key loaded in `ClassDistILL/settings/base.py`. You can generate one with:
  ```bash
  python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
  ```
* **`HF_TOKEN`** *(recommended)*: Hugging Face token exported to `os.environ` at startup for downloading `Qwen` model weights.

---

## Database Setup

ClassDistILL uses **SQLite** stored at `data/db.sqlite3` (configured in both `base.py` and `production.py`).

1. Ensure the `data/` directory contains your master course catalog (`courses.json`, `courses`, or `courses.txt`).
2. Apply database migrations:
   ```bash
   python manage.py migrate
   ```
3. *(Optional)* Create an admin superuser:
   ```bash
   python manage.py createsuperuser
   ```

The FAISS vector index (`data/qwen3_catalog.index`) is automatically built and saved on the first recommendation request if it does not already exist.

---

## How to Run the Application

Start the local development server with `--noreload` so the AI models stay cached in memory across requests:

```bash
python manage.py runserver --noreload
```

Open your browser and navigate to:
* `http://127.0.0.1:8000/`

*(For production deployments such as PythonAnywhere, point your WSGI configuration to `ClassDistILL.settings.production`, where `DEBUG = False` and `ALLOWED_HOSTS` is configured.)*

---

## How to Access the AI Functionality

1. **Sign up / Log in** to your ClassDistILL account.
2. **Complete your Student Profile** (Major, Track, Minors/Certificates, Starting Year, and Course Preferences — max 1,000 characters).
3. **Open a 4-Year Planner** from **My Plans** (add any courses you have already taken or plan to take).
4. **Click the AI Recommendations button** on the planner board. This sends an authenticated `POST` request to:
   ```text
   /planner/<planner_id>/recommendations/
   ```
5. The endpoint returns a JSON payload containing up to **4 recommended courses** (`course`, `code`, `name`, `description`, `suggested_semester`, `suggested_semester_id`, `reason`) along with an advisory `disclaimer`.

### Performance & Operational Notes
* **CPU Mode (`RUN_LLM_ON_CPU = False`):** Runs Stages 1 & 2 locally (measured ~45s cold start / ~38.5s warm start on CPU, ~5.1 GB peak RSS RAM) and skips Stage 3 (`Qwen3.5-4B`).
* **GPU Mode (`CUDA`):** Automatically switches to `torch.float16` and enables all 3 stages.
* **Rate Limit:** Limited to **5 recommendation requests per 60 seconds** per user (HTTP `429` if exceeded).