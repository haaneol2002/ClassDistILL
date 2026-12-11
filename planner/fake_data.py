import json
from functools import lru_cache
from django.conf import settings


@lru_cache(maxsize=1)
def get_course_catalog():
    file_path = settings.BASE_DIR / "data" / "courses.txt"
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)