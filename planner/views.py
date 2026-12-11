import json
from pathlib import Path

from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.shortcuts import get_object_or_404, redirect, render

from .models import Course, Planner, Semester, StudentProfile
from .models import StudentProfile, Planner, AcademicYear, Semester, Course
from .forms import StudentProfileForm


def _load_catalog():
    """Reads the master course catalog from BASE_DIR/data/."""
    data_dir = Path(settings.BASE_DIR) / "data"
    for filename in ("courses.json", "courses", "courses.txt"):
        file_path = data_dir / filename
        if file_path.exists():
            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
    return []


def signup(request):
    if request.user.is_authenticated:
        return redirect("planner:planner_board")

    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect("planner:profile_setup")
    else:
        form = UserCreationForm()

    return render(request, "planner/signup.html", {"form": form})


@login_required
def profile_setup(request):
    profile = StudentProfile.objects.filter(user=request.user).first()

    if request.method == "POST":
        form = StudentProfileForm(request.POST, instance=profile)
        if form.is_valid():
            saved_profile = form.save(commit=False)
            saved_profile.user = request.user
            saved_profile.save()
            planner, _ = Planner.objects.get_or_create(profile=saved_profile)
            if planner.academic_years.count() < 4:
                planner.build_academic_years()
            return redirect("planner:planner_board")
    else:
        form = StudentProfileForm(instance=profile)

    return render(
        request,
        "planner/profile_form.html",
        {"form": form, "profile": profile},
    )


@login_required
def planner_board(request):
    profile = StudentProfile.objects.filter(user=request.user).first()
    if not profile:
        return redirect("planner:profile_setup")

    planner, _ = Planner.objects.get_or_create(profile=profile)
    if planner.academic_years.count() < 4:
        planner.build_academic_years()

    academic_years = planner.academic_years.prefetch_related("semesters__courses").all()

    return render(
        request,
        "planner/planner.html",
        {
            "profile": profile,
            "planner": planner,
            "academic_years": academic_years,
        },
    )


@login_required
def course_search(request, semester_id):
    semester = get_object_or_404(
        Semester,
        id=semester_id,
        academic_year__planner__profile__user=request.user,
    )

    if request.method == "POST":
        course_major = request.POST.get("course_major", "").strip()
        course_code = request.POST.get("course_code", "").strip()
        course_name = request.POST.get("course_name", "").strip()
        description = request.POST.get("description", "").strip()

        Course.objects.get_or_create(
            user=request.user,
            course_major=course_major,
            course_code=course_code,
            term=semester.term,
            year=semester.year,
            defaults={
                "semester": semester,
                "course_name": course_name,
                "description": description,
            },
        )
        return redirect("planner:planner_board")

    query = request.GET.get("q", "").strip().lower()
    catalog = _load_catalog()

    if query:
        filtered = [
            c
            for c in catalog
            if query in f"{c.get('course', '')} {c.get('code', '')}".lower()
            or query in str(c.get("name", "")).lower()
            or query in str(c.get("description", "")).lower()
        ]
    else:
        filtered = catalog

    return render(
        request,
        "planner/course_search.html",
        {
            "semester": semester,
            "query": request.GET.get("q", ""),
            "courses": filtered[:60],
        },
    )


@login_required
def remove_course(request, course_id):
    if request.method == "POST":
        course = get_object_or_404(Course, id=course_id, user=request.user)
        course.delete()
    return redirect("planner:planner_board")