import json
from pathlib import Path

from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.db.models import Q
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .models import StudentProfile, Planner, AcademicYear, Semester, Course
from .forms import StudentProfileForm, PlannerForm
from .ai_model import recommend_courses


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


def home(request):
    profile = None
    planners = []
    if request.user.is_authenticated:
        profile = StudentProfile.objects.filter(user=request.user).first()
        if profile:
            planners = profile.planners.all()

    return render(
        request,
        "planner/home.html",
        {
            "profile": profile,
            "planners": planners,
        },
    )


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

            if not saved_profile.planners.exists():
                planner = Planner.objects.create(profile=saved_profile)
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
def my_plans(request):
    profile = StudentProfile.objects.filter(user=request.user).first()
    if not profile:
        return redirect("planner:profile_setup")

    planners = profile.planners.all()
    return render(
        request,
        "planner/my_plans.html",
        {
            "profile": profile,
            "planners": planners,
        },
    )


@login_required
def find_plans(request):
    query = request.GET.get("q", "").strip()
    public_planners = (
        Planner.objects.filter(is_public=True)
        .exclude(profile__user=request.user)
        .select_related("profile", "profile__user")
    )

    if query:
        public_planners = public_planners.filter(
            Q(name__icontains=query)
            | Q(profile__major__icontains=query)
            | Q(profile__track__icontains=query)
            | Q(profile__user__username__icontains=query)
        )

    return render(
        request,
        "planner/find_plans.html",
        {
            "public_planners": public_planners,
            "query": query,
        },
    )


@login_required
def public_plan_detail(request, planner_id):
    planner = get_object_or_404(
        Planner.objects.select_related("profile", "profile__user"),
        id=planner_id,
    )
    if not planner.is_public and planner.profile.user != request.user:
        return redirect("planner:find_plans")

    academic_years = planner.academic_years.prefetch_related("semesters__courses").all()

    return render(
        request,
        "planner/public_plan_detail.html",
        {
            "planner": planner,
            "academic_years": academic_years,
        },
    )


@login_required
def planner_board(request, planner_id=None):
    profile = StudentProfile.objects.filter(user=request.user).first()
    if not profile:
        return redirect("planner:profile_setup")

    if planner_id is not None:
        planner = get_object_or_404(Planner, id=planner_id, profile=profile)
    else:
        planner = profile.planners.first()
        if not planner:
            planner = Planner.objects.create(profile=profile)
            planner.build_academic_years()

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
def planner_recommendations(request, planner_id):
    profile = get_object_or_404(StudentProfile, user=request.user)
    planner = get_object_or_404(Planner, id=planner_id, profile=profile)
    recs = recommend_courses(profile, planner, top_k=4)
    return JsonResponse({"recommendations": recs})


@login_required
@require_POST
def create_planner(request):
    profile = get_object_or_404(StudentProfile, user=request.user)
    custom_name = request.POST.get("name", "").strip()
    is_public = request.POST.get("is_public") == "on"
    new_planner = Planner.objects.create(
        profile=profile,
        name=custom_name,
        is_public=is_public,
    )
    new_planner.build_academic_years()
    return redirect("planner:planner_detail", planner_id=new_planner.id)


@login_required
@require_POST
def save_planner(request, planner_id):
    planner = get_object_or_404(Planner, id=planner_id, profile__user=request.user)
    custom_name = request.POST.get("name", "").strip()
    if custom_name:
        planner.name = custom_name
    planner.is_public = request.POST.get("is_public") == "on"
    planner.save()
    return redirect("planner:my_plans")


@login_required
@require_POST
def rename_planner(request, planner_id):
    planner = get_object_or_404(Planner, id=planner_id, profile__user=request.user)
    form = PlannerForm(request.POST, instance=planner)
    if form.is_valid():
        updated = form.save(commit=False)
        updated.name = request.POST.get("name", "").strip()
        updated.save()
    return redirect("planner:planner_detail", planner_id=planner.id)


@login_required
@require_POST
def toggle_plan_visibility(request, planner_id):
    planner = get_object_or_404(Planner, id=planner_id, profile__user=request.user)
    planner.is_public = not planner.is_public
    planner.save(update_fields=["is_public"])
    next_url = request.POST.get("next") or "planner:my_plans"
    return redirect(next_url)


@login_required
@require_POST
def delete_planner(request, planner_id):
    planner = get_object_or_404(Planner, id=planner_id, profile__user=request.user)
    planner.delete()
    return redirect("planner:my_plans")


@login_required
def course_search(request, semester_id):
    semester = get_object_or_404(
        Semester,
        id=semester_id,
        academic_year__planner__profile__user=request.user,
    )
    active_planner = semester.academic_year.planner

    if request.method == "POST":
        course_major = request.POST.get("course_major", "").strip()
        course_code = request.POST.get("course_code", "").strip()
        course_name = request.POST.get("course_name", "").strip()
        description = request.POST.get("description", "").strip()

        Course.objects.get_or_create(
            user=request.user,
            semester=semester,
            course_major=course_major,
            course_code=course_code,
            defaults={
                "course_name": course_name,
                "description": description,
            },
        )
        active_planner.save(update_fields=["updated_at"])
        return redirect("planner:planner_detail", planner_id=active_planner.id)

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
            "planner": active_planner,
            "query": request.GET.get("q", ""),
            "courses": filtered[:60],
        },
    )


@login_required
def remove_course(request, course_id):
    if request.method == "POST":
        course = get_object_or_404(Course, id=course_id, user=request.user)
        planner_id = course.semester.academic_year.planner.id if course.semester else None
        course.delete()
        if planner_id:
            return redirect("planner:planner_detail", planner_id=planner_id)
    return redirect("planner:planner_board")