import json
import logging
from pathlib import Path

from django.conf import settings
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.core.cache import cache
from django.db.models import Q
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_POST

from .ai_model import recommend_courses
from .forms import PlannerForm, StudentProfileForm
from .models import AcademicYear, Course, Planner, Semester, StudentProfile

logger = logging.getLogger(__name__)

RECOMMEND_RATE_LIMIT = 5       # max requests
RECOMMEND_RATE_WINDOW = 60     # per N seconds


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


def _is_rate_limited(user_id: int, scope: str = "recs") -> bool:
    """Simple per-user fixed-window rate limiter using Django's cache."""
    key = f"rl:{scope}:{user_id}"
    count = cache.get(key)
    if count is None:
        cache.set(key, 1, timeout=RECOMMEND_RATE_WINDOW)
        return False
    if count >= RECOMMEND_RATE_LIMIT:
        return True
    cache.incr(key)
    return False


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
        {"profile": profile, "planners": planners},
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
        {"profile": profile, "planners": planners},
    )


@login_required
def find_plans(request):
    query = request.GET.get("q", "").strip()[:100]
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
        {"public_planners": public_planners, "query": query},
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
        {"planner": planner, "academic_years": academic_years},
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
        {"profile": profile, "planner": planner, "academic_years": academic_years},
    )


@login_required
@require_POST
def planner_recommendations(request, planner_id):
    if _is_rate_limited(request.user.id, scope="recs"):
        return JsonResponse(
            {"error": "Too many recommendation requests. Please wait a minute and try again."},
            status=429,
        )

    profile = get_object_or_404(StudentProfile, user=request.user)
    planner = get_object_or_404(Planner, id=planner_id, profile=profile)

    try:
        recs = recommend_courses(profile, planner, top_k=4)
    except Exception:
        logger.exception("Recommendation pipeline failed for planner_id=%s", planner_id)
        return JsonResponse(
            {"error": "Unable to generate recommendations right now. Please try again later."},
            status=500,
        )

    return JsonResponse({
        "recommendations": recs,
        "disclaimer": (
            "Recommendations are advisory only. Always verify prerequisites and degree "
            "requirements with the official course catalog and your academic advisor."
        ),
    })


@login_required
@require_POST
def create_planner(request):
    profile = get_object_or_404(StudentProfile, user=request.user)
    form = PlannerForm(request.POST)
    custom_name = form.cleaned_data["name"] if form.is_valid() else ""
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
    form = PlannerForm(request.POST, instance=planner)
    if form.is_valid():
        updated = form.save(commit=False)
        if not updated.name:
            updated.name = planner.name
        updated.is_public = request.POST.get("is_public") == "on"
        updated.save()
    return redirect("planner:my_plans")


@login_required
@require_POST
def rename_planner(request, planner_id):
    planner = get_object_or_404(Planner, id=planner_id, profile__user=request.user)
    form = PlannerForm(request.POST, instance=planner)
    if form.is_valid():
        form.save()
    return redirect("planner:planner_detail", planner_id=planner.id)


@login_required
@require_POST
def toggle_plan_visibility(request, planner_id):
    planner = get_object_or_404(Planner, id=planner_id, profile__user=request.user)
    planner.is_public = not planner.is_public
    planner.save(update_fields=["is_public"])

    next_url = request.POST.get("next", "")
    if next_url and url_has_allowed_host_and_scheme(
        url=next_url,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return redirect(next_url)
    return redirect("planner:my_plans")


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
    catalog = _load_catalog()

    if request.method == "POST":
        course_major = request.POST.get("course_major", "").strip().upper()
        course_code = request.POST.get("course_code", "").strip()

        # Verify submitted course exists in the master catalog JSON
        matched = next(
            (
                c
                for c in catalog
                if str(c.get("course", "")).upper() == course_major
                and str(c.get("code", "")).strip() == course_code
            ),
            None,
        )
        if matched is not None:
            Course.objects.get_or_create(
                user=request.user,
                semester=semester,
                course_major=str(matched.get("course", "")).upper(),
                course_code=str(matched.get("code", "")).strip(),
                defaults={
                    "course_name": str(matched.get("name", ""))[:150],
                    "description": str(matched.get("description", "")),
                },
            )
            active_planner.save(update_fields=["updated_at"])

        return redirect("planner:planner_detail", planner_id=active_planner.id)

    raw_query = request.GET.get("q", "").strip()[:100]
    query = raw_query.lower()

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
            "query": raw_query,
            "courses": filtered[:60],
        },
    )


@login_required
@require_POST
def remove_course(request, course_id):
    course = get_object_or_404(Course, id=course_id, user=request.user)
    planner_id = course.semester.academic_year.planner.id if course.semester else None
    course.delete()
    if planner_id:
        return redirect("planner:planner_detail", planner_id=planner_id)
    return redirect("planner:planner_board")