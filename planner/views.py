from django.shortcuts import render

def home(request):
    return render(request, 'base.html')

from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from .forms import StudentProfileForm
from .models import StudentProfile

def profile_setup(request):
    # Use the logged-in user, or fall back to your first superuser while auth is disabled
    active_user = request.user if request.user.is_authenticated else User.objects.first()

    if not active_user:
        return render(request, 'planner/profile_form.html', {
            'error': 'No user found in the database. Create a superuser first.'
        })

    profile, _ = StudentProfile.objects.get_or_create(user=active_user)

    if request.method == 'POST':
        form = StudentProfileForm(request.POST, instance=profile)
        if form.is_valid():
            form.save()
            return redirect('courses:profile_setup')
    else:
        form = StudentProfileForm(instance=profile)

    return render(request, 'planner/profile_form.html', {
        'form': form,
        'profile': profile,
    })

import json
from .ai_prototype import (
    get_model_and_tokenizer,
    build_prompt,
    generate_text,
    extract_json,
    _model_lock,
    generate_flashcards,
    process_syllabus_extraction
)
import logging
from django.views.decorators.http import require_POST
from django.http import JsonResponse
from django.shortcuts import redirect
from django.shortcuts import render
from django.template import loader
from django.urls import reverse_lazy
from django.views import View
from django.db.models import Q
from django.views.generic import (
    ListView,
    DetailView,
    CreateView,
    UpdateView,
    DeleteView
)

from .forms import CourseForm, SyllabusExtractionForm
from .models import Course, Syllabus, AcademicEvent, StudyTool
from io import BytesIO
from django.http import HttpResponse
from django.db.models import Count
from django.db.models.functions import TruncDate, TruncMonth
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from django.utils import timezone
import requests
from django.contrib.auth.decorators import login_required
from django.contrib.auth.mixins import LoginRequiredMixin

from django.contrib.auth import login, get_user_model
from .forms_auth import StudentSignUpForm
from django.contrib.auth import get_user_model
from django.db.models.functions import TruncMonth

User = get_user_model()


class CourseListView(LoginRequiredMixin, ListView):
    model = Course
    template_name = "courses/course_search.html"
    context_object_name = "course_rows_for_looping"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        q = self.request.GET.get("q")
        term = self.request.GET.get("term")

        search_qs = Course.objects.filter(user=self.request.user)

        if q:
            search_qs = search_qs.filter(
                Q(course_code__icontains=q) |
                Q(course_name__icontains=q)
            )

        if term:
            search_qs = search_qs.filter(term__exact=term)

        user_courses = Course.objects.filter(user=self.request.user)
        user_events = AcademicEvent.objects.filter(
            course__user=self.request.user
        )

        ctx["q"] = q
        ctx["term"] = term
        ctx["term_choices"] = Course.TERM_CHOICES
        ctx["search_results"] = search_qs

        ctx["total_courses"] = user_courses.count()
        ctx["total_events"] = user_events.count()

        ctx["courses_per_term"] = (
            user_courses
            .values("term")
            .annotate(n_courses=Count("id"))
            .order_by("term")
        )

        ctx["events_per_course"] = (
            user_courses
            .values("course_code")
            .annotate(
                n_events=Count("academicevent"),
                n_completed=Count(
                    "academicevent",
                    filter=Q(academicevent__status="completed"),
                ),
            )
            .order_by("course_code")
        )

        ctx["form"] = CourseForm()
        return ctx

    def post(self, request, *args, **kwargs):
        form = CourseForm(request.POST)
        if form.is_valid():
            course = form.save(commit=False)
            course.user = request.user
            course.save()
            return redirect("courses:course_search")
        self.object_list = self.get_queryset()
        ctx = self.get_context_data()
        ctx["form"] = form
        return self.render_to_response(ctx)


@login_required
def redirect_root_view(request):
    return redirect("courses:dashboard")


class StudyToolListView(LoginRequiredMixin, ListView):
    """
    Displays study tools generated for courses.
    """
    model = StudyTool
    template_name = "courses/study_tool_list.html"
    context_object_name = "study_tools"

    def get_queryset(self):
        return StudyTool.objects.filter(
            course__user=self.request.user
        )



@login_required
def course_list_view(request):
    """
    Displays all courses.

    This view demonstrates Django's render() shortcut:
    1. Query the Course model
    2. Put the queryset in a context dictionary
    3. Call render()
    """

    courses = Course.objects.filter(user=request.user)

    context = {
        "courses": courses,
    }

    return render(
        request,
        "courses/course_list.html",
        context,
    )


@login_required
def add_course(request):
    if request.method == "POST":
        form = CourseForm(request.POST)
        if form.is_valid():
            course = form.save(commit=False)
            course.user = request.user
            course.save()
            return redirect("courses:course_list")
    else:
        form = CourseForm()
    return render(request, "courses/course_form.html", {"form": form})


class CourseOverviewView(LoginRequiredMixin, View):
    def get(self, request):
        courses = Course.objects.filter(
            user=request.user
        ).order_by("course_code")

        context = {
            "courses": courses,
        }

        return render(
            request,
            "courses/course_list.html",
            context,
        )


@login_required
def event_search_view(request):
    if request.method == "POST":
        course_code = request.POST.get("course_code", "").strip()
        status = request.POST.get("status", "").strip()

        results_for_looping = AcademicEvent.objects.filter(course__user=request.user)

        if course_code:
            results_for_looping = results_for_looping.filter(
                course__course_code__icontains=course_code
            )
        if status:
            results_for_looping = results_for_looping.filter(status__exact=status)
    else:
        results_for_looping = None
        course_code = ""
        status = ""

    return render(
        request,
        "courses/event_search.html",
        {
            "results_for_looping": results_for_looping,
            "course_code": course_code,
            "status": status,
            "status_choices": AcademicEvent.STATUS_CHOICES,
        },
    )


@login_required
def course_summary_view(request):
    courses = Course.objects.filter(user=request.user)

    courses_by_term = (
        courses.values("term")
        .annotate(course_count=Count("id"))
        .order_by("term")
    )
    template = loader.get_template("courses/course_summary.html")
    context = {
        "courses": courses,
        "course_count": courses.count(),
        "courses_by_term": courses_by_term,
    }
    output = template.render(context, request)
    return HttpResponse(output)


class CourseDetailView(LoginRequiredMixin, DetailView):
    """
    Displays one specific Course.

    DetailView automatically retrieves the Course specified
    by the primary key in the URL.
    """

    model = Course
    template_name = "courses/course_detail.html"
    context_object_name = "course"

    def get_queryset(self):
        return Course.objects.filter(
            user=self.request.user
        )


class DashboardView(LoginRequiredMixin, View):
    """
    Displays the main ClassCompass dashboard.
    """

    def get(self, request):
        courses = Course.objects.filter(user=request.user)
        events = AcademicEvent.objects.filter(
            course__user=request.user
        )

        context = {
            "courses": courses,
            "events": events,
        }

        return render(
            request,
            "dashboard/dashboard.html",
            context,
        )


class CalendarView(LoginRequiredMixin, View):
    """
    Displays academic events in the calendar.
    """

    def get(self, request):
        events = AcademicEvent.objects.filter(
            course__user=request.user
        )

        context = {
            "events": events,
        }

        return render(
            request,
            "calendar/calendar.html",
            context,
        )


class CourseCreateView(LoginRequiredMixin, CreateView):
    """
    Creates a new Course.
    """

    model = Course
    form_class = CourseForm
    template_name = "courses/course_form.html"
    success_url = reverse_lazy("courses:course_list")

    def form_valid(self, form):
        form.instance.user = self.request.user
        return super().form_valid(form)


class CourseUpdateView(LoginRequiredMixin, UpdateView):
    """
    Updates an existing Course.
    """

    model = Course
    form_class = CourseForm
    template_name = "courses/course_form.html"
    success_url = reverse_lazy("courses:course_list")

    def get_queryset(self):
        return Course.objects.filter(
            user=self.request.user
        )


class CourseDeleteView(LoginRequiredMixin, DeleteView):
    """
    Deletes an existing Course.
    """

    model = Course

    template_name = "courses/course_confirm_delete.html"

    success_url = reverse_lazy(
        "courses:course_list"
    )

    def get_queryset(self):
        return Course.objects.filter(
            user=self.request.user
        )
#
#
# class SyllabusListView(LoginRequiredMixin, ListView):
#     """
#     Displays uploaded syllabi.
#     """
#
#     model = Syllabus
#     template_name = "courses/syllabus_list.html"
#     context_object_name = "syllabi"
#
#     def get_queryset(self):
#         return Syllabus.objects.filter(
#             course__user=self.request.user
#         )
#
#
#
#
# class EventDetailView(LoginRequiredMixin, DetailView):
#     """
#     Displays one AcademicEvent.
#     """
#
#     model = AcademicEvent
#     template_name = "events/event_detail.html"
#     context_object_name = "event"
#
#     def get_queryset(self):
#         return AcademicEvent.objects.filter(
#             course__user=self.request.user
#         )
#
#
# class EventCreateView(LoginRequiredMixin, CreateView):
#     """
#     Creates a new AcademicEvent.
#     """
#
#     model = AcademicEvent
#
#     fields = [
#         "course",
#         "title",
#         "event_type",
#         "description",
#         "scheduled_at",
#         "end_at",
#         "all_day",
#         "estimated_hours",
#         "estimate_source",
#         "source",
#         "status",
#     ]
#
#     template_name = "events/event_form.html"
#
#     success_url = reverse_lazy(
#         "courses:calendar"
#     )
#
#     def get_form(self, form_class=None):
#         form = super().get_form(form_class)
#         form.fields["course"].queryset = Course.objects.filter(
#             user=self.request.user
#         )
#         return form
#
#     def form_valid(self, form):
#         if form.cleaned_data["course"].user_id != self.request.user.id:
#             form.add_error("course", "Invalid course selected.")
#             return self.form_invalid(form)
#
#         return super().form_valid(form)
#
#
# class EventUpdateView(LoginRequiredMixin, UpdateView):
#     """
#     Updates an existing AcademicEvent.
#     """
#
#     model = AcademicEvent
#
#     fields = [
#         "course",
#         "title",
#         "event_type",
#         "description",
#         "scheduled_at",
#         "end_at",
#         "all_day",
#         "estimated_hours",
#         "estimate_source",
#         "source",
#         "status",
#     ]
#
#     template_name = "events/event_form.html"
#
#     success_url = reverse_lazy(
#         "courses:calendar"
#     )
#
#     def get_queryset(self):
#         return AcademicEvent.objects.filter(
#             course__user=self.request.user
#         )
#
#     def get_form(self, form_class=None):
#         form = super().get_form(form_class)
#         form.fields["course"].queryset = Course.objects.filter(
#             user=self.request.user
#         )
#         return form
#
#
# class EventDeleteView(LoginRequiredMixin, DeleteView):
#     """
#     Deletes an AcademicEvent.
#     """
#
#     model = AcademicEvent
#
#     template_name = "events/event_confirm_delete.html"
#
#     success_url = reverse_lazy(
#         "courses:calendar"
#     )
#
#     def get_queryset(self):
#         return AcademicEvent.objects.filter(
#             course__user=self.request.user
#         )
#

# @login_required
# def academic_event_chart(request):
#     events = AcademicEvent.objects.filter(course__user=request.user)
#     event_data = (
#         events
#         .annotate(event_date=TruncDate('scheduled_at'))
#         .values('event_date')
#         .annotate(count=Count('id'))
#         .order_by('event_date')
#     )
#     dates = [str(item['event_date']) for item in event_data]
#     counts = [item['count'] for item in event_data]
#     fig, ax = plt.subplots(figsize=(8, 5))
#     ax.bar(dates, counts, color='#93c5fd', edgecolor='#1d4ed8', linewidth=1.5, label='Scheduled Events')
#     ax.set_title('Academic Events by Date', fontsize=14, fontweight='bold')
#     ax.set_xlabel('Date', fontsize=12)
#     ax.locator_params(axis='y', integer=True)
#     ax.set_ylabel('Number\nof\nEvents', fontsize=12, rotation=0, labelpad=25)
#     ax.legend()
#     plt.tight_layout()
#     buffer = BytesIO()
#     plt.savefig(buffer, format='png')
#     buffer.seek(0)
#     plt.close(fig)
#     return HttpResponse(buffer.getvalue(), content_type='image/png')


@login_required
def api_courses(request):
    q = (request.GET.get("q") or "").strip()
    qs = Course.objects.filter(user=request.user)

    if q:
        qs = qs.filter(
            Q(course_code__icontains=q) |
            Q(course_name__icontains=q)
        )

    qs = qs.values(
        "id",
        "course_code",
        "course_name",
        "term",
        "year"
    )

    data = list(qs.order_by("course_code"))

    return JsonResponse({
        "count": len(data),
        "results": data
    })


# @login_required
# def api_events(request):
#     events = AcademicEvent.objects.filter(
#         course__user=request.user
#     ).select_related("course").order_by(
#         "scheduled_at",
#         "title"
#     )
#
#     results = []
#
#     for event in events:
#         results.append({
#             "id": event.id,
#             "course": event.course.course_code,
#             "title": event.title,
#             "event_type": event.event_type,
#             "scheduled_at": (
#                 event.scheduled_at.isoformat()
#                 if event.scheduled_at
#                 else None
#             ),
#             "estimated_hours": (
#                 float(event.estimated_hours)
#                 if event.estimated_hours is not None
#                 else None
#             ),
#             "status": event.status,
#         })
#
#     return JsonResponse({
#         "count": len(results),
#         "results": results,
#     })


# @login_required
# def reports_view(request):
#     courses = Course.objects.filter(user=request.user)
#     events = AcademicEvent.objects.filter(course__user=request.user)
#
#     courses_by_term = (
#         courses
#         .values("term")
#         .annotate(course_count=Count("id"))
#         .order_by("term")
#     )
#
#     events_by_course = (
#         courses
#         .values("course_code")
#         .annotate(
#             total_events=Count("academicevent"),
#             completed_events=Count(
#                 "academicevent",
#                 filter=Q(academicevent__status="completed")
#             ),
#         )
#         .order_by("course_code")
#     )
#
#     context = {
#         "courses_by_term": courses_by_term,
#         "events_by_course": events_by_course,
#         "total_courses": courses.count(),
#         "total_events": events.count(),
#     }
#
#     return render(request, "courses/reports.html", context)
#
#
# @login_required
# def export_courses_csv(request):
#     courses = Course.objects.filter(user=request.user).order_by(
#         "year",
#         "term",
#         "course_code"
#     )
#
#     timestamp = timezone.now().strftime("%Y-%m-%d_%H-%M")
#
#     response = HttpResponse(
#         content_type="text/csv"
#     )
#
#     response["Content-Disposition"] = (
#         f'attachment; filename="courses_{timestamp}.csv"'
#     )
#
#     writer = csv.writer(response)
#
#     writer.writerow([
#         "Course Code",
#         "Course Name",
#         "Term",
#         "Year",
#     ])
#
#     for course in courses:
#         writer.writerow([
#             course.course_code,
#             course.course_name,
#             course.term,
#             course.year,
#         ])
#
#     return response
#
#
# @login_required
# def export_courses_json(request):
#     courses = Course.objects.filter(user=request.user).order_by(
#         "year",
#         "term",
#         "course_code"
#     )
#
#     course_data = []
#
#     for course in courses:
#         course_data.append({
#             "course_code": course.course_code,
#             "course_name": course.course_name,
#             "term": course.term,
#             "year": course.year,
#         })
#
#     data = {
#         "generated_at": timezone.now().isoformat(),
#         "record_count": len(course_data),
#         "courses": course_data,
#     }
#
#     timestamp = timezone.now().strftime("%Y-%m-%d_%H-%M")
#
#     response = JsonResponse(
#         data,
#         json_dumps_params={"indent": 2}
#     )
#
#     response["Content-Disposition"] = (
#         f'attachment; filename="courses_{timestamp}.json"'
#     )
#
#     return response

#
# @login_required
# def vega_bar_chart_view(request):
#     return render(request, "courses/vega_bar_chart.html", )
#
#
# @login_required
# def vega_scatter_chart_view(request):
#     return render(request, "courses/vega_scatter_chart.html", )
#
#
# @login_required
# def external_resources(request):
#     q = request.GET.get("q", "").strip()
#
#     if not q:
#         return JsonResponse(
#             {"error": "Missing q parameter"},
#             status=400
#         )
#
#     courses = list(
#         Course.objects.filter(
#             user=request.user
#         ).filter(
#             Q(course_code__icontains=q) |
#             Q(course_name__icontains=q)
#         ).values(
#             "course_code",
#             "course_name"
#         )
#     )
#
#     try:
#         response = requests.get(
#             "https://openlibrary.org/search.json",
#             params={
#                 "q": q,
#                 "limit": 5,
#             },
#             timeout=5
#         )
#         response.raise_for_status()
#
#     except requests.RequestException:
#         return JsonResponse(
#             {"error": "Could not retrieve book data"},
#             status=502
#         )
#
#     books = []
#     for book in response.json().get("docs", []):
#         books.append({
#             "title": book.get("title"),
#             "authors": book.get("author_name", []),
#             "first_publish_year": book.get("first_publish_year"),
#         })
#
#     return JsonResponse({
#         "query": q,
#         "courses": courses,
#         "books": books,
#     })


def signup_view(request):
    if request.user.is_authenticated:
        return redirect("home")

    if request.method == "POST":
        form = StudentSignUpForm(request.POST)

        if form.is_valid():
            new_user = form.save()

            login(
                request,
                new_user,
                backend="django.contrib.auth.backends.ModelBackend"
            )

            return redirect("courses:dashboard")

    else:
        form = StudentSignUpForm()

    return render(
        request,
        "registration/signup.html",
        {"form": form},
    )


def public_api(request):
    User = get_user_model()

    monthly_signups = (
        User.objects
        .annotate(month=TruncMonth("date_joined"))
        .values("month")
        .annotate(new_users=Count("id"))
        .order_by("month")
    )

    data = []
    cumulative_total = 0

    for entry in monthly_signups:
        if entry["month"] is None:
            continue

        new_users = entry["new_users"]
        cumulative_total += new_users

        data.append({
            "month": entry["month"].strftime("%Y-%m"),
            "new_users": new_users,
            "total_users": cumulative_total,
        })

    return JsonResponse({
        "values": data
    })

@login_required
def syllabus_extractor_page(request):
    return render(
        request,
        "courses/syllabus_extractor.html",
    )

logger = logging.getLogger(__name__)

@login_required
@require_POST
def extract_syllabus_view(request):
    """
    POST endpoint that invokes a local Hugging Face
    model to extract assignment information.
    """
    form = SyllabusExtractionForm(body)
    if not form.is_valid():
        # Grab the first validation error encountered
        error_message = list(form.errors.values())[0][0]
        return JsonResponse({"error": error_message}, status=400)
    if len(request.body) > 12000:
        return JsonResponse(
            {"error": "Request body is too large."},
            status=413,
        )

    try:
        body = json.loads(request.body)
    except (ValueError, UnicodeDecodeError):
        return JsonResponse(
            {"error": "Invalid JSON."},
            status=400,
        )

    if not isinstance(body, dict):
        return JsonResponse(
            {"error": "Expected a JSON object."},
            status=400,
        )

    syllabus_text = body.get("syllabus", "")
    method = body.get("method", "zero_shot")

    if not isinstance(syllabus_text, str):
        return JsonResponse(
            {"error": "Syllabus must be a string."},
            status=400,
        )

    syllabus_text = syllabus_text.strip()

    if not syllabus_text:
        return JsonResponse(
            {"error": "Syllabus cannot be empty."},
            status=400,
        )

    if len(syllabus_text) > 5000:
        return JsonResponse(
            {"error": "Maximum 5000 characters allowed."},
            status=400,
        )

    if method not in ("zero_shot", "few_shot"):
        return JsonResponse(
            {"error": "Invalid prompting method."},
            status=400,
        )

    try:
        result = process_syllabus_extraction()
        return JsonResponse({
            "status": "success",
            "model": "Qwen/Qwen3-4B-Instruct-2507",
            "parsed_data": parsed_data,
            "latency_seconds": round(latency, 3),
            "generated_tokens": token_count,
        })
    except ValueError as ve:
        return JsonResponse({"status": "error", "error": str(ve)}, status=422)

    except Exception:
        logger.exception("Local Hugging Face inference failed")
        return JsonResponse(
            {
                "status": "error",
                "error": "Local model inference failed. Check server logs.",
            },
            status=500,
        )


