from django.contrib.auth import views as auth_views
from django.urls import path
from django.views.generic import TemplateView
from . import views

app_name = "planner"

urlpatterns = [
    path("", TemplateView.as_view(template_name="planner/home.html"), name="home"),

    # Authentication
    path("signup/", views.signup, name="signup"),
    path(
        "login/",
        auth_views.LoginView.as_view(
            template_name="planner/login.html",
            redirect_authenticated_user=True,
        ),
        name="login",
    ),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),

    # Profile & 4-year planner
    path("profile/", views.profile_setup, name="profile_setup"),
    path("planner/", views.planner_board, name="planner_board"),
    path(
        "planner/semester/<int:semester_id>/add/",
        views.course_search,
        name="course_search",
    ),
    path(
        "planner/course/<int:course_id>/remove/",
        views.remove_course,
        name="remove_course",
    ),
]