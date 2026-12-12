from django.contrib.auth import views as auth_views
from django.urls import path
from . import views

app_name = "planner"

urlpatterns = [
    path("", views.home, name="home"),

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
    path("my-plans/", views.my_plans, name="my_plans"),
    path("find-plans/", views.find_plans, name="find_plans"),
    path("find-plans/<int:planner_id>/", views.public_plan_detail, name="public_plan_detail"),
    path("planner/", views.planner_board, name="planner_board"),
    path("planner/<int:planner_id>/", views.planner_board, name="planner_detail"),
    path("planner/<int:planner_id>/recommendations/", views.planner_recommendations, name="planner_recommendations"),
    path("planner/new/", views.create_planner, name="create_planner"),
    path("planner/<int:planner_id>/save/", views.save_planner, name="save_planner"),
    path("planner/<int:planner_id>/rename/", views.rename_planner, name="rename_planner"),
    path("planner/<int:planner_id>/toggle-visibility/", views.toggle_plan_visibility, name="toggle_plan_visibility"),
    path("planner/<int:planner_id>/delete/", views.delete_planner, name="delete_planner"),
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