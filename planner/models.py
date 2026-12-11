from django.db import models

class Course(models.Model):

    TERM_CHOICES = [
        ("spring", "Spring"),
        ("summer", "Summer"),
        ("fall", "Fall"),
        ("winter", "Winter"),
    ]

    user = models.ForeignKey(#settings.AUTH_USER_MODEL,
                             on_delete=models.CASCADE)
    course_major = models.CharField(max_length=20)
    course_code = models.CharField(max_length=20)
    course_name = models.CharField(max_length=150)
    term = models.CharField(max_length=10, choices=TERM_CHOICES)
    year = models.PositiveSmallIntegerField()
    description = models.TextField(blank=True)

    class Meta:
        ordering = ["course_code"]

        constraints = [
            models.UniqueConstraint(fields=["user", "course_code", "term", "year"], name="unique_course_per_user_term")
        ]

    def __str__(self):
        return f"{self.course_major} {self.course_code}"


    # def get_absolute_url(self):
    #     return reverse("courses:course_detail", kwargs={"pk": self.pk})

from django.contrib.auth.models import User

class StudentProfile(models.Model):

    user = models.OneToOneField(
        User,
        on_delete=models.CASCADE,
        related_name='student_profile'
    )
    major = models.CharField(max_length=100)
    track = models.CharField(max_length=100, blank=True)
    minors_certificates = models.CharField(max_length=255, blank=True)
    starting_year = models.PositiveSmallIntegerField()
    preferences = models.TextField(blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"{self.user.username} - {self.major} ({self.starting_year})"


from django import forms
from .models import StudentProfile

class StudentProfileForm(forms.ModelForm):
    class Meta:
        model = StudentProfile
        fields = ['major', 'track', 'minors_certificates', 'starting_year', 'preferences']
        labels = {
            'major': 'Major',
            'track': 'Track / Concentration',
            'minors_certificates': 'Minors / Additional Certificates',
            'starting_year': 'Starting Year',
            'preferences': 'Course Preferences',
        }
        widgets = {
            'major': forms.TextInput(attrs={
                'placeholder': 'e.g., Physics, Chemistry',
                'class': 'form-control',
            }),
            'track': forms.TextInput(attrs={
                'placeholder': 'e.g., Data Science, Theoretical, Pre-Med (optional)',
                'class': 'form-control',
            }),
            'minors_certificates': forms.TextInput(attrs={
                'placeholder': 'e.g., Statistics Minor, Computational Science Certificate',
                'class': 'form-control',
            }),
            'starting_year': forms.Select(attrs={
                'class': 'form-select',
            }),
            'preferences': forms.Textarea(attrs={
                'rows': 4,
                'placeholder': 'e.g., Interested in machine learning...',
                'class': 'form-control',
            }),
        }

class Planner(models.Model):
    """Top-level 4-year degree planner tied to a student's profile."""
    profile = models.OneToOneField(
        StudentProfile,
        on_delete=models.CASCADE,
        related_name='planner'
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Planner for {self.profile.user.username} ({self.profile.starting_year}–{self.profile.starting_year + 4})"

    def build_academic_years(self):
        """Creates 4 academic year sections starting from profile.starting_year,
        each with a Fall semester and a Spring semester."""
        start = self.profile.starting_year
        valid_start_years = []

        for offset in range(4):
            fall_year = start + offset
            spring_year = fall_year + 1
            valid_start_years.append(fall_year)

            academic_year, _ = AcademicYear.objects.get_or_create(
                planner=self,
                year_number=offset + 1,
                defaults={
                    "start_year": fall_year,
                    "end_year": spring_year,
                }
            )
            if academic_year.start_year != fall_year or academic_year.end_year != spring_year:
                academic_year.start_year = fall_year
                academic_year.end_year = spring_year
                academic_year.save()

            # Create Fall semester (e.g., Fall 2026) and Spring semester (e.g., Spring 2027)
            Semester.objects.get_or_create(
                academic_year=academic_year,
                term="fall",
                defaults={"year": fall_year}
            )
            Semester.objects.get_or_create(
                academic_year=academic_year,
                term="spring",
                defaults={"year": spring_year}
            )


