from django.db import models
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


class Planner(models.Model):
    """A saved 4-year degree planner tied to a student's profile."""
    profile = models.ForeignKey(
        StudentProfile,
        on_delete=models.CASCADE,
        related_name='planners'
    )
    name = models.CharField(max_length=150, blank=True)
    is_public = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at']

    def save(self, *args, **kwargs):
        if not self.name:
            end_year = self.profile.starting_year + 4
            self.name = f"{self.profile.major} 4-Year Plan ({self.profile.starting_year}–{end_year})"
        super().save(*args, **kwargs)

    def __str__(self):
        return self.name

    def build_academic_years(self):
        """Creates 4 academic year sections starting from profile.starting_year,
        each with a Fall semester and a Spring semester."""
        start = self.profile.starting_year

        for offset in range(4):
            fall_year = start + offset
            spring_year = fall_year + 1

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


class AcademicYear(models.Model):
    """One of the 4 academic year sections (e.g., Year 1: 2026–2027)."""
    planner = models.ForeignKey(
        Planner,
        on_delete=models.CASCADE,
        related_name='academic_years'
    )
    year_number = models.PositiveSmallIntegerField()  # 1, 2, 3, 4
    start_year = models.PositiveSmallIntegerField()   # e.g., 2026
    end_year = models.PositiveSmallIntegerField()     # e.g., 2027

    class Meta:
        ordering = ['year_number']
        constraints = [
            models.UniqueConstraint(
                fields=['planner', 'year_number'],
                name='unique_academic_year_per_planner'
            )
        ]

    def __str__(self):
        return f"Year {self.year_number} ({self.start_year}-{self.end_year})"


class Semester(models.Model):
    """Fall or Spring semester inside an AcademicYear section."""
    TERM_CHOICES = [
        ("fall", "Fall"),
        ("spring", "Spring"),
    ]

    academic_year = models.ForeignKey(
        AcademicYear,
        on_delete=models.CASCADE,
        related_name='semesters'
    )
    term = models.CharField(max_length=10, choices=TERM_CHOICES)
    year = models.PositiveSmallIntegerField()

    class Meta:
        ordering = ['year', 'term']
        constraints = [
            models.UniqueConstraint(
                fields=['academic_year', 'term'],
                name='unique_term_per_academic_year'
            )
        ]

    def __str__(self):
        return f"{self.get_term_display()} {self.year}"


class Course(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="courses")
    semester = models.ForeignKey(
        Semester,
        on_delete=models.CASCADE,
        related_name="courses",
        null=True,
        blank=True,
    )
    course_major = models.CharField(max_length=20)
    course_code = models.CharField(max_length=20)
    course_name = models.CharField(max_length=150)
    credit_hours = models.PositiveSmallIntegerField(default=3)
    description = models.TextField(blank=True)

    class Meta:
        ordering = ["course_major", "course_code"]
        constraints = [
            models.UniqueConstraint(
                fields=["user", "semester", "course_major", "course_code"],
                name="unique_course_per_user_semester",
            )
        ]

    def __str__(self):
        return f"{self.course_major} {self.course_code}"