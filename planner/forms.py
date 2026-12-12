from datetime import date
from django import forms
from .models import StudentProfile, Planner
CURRENT_YEAR = date.today().year
YEAR_CHOICES = [(year, str(year)) for year in range(CURRENT_YEAR - 4, CURRENT_YEAR + 6)]


class StudentProfileForm(forms.ModelForm):
    required_css_class = 'required'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['major'].required = True
        self.fields['starting_year'].required = True

        self.fields['track'].required = False
        self.fields['minors_certificates'].required = False
        self.fields['preferences'].required = False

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
                'placeholder': 'e.g., Statistics Minor, Computational Science Certificate (optional)',
                'class': 'form-control',
            }),
            'starting_year': forms.Select(
                choices=[('', '---------')] + YEAR_CHOICES,
                attrs={'class': 'form-select'},
            ),
            'preferences': forms.Textarea(attrs={
                'rows': 4,
                'placeholder': 'e.g., Interested in machine learning... (optional)',
                'class': 'form-control',
            }),
        }

class PlannerForm(forms.ModelForm):
    class Meta:
        model = Planner
        fields = ['name']
        labels = {'name': 'Plan Name'}
        widgets = {
            'name': forms.TextInput(attrs={
                'placeholder': 'e.g., Physics Pre-Med Track (2026–2030)',
                'class': 'form-control',
            }),
        }