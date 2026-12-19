from .base import *

DEBUG = False
ALLOWED_HOSTS = ['localhost', '127.0.0.1',
                 'wheelinthesky.pythonanywhere.com']

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'data' / 'db.sqlite3',
    }
}

MIDDLEWARE.insert(1, "whitenoise.middleware.WhiteNoiseMiddleware")