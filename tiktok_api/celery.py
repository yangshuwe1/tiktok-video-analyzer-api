import sys
import os
import multiprocessing as mp
mp.set_start_method('spawn', force=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from celery import Celery

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'tiktok_api.settings.development')

app = Celery('tiktok_api')
app.config_from_object('django.conf:settings', namespace='CELERY')
app.autodiscover_tasks()