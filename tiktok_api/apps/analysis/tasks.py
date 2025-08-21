from celery import shared_task
from tiktok_api.apps.videos.models import Video
from tiktok_api.apps.analysis.models import AnalysisResult
from datetime import datetime
from django.utils import timezone
import os

from tiktok_api.apps.analysis.feature_extractor.tiktok_feature_extractor import TikTokFeatureExtractor

@shared_task
def analyze_video_task(video_id):
    video = Video.objects.get(id=video_id)
    video.status = 'processing'
    video.save()
    try:
        output_dir = os.path.join("media", "analysis_results", str(video.id))
        os.makedirs(output_dir, exist_ok=True)
        extractor = TikTokFeatureExtractor()
        result = extractor.extract_video_features(video.file.path)
        AnalysisResult.objects.create(
            video=video,
            analysis_timestamp=timezone.now(),
            analysis_type='batch_gpt4o',
            audio_transcript=result.get('speech_text', ''),
            analysis_result=result
        )
        video.status = 'done'
    except Exception:
        video.status = 'failed'
    video.save()