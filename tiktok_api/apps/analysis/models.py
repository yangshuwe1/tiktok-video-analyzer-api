from django.db import models
from tiktok_api.apps.videos.models import Video

class AnalysisResult(models.Model):
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name='analysis_results')
    analysis_timestamp = models.DateTimeField() 
    analysis_type = models.CharField(max_length=100) 
    audio_transcript = models.TextField(blank=True)  
    analysis_result = models.JSONField()
    summary = models.JSONField(null=True, blank=True) 
    created_at = models.DateTimeField(auto_now_add=True) 

    def __str__(self):
        return f"{self.video.title} - {self.analysis_type}"
# Create your models here.
