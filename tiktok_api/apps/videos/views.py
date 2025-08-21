from django.shortcuts import render

from rest_framework import viewsets
from .models import Video
from .serializers import VideoSerializer
from tiktok_api.apps.analysis.tasks import analyze_video_task

class VideoViewSet(viewsets.ModelViewSet):
    queryset = Video.objects.all().order_by('-uploaded_at')
    serializer_class = VideoSerializer

    def perform_create(self, serializer):
        video = serializer.save()
        analyze_video_task.delay(video.id) 
