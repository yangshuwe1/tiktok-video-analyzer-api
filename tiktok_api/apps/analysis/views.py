from django.shortcuts import render
from tiktok_api.apps.analysis.tasks import analyze_video_task

from rest_framework import viewsets
from .models import AnalysisResult
from .serializers import AnalysisResultSerializer
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework import status

class AnalysisResultViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = AnalysisResult.objects.all().order_by('-created_at')
    serializer_class = AnalysisResultSerializer

    @action(detail=True, methods=['get'])
    def download(self, request, pk=None):
        result = self.get_object()
        response = Response(result.analysis_result)
        response['Content-Disposition'] = f'attachment; filename=analysis_{result.id}.json'
        return response
