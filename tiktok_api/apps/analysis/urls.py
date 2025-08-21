from rest_framework.routers import DefaultRouter
from .views import AnalysisResultViewSet

router = DefaultRouter()
router.register(r'analysis', AnalysisResultViewSet, basename='analysis')

urlpatterns = router.urls