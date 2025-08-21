from django.db import models
class Video(models.Model):
    title = models.CharField(max_length=255) 
    file = models.FileField(upload_to='videos/')
    duration = models.FloatField(default=0) 
    width = models.IntegerField(default=0) 
    height = models.IntegerField(default=0)
    frame_rate = models.FloatField(default=0)
    file_size = models.BigIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(max_length=20, default='pending')
    
    def __str__(self):
        return self.title
