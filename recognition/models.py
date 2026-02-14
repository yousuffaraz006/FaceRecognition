from django.db import models
from django.utils import timezone


class Person(models.Model):
    name = models.CharField(max_length=100, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name

    class Meta:
        ordering = ['-created_at']


class PersonImage(models.Model):
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='images')
    image = models.ImageField(upload_to="faces/")
    embedding = models.JSONField()
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.person.name} - Image {self.id}"

    class Meta:
        ordering = ['-uploaded_at']


class DetectionLog(models.Model):
    person = models.ForeignKey(Person, on_delete=models.SET_NULL, null=True, blank=True)
    confidence = models.FloatField(default=0.0)
    detected_at = models.DateTimeField(auto_now_add=True)
    was_new_user = models.BooleanField(default=False)

    def __str__(self):
        person_name = self.person.name if self.person else "Unknown"
        return f"{person_name} - {self.confidence} at {self.detected_at}"

    class Meta:
        ordering = ['-detected_at']