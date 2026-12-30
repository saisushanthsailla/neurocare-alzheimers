from django.conf import settings
from django.db import models


class ResearchProfile(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    contact = models.CharField(max_length=30, blank=True)
    address = models.CharField(max_length=200, blank=True)
