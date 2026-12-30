import os
import django
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Detection.settings")
django.setup()
from DetectionApp import ml

result = ml.train()
for entry in result["metrics"]:
    print(entry["name"], entry["scores"])
print("Sample predictions:", len(ml.predict(ml.SAMPLE)))
