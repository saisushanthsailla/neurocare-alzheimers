from django.test import TestCase
from django.contrib.auth.models import User
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile


class WorkspaceTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="researcher", password="Clin1cal-Test-Password")
        self.client.force_login(self.user)

    def test_dashboard_and_feature_pages(self):
        for name in ("dashboard", "LoadDataset", "FeaturesExtraction", "RunML", "Predict"):
            self.assertEqual(self.client.get(reverse(name)).status_code, 200)

    def test_invalid_upload(self):
        response = self.client.post(reverse("LoadDatasetAction"), {"t1": SimpleUploadedFile("bad.csv", b"age\n25")}, follow=True)
        self.assertContains(response, "Missing columns")

    def test_sample_predictions(self):
        response = self.client.post(reverse("PredictAction"), {"sample": "1"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["rows"]), 13)

    def test_logout(self):
        self.client.post(reverse("logout"))
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 302)

    def test_registration_and_login(self):
        self.client.logout()
        response = self.client.post(reverse("RegisterAction"), {
            "t1": "newresearcher", "t2": "Secur3-Research-Passphrase",
            "t3": "123456789", "t4": "research@example.com", "t5": "Research lab",
        }, follow=True)
        self.assertContains(response, "Good to see you, newresearcher")
        account = User.objects.get(username="newresearcher")
        self.assertEqual(account.researchprofile.contact, "123456789")
        self.assertTrue(account.check_password("Secur3-Research-Passphrase"))
        self.client.post(reverse("logout"))
        response = self.client.post(reverse("UserLoginAction"), {
            "t1": "newresearcher", "t2": "Secur3-Research-Passphrase",
        }, follow=True)
        self.assertContains(response, "Good to see you, newresearcher")
