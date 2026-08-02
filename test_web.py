import io
import unittest
import zipfile
from unittest.mock import patch

from web import app


class TestWebInterface(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Task Automation Bot", response.data)

    def test_analyze_endpoint(self):
        payload = {
            "source": '"""Sample module."""\n\ndef greet(name):\n    """Say hello."""\n    print(f"Hello, {name}")\n',
            "mode": "local",
        }
        response = self.client.post("/analyze", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("summary", data)
        self.assertIn("metadata", data)
        self.assertIn("quality", data)
        self.assertIn("suggestions", data)
        self.assertEqual(data["metadata"]["language"], "Python")

    def test_analyze_endpoint_reports_quality_signals(self):
        source = "import os\n\ndef run(value):\n    # TODO: validate value\n    try:\n        return value\n    except Exception:\n        pass\n"
        response = self.client.post("/analyze", json={"source": source, "mode": "local", "filename": "quality.py"})
        self.assertEqual(response.status_code, 200)
        titles = {item["title"] for item in response.get_json()["quality"]}
        self.assertIn("Open work markers", titles)
        self.assertIn("Broad exception handling", titles)

    def test_analyze_javascript_upload(self):
        response = self.client.post(
            "/analyze-file",
            data={"file": (io.BytesIO(b"const greeting = 'hello';\n"), "widget.js"), "mode": "local"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["metadata"]["language"], "JS")

    def test_analyze_file_endpoint(self):
        data = {
            "mode": "local",
        }
        file_content = b'"""Upload test."""\n\nprint("ok")\n'
        response = self.client.post(
            "/analyze-file",
            data={"file": (io.BytesIO(file_content), "upload_test.py"), "mode": "local"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("summary", data)
        self.assertIn("tasks", data)

    def test_analyze_project_archive(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("src/app.py", "def run():\n    return 1\n")
            bundle.writestr("src/view.ts", "export const answer = 42;\n")
            bundle.writestr("README.md", "not analyzed")
        archive.seek(0)
        response = self.client.post(
            "/analyze-project",
            data={"file": (archive, "project.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["metadata"]["files"], 2)
        self.assertEqual(data["metadata"]["language"], "Project archive")

    def test_analyze_project_rejects_invalid_archive(self):
        response = self.client.post(
            "/analyze-project",
            data={"file": (io.BytesIO(b"not a zip"), "project.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_ai_only_mode_reports_provider_failure(self):
        with patch("web.openai_available", return_value=True), patch(
            "web.analyze_source_payload", side_effect=RuntimeError("provider unavailable")
        ):
            response = self.client.post(
                "/analyze", json={"source": "def ping():\n    return 'pong'\n", "mode": "always"}
            )
        self.assertEqual(response.status_code, 502)
        self.assertIn(b"provider unavailable", response.data)

    def test_files_endpoint(self):
        response = self.client.get("/files")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, dict)
        self.assertIn("base_dir", data)
        self.assertIn("files", data)
        self.assertIsInstance(data["files"], list)

    def test_read_file_endpoint(self):
        response = self.client.get("/read-file", query_string={"path": "README.md"})
        self.assertEqual(response.status_code, 404)
        response = self.client.get("/read-file", query_string={"path": "tests/test_web.py"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsInstance(data, dict)
        self.assertEqual(data.get("path"), "tests/test_web.py")
        self.assertIn("content", data)


if __name__ == "__main__":
    unittest.main()
