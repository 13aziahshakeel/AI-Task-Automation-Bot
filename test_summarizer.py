import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from summarizer import analyze_python_path, analyze_python_source, find_python_files


class TestSummarizer(unittest.TestCase):
    def test_analyze_python_path(self):
        content = '''"""Module summary."""

def greet(name):
    """Greet a person by name."""
    print(f"Hello, {name}")
'''
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "example.py"
            file_path.write_text(content, encoding="utf-8")
            analysis = analyze_python_path(file_path)

            self.assertEqual(analysis.lines, 5)
            self.assertIn("Module docstring summary", analysis.summary)
            self.assertEqual(len(analysis.functions), 1)
            self.assertIn("greet(name)", analysis.summary)
            self.assertFalse(any("Add a docstring" in task for task in analysis.automation_tasks))

    def test_find_python_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            file1 = root / "a.py"
            file2 = root / "b.txt"
            subdir = root / "sub"
            subdir.mkdir()
            file3 = subdir / "c.py"
            file1.write_text("print('a')", encoding="utf-8")
            file2.write_text("not python", encoding="utf-8")
            file3.write_text("print('c')", encoding="utf-8")

            files = find_python_files(root, recursive=True)
            self.assertEqual({p.name for p in files}, {"a.py", "c.py"})
            files_non_recursive = find_python_files(root, recursive=False)
            self.assertEqual({p.name for p in files_non_recursive}, {"a.py"})

    def test_analyze_python_source_with_api_flag(self):
        content = '''"""Module summary."""

def greet(name):
    """Greet a person by name."""
    print(f"Hello, {name}")
'''
        # This verifies deterministic fallback behavior without making a network request.
        with patch("ai_integration.openai_available", return_value=False):
            analysis = analyze_python_source(content, use_openai=True)

        self.assertEqual(analysis.lines, 5)
        self.assertIn("Module docstring summary", analysis.summary)
        self.assertEqual(len(analysis.functions), 1)
        self.assertIn("greet(name)", analysis.summary)

    def test_strict_api_mode_propagates_provider_failure(self):
        with patch("ai_integration.openai_available", return_value=True), patch(
            "ai_integration.summarize_python_code", side_effect=RuntimeError("provider unavailable")
        ):
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                analyze_python_source("def ping():\n    return 'pong'\n", use_openai=True, strict_api=True)

    def test_local_analysis_handles_invalid_python(self):
        analysis = analyze_python_source("def unfinished(:\n", use_openai=False)
        self.assertEqual(analysis.lines, 1)
        self.assertIn("no top-level docstring", analysis.summary)


if __name__ == "__main__":
    unittest.main()
