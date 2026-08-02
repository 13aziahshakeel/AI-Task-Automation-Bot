import ast
import os
import re
import tokenize
from collections import Counter
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PythonAnalysis:
    path: Path
    lines: int
    functions: List[Dict[str, str]]
    classes: List[Dict[str, str]]
    module_docstring: str
    comments: List[str]
    summary: str
    automation_tasks: List[str]


def read_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def find_python_files(path: Path, recursive: bool = True, limit: int = 50) -> List[Path]:
    if path.is_file() and path.suffix == ".py":
        return [path]

    pattern = "**/*.py" if recursive else "*.py"
    files = [file for file in path.glob(pattern) if file.is_file()]
    files.sort()
    return files[:limit]


def split_sentences(text: str) -> List[str]:
    text = text.strip().replace("\n", " ")
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def score_sentences(sentences: List[str], text: str) -> Dict[str, int]:
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    if not words:
        return {sentence: 0 for sentence in sentences}
    frequency = Counter(words)
    return {
        sentence: sum(frequency[word] for word in re.findall(r"\b[a-zA-Z]{3,}\b", sentence.lower()))
        for sentence in sentences
    }


def summarize_text(text: str, max_sentences: int = 3) -> str:
    if not text:
        return "No summary available."

    sentences = split_sentences(text)
    if not sentences:
        return text.strip()[:300]

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    scores = score_sentences(sentences, text)
    top_sentences = sorted(sentences, key=lambda s: scores.get(s, 0), reverse=True)[:max_sentences]
    return " ".join(top_sentences)


def extract_comments(source: str) -> List[str]:
    comments: List[str] = []
    try:
        tokens = tokenize.generate_tokens(StringIO(source).readline)
        for token_type, token_value, *_ in tokens:
            if token_type == tokenize.COMMENT:
                if token_value.startswith("#!"):
                    continue
                comment_text = token_value.lstrip("#").strip()
                if not comment_text:
                    continue
                if comment_text.lower().startswith("coding"):
                    continue
                comments.append(comment_text)
    except tokenize.TokenError:
        pass
    return comments


def extract_python_details(source: str) -> Dict[str, object]:
    module_docstring = ""
    functions: List[Dict[str, str]] = []
    classes: List[Dict[str, str]] = []
    try:
        tree = ast.parse(source)
        module_docstring = ast.get_docstring(tree) or ""
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [arg.arg for arg in node.args.args]
                docstring = ast.get_docstring(node) or ""
                signature = f"{node.name}({', '.join(args)})"
                functions.append({
                    "name": node.name,
                    "signature": signature,
                    "doc": docstring.strip().splitlines()[0] if docstring else "",
                })
            elif isinstance(node, ast.ClassDef):
                docstring = ast.get_docstring(node) or ""
                classes.append({
                    "name": node.name,
                    "doc": docstring.strip().splitlines()[0] if docstring else "",
                })
    except SyntaxError:
        pass
    return {
        "module_docstring": module_docstring.strip(),
        "functions": functions,
        "classes": classes,
    }


def build_summary(details: Dict[str, object], comments: List[str], source: str) -> str:
    module_docstring = details["module_docstring"]
    functions = details["functions"]
    classes = details["classes"]

    summary_parts = []
    if module_docstring:
        summary_parts.append("Module docstring summary: " + summarize_text(module_docstring))
    if comments:
        summary_parts.append("Comment summary: " + summarize_text(" ".join(comments)))
    if not summary_parts:
        summary_parts.append("This file has no top-level docstring or comment summary. The function and class names were analyzed instead.")
        code_sentences = split_sentences(source)
        if code_sentences:
            summary_parts.append("Code preview: " + summarize_text(" ".join(code_sentences[:5]), max_sentences=2))

    summary = " ".join(summary_parts)
    if functions:
        function_descriptions = [f"{item['signature']}: {item['doc'] or 'No docstring.'}" for item in functions[:5]]
        summary += " Functions: " + "; ".join(function_descriptions)
    if classes:
        class_descriptions = [f"{item['name']}: {item['doc'] or 'No docstring.'}" for item in classes[:5]]
        summary += " Classes: " + "; ".join(class_descriptions)
    return summary.strip()


def generate_automation_tasks(details: Dict[str, object], comments: List[str], source: str) -> List[str]:
    tasks: List[str] = []
    functions = details["functions"]
    classes = details["classes"]
    module_docstring = details["module_docstring"]
    if not module_docstring:
        tasks.append("Add a module-level docstring explaining the file's purpose.")
    if not comments:
        tasks.append("Add helpful comments for non-obvious sections of code.")

    for item in functions:
        if not item["doc"]:
            tasks.append(f"Add a docstring to the function {item['signature']}.")
    for item in classes:
        if not item["doc"]:
            tasks.append(f"Add a docstring to the class {item['name']}.")

    if "TODO" in source or "FIXME" in source:
        tasks.append("Resolve TODO/FIXME notes left in the code.")
    if len(source.splitlines()) > 250 and not any("@pytest" in line for line in source.splitlines()):
        tasks.append("Break this file into smaller modules if the file logic is hard to follow.")

    return tasks


def analyze_python_source(
    source: str,
    path: Optional[Path] = None,
    use_openai: bool = False,
    strict_api: bool = False,
) -> PythonAnalysis:
    comments = extract_comments(source)
    details = extract_python_details(source)
    if use_openai:
        try:
            from ai_integration import openai_available, summarize_python_code

            if openai_available():
                remote_result = summarize_python_code(source)
                summary = str(remote_result.get("summary", ""))
                automation_tasks = [str(task) for task in remote_result.get("tasks", [])]
            else:
                summary = build_summary(details, comments, source)
                automation_tasks = generate_automation_tasks(details, comments, source)
        except Exception:
            if strict_api:
                raise
            summary = build_summary(details, comments, source)
            automation_tasks = generate_automation_tasks(details, comments, source)
    else:
        summary = build_summary(details, comments, source)
        automation_tasks = generate_automation_tasks(details, comments, source)

    return PythonAnalysis(
        path=path or Path("<source>"),
        lines=len(source.splitlines()),
        functions=details["functions"],
        classes=details["classes"],
        module_docstring=details["module_docstring"],
        comments=comments,
        summary=summary,
        automation_tasks=automation_tasks,
    )


def analyze_python_path(path: Path, use_openai: bool = False) -> PythonAnalysis:
    source = read_file(path)
    return analyze_python_source(source, path=path, use_openai=use_openai)


def format_analysis_report(analyses: List[PythonAnalysis]) -> str:
    sections = []
    for analysis in analyses:
        sections.append(f"File: {analysis.path}")
        sections.append(f"Lines: {analysis.lines}")
        sections.append(f"Summary:\n{analysis.summary}")
        if analysis.automation_tasks:
            sections.append("Automation tasks:")
            for task in analysis.automation_tasks:
                sections.append(f"- {task}")
        else:
            sections.append("Automation tasks: None detected.")
        sections.append("-")
    return "\n".join(sections).strip()
