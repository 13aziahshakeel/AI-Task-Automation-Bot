#!/usr/bin/env python3
import argparse
import ast
import json
import os
import re
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request

from summarizer import analyze_python_source
from ai_integration import get_openai_status_message, openai_available


ALLOWED_EXTENSIONS = {"py", "js", "ts", "java", "cpp", "c", "h", "cs", "go", "rs", "rb", "php", "txt"}
BASE_DIR = Path.cwd().resolve()
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 10 * 1024 * 1024
MAX_ARCHIVE_MEMBER_BYTES = 1 * 1024 * 1024
MAX_ARCHIVE_FILES = 20


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def parse_settings(raw_settings: Any) -> dict[str, Any]:
    if isinstance(raw_settings, dict):
        return raw_settings
    if isinstance(raw_settings, str):
        try:
            decoded = json.loads(raw_settings)
            return decoded if isinstance(decoded, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def build_quality_report(
    source: str, is_python: bool, settings: dict[str, Any] | None = None
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return lightweight, deterministic quality signals and actionable fixes."""
    signals: list[dict[str, str]] = []
    suggestions: list[dict[str, str]] = []
    lines = source.splitlines()
    settings = settings or {}
    line_limit = int(settings.get("line_length", 100))
    line_limit = max(40, min(line_limit, 240))
    enabled = lambda name: settings.get(name, True) is not False
    if not source.strip():
        return signals, suggestions

    def add(title: str, detail: str, before: str, after: str) -> None:
        signals.append({"title": title, "detail": detail})
        suggestions.append({"title": title, "before": before, "after": after})

    todo_count = len(re.findall(r"\b(?:TODO|FIXME|XXX)\b", source, re.IGNORECASE))
    if todo_count and enabled("todo"):
        add("Open work markers", f"{todo_count} TODO/FIXME marker(s) found.", "# TODO: handle error", "# Resolved: handle the expected error explicitly")
    broad_except = len(re.findall(r"^\s*except\s*:\s*$|^\s*except\s+Exception", source, re.MULTILINE))
    if broad_except and enabled("broad_exceptions"):
        add("Broad exception handling", f"{broad_except} broad exception handler(s) found.", "except Exception:\n    pass", "except ValueError as error:\n    logger.warning(error)")
    long_lines = [index + 1 for index, line in enumerate(lines) if len(line) > line_limit]
    if long_lines:
        add("Long lines", f"{len(long_lines)} line(s) exceed {line_limit} characters.", "result = very_long_expression_with_many_arguments(...) ", "result = helper(\n    first_argument,\n    second_argument,\n)")
    if is_python:
        missing_hints = len(re.findall(r"^\s*(?:async\s+)?def\s+\w+\((?![^\n]*->)", source, re.MULTILINE))
        if missing_hints and enabled("type_hints"):
            add("Type hints", f"{missing_hints} function(s) may benefit from return type hints.", "def total(items):", "def total(items: list[int]) -> int:")
        unused_imports = re.findall(r"^\s*import\s+([A-Za-z_]\w*)\s*$", source, re.MULTILINE)
        unused = [name for name in unused_imports if len(re.findall(rf"\b{re.escape(name)}\b", source)) == 1]
        if unused and enabled("unused_imports"):
            add("Possible unused imports", f"Review: {', '.join(unused[:4])}.", "import requests", "# Remove imports that are no longer referenced")
    if len(lines) > 250:
        add("Large file", f"This file has {len(lines)} lines; consider splitting responsibilities.", "class Service:\n    # API, storage, and UI work", "# Split API, storage, and UI into focused modules")
    return signals, suggestions


def analyze_source_payload(
    source: str, filename: str, use_openai: bool, strict_api: bool = False, settings: dict[str, Any] | None = None
) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    is_python = suffix in {"", ".py"}
    syntax_error: dict[str, Any] | None = None
    if is_python:
        try:
            ast.parse(source)
        except SyntaxError as error:
            syntax_error = {"message": error.msg, "line": error.lineno or 0, "column": error.offset or 0}
        analysis = analyze_python_source(source, use_openai=use_openai, strict_api=strict_api)
        functions = analysis.functions
        classes = analysis.classes
        summary = analysis.summary
        tasks = analysis.automation_tasks
    else:
        functions = []
        classes = []
        summary = f"{filename} contains {len(source.splitlines())} lines of {suffix.lstrip('.') or 'text'} source. Use the quality signals below to guide cleanup."
        tasks = ["Add a concise file header describing this file's role.", "Review the quality signals and apply the suggested improvements."]
    quality, suggestions = build_quality_report(source, is_python, settings)
    return {
        "summary": summary,
        "tasks": tasks,
        "metadata": {
            "filename": filename,
            "language": "Python" if is_python else suffix.lstrip(".").upper(),
            "lines": len(source.splitlines()),
            "functions": len(functions),
            "classes": len(classes),
            "todos": len(re.findall(r"\b(?:TODO|FIXME|XXX)\b", source, re.IGNORECASE)),
            "syntax_error": syntax_error,
        },
        "quality": quality,
        "suggestions": suggestions,
    }


def safe_path(relative_path: str) -> Path:
    candidate = (BASE_DIR / relative_path).resolve()
    if not str(candidate).startswith(str(BASE_DIR)):
        raise ValueError("Path escapes the base directory")
    return candidate


def list_project_python_files() -> list[dict]:
    entries = []
    for root, _, files in sorted(os.walk(BASE_DIR)):
        for name in sorted(files):
            if name.endswith(".py"):
                rel_path = Path(root).joinpath(name).relative_to(BASE_DIR).as_posix()
                entries.append({"path": rel_path, "name": name})
    return entries

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Task Automation Bot</title>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/github-dark.min.css">
  <style>
    :root {
      color-scheme: dark;
      font-family: Inter, Arial, sans-serif;
      --bg: #111a3b;
      --panel: rgba(20, 31, 69, 0.86);
      --panel-border: rgba(121, 163, 255, 0.28);
      --surface: #243873;
      --surface-soft: #30478b;
      --text: #f5f8ff;
      --muted: #c0c9e8;
      --accent: #5eead4;
      --accent-soft: #2dd4bf;
      --success: #86efac;
      --danger: #fda4af;
    }

    body { font-family: Inter, Arial, sans-serif; margin: 0; min-height: 100vh; background: radial-gradient(circle at 15% 5%, #6d3bd1 0%, transparent 28%), radial-gradient(circle at 85% 15%, #0478ba 0%, transparent 31%), linear-gradient(135deg, #182b68 0%, #142052 45%, #0a1233 100%); color: var(--text); }
    .page { max-width: 1200px; margin: 0 auto; padding: 24px; }
    .page-header { display: flex; align-items: center; justify-content: space-between; gap: 16px; margin-bottom: 8px; }
    .page-title { display: flex; align-items: center; gap: 12px; }
    .page-title img { width: 58px; height: 58px; border-radius: 16px; object-fit: cover; box-shadow: 0 12px 32px rgba(2, 6, 23, 0.35); border: 1px solid rgba(94, 234, 212, 0.58); }
    h1 { margin: 0; font-size: 2rem; letter-spacing: -0.04em; }
    p { color: var(--muted); line-height: 1.7; }
    textarea, input[type=file], select { width: 100%; padding: 14px; border: 1px solid var(--panel-border); border-radius: 14px; font-family: inherit; background: var(--surface); color: var(--text); }
    button:focus-visible, textarea:focus-visible, input:focus-visible, select:focus-visible { outline: 3px solid #fbbf24; outline-offset: 3px; }
    textarea { min-height: 260px; resize: vertical; }
    select { appearance: none; }
    button { background: linear-gradient(135deg, var(--accent), #60a5fa); color: #10204c; border: none; padding: 12px 18px; border-radius: 12px; cursor: pointer; font-size: 0.96rem; font-weight: 700; transition: background 160ms ease, transform 160ms ease; }
    button:hover { background: var(--accent-soft); }
    .button-secondary { background: rgba(49, 69, 139, 0.9); color: var(--text); }
    .button-secondary:hover { background: #526cc2; }
    .button-row { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
    .field { margin-bottom: 18px; }
    .result { background: var(--panel); border: 1px solid var(--panel-border); border-radius: 18px; padding: 24px; margin-top: 20px; box-shadow: 0 20px 70px rgba(0, 0, 0, 0.25); }
    .result pre { white-space: pre-wrap; word-break: break-word; background: #0b1220; border-radius: 12px; padding: 18px; color: var(--text); }
    .result ul { margin: 16px 0 0 20px; }
    .workspace { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(320px, 0.9fr); gap: 22px; align-items: start; }
    .editor-panel, .preview-panel, .file-panel, .result { background: var(--panel); border: 1px solid var(--panel-border); border-radius: 18px; padding: 24px; }
    .preview-panel { min-height: 560px; }
    .preview-box { background: #111b43; color: #d8e3ff; border: 1px solid rgba(121, 163, 255, 0.3); border-radius: 16px; padding: 18px; min-height: 480px; overflow: auto; font-family: Menlo, Monaco, Consolas, 'Liberation Mono', monospace; font-size: 0.95rem; }
    .preview-box pre { margin: 0; }
    .preview-box .keyword { color: #a5b4fc; font-weight: 700; }
    .preview-box .string { color: #86efac; }
    .preview-box .comment { color: #94a3b8; font-style: italic; }
    .preview-box .number { color: #fbbf24; }
    .panel-title { font-size: 1rem; font-weight: 700; margin-bottom: 14px; color: var(--text); }
    .file-item { margin-bottom: 10px; }
    .file-item button { width: 100%; text-align: left; background: var(--surface); border: 1px solid var(--panel-border); border-radius: 14px; padding: 12px 14px; color: var(--text); cursor: pointer; font-size: 0.95rem; transition: background 140ms ease; }
    .file-item button:hover { background: #3955a7; }
    .tag { display: inline-flex; align-items: center; padding: 5px 12px; background: #344b98; border-radius: 999px; color: var(--muted); font-size: 0.85rem; margin-right: 8px; }
    .badge { display: inline-flex; align-items: center; padding: 5px 12px; background: #344b98; border-radius: 999px; color: var(--text); font-size: 0.8rem; margin-right: 8px; }
    .notice { font-size: 0.95rem; color: var(--muted); }
    .status { font-weight: 600; margin-bottom: 12px; color: var(--text); }
    .info-row { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; color: var(--muted); margin-top: 10px; }
    .info-pill { display: inline-flex; align-items: center; gap: 8px; padding: 8px 12px; background: rgba(36, 56, 115, 0.9); border: 1px solid rgba(121, 163, 255, 0.32); border-radius: 999px; font-size: 0.86rem; }
    .panel-section { margin-bottom: 20px; }
    .tabs { display: flex; gap: 12px; margin-bottom: 18px; }
    .tab { background: #243873; border: 1px solid var(--panel-border); border-radius: 12px; padding: 10px 14px; color: var(--muted); cursor: pointer; }
    .tab.active { background: #344b98; color: var(--text); border-color: var(--accent); }
    .hidden { display: none; }
    .hero-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; margin: 0 0 22px; }
    .hero-card { padding: 12px; border-radius: 18px; background: linear-gradient(135deg, rgba(86, 54, 173, 0.82) 0%, rgba(17, 68, 139, 0.88) 100%); border: 1px solid rgba(137, 207, 255, 0.38); box-shadow: 0 16px 42px rgba(2, 6, 50, 0.34); overflow: hidden; }
    .hero-card img { width: 100%; height: 240px; object-fit: cover; object-position: center; border-radius: 14px; border: 1px solid rgba(191, 219, 254, 0.4); display: block; transform: scale(1.02); }
    .hero-card h3 { margin: 10px 0 6px; font-size: 0.98rem; }
    .hero-card p { margin: 0; font-size: 0.9rem; color: var(--muted); }
    .output-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
    .dashboard { display: grid; grid-template-columns: 1.35fr repeat(3, 1fr); gap: 14px; margin: 0 0 22px; }
    .dashboard-card { background: rgba(25, 43, 99, 0.88); border: 1px solid var(--panel-border); border-radius: 16px; padding: 18px; min-height: 92px; box-shadow: 0 14px 32px rgba(3, 9, 35, 0.2); }
    .dashboard-card.primary { background: linear-gradient(135deg, #7648d8, #2367b6); }
    .dashboard-card:nth-child(2) { border-top: 3px solid #5eead4; }
    .dashboard-card:nth-child(3) { border-top: 3px solid #fbbf24; }
    .dashboard-card:nth-child(4) { border-top: 3px solid #f472b6; }
    .dashboard-label { color: var(--muted); font-size: 0.78rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; }
    .dashboard-value { margin-top: 10px; color: var(--text); font-size: 1.6rem; font-weight: 750; letter-spacing: -0.04em; }
    .dashboard-detail { margin-top: 5px; color: var(--muted); font-size: 0.85rem; }
    .drop-zone { border: 2px dashed rgba(94, 234, 212, 0.55); border-radius: 14px; padding: 18px; text-align: center; color: var(--muted); background: rgba(36, 56, 115, 0.45); transition: 160ms ease; }
    .drop-zone.dragging { background: rgba(94, 234, 212, 0.17); border-color: var(--accent); color: var(--text); }
    .progress { display: none; margin: 12px 0; color: var(--accent); font-weight: 700; }
    .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 16px 0; }
    .metric { background: var(--surface); border-radius: 12px; padding: 12px; }
    .metric strong { display: block; font-size: 1.15rem; color: var(--accent); }
    .quality-list, .suggestion-list, .history-list { display: grid; gap: 10px; }
    .quality-item, .suggestion-item, .history-item { border: 1px solid var(--panel-border); border-radius: 12px; padding: 13px; background: rgba(36, 56, 115, 0.5); }
    .suggestion-code { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; font-family: Menlo, Monaco, monospace; font-size: 0.78rem; }
    .suggestion-code div { padding: 8px; background: #111b43; border-radius: 8px; white-space: pre-wrap; }
    .history-panel { margin-top: 22px; }
    .privacy-note { padding: 12px 14px; border-left: 3px solid var(--accent); background: rgba(36, 56, 115, 0.42); border-radius: 8px; font-size: 0.9rem; color: var(--muted); }
    .settings-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 10px; }
    .setting { display: flex; gap: 8px; align-items: center; color: var(--muted); font-size: 0.88rem; }
    .setting input { width: auto; accent-color: var(--accent); }
    @media (max-width: 1120px) {
      .workspace { grid-template-columns: 1fr; }
      .preview-panel { min-height: 360px; }
    }
    @media (max-width: 720px) {
      .hero-grid { grid-template-columns: 1fr; }
      .dashboard { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 480px) { .dashboard { grid-template-columns: 1fr; } }
    @media (max-width: 640px) { .page { padding: 16px; } .metrics, .suggestion-code, .settings-grid { grid-template-columns: 1fr; } h1 { font-size: 1.55rem; } .button-row button { width: 100%; } }
  </style>
</head>
<body>
  <div class="page">
    <div class="page-header">
      <div class="page-title">
        <img src="/static/header-bot.jpg" alt="Robot and automation-themed AI illustration" />
        <h1>AI Task Automation Bot</h1>
      </div>
    </div>
    <p>{{ notice }}</p>
    <p>Paste Python code below or choose a local file. The tool summarizes the code and suggests automation improvements.</p>
    <div class="privacy-note">Privacy: Local mode analyzes code in this app without sending it to an AI provider. Auto and AI-only modes may send Python code to your configured provider. Recent analyses are saved only in this browser unless you turn off history below.</div>
    <section class="dashboard" aria-label="Code analysis dashboard">
      <div class="dashboard-card primary">
        <div class="dashboard-label">Workspace status</div>
        <div class="dashboard-value" id="dashboardStatus">Ready to analyze</div>
        <div class="dashboard-detail" id="dashboardSource">No source loaded</div>
      </div>
      <div class="dashboard-card">
        <div class="dashboard-label">Code footprint</div>
        <div class="dashboard-value" id="dashboardLines">0 lines</div>
        <div class="dashboard-detail" id="dashboardStructure">0 functions · 0 classes</div>
      </div>
      <div class="dashboard-card">
        <div class="dashboard-label">Analysis mode</div>
        <div class="dashboard-value" id="dashboardMode">Auto</div>
        <div class="dashboard-detail">Uses AI when available</div>
      </div>
      <div class="dashboard-card">
        <div class="dashboard-label">Automation ideas</div>
        <div class="dashboard-value" id="dashboardTasks">—</div>
        <div class="dashboard-detail">Generated after analysis</div>
      </div>
    </section>
    <div class="hero-grid">
      <div class="hero-card">
        <img src="/static/hero-card-1.svg" alt="Robot and automation-themed hero illustration" />
        <h3>AI Task Automation Bot</h3>
        <p>Turn raw Python files into concise summaries and automation ideas in one polished local workflow.</p>
      </div>
      <div class="hero-card">
        <img src="/static/hero-card-2.jpg" alt="Bot and automation-themed interface illustration" />
        <h3>Smart code insights</h3>
        <p>Use DeepSeek or OpenAI to get richer summaries and practical next steps for your projects.</p>
      </div>
    </div>
    <div class="workspace">
      <div class="editor-panel">
        <div class="field">
          <label class="notice">Python code</label>
          <textarea id="source" rows="14" aria-label="Source code editor" placeholder="Paste your source code here"></textarea>
        </div>
        <div class="field">
          <label class="notice">Choose a file</label>
          <input id="fileInput" type="file" aria-label="Choose a source file" accept=".py,.js,.ts,.java,.cpp,.c,.h,.cs,.go,.rs,.rb,.php,.txt" />
          <p class="notice">Supported files: <span class="tag">.py</span><span class="tag">.js</span><span class="tag">.ts</span><span class="tag">.java</span><span class="tag">.cpp</span><span class="tag">.c</span><span class="tag">.h</span><span class="tag">.cs</span><span class="tag">.go</span><span class="tag">.rs</span><span class="tag">.rb</span><span class="tag">.php</span><span class="tag">.txt</span></p>
          <div id="selectedFile" class="notice">No file selected.</div>
          <div class="info-row">
            <span class="info-pill" id="filePath">No file loaded</span>
            <span class="info-pill" id="codeStats">Lines: 0 • Functions: 0 • Classes: 0</span>
          </div>
        </div>
        <div id="dropZone" class="drop-zone">Drop a supported code file here, or use the picker above.</div>
        <div class="field" style="margin-top:18px;">
          <label class="notice">Project ZIP (.zip, up to 20 supported files)</label>
          <input id="projectInput" type="file" aria-label="Choose a project ZIP archive" accept=".zip" />
        </div>
        <div class="field">
          <label class="notice">Summarization mode</label>
          <select id="useApi">
            <option value="auto">Use AI model if available, otherwise local</option>
            <option value="always">Use AI model only</option>
            <option value="local">Use local heuristic summarization</option>
          </select>
          <div class="settings-grid" aria-label="Analysis rule settings">
            <label class="setting"><input id="checkTodo" type="checkbox" checked> Flag TODOs</label>
            <label class="setting"><input id="checkTypes" type="checkbox" checked> Flag missing type hints</label>
            <label class="setting"><input id="checkExceptions" type="checkbox" checked> Flag broad exceptions</label>
            <label class="setting"><input id="checkImports" type="checkbox" checked> Flag unused imports</label>
            <label class="setting">Line limit <input id="lineLength" type="number" min="40" max="240" value="100" aria-label="Maximum line length"></label>
            <label class="setting"><input id="saveHistory" type="checkbox" checked> Save analysis history</label>
          </div>
        </div>
        <div class="button-row">
          <button id="submit">Analyze code</button>
          <button id="submitFile" type="button">Analyze selected file</button>
          <button id="loadSample" type="button" class="button-secondary">Load sample code</button>
          <button id="clearCode" type="button" class="button-secondary">Clear editor</button>
        </div>
        <div id="progress" class="progress" aria-live="polite"></div>
        <div id="feedback" class="notice"></div>
      </div>
      <div class="preview-panel">
        <div class="panel-title">Code preview</div>
        <div id="preview" class="preview-box"><pre id="previewContent">No code to preview.</pre></div>
      </div>
    </div>
    <div id="output" class="result" style="display:none;"></div>
    <section class="result history-panel">
      <div class="output-header"><div class="panel-title">Recent analyses</div><div><button id="compareHistory" type="button" class="button-secondary">Compare last two</button><button id="clearHistory" type="button" class="button-secondary">Clear history</button></div></div>
      <div id="history" class="history-list"><div class="notice">Your latest analyses will be saved in this browser.</div></div>
      <div id="comparison" class="notice" aria-live="polite"></div>
    </section>
  </div>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js"></script>
  <script>
    const fileInput = document.getElementById('fileInput');
    const source = document.getElementById('source');
    const feedback = document.getElementById('feedback');
    const output = document.getElementById('output');
    const submit = document.getElementById('submit');
    const dashboardStatus = document.getElementById('dashboardStatus');
    const dashboardSource = document.getElementById('dashboardSource');
    const dashboardLines = document.getElementById('dashboardLines');
    const dashboardStructure = document.getElementById('dashboardStructure');
    const dashboardMode = document.getElementById('dashboardMode');
    const dashboardTasks = document.getElementById('dashboardTasks');
    const projectInput = document.getElementById('projectInput');
    const dropZone = document.getElementById('dropZone');
    const progress = document.getElementById('progress');
    const historyPanel = document.getElementById('history');
    const comparison = document.getElementById('comparison');

    renderHistory();

    function setProgress(message) {
      progress.textContent = message || '';
      progress.style.display = message ? 'block' : 'none';
    }

    function analysisSettings() {
      return {
        todo: document.getElementById('checkTodo').checked,
        type_hints: document.getElementById('checkTypes').checked,
        broad_exceptions: document.getElementById('checkExceptions').checked,
        unused_imports: document.getElementById('checkImports').checked,
        line_length: Number(document.getElementById('lineLength').value) || 100,
      };
    }

    const previewContent = document.getElementById('previewContent');

    fileInput.addEventListener('change', (event) => loadLocalFile(event.target.files[0]));

    function loadLocalFile(file) {
      const selectedFile = document.getElementById('selectedFile');
      if (!file) {
        selectedFile.textContent = 'No file selected.';
        return;
      }
      selectedFile.textContent = `Selected file: ${file.name}`;
      document.getElementById('filePath').textContent = file.name;
      dashboardSource.textContent = file.name;
      dashboardStatus.textContent = 'Source loaded';
      const reader = new FileReader();
      reader.onload = () => {
        source.value = reader.result;
        updatePreview();
      };
      reader.readAsText(file, 'utf-8');
    }

    ['dragenter', 'dragover'].forEach(eventName => dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add('dragging');
    }));
    ['dragleave', 'drop'].forEach(eventName => dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove('dragging');
    }));
    dropZone.addEventListener('drop', (event) => {
      const file = event.dataTransfer.files[0];
      if (!file) return;
      if (file.name.toLowerCase().endsWith('.zip')) {
        projectInput.files = event.dataTransfer.files;
        analyzeProject(file);
      } else {
        loadLocalFile(file);
      }
    });

    submit.addEventListener('click', async () => {
      analyzeSource();
    });

    document.getElementById('loadSample').addEventListener('click', () => {
      source.value = `\"\"\"Example Python module.\"\"\"

import math


def summarize_numbers(numbers):
    \"\"\"Return a short description of the numeric input list.\"\"\"
    total = sum(numbers)
    count = len(numbers)
    average = total / count if count else 0
    return f"Processed {count} values with average {average:.2f}."


class Calculator:
    \"\"\"Simple math utilities.\"\"\"

    @staticmethod
    def multiply(a, b):
        return a * b
`;
      document.getElementById('selectedFile').textContent = 'Loaded sample code.';
      document.getElementById('filePath').textContent = 'Sample code';
      dashboardSource.textContent = 'Sample code';
      dashboardStatus.textContent = 'Sample ready';
      updatePreview();
    });

    document.getElementById('clearCode').addEventListener('click', () => {
      source.value = '';
      document.getElementById('selectedFile').textContent = 'No file selected.';
      document.getElementById('filePath').textContent = 'No file loaded';
      document.getElementById('codeStats').textContent = 'Lines: 0 • Functions: 0 • Classes: 0';
      dashboardStatus.textContent = 'Ready to analyze';
      dashboardSource.textContent = 'No source loaded';
      dashboardLines.textContent = '0 lines';
      dashboardStructure.textContent = '0 functions · 0 classes';
      dashboardTasks.textContent = '—';
      updatePreview();
      output.style.display = 'none';
      feedback.textContent = '';
    });

    source.addEventListener('input', updatePreview);

    document.getElementById('useApi').addEventListener('change', (event) => {
      const labels = { auto: 'Auto', always: 'AI only', local: 'Local' };
      dashboardMode.textContent = labels[event.target.value];
    });

    projectInput.addEventListener('change', (event) => analyzeProject(event.target.files[0]));

    async function analyzeProject(file) {
      if (!file) return;
      output.style.display = 'none';
      setProgress('Reading project archive…');
      const formData = new FormData();
      formData.append('file', file);
      try {
        setProgress('Inspecting project structure…');
        const response = await fetch('/analyze-project', { method: 'POST', body: formData });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || 'Project analysis failed.');
        showResult(result);
        dashboardSource.textContent = file.name;
      } catch (error) {
        feedback.textContent = error.message || 'Unable to analyze the project archive.';
      } finally {
        setProgress('');
      }
    }

    document.getElementById('submitFile').addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) {
        feedback.textContent = 'Please select a .py file first.';
        return;
      }
      const formData = new FormData();
      formData.append('file', file);
      formData.append('mode', document.getElementById('useApi').value);
      formData.append('settings', JSON.stringify(analysisSettings()));
      output.style.display = 'none';
      feedback.textContent = '';
      setProgress('Uploading source file…');
      try {
        const response = await fetch('/analyze-file', {
          method: 'POST',
          body: formData,
        });
        const result = await response.json();
        if (!response.ok) {
          feedback.textContent = result.error || 'Failed to analyze uploaded file.';
          return;
        }
        showResult(result);
      } catch (error) {
        feedback.textContent = error.message || 'Unexpected error.';
      } finally {
        setProgress('');
      }
    });

    async function analyzeSource() {
      output.style.display = 'none';
      feedback.textContent = '';
      const code = source.value.trim();
      if (!code) {
        feedback.textContent = 'Please paste some Python code or choose a file.';
        return;
      }
      updatePreview();
      const mode = document.getElementById('useApi').value;
      feedback.textContent = '';
      setProgress('Reading code structure…');
      dashboardStatus.textContent = 'Analyzing…';
      try {
        const response = await fetch('/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source: code, mode, settings: analysisSettings(), filename: document.getElementById('filePath').textContent === 'No file loaded' ? 'pasted_code.py' : document.getElementById('filePath').textContent }),
        });
        const result = await response.json();
        if (!response.ok) {
          feedback.textContent = result.error || 'Failed to analyze code.';
          return;
        }
        showResult(result);
      } catch (error) {
        feedback.textContent = error.message || 'Unexpected error.';
      } finally {
        setProgress('');
      }
    }

    function updatePreview() {
      const previewText = source.value.replace(/\\t/g, '    ').trim();
      previewContent.innerHTML = highlightCode(previewText || 'No code to preview.');
      const lines = previewText ? previewText.split('\\n').length : 0;
      const functions = (previewText.match(/^\s*def\s+/gm) || []).length;
      const classes = (previewText.match(/^\s*class\s+/gm) || []).length;
      document.getElementById('codeStats').textContent = `Lines: ${lines} • Functions: ${functions} • Classes: ${classes}`;
      dashboardLines.textContent = `${lines} ${lines === 1 ? 'line' : 'lines'}`;
      dashboardStructure.textContent = `${functions} ${functions === 1 ? 'function' : 'functions'} · ${classes} ${classes === 1 ? 'class' : 'classes'}`;
    }

    function escapeHtml(value) {
      return String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function highlightCode(value) {
      if (window.hljs) {
        return window.hljs.highlightAuto(value).value;
      }
      return escapeHtml(value)
        .replace(/(#[^\\n]*)/g, '<span class="comment">$1</span>')
        .replace(/(&quot;[^&]*?&quot;|'[^']*')/g, '<span class="string">$1</span>')
        .replace(/\\b(def|class|return|import|from|for|while|if|else|elif|try|except|async|await|True|False|None)\\b/g, '<span class="keyword">$1</span>')
        .replace(/\\b(\\d+(?:\\.\\d+)?)\\b/g, '<span class="number">$1</span>');
    }

    function showResult(result) {
      output.style.display = 'block';
      output.innerHTML = formatResult(result);
      dashboardStatus.textContent = 'Analysis complete';
      dashboardTasks.textContent = result.tasks.length;
      feedback.textContent = '';
      saveHistory(result);
    }

    function formatResult(result) {
      const metadata = result.metadata || {};
      const quality = result.quality || [];
      const suggestions = result.suggestions || [];
      return `
        <div class="output-header">
          <div>
            <span class="badge">Summary</span>
            <span class="badge">Tasks: ${result.tasks.length}</span>
          </div>
          <div>
            <button type="button" onclick="copyText('summaryText')" class="button-secondary">Copy summary</button>
            <button type="button" onclick="copyText('tasksText')" class="button-secondary">Copy tasks</button>
            <button type="button" onclick="exportResult('md')" class="button-secondary">Export Markdown</button>
            <button type="button" onclick="exportResult('json')" class="button-secondary">Export JSON</button>
            <button type="button" onclick="exportResult('pdf')" class="button-secondary">Save as PDF</button>
          </div>
        </div>
        <div class="metrics">
          <div class="metric"><strong>${metadata.lines || 0}</strong>lines</div>
          <div class="metric"><strong>${metadata.functions || 0}</strong>functions</div>
          <div class="metric"><strong>${metadata.classes || 0}</strong>classes</div>
          <div class="metric"><strong>${metadata.todos || 0}</strong>TODOs</div>
        </div>
        ${metadata.syntax_error ? `<div class="quality-item"><strong>Python syntax error — line ${metadata.syntax_error.line}, column ${metadata.syntax_error.column}</strong><br><span class="notice">${escapeHtml(metadata.syntax_error.message)}</span></div>` : ''}
        <div class="status"><strong>Summary</strong></div>
        <pre id="summaryText">${escapeHtml(result.summary)}</pre>
        <div class="status"><strong>Automation tasks</strong></div>
        <pre id="tasksText">${escapeHtml(result.tasks.join('\\n'))}</pre>
        <div class="status"><strong>Code quality signals</strong></div>
        <div class="quality-list">${quality.length ? quality.map(item => `<div class="quality-item"><strong>${escapeHtml(item.title)}</strong><br><span class="notice">${escapeHtml(item.detail)}</span></div>`).join('') : '<div class="notice">No lightweight quality signals found.</div>'}</div>
        <div class="status" style="margin-top:16px;"><strong>Suggested improvements</strong></div>
        <div class="suggestion-list">${suggestions.length ? suggestions.map(item => `<div class="suggestion-item"><strong>${escapeHtml(item.title)}</strong><div class="suggestion-code"><div><b>Before</b>\\n${escapeHtml(item.before)}</div><div><b>After</b>\\n${escapeHtml(item.after)}</div></div></div>`).join('') : '<div class="notice">No specific rewrite suggestions were needed.</div>'}</div>
      `;
    }

    let latestResult = null;
    function saveHistory(result) {
      latestResult = result;
      const entry = { time: new Date().toLocaleString(), filename: result.metadata?.filename || 'Source code', summary: result.summary, result };
      const items = JSON.parse(localStorage.getItem('aiTaskHistory') || '[]');
      localStorage.setItem('aiTaskHistory', JSON.stringify([entry, ...items].slice(0, 8)));
      renderHistory();
    }
    function renderHistory() {
      const items = JSON.parse(localStorage.getItem('aiTaskHistory') || '[]');
      historyPanel.innerHTML = items.length ? items.map((item, index) => `<button class="history-item" type="button" data-history="${index}"><strong>${escapeHtml(item.filename)}</strong><br><span class="notice">${escapeHtml(item.time)} · ${escapeHtml(item.summary.slice(0, 110))}</span></button>`).join('') : '<div class="notice">Your latest analyses will be saved in this browser.</div>';
      historyPanel.querySelectorAll('[data-history]').forEach(button => button.addEventListener('click', () => { const item = items[Number(button.dataset.history)]; if (item) showResult(item.result); }));
    }
    window.exportResult = function(format) {
      if (!latestResult) return;
      if (format === 'pdf') {
        const printWindow = window.open('', '_blank');
        if (!printWindow) return;
        printWindow.document.write(`<!doctype html><title>Code analysis report</title><style>body{font:15px Arial;max-width:760px;margin:40px auto;line-height:1.6}pre{white-space:pre-wrap;background:#f3f4f6;padding:16px;border-radius:8px}</style><h1>AI Task Automation Report</h1><h2>Summary</h2><pre>${escapeHtml(latestResult.summary)}</pre><h2>Automation tasks</h2><pre>${escapeHtml(latestResult.tasks.join('\\n'))}</pre>`);
        printWindow.document.close();
        printWindow.focus();
        printWindow.print();
        return;
      }
      const body = format === 'json' ? JSON.stringify(latestResult, null, 2) : `# AI Task Automation Report\\n\\n## Summary\\n${latestResult.summary}\\n\\n## Tasks\\n${latestResult.tasks.map(task => `- ${task}`).join('\\n')}`;
      const blob = new Blob([body], { type: format === 'json' ? 'application/json' : 'text/markdown' });
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = `code-analysis.${format}`;
      link.click();
      URL.revokeObjectURL(link.href);
    };

    window.copyText = function(id) {
      const el = document.getElementById(id);
      if (!el) return;
      const text = el.textContent || el.innerText || '';
      navigator.clipboard.writeText(text).then(() => {
        feedback.textContent = 'Copied to clipboard.';
        setTimeout(() => { feedback.textContent = ''; }, 1800);
      });
    };
  </script>
</body>
</html>"""

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@app.route("/", methods=["GET"])
def index() -> str:
    notice = get_openai_status_message()
    return render_template_string(HTML_TEMPLATE, notice=notice)


@app.route("/analyze", methods=["POST"])
def analyze() -> object:
    payload = request.get_json(silent=True) or {}
    source = payload.get("source", "")
    mode = payload.get("mode", "auto")
    if not source.strip():
        return jsonify(error="Source code is required."), 400

    use_openai = mode == "always" or (mode == "auto" and openai_available())
    if mode == "always" and not openai_available():
        return jsonify(error="AI integration is not available."), 400

    try:
        return jsonify(analyze_source_payload(source, payload.get("filename", "pasted_code.py"), use_openai, strict_api=mode == "always", settings=parse_settings(payload.get("settings"))))
    except Exception as error:
        return jsonify(error=f"AI analysis failed: {error}"), 502


@app.route("/analyze-file", methods=["POST"])
def analyze_file() -> object:
    file = request.files.get("file")
    mode = request.form.get("mode", "auto")
    if not file or file.filename == "":
        return jsonify(error="A Python file is required."), 400
    if not allowed_file(file.filename):
        return jsonify(error="Only .py files are supported."), 400

    source = file.read().decode("utf-8", errors="replace")
    use_openai = mode == "always" or (mode == "auto" and openai_available())
    if mode == "always" and not openai_available():
        return jsonify(error="AI integration is not available."), 400

    try:
        return jsonify(analyze_source_payload(source, file.filename, use_openai, strict_api=mode == "always", settings=parse_settings(request.form.get("settings"))))
    except Exception as error:
        return jsonify(error=f"AI analysis failed: {error}"), 502


@app.route("/analyze-project", methods=["POST"])
def analyze_project() -> object:
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.lower().endswith(".zip"):
        return jsonify(error="Please upload a ZIP project archive."), 400
    try:
        raw_archive = uploaded.read()
        if len(raw_archive) > MAX_UPLOAD_BYTES:
            return jsonify(error="Project archive exceeds the 5 MB upload limit."), 413
        archive = zipfile.ZipFile(BytesIO(raw_archive))
    except zipfile.BadZipFile:
        return jsonify(error="The uploaded file is not a valid ZIP archive."), 400

    members = archive.infolist()
    if len(members) > 500:
        return jsonify(error="Archive has too many entries."), 400
    if any(member.file_size > MAX_ARCHIVE_MEMBER_BYTES for member in members):
        return jsonify(error="An archive file exceeds the 1 MB per-file limit."), 400
    if sum(member.file_size for member in members) > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        return jsonify(error="Archive exceeds the 10 MB uncompressed limit."), 400
    if any(member.compress_size and member.file_size > member.compress_size * 100 for member in members):
        return jsonify(error="Archive compression ratio is unsafe."), 400
    files = [member for member in members if not member.is_dir() and Path(member.filename).suffix.lower().lstrip(".") in ALLOWED_EXTENSIONS]
    files = [member for member in files if not Path(member.filename).is_absolute() and ".." not in Path(member.filename).parts]
    if len(files) > MAX_ARCHIVE_FILES:
        return jsonify(error=f"Archive contains more than {MAX_ARCHIVE_FILES} supported files."), 400
    if not files:
        return jsonify(error="No supported code files were found in the archive."), 400
    total_lines = 0
    total_functions = 0
    total_classes = 0
    all_tasks: list[str] = []
    all_quality: list[dict[str, str]] = []
    for member in files:
        source = archive.read(member).decode("utf-8", errors="replace")
        result = analyze_source_payload(source, member.filename, use_openai=False)
        total_lines += result["metadata"]["lines"]
        total_functions += result["metadata"]["functions"]
        total_classes += result["metadata"]["classes"]
        all_tasks.extend(result["tasks"])
        all_quality.extend(result["quality"])
    return jsonify(
        summary=f"Project overview: analyzed {len(files)} supported source file(s) from {uploaded.filename}.",
        tasks=list(dict.fromkeys(all_tasks))[:10],
        metadata={"filename": uploaded.filename, "language": "Project archive", "lines": total_lines, "functions": total_functions, "classes": total_classes, "todos": 0, "files": len(files)},
        quality=all_quality[:10],
        suggestions=[],
    )


@app.route("/files", methods=["GET"])
def files() -> object:
    files = list_project_python_files()
    return jsonify(base_dir=str(BASE_DIR), files=files)


@app.route("/read-file", methods=["GET"])
def read_file() -> object:
    relative_path = request.args.get("path", "")
    if not relative_path:
        return jsonify(error="Path parameter is required."), 400
    try:
        path = safe_path(relative_path)
    except ValueError:
        return jsonify(error="Invalid file path."), 400
    if not path.exists() or not path.is_file() or path.suffix != ".py":
        return jsonify(error="Python file not found."), 404
    content = path.read_text(encoding="utf-8", errors="replace")
    return jsonify(path=relative_path, content=content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AI Task Automation web interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the web server.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the web server.")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
