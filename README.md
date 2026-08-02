# AI Task Automation Bot

A simple Python CLI tool that analyzes Python code and produces a concise AI-style summary, plus suggested automation tasks for improving the code.

## What it does

- Reads a Python file or all Python files in a directory
- Extracts module docstrings, comments, function and class metadata
- Generates a readable summary of code intent and structure
- Suggests tasks such as adding missing docstrings or resolving TODOs

## Requirements

- Python 3.8+
- Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

From the project directory:

```bash
python task_bot.py path/to/file.py
```

To summarize an entire directory recursively:

```bash
python task_bot.py path/to/project --recursive
```

To save the report to a file:

```bash
python task_bot.py path/to/file.py --output summary.txt
```

To use an AI API summarization backend when you have a key:

```bash
# DeepSeek
export DEEPSEEK_API_KEY="your_deepseek_api_key"
python task_bot.py path/to/file.py --use-api

# Or OpenAI (still supported)
export OPENAI_API_KEY="your_openai_api_key"
python task_bot.py path/to/file.py --use-api
```

## Web Interface

Start the web UI locally:

```bash
python web.py
```

Open `http://127.0.0.1:8000` and paste Python code, upload a `.py` file, or browse the local project file tree to select code for analysis.

The web UI includes a live highlighted preview, drag-and-drop source upload, a sample-code loader, and summary/task copy buttons. It accepts Python, JavaScript, TypeScript, Java, C/C++, C#, Go, Rust, Ruby, PHP, and text files. You can also upload a ZIP archive to receive a project overview (up to 20 supported files).

Each analysis includes code metrics, lightweight quality signals (such as TODOs, long lines, broad exception handlers, and possible unused imports), practical before/after improvement suggestions, Markdown/JSON export, and browser-local analysis history. If `DEEPSEEK_API_KEY` or `OPENAI_API_KEY` is configured, Python summaries can use AI automatically.

## Notes

This tool works without an AI API key by using local heuristic summarization. When a DeepSeek or OpenAI key and the `openai` package are available, you can use the API for richer summaries.
