#!/usr/bin/env python3
import argparse
from pathlib import Path

from summarizer import analyze_python_path, find_python_files, format_analysis_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Task Automation Bot: summarize and inspect Python code files."
    )
    parser.add_argument(
        "path",
        help="Path to a Python file or directory containing Python files.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search recursively when a directory is provided.",
    )
    parser.add_argument(
        "--output",
        help="Write the formatted summary report to a text file.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=20,
        help="Maximum number of Python files to analyze in a directory.",
    )
    parser.add_argument(
        "--use-api",
        action="store_true",
        help="Use OpenAI API for summarization when OPENAI_API_KEY is configured.",
    )

    args = parser.parse_args()
    path = Path(args.path).expanduser().resolve()

    if not path.exists():
        raise SystemExit(f"Error: path does not exist: {path}")

    results = []
    if path.is_dir():
        files = find_python_files(path, recursive=args.recursive, limit=args.max_files)
        if not files:
            raise SystemExit(f"No Python files found in {path}")
        for file_path in files:
            results.append(analyze_python_path(file_path, use_openai=args.use_api))
    else:
        if path.suffix != ".py":
            raise SystemExit("Please provide a Python file ending in .py or a directory.")
        results.append(analyze_python_path(path, use_openai=args.use_api))

    report = format_analysis_report(results)
    print(report)
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.write_text(report, encoding="utf-8")
        print(f"\nSaved report to {output_path}")


if __name__ == "__main__":
    main()
