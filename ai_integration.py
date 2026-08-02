import json
import os
from pathlib import Path
from typing import Dict, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore


DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_OPENAI_MODEL = "gpt-3.5-turbo"


def _read_env_file() -> Dict[str, str]:
    values: Dict[str, str] = {}
    search_roots = []
    for base in [Path(__file__).resolve().parent, Path.cwd().resolve()]:
        if base not in search_roots:
            search_roots.append(base)
        for parent in base.parents:
            if parent not in search_roots:
                search_roots.append(parent)

    for directory in search_roots:
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):]
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                if key not in {"OPENAI_API_KEY", "DEEPSEEK_API_KEY"}:
                    continue
                value = value.strip().strip('"').strip("'")
                if value:
                    values[key] = value
        except OSError:
            continue
    return values


def get_openai_api_key() -> Optional[str]:
    return os.environ.get("OPENAI_API_KEY") or _read_env_file().get("OPENAI_API_KEY")


def get_deepseek_api_key() -> Optional[str]:
    return os.environ.get("DEEPSEEK_API_KEY") or _read_env_file().get("DEEPSEEK_API_KEY")


def get_provider_config() -> Optional[Dict[str, Optional[str]]]:
    deepseek_api_key = get_deepseek_api_key()
    if deepseek_api_key:
        return {
            "provider": "deepseek",
            "api_key": deepseek_api_key,
            "base_url": os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL,
            "model": os.environ.get("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL,
        }

    openai_api_key = get_openai_api_key()
    if openai_api_key:
        return {
            "provider": "openai",
            "api_key": openai_api_key,
            "base_url": os.environ.get("OPENAI_BASE_URL"),
            "model": os.environ.get("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL,
        }

    return None


def openai_available() -> bool:
    return OpenAI is not None and bool(get_provider_config())


def get_openai_status_message() -> str:
    provider_config = get_provider_config()
    if provider_config:
        if provider_config["provider"] == "deepseek":
            return "DeepSeek mode is available."
        return "OpenAI mode is available."
    if OpenAI is not None:
        return "The AI package is installed, but no API key was found. Put DEEPSEEK_API_KEY or OPENAI_API_KEY in your shell or a .env file and restart the server."
    return "The openai package is not installed. Install it with pip install openai to enable AI mode."


def summarize_with_openai(source: str, model: Optional[str] = None) -> Dict[str, object]:
    provider_config = get_provider_config()
    if not provider_config:
        raise RuntimeError("No AI API key is configured. Set DEEPSEEK_API_KEY or OPENAI_API_KEY.")
    if OpenAI is None:
        raise RuntimeError("The openai package is not installed.")

    client_kwargs = {"api_key": provider_config["api_key"]}
    base_url = provider_config.get("base_url")
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    prompt = (
        "You are a helpful assistant that summarizes Python source code and suggests practical automation improvements. "
        "Return a JSON object with two keys: 'summary' (a concise high-level summary) and 'tasks' (a list of suggested automation or cleanup tasks). "
        "Do not include any additional keys or explanation outside the JSON object.\n\n"
        "Source code:\n" + source
    )

    response = client.chat.completions.create(
        model=model or provider_config["model"],
        messages=[
            {"role": "system", "content": "You summarize Python code and recommend improvements."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=400,
        temperature=0.2,
    )
    content = response.choices[0].message.content or ""
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        trimmed = content
        start = trimmed.find("{")
        end = trimmed.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(trimmed[start:end + 1])
            except json.JSONDecodeError:
                pass
        raise ValueError(
            f"{provider_config['provider'].title()} returned invalid JSON. Ensure the model responds with a valid JSON object."
        )


def summarize_python_code(source: str, model: Optional[str] = None) -> Dict[str, object]:
    result = summarize_with_openai(source, model=model)
    if not isinstance(result, dict):
        raise ValueError("AI response was not a JSON object.")
    summary = result.get("summary")
    tasks = result.get("tasks")
    if not isinstance(summary, str) or not isinstance(tasks, list):
        raise ValueError("AI response JSON must contain 'summary' as string and 'tasks' as list.")
    return {"summary": summary, "tasks": tasks}
