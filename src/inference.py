"""One JSON completion function per answer, shared by generation and review."""

from contextlib import contextmanager
from functools import partial

import httpx
from groq import Groq

from src import config


class InferenceError(Exception):
    """A safe diagnostic without upstream responses or question text."""


def model_name():
    return config.OLLAMA_MODEL if config.PROVIDER == "ollama" else config.GROQ_MODEL


def configuration_error():
    if config.PROVIDER == "ollama":
        if not config.OLLAMA_MODEL or config.OLLAMA_MODEL.lower().endswith((":cloud", "-cloud")):
            return "Select a local Ollama model."
    elif config.PROVIDER == "groq":
        if not config.GROQ_API_KEY or config.GROQ_API_KEY.startswith("your_"):
            return "Live answers are unavailable. You can still open the sample Q&A."
    else:
        return "Invalid inference provider. Choose groq or ollama."
    return None


def groq_completion(client, messages):
    response = client.chat.completions.create(
        messages=messages, model=config.GROQ_MODEL, temperature=0.0,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content if response.choices else None


def ollama_completion(client, messages):
    try:
        response = client.post("http://127.0.0.1:11434/api/chat", json={
            "model": config.OLLAMA_MODEL, "messages": messages, "stream": False,
            "format": "json", "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 1024},
        })
        if response.status_code == 404:
            raise InferenceError("The configured local model is missing. Check ollama list.")
        response.raise_for_status()
        data = response.json()
        if data.get("done") is not True or data.get("done_reason") == "length":
            raise InferenceError("Ollama did not finish its response. Try a shorter question.")
        content = data["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError
        return content
    except httpx.TimeoutException as exc:
        raise InferenceError("Ollama timed out. Try a smaller local model.") from exc
    except httpx.ConnectError as exc:
        raise InferenceError("Cannot reach Ollama. Start Ollama on this computer and retry.") from exc
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InferenceError("Invalid response from the local Ollama service.") from exc


@contextmanager
def completion_session(*, before_request=None):
    problem = configuration_error()
    if problem:
        raise InferenceError(problem)
    local = config.PROVIDER == "ollama"
    hooks = {"request": [before_request]} if before_request else {}
    with httpx.Client(timeout=120 if local else 30, trust_env=not local, event_hooks=hooks) as transport:
        if local:
            yield partial(ollama_completion, transport)
        else:
            client = Groq(api_key=config.GROQ_API_KEY, timeout=30, http_client=transport)
            yield partial(groq_completion, client)
