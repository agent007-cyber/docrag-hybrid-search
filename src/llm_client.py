import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

_LAST_CALL_AT = 0.0
_RATE_LIMIT_LOCK = threading.Lock()


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes", "on"}


def configured_llm_name() -> str:
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    if provider == "auto":
        if os.getenv("GROQ_API_KEY"):
            provider = "groq"
        elif os.getenv("MISTRAL_API_KEY"):
            provider = "mistral"
        elif _env_flag("ALLOW_GOOGLE_LLM_FALLBACK") and (
            os.getenv("GOOGLE_LLM_API_KEY") or os.getenv("GOOGLE_API_KEY")
        ):
            provider = "google"
        else:
            provider = "unconfigured"

    if provider == "groq":
        return f"groq:{os.getenv('GROQ_MODEL', 'llama-3.1-8b-instant')}"
    if provider == "mistral":
        return f"mistral:{os.getenv('MISTRAL_MODEL', 'mistral-small-latest')}"
    if provider == "google":
        return f"google:{os.getenv('GOOGLE_LLM_MODEL', 'gemini-flash-latest')}"
    return provider


def _rate_limit() -> None:
    min_seconds = float(os.getenv("LLM_RATE_LIMIT_MIN_SECONDS", "1.0"))
    if min_seconds <= 0:
        return

    global _LAST_CALL_AT
    with _RATE_LIMIT_LOCK:
        now = time.monotonic()
        wait_for = min_seconds - (now - _LAST_CALL_AT)
        if wait_for > 0:
            time.sleep(wait_for)
        _LAST_CALL_AT = time.monotonic()


def _trim_prompt(prompt: str) -> str:
    max_chars = int(os.getenv("LLM_MAX_PROMPT_CHARS", "24000"))
    if max_chars <= 0 or len(prompt) <= max_chars:
        return prompt

    keep_head = max_chars // 2
    keep_tail = max_chars - keep_head
    logger.warning(
        "Trimming LLM prompt from %d to %d characters to control quota usage.",
        len(prompt),
        max_chars,
    )
    return (
        prompt[:keep_head]
        + "\n\n[... middle of prompt trimmed to reduce LLM usage ...]\n\n"
        + prompt[-keep_tail:]
    )


def _post_json(url: str, api_key: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "DocRAG/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{e.code} response from LLM provider: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Could not reach LLM provider: {e.reason}") from e


def _call_openai_compatible(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
) -> str:
    response = _post_json(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        },
    )
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError(f"{provider} returned no choices")
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        content = "".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def _call_google(prompt: str, temperature: float) -> str:
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_LLM_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_LLM_API_KEY or GOOGLE_API_KEY is not set")

    model = os.getenv("GOOGLE_LLM_MODEL", "gemini-flash-latest")
    response = ChatGoogleGenerativeAI(
        model=model,
        api_key=api_key,
        temperature=temperature,
    ).invoke(prompt)
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def call_llm(prompt: str, *, task: str, temperature: float = 0) -> str:
    """Call the configured chat LLM.

    By default this uses Groq or Mistral when their keys are present. Gemini chat
    is only used when LLM_PROVIDER=google, or when ALLOW_GOOGLE_LLM_FALLBACK=1
    and no alternate provider key is configured.
    """
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    if provider == "auto":
        if os.getenv("GROQ_API_KEY"):
            provider = "groq"
        elif os.getenv("MISTRAL_API_KEY"):
            provider = "mistral"
        elif _env_flag("ALLOW_GOOGLE_LLM_FALLBACK") and (
            os.getenv("GOOGLE_LLM_API_KEY") or os.getenv("GOOGLE_API_KEY")
        ):
            provider = "google"
        else:
            raise RuntimeError(
                "No chat LLM is configured. Set GROQ_API_KEY or MISTRAL_API_KEY "
                "in .env. Gemini is reserved for embeddings unless you explicitly "
                "set LLM_PROVIDER=google."
            )

    prompt = _trim_prompt(prompt)
    _rate_limit()

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in .env")
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        logger.info("Calling Groq model %s for %s.", model, task)
        return _call_openai_compatible(
            provider="Groq",
            base_url="https://api.groq.com/openai/v1/chat/completions",
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
        )

    if provider == "mistral":
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set in .env")
        model = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
        logger.info("Calling Mistral model %s for %s.", model, task)
        return _call_openai_compatible(
            provider="Mistral",
            base_url="https://api.mistral.ai/v1/chat/completions",
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
        )

    if provider == "google":
        logger.warning("Using Gemini for chat because LLM_PROVIDER=google.")
        return _call_google(prompt, temperature)

    raise RuntimeError(f"Unsupported LLM_PROVIDER={provider!r}; use auto, groq, mistral, or google.")
