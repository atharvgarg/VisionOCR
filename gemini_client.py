"""
Thin wrapper around the Google Gemini API for multimodal (vision) calls.

Handles:
- Sending a text prompt alongside multiple page images
- Requesting and parsing JSON responses
- Retrying on transient / rate-limit errors
"""

import json
import logging
import re
import time

from google import genai
from google.genai import types

from VisionOCR.config import GEMINI_API_KEY, MAX_RETRIES, RETRY_DELAY_SECONDS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Context caching helpers
# ---------------------------------------------------------------------------


def create_content_cache(
    model: str,
    text_content: str,
    display_name: str = "visionocr-cache",
    ttl: str = "300s",
) -> str | None:
    """Create an explicit content cache and return its name.

    Returns ``None`` if the API call fails (the caller should fall back to
    sending the full prompt without caching).
    """
    client = _get_client()
    try:
        cache = client.caches.create(
            model=model,
            config=types.CreateCachedContentConfig(
                contents=[text_content],
                display_name=display_name,
                ttl=ttl,
            ),
        )
        logger.info("Created content cache: %s", cache.name)
        return cache.name
    except Exception as exc:
        logger.warning("Failed to create content cache (will skip caching): %s", exc)
        return None


def delete_content_cache(cache_name: str) -> None:
    """Best-effort deletion of a content cache."""
    client = _get_client()
    try:
        client.caches.delete(cache_name)
        logger.info("Deleted content cache: %s", cache_name)
    except Exception as exc:
        logger.warning("Failed to delete content cache %s: %s", cache_name, exc)

# Initialise the client once at module level
_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. "
                "Add it to your .env file or set the environment variable."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def call_gemini_vision(
    model: str,
    prompt: str,
    images: list[bytes],
    max_output_tokens: int = 8192,
    max_retries: int | None = None,
    retry_delay: float | None = None,
    thinking_budget: int | None = None,
    cached_content: str | None = None,
) -> dict:
    """Send a text prompt + page images to Gemini and return parsed JSON.

    Parameters
    ----------
    model:
        Gemini model name, e.g. ``"gemini-2.5-flash"``.
    prompt:
        The full text prompt (including the question list, instructions, etc.).
    images:
        List of raw image bytes (JPEG/PNG).  Order matters — earlier images
        correspond to earlier pages as described in the prompt.
    max_output_tokens:
        Cap on the response length.
    max_retries / retry_delay:
        Override the global retry settings when provided.
    thinking_budget:
        See ``call_gemini_vision_with_usage`` for details.
    cached_content:
        See ``call_gemini_vision_with_usage`` for details.

    Returns
    -------
    Parsed JSON ``dict`` from the model response.

    Raises
    ------
    RuntimeError
        If all retries are exhausted or the response cannot be parsed.
    """
    parsed, _usage = call_gemini_vision_with_usage(
        model=model,
        prompt=prompt,
        images=images,
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
        retry_delay=retry_delay,
        thinking_budget=thinking_budget,
        cached_content=cached_content,
    )
    return parsed


def call_gemini_vision_with_usage(
    model: str,
    prompt: str,
    images: list[bytes],
    max_output_tokens: int = 8192,
    max_retries: int | None = None,
    retry_delay: float | None = None,
    thinking_budget: int | None = None,
    cached_content: str | None = None,
) -> tuple[dict | list, dict | None]:
    """Send a text prompt + images to Gemini and return (parsed_json, usage).

    `usage` is best-effort. If the SDK doesn't expose usage metadata in a
    particular version, this returns `None` rather than failing.

    Parameters
    ----------
    thinking_budget:
        Controls Gemini 2.5+ thinking tokens.
        ``None`` = don't set (unlimited, model default).
        ``0``    = disable thinking entirely.
        Positive int = cap thinking tokens to this value.
    cached_content:
        Name of a previously created content cache to use as prefix.
        When provided, the ``prompt`` should contain only the per-request
        portion (the cached prefix is prepended automatically by the API).
    """
    retries = max_retries if max_retries is not None else MAX_RETRIES
    delay = retry_delay if retry_delay is not None else RETRY_DELAY_SECONDS
    client = _get_client()

    contents: list = [prompt]
    for img_bytes in images:
        mime = _guess_mime(img_bytes)
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))

    thinking_config = None
    if thinking_budget is not None:
        thinking_config = types.ThinkingConfig(thinking_budget=thinking_budget)

    config = types.GenerateContentConfig(
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        thinking_config=thinking_config,
        cached_content=cached_content,
    )

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            parsed = _parse_json_response(response.text)
            usage = _extract_usage_metadata(response)
            return parsed, usage

        except json.JSONDecodeError as exc:
            logger.warning(
                "Attempt %d/%d: failed to parse JSON from model response: %s",
                attempt, retries, exc,
            )
            last_error = exc

        except Exception as exc:
            logger.warning(
                "Attempt %d/%d: Gemini API error: %s", attempt, retries, exc,
            )
            last_error = exc

        if attempt < retries:
            sleep_time = delay * (2 ** (attempt - 1))
            logger.info("Retrying in %.1fs …", sleep_time)
            time.sleep(sleep_time)

    raise RuntimeError(
        f"Gemini call failed after {retries} attempts. Last error: {last_error}"
    )


def _extract_usage_metadata(response) -> dict | None:
    """Best-effort extraction of token counts from the Gemini response."""
    # SDKs typically expose usage metadata as `response.usage_metadata`
    usage = getattr(response, "usage_metadata", None) or getattr(
        response, "usageMetadata", None
    )
    if usage is None:
        return None

    # Prefer attribute access; fall back to dict-like access.
    def _get(obj, key: str):
        if hasattr(obj, key):
            return getattr(obj, key)
        if isinstance(obj, dict):
            return obj.get(key)
        return None

    prompt_tokens = _get(usage, "prompt_token_count")
    output_tokens = _get(usage, "candidates_token_count")
    total_tokens = _get(usage, "total_token_count")
    thinking_tokens = _get(usage, "thoughts_token_count")

    # Some SDK variants may use different field names.
    if prompt_tokens is None:
        prompt_tokens = _get(usage, "input_token_count")
    if output_tokens is None:
        output_tokens = _get(usage, "output_token_count")
    if total_tokens is None:
        total_tokens = (
            prompt_tokens + output_tokens
            if prompt_tokens is not None and output_tokens is not None
            else None
        )

    # Derive thinking tokens if the SDK didn't report them directly.
    if thinking_tokens is None and all(
        v is not None for v in (total_tokens, prompt_tokens, output_tokens)
    ):
        derived = total_tokens - prompt_tokens - output_tokens
        if derived > 0:
            thinking_tokens = derived

    if prompt_tokens is None and output_tokens is None and total_tokens is None:
        return None

    return {
        "input_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "total_tokens": total_tokens,
    }


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _parse_json_response(text: str) -> dict | list:
    """Extract and parse JSON from the model's text response.

    Handles cases where the model wraps JSON in markdown fences like
    ``\u0060\u0060\u0060json … \u0060\u0060\u0060``.
    """
    cleaned = text.strip()

    fence_match = re.search(
        r"```(?:json)?\s*\n?(.*?)```",
        cleaned,
        re.DOTALL,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()

    return json.loads(cleaned)


def _guess_mime(data: bytes) -> str:
    """Return the MIME type for common image formats based on magic bytes."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"
