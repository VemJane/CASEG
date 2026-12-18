"""Structured memory operations through the DeepSeek API."""
from __future__ import annotations

import asyncio
import json
import os
import time
import zlib

from typing import Any

import httpx


class ModelError(RuntimeError):
    pass


def validate_json(value: Any, schema: dict, path: str = "output") -> None:
    """Validate the deliberately small JSON-schema subset used by our prompts."""
    if "anyOf" in schema:
        for alternative in schema["anyOf"]:
            try:
                validate_json(value, alternative, path)
                return
            except ModelError:
                pass
        raise ModelError(f"No JSON variant matched at {path}")
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    valid = {
        "object": isinstance(value, dict), "array": isinstance(value, list),
        "string": isinstance(value, str), "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool), "null": value is None,
    }
    if kind and not any(valid.get(k, True) for k in kinds):
        raise ModelError(f"Invalid JSON type at {path}")
    if "enum" in schema and value not in schema["enum"]:
        raise ModelError(f"Invalid JSON enum at {path}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            raise ModelError(f"Missing JSON field at {path}")
        if schema.get("additionalProperties") is False and set(value) - set(props):
            raise ModelError(f"Unexpected JSON field at {path}")
        for key, item in value.items():
            if key in props:
                validate_json(item, props[key], f"{path}.{key}")
    if isinstance(value, list):
        if len(value) > schema.get("maxItems", 10000) or len(value) < schema.get("minItems", 0):
            raise ModelError(f"Invalid JSON array length at {path}")
        for index, item in enumerate(value):
            validate_json(item, schema.get("items", {}), f"{path}[{index}]")
    if isinstance(value, str) and not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", 50000):
        raise ModelError(f"Invalid JSON text length at {path}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < schema.get("minimum", float("-inf")) or value > schema.get("maximum", float("inf")):
            raise ModelError(f"Invalid JSON number at {path}")


class DeepSeekClient:
    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        self.base_url = str(config.get("deepseek_base_url") or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        if self.base_url not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
            raise ModelError("Only the requested official DeepSeek endpoint is enabled")
        self.model = "deepseek-flash"
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.timeout = float(config.get("deepseek_timeout", 60))
        self.last_usage: dict = {}
        self.last_model: str | None = None
        self.last_elapsed_ms = 0

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _decode_limited(raw: bytes, encoding: str, limit: int = 512000) -> bytes:
        """Bound decompression too; requesting identity does not force a proxy."""
        encoding = encoding.strip().lower()
        if not encoding or encoding == "identity":
            if len(raw) > limit:
                raise ModelError("DeepSeek response exceeded size limit; request not committed")
            return raw
        if encoding not in {"gzip", "x-gzip", "deflate"}:
            raise ModelError("DeepSeek unsupported response encoding; request not committed")
        window = 16 + zlib.MAX_WBITS if encoding in {"gzip", "x-gzip"} else zlib.MAX_WBITS
        output = bytearray()
        pending = raw
        try:
            while pending:
                decoder = zlib.decompressobj(window)
                output.extend(decoder.decompress(pending, limit - len(output) + 1))
                if len(output) > limit or decoder.unconsumed_tail:
                    raise ModelError("DeepSeek response exceeded size limit; request not committed")
                output.extend(decoder.flush(limit - len(output) + 1))
                if len(output) > limit:
                    raise ModelError("DeepSeek response exceeded size limit; request not committed")
                if not decoder.eof:
                    raise ModelError("DeepSeek incomplete compressed response; request not committed")
                pending = decoder.unused_data
                if pending and encoding == "deflate":
                    raise ModelError("DeepSeek invalid compressed response; request not committed")
            return bytes(output)
        except zlib.error:
            raise ModelError("DeepSeek invalid compressed response; request not committed") from None

    async def _request(self, body: dict, started: float) -> bytes:
        """Cancellation bounds headers/read/keep-alives, not just yielded text."""
        timeout = httpx.Timeout(self.timeout, read=min(self.timeout, 15))
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            async with client.stream("POST", f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Accept-Encoding": "identity"}, json=body) as response:
                if response.status_code != 200:
                    raise ModelError(f"DeepSeek HTTP {response.status_code}; request not committed")
                # Response(json=...) fixtures are already read/decoded; preserve
                # MockTransport compatibility without attempting iter_raw twice.
                if response.is_stream_consumed:
                    return self._decode_limited(response.content, "identity")
                chunks, size = [], 0
                async for chunk in response.aiter_raw():
                    if time.monotonic() - started > self.timeout:
                        raise ModelError("DeepSeek total deadline exceeded; request not committed")
                    size += len(chunk)
                    if size > 512000:
                        raise ModelError("DeepSeek response exceeded size limit; request not committed")
                    chunks.append(chunk)
                return self._decode_limited(b"".join(chunks), response.headers.get("content-encoding", ""))

    async def _request_with_deadline(self, body: dict, started: float) -> bytes:
        remaining = self.timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise ModelError("DeepSeek total deadline exceeded; request not committed")
        try:
            return await asyncio.wait_for(self._request(body, started), timeout=remaining)
        except asyncio.TimeoutError:
            raise ModelError("DeepSeek total deadline exceeded; request not committed") from None

    def __call__(self, task: str, payload: dict) -> dict:
        from .prompts import OUTPUT_SCHEMAS, SYSTEM_PROMPTS
        if not self.api_key:
            raise ModelError("DEEPSEEK_API_KEY is not configured on the server")
        if task not in SYSTEM_PROMPTS:
            raise ModelError("Unknown memory task")
        started = time.monotonic()
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS[task] + "\nMatch this JSON schema exactly, including array element types:\n" + json.dumps(OUTPUT_SCHEMAS[task], ensure_ascii=False, separators=(",", ":"))},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "temperature": 0,
            "max_tokens": 3500 if task in {"relations", "compact"} else 2200,
        }
        try:
            # Ignore broken shell proxy variables; never log HTTP headers or bodies.
            # A total async deadline cancels network awaits even when compressed
            # keep-alives never produce decoded chunks. No background thread is
            # abandoned when a request times out.
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                raise ModelError("DeepSeek synchronous client requires a worker thread; request not committed")
            raw = asyncio.run(self._request_with_deadline(body, started))
            if time.monotonic() - started > self.timeout:
                raise ModelError("DeepSeek total deadline exceeded; request not committed")
            data = json.loads(raw)
            self.last_usage = data.get("usage", {})
            self.last_model = data.get("model")
            self.last_elapsed_ms = round((time.monotonic() - started) * 1000)
            content = data["choices"][0]["message"].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ModelError("DeepSeek returned empty JSON content")
            result = json.loads(content)
            validate_json(result, OUTPUT_SCHEMAS[task])
            return result
        except ModelError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelError(f"DeepSeek {type(exc).__name__}; request not committed") from None
