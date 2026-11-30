"""LLM access (OpenRouter) with bounded retries, deadlines and model fallback.

A request is retried (with jittered backoff) only if the provider fails before the
first token, so a partially streamed answer is never duplicated. Rate limits
are per model, so a 429 (or the service being over capacity) moves straight on to
the next configured model instead of waiting; a request one model rejects (retired
model, unsupported parameter) also moves on; auth and billing errors fail at once.
When every option is exhausted the caller gets LLMUnavailable and must return a
clear error instead of an answer.
"""

import asyncio
from typing import AsyncIterator, Dict, List, Optional, Sequence, Tuple

from backend.common.metrics import metrics
from backend.common.retry import backoff_delay
from backend.config import (
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_FALLBACK_MODELS, OPENROUTER_MODEL, LLM_FIRST_TOKEN_TIMEOUT, LLM_MAX_ATTEMPTS, LLM_MAX_TOKENS,
    LLM_PROVIDER, LLM_REASONING_EFFORT, LLM_TEMPERATURE, LLM_TOTAL_TIMEOUT,
)

_CAPACITY_STATUS = (429, 498, 503)  # rate limited or over capacity: another model may have room
_FATAL_STATUS = (401, 402, 403)  # auth or billing: no model can succeed
_MODEL_REJECTED_STATUS = (400, 404, 413)  # this model can't serve the request; try the next one


class LLMUnavailable(RuntimeError):
    def __init__(self, message: str, rate_limited: bool = False, out_of_credit: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited
        self.out_of_credit = out_of_credit


def is_rate_limit(error: BaseException) -> bool:
    return "RateLimit" in type(error).__name__ or getattr(error, "status_code", None) in _CAPACITY_STATUS


class OpenRouterModel:
    """One OpenRouter model behind a streaming interface that yields text deltas.

    Chunks without text (e.g. while a reasoning model thinks) yield "" so the caller
    can tell a model that is working from a stalled connection.
    """

    def __init__(self, api_key: str, model: str, max_tokens: int):
        from langchain_openai import ChatOpenAI  # lazy: keeps cold starts short

        self.model = model
        # gpt-oss models reason before answering; low effort keeps time-to-first-token short.
        extra = ({"extra_body": {"reasoning": {"effort": LLM_REASONING_EFFORT}}}
                 if "gpt-oss" in model and LLM_REASONING_EFFORT else {})
        # Retries and fallback are handled by LLMClient, where the deadlines are known.
        self.llm = ChatOpenAI(model=model, api_key=api_key, base_url=OPENROUTER_BASE_URL,
                              temperature=LLM_TEMPERATURE, max_tokens=max_tokens, max_retries=0,
                              stream_usage=True, **extra)

    async def astream(self, system: str, user: str, usage: Optional[Dict] = None) -> AsyncIterator[str]:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = ([SystemMessage(content=system)] if system else []) + [HumanMessage(content=user)]
        async for chunk in self.llm.astream(messages):
            meta = getattr(chunk, "usage_metadata", None)
            if meta:  # sent once, on the final chunk
                if usage is not None:
                    usage["model"] = self.model
                    usage["input_tokens"] = usage.get("input_tokens", 0) + meta.get("input_tokens", 0)
                    usage["output_tokens"] = usage.get("output_tokens", 0) + meta.get("output_tokens", 0)
                metrics.incr("llm.input_tokens", meta.get("input_tokens", 0))
                metrics.incr("llm.output_tokens", meta.get("output_tokens", 0))
            yield chunk.content if isinstance(chunk.content, str) else ""


class LLMClient:
    provider = LLM_PROVIDER

    def __init__(self, api_key: Optional[str] = None, models: Optional[Sequence[str]] = None,
                 max_tokens: int = LLM_MAX_TOKENS):
        key = api_key or OPENROUTER_API_KEY
        names = list(models) if models else [OPENROUTER_MODEL] + [m for m in OPENROUTER_FALLBACK_MODELS if m != OPENROUTER_MODEL]
        self.model = names[0]
        self.clients: List[Tuple[str, OpenRouterModel]] = [(m, OpenRouterModel(key, m, max_tokens)) for m in names] if key else []
        self.last_model: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self.clients)

    async def _stream_once(self, llm, system: str, user: str, deadline: float, loop,
                           usage: Optional[Dict]) -> AsyncIterator[str]:
        emitted = False
        agen = llm.astream(system, user, usage).__aiter__()
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise LLMUnavailable("LLM response exceeded the end-to-end deadline")
                # Before the first token, any gap longer than the first-token timeout is a stall.
                timeout = remaining if emitted else min(LLM_FIRST_TOKEN_TIMEOUT, remaining)
                try:
                    chunk = await asyncio.wait_for(agen.__anext__(), timeout=timeout)
                except StopAsyncIteration:
                    return
                if chunk:
                    emitted = True
                    yield chunk
        finally:
            aclose = getattr(agen, "aclose", None)
            if aclose:
                try:
                    await aclose()
                except Exception:
                    pass

    async def stream(self, system_prompt: str, user_message: str,
                     usage: Optional[Dict] = None) -> AsyncIterator[str]:
        """Stream answer text. `usage`, if given, receives the model and token counts."""
        if not self.clients:
            raise LLMUnavailable("No LLM provider is configured")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + LLM_TOTAL_TIMEOUT
        last_error: Optional[BaseException] = None

        for model, llm in self.clients:
            for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
                emitted = False
                try:
                    async for token in self._stream_once(llm, system_prompt, user_message, deadline, loop, usage):
                        emitted = True
                        yield token
                    self.last_model = model
                    return
                except LLMUnavailable:
                    metrics.incr("llm.errors")
                    raise
                except Exception as e:  # provider error or first-token timeout
                    metrics.incr("llm.errors")
                    last_error = e
                    if emitted:
                        raise LLMUnavailable(f"LLM provider error: {type(e).__name__}") from e
                    status = getattr(e, "status_code", None)
                    if status == 402:
                        metrics.incr("llm.out_of_credit")
                        raise LLMUnavailable("LLM account is out of credit", out_of_credit=True) from e
                    if status in _FATAL_STATUS:
                        raise LLMUnavailable(f"LLM request rejected: {type(e).__name__}") from e
                    if status in _MODEL_REJECTED_STATUS:
                        metrics.incr("llm.model_rejected")
                        break
                    if is_rate_limit(e) or isinstance(e, asyncio.TimeoutError):
                        # Quota used up, over capacity, or stalled before its first token:
                        # move to the next model now rather than retrying this one.
                        metrics.incr("llm.rate_limited" if is_rate_limit(e) else "llm.first_token_timeout")
                        break
                    delay = backoff_delay(attempt, base=0.5, cap=4)
                    if attempt == LLM_MAX_ATTEMPTS or loop.time() + delay >= deadline:
                        break
                    metrics.incr("llm.retries")
                    await asyncio.sleep(delay)
            else:
                continue
            metrics.incr("llm.model_fallback")

        raise LLMUnavailable(
            f"LLM provider error: {type(last_error).__name__ if last_error else 'unknown'}",
            rate_limited=last_error is not None and is_rate_limit(last_error),
        ) from last_error

    async def complete(self, system_prompt: str, user_message: str) -> str:
        parts = [token async for token in self.stream(system_prompt, user_message)]
        return "".join(parts)
