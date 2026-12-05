"""Single OpenRouter client (OpenAI-compatible SDK) with retries, usage accounting and a mock mode."""
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .config import settings


@dataclass
class LLMCall:
    ts: float
    agent: str
    purpose: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    ok: bool
    error: str = ""
    mock: bool = False

    @property
    def cost(self) -> float:
        return (self.tokens_in * settings.price_in + self.tokens_out * settings.price_out) / 1e6


class LLMError(Exception):
    pass


def extract_json(text: str) -> Any:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise LLMError("no JSON object in model output")
        return json.loads(m.group(0))


class LLM:
    def __init__(self):
        self.calls: list[LLMCall] = []
        self._client = None
        self.on_call: Optional[Callable[[LLMCall], None]] = None

    @property
    def mock(self) -> bool:
        return settings.mock_llm

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=settings.api_key, base_url="https://openrouter.ai/api/v1",
                                  timeout=60, max_retries=0)
        return self._client

    def _record(self, c: LLMCall):
        self.calls.append(c)
        if self.on_call:
            self.on_call(c)

    def chat(self, agent: str, purpose: str, system: str, user: str, *, mock_text: str = "",
             json_mode: bool = False, retries: int = 2, max_tokens: int = 1500) -> str:
        """Returns text. In mock mode returns mock_text. Raises LLMError after retries."""
        t0 = time.time()
        if self.mock:
            tin = (len(system) + len(user)) // 4
            tout = max(1, len(mock_text) // 4)
            self._record(LLMCall(t0, agent, purpose, 5.0, tin, tout, True, mock=True))
            return mock_text
        last = ""
        for attempt in range(retries + 1):
            t0 = time.time()
            try:
                r = self._get_client().chat.completions.create(
                    model=settings.model, max_tokens=max_tokens, temperature=0.2,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                text = r.choices[0].message.content or ""
                u = r.usage
                self._record(LLMCall(t0, agent, purpose, (time.time() - t0) * 1000,
                                     getattr(u, "prompt_tokens", 0) or 0,
                                     getattr(u, "completion_tokens", 0) or 0, True))
                return text
            except Exception as e:  # rate limit, timeout, auth, network...
                last = f"{type(e).__name__}: {str(e)[:200]}"
                self._record(LLMCall(t0, agent, purpose, (time.time() - t0) * 1000, 0, 0, False, last))
                if "auth" in last.lower() or "401" in last:
                    break  # retrying a bad key is pointless
                time.sleep(min(2 ** attempt, 4))
        raise LLMError(last)

    def json(self, agent: str, purpose: str, system: str, user: str, *, mock_result: dict) -> dict:
        text = self.chat(agent, purpose, system + "\nRespond with ONLY a single valid JSON object.", user,
                         mock_text=json.dumps(mock_result), json_mode=True)
        return extract_json(text)


llm = LLM()
