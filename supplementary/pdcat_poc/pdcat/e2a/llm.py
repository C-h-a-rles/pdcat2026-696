"""Minimal OpenAI-compatible client for the local vLLM backbone.

Deliberately dependency-free (stdlib only) so the pilot runs on the same
interpreter as the E1 code without installing an SDK. Every call is timed and
its token usage is accumulated, because Tokens/Task and Agent Calls/Task are
first-class E2-A metrics (plan section 11).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import SAMPLING_SEED


@dataclass
class LLMResult:
    """One completion attempt, successful or not."""

    ok: bool
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0
    attempts: int = 0
    error: str = ""


class LLMClient:
    """Thread-safe chat-completions client with bounded retries."""

    def __init__(self, base_url: str, model: str, temperature: float = 0.0,
                 max_tokens: int = 640, timeout: float = 300.0,
                 max_retries: int = 2, seed: int = SAMPLING_SEED):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.seed = int(seed)
        self._lock = threading.Lock()
        self.n_requests = 0
        self.n_failed = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_latency = 0.0

    # -- introspection -----------------------------------------------------
    def stats(self) -> Dict[str, float]:
        with self._lock:
            calls = max(self.n_requests, 1)
            return {
                "n_requests": float(self.n_requests),
                "n_failed": float(self.n_failed),
                "prompt_tokens": float(self.prompt_tokens),
                "completion_tokens": float(self.completion_tokens),
                "mean_latency": self.total_latency / calls,
            }

    def list_models(self) -> Optional[List[str]]:
        try:
            with urllib.request.urlopen(self.base_url + "/models",
                                        timeout=self.timeout) as resp:
                payload = json.load(resp)
            return [m.get("id", "") for m in payload.get("data", [])]
        except Exception:
            return None

    # -- completion --------------------------------------------------------
    def chat(self, messages: List[Dict[str, str]],
             max_tokens: Optional[int] = None,
             seed: Optional[int] = None,
             temperature: Optional[float] = None) -> LLMResult:
        """One completion. `seed` overrides the frozen sampling seed, which the
        self-consistency probe needs to draw independent samples.
        `temperature` overrides the client default for the per-role sampling
        of the E2-B parallel protocol."""

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": float(self.temperature if temperature is None
                                 else temperature),
            "max_tokens": int(max_tokens if max_tokens is not None else self.max_tokens),
            "seed": int(self.seed if seed is None else seed),
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        attempts_allowed = self.max_retries + 1
        last_error = ""
        for attempt in range(1, attempts_allowed + 1):
            started = time.time()
            try:
                request = urllib.request.Request(
                    self.base_url + "/chat/completions", data=body,
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    data = json.load(resp)
                latency = time.time() - started
                if "choices" not in data or not data["choices"]:
                    raise ValueError(f"malformed response: {str(data)[:200]}")
                text = data["choices"][0].get("message", {}).get("content") or ""
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                with self._lock:
                    self.n_requests += 1
                    self.prompt_tokens += prompt_tokens
                    self.completion_tokens += completion_tokens
                    self.total_latency += latency
                return LLMResult(ok=True, text=text, prompt_tokens=prompt_tokens,
                                 completion_tokens=completion_tokens,
                                 latency=latency, attempts=attempt)
            except Exception as exc:                       # network / server error
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts_allowed:
                    time.sleep(min(1.0 + attempt, 5.0))
        with self._lock:
            self.n_requests += 1
            self.n_failed += 1
        return LLMResult(ok=False, attempts=attempts_allowed, error=last_error)


class TieredClient:
    """One LLMClient per backbone tier of a heterogeneous fleet (E2-C3).

    The runtime selects the client of an agent's tier through ``for_tier``.
    Legacy single-tier call sites keep working: ``chat`` delegates to the
    lowest tier when no tier is requested.
    """

    def __init__(self, clients: Dict[int, LLMClient]):
        if not clients:
            raise ValueError("tiered client needs at least one LLMClient")
        self.clients = dict(sorted((int(k), v) for k, v in clients.items()))

    def for_tier(self, tier: int) -> LLMClient:
        if int(tier) in self.clients:
            return self.clients[int(tier)]
        return self.clients[min(self.clients)]

    def chat(self, messages, **kwargs) -> LLMResult:
        return self.for_tier(min(self.clients)).chat(messages, **kwargs)

    def stats(self) -> Dict:
        return {f"tier{t}": client.stats()
                for t, client in self.clients.items()}

    def list_models(self):
        out = []
        for tier, client in self.clients.items():
            names = client.list_models() or []
            out.extend(f"tier{tier}:{name}" for name in names)
        return out
