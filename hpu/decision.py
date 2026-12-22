"""Client for a decision server: typed questions about a text in, probabilities out.

Such a model writes no text, so it cannot propose repairs or compile a memo. It can judge what the other parts
produce. Nothing in the core calls it yet; the live tests do."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from .heuristics import LLMError

COMMITS = {"type": "noul", "instructions": "Does this sentence from a strategy memo state a plan, limit, target, hire, "
           "budget or deadline that the company is currently committed to?"}
SOUND = {"type": "noul", "instructions": "Is this a sensible way for the company to fix the problem described?"}


class DecisionClient:
    def __init__(self, base_url: str, api_key: str = "", timeout: float = 90):
        self.base_url, self.api_key, self.timeout = re.sub(r"(/v1(/(decisions|systemone))?)?/*$", "", base_url), api_key, timeout

    @classmethod
    def from_env(cls) -> "DecisionClient":
        base = os.environ.get("HPU_DECISION_BASE_URL")
        if not base:
            raise LLMError("set HPU_DECISION_BASE_URL to the decision server")
        return cls(base, os.environ.get("HPU_DECISION_API_KEY", ""), float(os.environ.get("HPU_DECISION_TIMEOUT") or 90))

    def _call(self, path: str, body: dict | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "User-Agent": "http-client/1"}
        if self.api_key and body is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, json.dumps(body).encode() if body is not None else None, headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as err:
            raise LLMError(f"decision server: HTTP {err.code} {err.read(300).decode(errors='replace')}") from err
        except (OSError, ValueError) as err:
            raise LLMError(f"decision server at {self.base_url} failed: {err}") from err

    def health(self) -> dict[str, Any]:
        return self._call("/health")

    def decide(self, state: str, questions: dict[str, dict]) -> dict[str, dict]:
        answers = self._call("/v1/decisions", {"state": state, "questions": questions}).get("answers", {})
        if set(answers) != set(questions):
            raise LLMError(f"decision server answered {sorted(answers)}, not {sorted(questions)}")
        return answers

    def probability(self, state: str, question: dict) -> float:
        """The probability of yes. One question per request, so no answer depends on another."""
        return float(self.decide(state, {"q": question})["q"]["noul"])
