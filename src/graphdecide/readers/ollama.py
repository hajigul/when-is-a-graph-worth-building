"""Optional reader backed by a local Ollama model.

Answerability (metrics.py) is generator-free on purpose. This reader exists so the
proxy can be checked against a real model: run the sweep with `reader: ollama` and
confirm that generated-answer scores move with answerability.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from graphdecide.schema import Question

PROMPT = """Answer the question using only the context. Be terse.

Rules:
- If the answer is a list, separate items with commas and give nothing else.
- If the answer is a number, reply with the number alone.
- If the question is yes or no, reply with yes or no alone.
- If the context does not contain the answer, reply: unknown

Context:
{context}

Question: {question}
Answer:"""


class OllamaReader:
    def __init__(self, model: str = "llama3.2:3b", host: str = "http://127.0.0.1:11434",
                 timeout: int = 120):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=5) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def answer(self, question: Question, context: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": PROMPT.format(context=context, question=question.text),
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 128},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read()).get("response", "").strip()
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            return f"[reader error: {exc}]"
