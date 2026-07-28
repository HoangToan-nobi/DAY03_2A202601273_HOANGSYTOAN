import time
from typing import Any, Dict, Generator, Optional

import requests

from src.core.llm_provider import LLMProvider


class OllamaProvider(LLMProvider):
    """LLM provider for local Ollama models."""

    def __init__(
        self,
        model_name: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        timeout: int = 300,
        num_predict: int = 256,
        num_ctx: int = 2048,
        keep_alive: str = "10m",
    ):
        super().__init__(model_name=model_name)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        start_time = time.time()
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System:\n{system_prompt}\n\nUser:\n{prompt}"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model_name,
                "prompt": full_prompt,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": 0.0,
                    "num_predict": self.num_predict,
                    "num_ctx": self.num_ctx,
                },
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        latency_ms = int((time.time() - start_time) * 1000)

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

        return {
            "content": data.get("response", "").strip(),
            "usage": usage,
            "latency_ms": latency_ms,
            "provider": "ollama",
        }

    def stream(self, prompt: str, system_prompt: Optional[str] = None) -> Generator[str, None, None]:
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"System:\n{system_prompt}\n\nUser:\n{prompt}"

        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model_name,
                "prompt": full_prompt,
                "stream": True,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": 0.0,
                    "num_predict": self.num_predict,
                    "num_ctx": self.num_ctx,
                },
            },
            timeout=self.timeout,
            stream=True,
        )
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            data = line.decode("utf-8")
            try:
                chunk = requests.models.complexjson.loads(data)
            except ValueError:
                continue
            token = chunk.get("response", "")
            if token:
                yield token
