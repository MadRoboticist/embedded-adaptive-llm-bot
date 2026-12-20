"""Simple Grok / xAI API client for low-confidence fallback."""
import os
import requests
from typing import Optional

class GrokClient:
    def __init__(self, api_key: Optional[str] = None, model: str = "grok-4"):
        self.api_key = api_key or os.getenv("XAI_API_KEY")
        self.model = model
        self.base_url = "https://api.x.ai/v1"

    def available(self) -> bool:
        return bool(self.api_key)

    def query(self, prompt: str, system: str = "You are a helpful robotics assistant.") -> Optional[str]:
        if not self.available():
            return None
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 256
                },
                timeout=30
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Grok query failed: {e}")
            return None
