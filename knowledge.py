"""Simple knowledge base for learning from Grok answers."""
import json
from pathlib import Path
from typing import List, Dict

class KnowledgeBase:
    def __init__(self, path: str = "knowledge/examples.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.examples: List[Dict] = []
        self.load()

    def load(self):
        if self.path.exists():
            with open(self.path) as f:
                self.examples = [json.loads(line) for line in f if line.strip()]

    def add(self, prompt: str, response: str, source: str = "grok"):
        ex = {"prompt": prompt, "response": response, "source": source}
        self.examples.append(ex)
        with open(self.path, "a") as f:
            f.write(json.dumps(ex) + "\n")

    def get_few_shot(self, n: int = 3) -> str:
        recent = self.examples[-n:] if self.examples else []
        return "\n".join([f"Q: {e['prompt']}\nA: {e['response']}" for e in recent])

    def to_training_pairs(self):
        return [(e["prompt"], e["response"]) for e in self.examples]
