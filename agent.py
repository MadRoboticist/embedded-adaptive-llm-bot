"""
Main adaptive open-weights LLM bot with self-improvement and agentic mode.
"""
import torch
from model import TinyLLM, create_model_for_hardware
from hardware_detector import detect_platform
from grok_client import GrokClient
from knowledge import KnowledgeBase
from trainer import Trainer
from self_improve import SelfImprover
from agentic import AgenticLayer
from hardware.interface import HardwareInterface

class AdaptiveBot:
    def __init__(self, conf_threshold: float = -2.5):
        self.hw = detect_platform()
        print(f"Detected hardware: {self.hw}")
        self.model = create_model_for_hardware(
            ram_mb=self.hw["ram_mb"],
            has_gpu=self.hw["has_gpu"],
            cores=self.hw["cores"]
        )
        device = "cuda" if self.hw["has_gpu"] and torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        try:
            self.model.load_state_dict(torch.load("models/tiny_llm.pt", map_location=self.device))
            print("Loaded previous weights.")
        except Exception:
            print("Starting from random initialization.")
        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model: {n_params/1e6:.2f}M params on {device}")

        self.grok = GrokClient()
        self.kb = KnowledgeBase()
        self.trainer = Trainer(self.model, self.kb, self.grok)
        self.improver = SelfImprover(self.grok, self.kb)
        self.hardware = HardwareInterface()
        self.conf_threshold = conf_threshold

        self.agentic = AgenticLayer(
            generate_fn=self.generate_with_confidence,
            grok=self.grok,
            kb=self.kb,
            hardware=self.hardware
        )

    def encode(self, text: str) -> torch.Tensor:
        b = text.encode("utf-8", errors="ignore")[:self.model.max_seq]
        return torch.tensor([list(b)], dtype=torch.long, device=self.device)

    def decode(self, ids: torch.Tensor) -> str:
        return bytes([i for i in ids[0].tolist() if i < 256]).decode("utf-8", errors="ignore")

    def generate_with_confidence(self, prompt: str, max_new: int = 64) -> tuple:
        idx = self.encode(prompt)
        conf_sum = 0.0
        n = 0
        for _ in range(max_new):
            logits, _ = self.model(idx)
            last_logits = logits[:, -1, :]
            probs = torch.softmax(last_logits / 0.8, dim=-1)
            next_id = torch.multinomial(probs, 1)
            logp = torch.log(probs[0, next_id.item()].clamp(min=1e-10))
            conf_sum += logp.item()
            n += 1
            idx = torch.cat([idx, next_id], dim=1)
            if next_id.item() == 0 or next_id.item() == 10:
                break
        text = self.decode(idx)
        avg_conf = conf_sum / max(n, 1)
        return text, avg_conf

    def answer(self, query: str, context: str = "") -> str:
        full_prompt = context + "\n" + query if context else query
        response, conf = self.generate_with_confidence(full_prompt)
        print(f"Local conf: {conf:.3f}")
        if conf < self.conf_threshold and self.grok.available():
            print("Low confidence → querying Grok...")
            grok_ans = self.grok.query(query)
            if grok_ans:
                self.kb.add(query, grok_ans)
                return f"[Learned] {grok_ans}"
        return response

    def run_interactive(self):
        print("Adaptive open-weights self-improving agent ready.")
        print("Commands:")
        print("  train                  — fine-tune weights")
        print("  improve                — self-improvement cycle")
        print("  retrain <task>         — adapt to new task")
        print("  agent <goal>           — run agentic temporal plan toward goal")
        print("  quit")
        print(f"Knowledge examples: {len(self.kb.examples)}")
        while True:
            try:
                q = input("\nYou: ").strip()
                if not q:
                    continue
                low = q.lower()
                if low in ("quit", "exit"):
                    break
                if low == "train":
                    self.trainer.train()
                    continue
                if low == "improve":
                    self.improver.run_improvement_cycle()
                    continue
                if low.startswith("retrain "):
                    self.trainer.retrain_for_task(q[8:].strip())
                    continue
                if low.startswith("agent "):
                    goal = q[6:].strip()
                    if goal:
                        self.agentic.run(goal)
                    continue
                ans = self.answer(q)
                print(f"Bot: {ans}")
            except KeyboardInterrupt:
                break

if __name__ == "__main__":
    bot = AdaptiveBot()
    bot.run_interactive()
