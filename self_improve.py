"""
Self-improvement module.
Uses Grok to propose improvements to code, architecture, training, or confidence estimation.
Applies changes carefully (backs up files, optional dry-run).
Goal: reduce dependence on Grok for the trained domain and enable rapid re-training.
"""
import shutil
from pathlib import Path
from grok_client import GrokClient
from knowledge import KnowledgeBase

class SelfImprover:
    def __init__(self, grok: GrokClient, kb: KnowledgeBase, backup_dir: str = "backups"):
        self.grok = grok
        self.kb = kb
        self.backup_dir = Path(backup_dir)
        self.backup_dir.mkdir(exist_ok=True)

    def backup_file(self, path: str):
        src = Path(path)
        if src.exists():
            dest = self.backup_dir / f"{src.name}.bak"
            shutil.copy(src, dest)
            print(f"Backed up {path} -> {dest}")

    def request_code_improvement(self, file_path: str, goal: str) -> str:
        if not self.grok.available():
            return None
        with open(file_path) as f:
            current = f.read()
        prompt = (
            f"You are helping improve a tiny embedded open-weights LLM bot.\n"
            f"Goal: {goal}\n"
            f"Current file {file_path}:\n```python\n{current}\n```\n"
            "Propose an improved version of the entire file. "
            "Keep it compatible with the existing architecture (TinyLLM, byte-level, pure PyTorch). "
            "Focus on performance, confidence estimation, or self-adaptation. "
            "Return ONLY the full improved Python code, no explanation."
        )
        return self.grok.query(prompt)

    def apply_improvement(self, file_path: str, new_content: str, dry_run: bool = True):
        if dry_run:
            print(f"[DRY RUN] Would update {file_path} with {len(new_content)} chars")
            return
        self.backup_file(file_path)
        with open(file_path, "w") as f:
            f.write(new_content)
        print(f"Applied improvement to {file_path}")

    def improve_model_architecture(self):
        suggestion = self.request_code_improvement(
            "model.py",
            "Make the transformer more efficient for tiny embedded devices while keeping random-init compatibility. "
            "Improve confidence estimation hooks if possible."
        )
        if suggestion:
            self.apply_improvement("model.py", suggestion, dry_run=True)

    def improve_training(self):
        suggestion = self.request_code_improvement(
            "trainer.py",
            "Make training faster and more sample-efficient for quick task adaptation on embedded hardware."
        )
        if suggestion:
            self.apply_improvement("trainer.py", suggestion, dry_run=True)

    def check_independence(self, recent_queries: int = 20) -> float:
        if len(self.kb.examples) < 5:
            return 1.0
        recent = self.kb.examples[-recent_queries:]
        grok_count = sum(1 for e in recent if e.get("source") == "grok")
        return grok_count / len(recent)

    def run_improvement_cycle(self):
        dep = self.check_independence()
        print(f"Current Grok dependence (recent): {dep:.2%}")
        if dep > 0.3 and self.grok.available():
            print("High dependence — requesting code improvements from Grok...")
            self.improve_model_architecture()
            self.improve_training()
        else:
            print("Local performance improving; focusing on weight updates.")
