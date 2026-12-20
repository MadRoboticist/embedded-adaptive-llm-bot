"""
On-device / offline trainer for the tiny open-weights model.
Fine-tunes on knowledge base examples or task-specific data.
Can request Grok to generate synthetic training data or better hyperparameters.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from model import TinyLLM
from knowledge import KnowledgeBase
from grok_client import GrokClient
import json
from pathlib import Path

class TextDataset(Dataset):
    def __init__(self, pairs, max_seq=128):
        self.pairs = pairs
        self.max_seq = max_seq

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        prompt, response = self.pairs[idx]
        text = f"Q: {prompt}\nA: {response}"
        ids = list(text.encode("utf-8", errors="ignore"))[:self.max_seq]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        return x, y

def collate(batch):
    max_len = max(len(x) for x, _ in batch)
    xs, ys = [], []
    for x, y in batch:
        pad = max_len - len(x)
        xs.append(F.pad(x, (0, pad), value=0))
        ys.append(F.pad(y, (0, pad), value=-100))
    return torch.stack(xs), torch.stack(ys)

class Trainer:
    def __init__(self, model: TinyLLM, kb: KnowledgeBase, grok: GrokClient = None, lr=1e-4):
        self.model = model
        self.kb = kb
        self.grok = grok
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.device = next(model.parameters()).device

    def prepare_data(self, task_name: str = None):
        pairs = self.kb.to_training_pairs()
        if not pairs and self.grok and self.grok.available():
            print("No local data — requesting synthetic examples from Grok...")
            synth = self.grok.query(
                f"Generate 10 diverse Q&A pairs for a robotics/embedded AI task{f' focused on {task_name}' if task_name else ''}. "
                "Format as JSON list of {\"prompt\": \"...\", \"response\": \"...\"}."
            )
            if synth:
                try:
                    data = json.loads(synth)
                    for item in data:
                        self.kb.add(item["prompt"], item["response"], source="grok_synth")
                    pairs = self.kb.to_training_pairs()
                except:
                    pass
        return pairs

    def train(self, steps=50, batch_size=4, task_name: str = None):
        pairs = self.prepare_data(task_name)
        if len(pairs) < 2:
            print("Not enough data to train.")
            return False
        ds = TextDataset(pairs, self.model.max_seq)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
        self.model.train()
        for step in range(steps):
            for xb, yb in dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                _, loss = self.model(xb, yb)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                if step % 10 == 0:
                    print(f"Step {step}: loss={loss.item():.4f}")
                break
        self.model.eval()
        Path("models").mkdir(exist_ok=True)
        torch.save(self.model.state_dict(), "models/tiny_llm.pt")
        print("Weights saved to models/tiny_llm.pt")
        return True

    def retrain_for_task(self, task_description: str):
        print(f"Adapting to new task: {task_description}")
        return self.train(steps=30, task_name=task_description)
