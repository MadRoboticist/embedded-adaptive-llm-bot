"""
Optional hard-drive memory layer.
Detects USB/external drives, scales usage to available free space.
Stores knowledge, trajectories, maps, model checkpoints, logs.
All functions are no-ops if no suitable drive is present.
"""
import os
import shutil
import json
from pathlib import Path
from typing import Optional, Dict, List

class HardDriveMemory:
    def __init__(self, min_free_gb: float = 1.0):
        self.min_free_gb = min_free_gb
        self.mount_point: Optional[Path] = None
        self.base_dir: Optional[Path] = None
        self.capacity_tier = "none"
        self._detect()

    def _detect(self):
        candidates = []
        for root in ["/media", "/mnt", "/run/media"]:
            if not os.path.exists(root):
                continue
            for entry in Path(root).iterdir():
                if entry.is_dir() and os.access(entry, os.W_OK):
                    try:
                        usage = shutil.disk_usage(entry)
                        free_gb = usage.free / (1024**3)
                        if free_gb >= self.min_free_gb:
                            candidates.append((free_gb, entry))
                    except Exception:
                        continue
        if candidates:
            candidates.sort(reverse=True)
            free, path = candidates[0]
            self.mount_point = path
            self.base_dir = path / "embedded_llm_bot"
            self.base_dir.mkdir(exist_ok=True)
            if free >= 100:
                self.capacity_tier = "large"
            elif free >= 16:
                self.capacity_tier = "medium"
            else:
                self.capacity_tier = "small"
            print(f"Hard-drive memory active: {path} ({free:.1f} GB free, tier={self.capacity_tier})")
        else:
            print("No suitable external hard-drive found — memory features disabled.")

    def available(self) -> bool:
        return self.base_dir is not None

    def get_limits(self) -> Dict:
        if not self.available():
            return {"max_knowledge": 100, "max_trajectories": 10, "max_maps": 0}
        if self.capacity_tier == "large":
            return {"max_knowledge": 100_000, "max_trajectories": 5000, "max_maps": 100}
        if self.capacity_tier == "medium":
            return {"max_knowledge": 10_000, "max_trajectories": 500, "max_maps": 20}
        return {"max_knowledge": 1000, "max_trajectories": 50, "max_maps": 2}

    def save_trajectory(self, name: str, points: List) -> bool:
        if not self.available():
            return False
        limits = self.get_limits()
        traj_dir = self.base_dir / "trajectories"
        traj_dir.mkdir(exist_ok=True)
        existing = list(traj_dir.glob("*.json"))
        if len(existing) >= limits["max_trajectories"]:
            oldest = min(existing, key=lambda p: p.stat().st_mtime)
            oldest.unlink()
        path = traj_dir / f"{name}.json"
        data = [{"x": p.x, "y": p.y, "theta": p.theta, "speed": p.speed, "t": p.t} for p in points]
        with open(path, "w") as f:
            json.dump(data, f)
        return True

    def save_knowledge_extra(self, examples: List[Dict]) -> bool:
        if not self.available():
            return False
        limits = self.get_limits()
        path = self.base_dir / "knowledge_extra.jsonl"
        with open(path, "a") as f:
            for ex in examples[-limits["max_knowledge"]:]:
                f.write(json.dumps(ex) + "\n")
        return True

    def load_trajectories(self, n: int = 5) -> List:
        if not self.available():
            return []
        traj_dir = self.base_dir / "trajectories"
        if not traj_dir.exists():
            return []
        files = sorted(traj_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:n]
        results = []
        for f in files:
            try:
                with open(f) as fh:
                    results.append(json.load(fh))
            except Exception:
                continue
        return results

    def get_status(self) -> str:
        if not self.available():
            return "Hard-drive memory: disabled"
        free = shutil.disk_usage(self.mount_point).free / (1024**3)
        limits = self.get_limits()
        return (f"Hard-drive memory: {self.mount_point} "
                f"({free:.1f} GB free, tier={self.capacity_tier}, "
                f"limits={limits})")
