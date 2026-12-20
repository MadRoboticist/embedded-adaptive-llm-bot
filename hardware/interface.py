"""
Hardware interface for the agentic layer.
Extend for real LiDAR, camera, IMU, GPS, motors, speakers, displays.
"""
import time
from typing import Dict

class HardwareInterface:
    def observe(self) -> Dict:
        return {
            "timestamp": time.time(),
            "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
            "lidar_ranges": [1.5] * 36,
            "battery": 0.85
        }

    def execute(self, action) -> bool:
        name = getattr(action, "name", "unknown")
        desc = getattr(action, "description", str(action))
        print(f"[HW] {desc}")
        if name in ("move_forward", "forward"):
            print("  → driving forward")
        elif name in ("turn", "rotate"):
            print("  → turning")
        elif name in ("speak", "say"):
            print("  → speaking")
        elif name == "observe":
            print("  → sensing")
        elif name in ("stop", "halt"):
            print("  → stopping")
        time.sleep(min(getattr(action, "duration_s", 0.5), 1.0))
        return True

    def available_actions(self) -> list:
        return ["move_forward", "turn", "stop", "speak", "observe"]
