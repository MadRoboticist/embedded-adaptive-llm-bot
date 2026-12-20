"""
Agentic layer with temporal planning + dedicated motion planner.
"""
import time
from typing import List, Dict, Optional, Callable
from grok_client import GrokClient
from knowledge import KnowledgeBase
from planning.motion_planner import MotionPlanner, TrajectoryPoint
from storage.harddrive import HardDriveMemory

class Action:
    def __init__(self, name: str, params: Dict = None, duration_s: float = 1.0, description: str = ""):
        self.name = name
        self.params = params or {}
        self.duration_s = duration_s
        self.description = description or name

    def __repr__(self):
        return f"{self.name}({self.duration_s}s)"

class TemporalPlan:
    def __init__(self, goal: str, steps: List[Action], confidence: float = 0.0, source: str = "local"):
        self.goal = goal
        self.steps = steps
        self.confidence = confidence
        self.source = source
        self.created_at = time.time()

    def is_complete(self) -> bool:
        return len(self.steps) == 0

class AgenticLayer:
    def __init__(self, generate_fn: Callable, grok: GrokClient, kb: KnowledgeBase, hardware=None):
        self.generate_fn = generate_fn
        self.grok = grok
        self.kb = kb
        self.hardware = hardware
        self.motion = MotionPlanner()
        self.storage = HardDriveMemory()
        self.current_goal: Optional[str] = None
        self.current_plan: Optional[TemporalPlan] = None
        self.history: List[Dict] = []

    def set_goal(self, goal: str):
        self.current_goal = goal
        self.current_plan = None
        self.motion.clear_plan()
        print(f"Goal: {goal}")
        print(self.storage.get_status())

    def plan(self, goal: str, observation: Dict) -> TemporalPlan:
        prompt = (
            f"Goal: {goal}\n"
            f"Observation: {observation}\n"
            "List 3-6 concrete sequential high-level actions. "
            "For motion goals include 'plan_trajectory' or 'move_to'. "
            "One action per line."
        )
        response, conf = self.generate_fn(prompt)
        plan_text = response
        source = "local"
        if conf < -2.0 and self.grok and self.grok.available():
            print("Low plan confidence → Grok...")
            grok_ans = self.grok.query(prompt)
            if grok_ans:
                plan_text = grok_ans
                source = "grok"
                self.kb.add(prompt, grok_ans, source="grok_plan")

        steps = self._parse_actions(plan_text)
        plan = TemporalPlan(goal, steps, conf if source == "local" else 0.85, source)
        print(f"High-level plan from {source} ({len(steps)} steps):")
        for i, a in enumerate(steps, 1):
            print(f"  {i}. {a.description}")
        return plan

    def _parse_actions(self, text: str) -> List[Action]:
        actions = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            clean = line.lstrip("0123456789.-)* ").strip()
            if not clean or len(clean) < 3:
                continue
            parts = clean.split()
            name = parts[0].lower().replace(".", "")
            duration = 1.0
            if len(parts) > 1:
                try:
                    duration = float(parts[-1])
                except ValueError:
                    pass
            actions.append(Action(name, {"raw": clean}, duration, clean))
        if not actions:
            actions.append(Action("observe", duration_s=0.5, description="observe"))
        return actions[:8]

    def execute_motion(self, goal_pose: Dict, observation: Dict):
        start = observation.get("pose", {"x": 0, "y": 0, "theta": 0})
        traj = self.motion.plan_trajectory(start, goal_pose)
        print(f"Trajectory planned: {len(traj)} points")
        if self.storage.available():
            self.storage.save_trajectory(f"traj_{int(time.time())}", traj)

        for _ in range(12):
            cmd = self.motion.next_command(start, observation.get("lidar_ranges"))
            print(f"  Motion cmd: {cmd}")
            if cmd["mode"] == "idle":
                break
            time.sleep(0.15)
        return True

    def step(self) -> bool:
        if not self.current_goal:
            return False
        obs = self.hardware.observe() if self.hardware else {"time": time.time(), "pose": {"x": 0, "y": 0, "theta": 0}}
        self.history.append({"obs": obs, "goal": self.current_goal})

        if self.current_plan is None or self.current_plan.is_complete():
            self.current_plan = self.plan(self.current_goal, obs)

        if self.current_plan.steps:
            action = self.current_plan.steps.pop(0)
            name = action.name
            if name in ("plan_trajectory", "move_to", "navigate"):
                goal_pose = {"x": 2.0, "y": 1.0}
                self.execute_motion(goal_pose, obs)
            elif self.hardware:
                self.hardware.execute(action)
            else:
                print(f"  [ACT] {action.description}")
        return bool(self.current_plan and self.current_plan.steps)

    def run(self, goal: str, max_steps: int = 6):
        self.set_goal(goal)
        for i in range(max_steps):
            print(f"\n=== Cycle {i+1} ===")
            if not self.step():
                print("Plan complete.")
                break
            time.sleep(0.1)
        print("Agentic execution complete.")
        if self.storage.available() and self.kb.examples:
            self.storage.save_knowledge_extra(self.kb.examples[-50:])
