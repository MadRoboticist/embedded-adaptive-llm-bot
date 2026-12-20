"""
Lightweight agentic layer with temporal planning for physical AI.
Observe → Plan → Act loop with goal tracking.
"""
import time
from typing import List, Dict, Optional, Callable
from grok_client import GrokClient
from knowledge import KnowledgeBase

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
        self.current_goal: Optional[str] = None
        self.current_plan: Optional[TemporalPlan] = None
        self.history: List[Dict] = []

    def set_goal(self, goal: str):
        self.current_goal = goal
        self.current_plan = None
        print(f"Goal: {goal}")

    def plan(self, goal: str, observation: Dict) -> TemporalPlan:
        prompt = (
            f"Goal: {goal}\n"
            f"Observation: {observation}\n"
            "List 3-6 concrete sequential actions to achieve the goal. "
            "Use simple actions like: move_forward 1.0, turn 90, speak hello, observe, stop. "
            "One action per line, numbered."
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
        print(f"Plan from {source} ({len(steps)} steps, conf={plan.confidence:.2f}):")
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
            actions.append(Action("observe", duration_s=0.5, description="observe environment"))
        return actions[:8]

    def step(self) -> bool:
        if not self.current_goal:
            return False
        obs = self.hardware.observe() if self.hardware else {"time": time.time()}
        self.history.append({"obs": obs, "goal": self.current_goal})

        if self.current_plan is None or self.current_plan.is_complete():
            self.current_plan = self.plan(self.current_goal, obs)

        if self.current_plan.steps:
            action = self.current_plan.steps.pop(0)
            success = True
            if self.hardware:
                success = self.hardware.execute(action)
            else:
                print(f"  [ACT] {action.description}")
            if not success:
                print("Action failed — replanning next cycle")
                self.current_plan = None
        return not (self.current_plan and self.current_plan.is_complete() and not self.current_plan.steps)

    def run(self, goal: str, max_steps: int = 8):
        self.set_goal(goal)
        for i in range(max_steps):
            print(f"\n=== Cycle {i+1} ===")
            cont = self.step()
            if not cont or (self.current_plan and self.current_plan.is_complete()):
                print("Goal reached or plan finished.")
                break
            time.sleep(0.1)
        print("Agentic execution complete.")
