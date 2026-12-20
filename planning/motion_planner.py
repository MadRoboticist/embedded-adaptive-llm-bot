"""
Dedicated motion / trajectory / path planning handler.
Has both reactive (immediate obstacle response) and planned (goal-directed trajectory) components.
Can be used as a learned expert later (fine-tune on successful trajectories).
"""
import math
import time
from typing import List, Dict, Tuple, Optional

class TrajectoryPoint:
    def __init__(self, x: float, y: float, theta: float = 0.0, speed: float = 0.3, t: float = 0.0):
        self.x = x
        self.y = y
        self.theta = theta
        self.speed = speed
        self.t = t

    def __repr__(self):
        return f"({self.x:.2f}, {self.y:.2f}, θ={self.theta:.1f})"

class MotionPlanner:
    def __init__(self, max_speed: float = 0.5, safety_distance: float = 0.4):
        self.max_speed = max_speed
        self.safety_distance = safety_distance
        self.current_trajectory: List[TrajectoryPoint] = []
        self.trajectory_index = 0

    def reactive_avoid(self, lidar_ranges: List[float], current_pose: Dict) -> Optional[Dict]:
        """Immediate reactive control from LiDAR. Returns velocity command or None if clear."""
        if not lidar_ranges:
            return None
        front = lidar_ranges[:len(lidar_ranges)//3] + lidar_ranges[-len(lidar_ranges)//3:]
        min_front = min(front) if front else 10.0
        if min_front < self.safety_distance:
            left = sum(lidar_ranges[:len(lidar_ranges)//2])
            right = sum(lidar_ranges[len(lidar_ranges)//2:])
            turn = 0.8 if left > right else -0.8
            return {"linear": 0.0, "angular": turn, "mode": "reactive_avoid"}
        return None

    def plan_trajectory(self, start: Dict, goal: Dict, obstacles: List = None) -> List[TrajectoryPoint]:
        """Simple planned trajectory (straight-line + basic smoothing)."""
        sx, sy = start.get("x", 0), start.get("y", 0)
        gx, gy = goal.get("x", 1), goal.get("y", 1)
        dist = math.hypot(gx - sx, gy - sy)
        steps = max(4, int(dist / 0.3))
        traj = []
        for i in range(steps + 1):
            t = i / steps
            x = sx + t * (gx - sx)
            y = sy + t * (gy - sy)
            theta = math.atan2(gy - sy, gx - sx)
            speed = self.max_speed * (0.5 + 0.5 * math.sin(t * math.pi))
            traj.append(TrajectoryPoint(x, y, theta, speed, t * dist / self.max_speed))
        self.current_trajectory = traj
        self.trajectory_index = 0
        return traj

    def next_command(self, current_pose: Dict, lidar: List[float] = None) -> Dict:
        """Combined: prefer reactive if needed, else follow planned trajectory."""
        reactive = self.reactive_avoid(lidar or [], current_pose)
        if reactive:
            return reactive

        if not self.current_trajectory or self.trajectory_index >= len(self.current_trajectory):
            return {"linear": 0.0, "angular": 0.0, "mode": "idle"}

        target = self.current_trajectory[self.trajectory_index]
        dx = target.x - current_pose.get("x", 0)
        dy = target.y - current_pose.get("y", 0)
        dist = math.hypot(dx, dy)
        if dist < 0.15:
            self.trajectory_index += 1
            return self.next_command(current_pose, lidar)

        desired_theta = math.atan2(dy, dx)
        current_theta = current_pose.get("theta", 0)
        angle_err = (desired_theta - current_theta + math.pi) % (2 * math.pi) - math.pi
        linear = min(self.max_speed, target.speed) if abs(angle_err) < 0.5 else 0.1
        angular = max(-1.0, min(1.0, angle_err * 2.0))
        return {"linear": linear, "angular": angular, "mode": "planned", "target": str(target)}

    def clear_plan(self):
        self.current_trajectory = []
        self.trajectory_index = 0
