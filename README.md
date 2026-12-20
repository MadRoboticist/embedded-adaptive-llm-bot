# Embedded Adaptive Open-Weights LLM Bot
## Self-Improving + Agentic + Motion Planning + Optional Hard-Drive Memory

Small open-weights model for embedded Linux with:

- Hardware-adaptive local LLM (random init, learns from Grok)
- Self-improvement (weights + code via Grok)
- Agentic temporal planning (observe → plan → act)
- **Dedicated motion/trajectory planner** (reactive obstacle avoidance + planned trajectories)
- **Optional hard-drive memory** (auto-detects USB drives, scales storage limits to free space)

### Motion Planning
The motion planner (`planning/motion_planner.py`) provides:
- Reactive layer: immediate LiDAR-based avoidance
- Planned layer: simple goal-directed trajectories (easy to replace with A*, RRT, or a learned expert)
- Combined `next_command()` that prefers reactive when needed

### Hard-Drive Memory
`storage/harddrive.py`:
- Auto-detects writable external drives (≥1 GB free)
- Tiers: small / medium / large → different limits on knowledge, trajectories, maps
- All functions are no-ops if no drive is present
- Stores trajectories, extra knowledge, future maps/checkpoints

### Commands
```
agent navigate to the charging station
train
improve
retrain obstacle avoidance
```

### Quick Start
```bash
git clone https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git
cd embedded-adaptive-llm-bot
pip install -r requirements.txt
export XAI_API_KEY=your_key
python agent.py
```

Extend `hardware/interface.py` for real sensors/actuators.  
Plug in a USB hard-drive and the bot will automatically use it for larger memory.

MIT — fully open.
