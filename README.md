# Embedded Adaptive Open-Weights LLM Bot

Small open-weights decoder-only transformer for embedded Linux  
(Raspberry Pi, ODROID, BeagleBone, Jetson TX2) with:

- Hardware-adaptive model size
- Low-confidence fallback to Grok + learning
- On-device fine-tuning and self-improvement
- Agentic temporal planning
- Dedicated motion planner (reactive + planned)
- Optional scalable hard-drive memory (USB)

**Status**: Public, open weights (random init), MIT license.

## Quick Start
```bash
git clone https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git
cd embedded-adaptive-llm-bot
pip install -r requirements.txt
export XAI_API_KEY=your_key   # optional, for Grok fallback
python agent.py
```

## Commands
```
train
improve
retrain <task>
agent <goal>
```

## Key Modules
- `model.py` — TinyLLM (KV-cache, cached mask)
- `agent.py` — Main interactive bot
- `agentic.py` — Observe-plan-act loop
- `planning/motion_planner.py` — Reactive + planned motion
- `storage/harddrive.py` — Optional USB drive memory
- `hardware/interface.py` — Sensor/actuator bridge

Extend `HardwareInterface` for real drivers.
