# Embedded Adaptive Open-Weights LLM Bot
## Self-Improving + Agentic (Temporal Planning)

Small open-weights model for embedded Linux (Raspberry Pi, ODROID, BeagleBone, Jetson TX2) that can:
- Run locally with hardware-scaled size
- Fall back to Grok on low confidence and learn
- Fine-tune its own weights
- Request code improvements from Grok
- **Act as an agent with temporal planning** (observe → plan → act) toward goals

### Agentic Mode (Physical AI step)
```
agent navigate to the door
agent speak the current battery level then move forward
```
The agent:
1. Observes hardware state
2. Generates a short sequential plan (local model or Grok)
3. Executes actions one by one via the hardware interface
4. Replans if needed

### Other Commands
- `train` — fine-tune on accumulated knowledge
- `improve` — Grok-assisted code/architecture improvement
- `retrain <task>` — quick adaptation to a new task

### Quick Start
```bash
git clone https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git
cd embedded-adaptive-llm-bot
pip install -r requirements.txt
export XAI_API_KEY=your_key
python agent.py
```

Hardware stubs are in `hardware/interface.py` — extend `observe()` and `execute()` for real sensors and motors.

MIT — fully open weights and code.
