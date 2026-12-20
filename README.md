# Embedded Adaptive Open-Weights LLM Bot (Self-Improving)

A small, fully open-weights language model and robotics bot for embedded Linux (Raspberry Pi, ODROID XU4, BeagleBone, Jetson TX2).

## Key Features
- **Open weights from scratch**: Custom tiny decoder-only transformer. Starts with random initialization.
- **Hardware adaptive**: Scales model size based on detected RAM/GPU.
- **Uncertainty-aware + Grok fallback**: Queries Grok on low confidence and learns.
- **Self-improvement**: Can fine-tune its own weights on accumulated data, request Grok to improve its own code/architecture/training loop, and quickly re-train for new tasks.
- **Goal**: Reach high local performance so Grok is rarely needed for the trained domain, while remaining able to adapt rapidly.

## Self-Improvement Loop
1. Run interactive mode and use Grok for hard queries (data accumulates in `knowledge/examples.jsonl`).
2. Type `train` to fine-tune weights on local data (saves to `models/tiny_llm.pt`).
3. Type `improve` to let Grok propose better code for model/trainer (dry-run by default; review then apply).
4. Type `retrain <task description>` to quickly adapt to a new task by generating data via Grok then fine-tuning.

Success metric: local confidence stays high and Grok dependence drops for the target domain.

## Quick Start
```bash
git clone https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git
cd embedded-adaptive-llm-bot
pip install -r requirements.txt
export XAI_API_KEY=your_key   # required for learning & self-improvement
python agent.py
```

## Architecture Notes
- Byte-level encoding, pure PyTorch, RMSNorm + multi-head attention.
- Training is intentionally lightweight for embedded devices.
- Code changes are proposed via Grok and applied with backups for safety.

## License
MIT — fully open.
