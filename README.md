# Embedded Adaptive Open-Weights LLM Bot

A small, fully open-weights language model and robotics bot designed for embedded Linux systems (Raspberry Pi B / modern Pis, ODROID XU4, BeagleBone, Jetson TX2).

## Key Features
- **Open weights from scratch**: Custom tiny decoder-only transformer. Weights are randomly initialized (no pretrained proprietary models).
- **Hardware adaptive**: Automatically detects RAM, CPU cores, and GPU (CUDA) and scales model size (layers, embedding dim) accordingly.
- **Uncertainty-aware**: Generates responses while tracking token-level confidence (entropy / mean log-probability). On low confidence, queries a larger model (Grok via xAI API) and uses the answer to learn.
- **Learning**: Stores high-quality Q&A pairs from Grok and supports on-device or offline fine-tuning of the small model.
- **Sensor & actuator ready**: Modular interfaces for LiDAR, cameras, IMU, GPS, microphones, motors, speakers, and displays.
- **Embedded focused**: Pure PyTorch (CPU or CUDA), lightweight dependencies, runs on ARM Linux.

## Supported Hardware (approximate)
| Platform          | Typical RAM | GPU     | Suggested model size |
|-------------------|-------------|---------|----------------------|
| Raspberry Pi B    | 512 MB      | No      | Micro (~100k-500k params) |
| ODROID XU4        | 2 GB        | No      | Tiny (~1-5M) |
| BeagleBone        | 512 MB-1 GB | No      | Micro/Tiny |
| Jetson TX2        | 8 GB        | Pascal  | Small (~10-50M) |
| Modern Pi 4/5     | 2-8 GB      | No      | Tiny/Small |

## Quick Start
1. Clone this repo on your embedded device.
2. Install dependencies: `pip install -r requirements.txt` (PyTorch for ARM available via official wheels or JetPack).
3. Set `XAI_API_KEY` environment variable if you want Grok fallback.
4. Run: `python agent.py`

The model starts with random weights. It will frequently query Grok until it accumulates enough training data and is fine-tuned.

## Architecture
- Decoder-only transformer with RMSNorm, multi-head attention.
- Byte-level tokenizer (vocab=256) to minimize dependencies.
- Confidence = average negative log-prob of generated tokens.
- Knowledge base: JSONL of (prompt, response) pairs for few-shot or training.

## Learning Loop
1. User / sensor query arrives.
2. Small model generates answer + confidence.
3. If confidence < threshold → query Grok, store pair, optionally trigger short gradient step.
4. Periodically (or on stronger host) run full fine-tune on accumulated data and update weights.

## Hardware Integration
See `hardware/` for stubs. Extend with ROS 2, pigpio, OpenCV, gpsd, etc.

## License
MIT — fully open weights and code.
