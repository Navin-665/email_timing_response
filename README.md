# Neural Email Triage Agent

An intelligent, context-aware Reinforcement Learning (RL) agent that prioritizes and triages emails based on urgency, sender trust, temporal context, and current workload. It uses a custom Natural Language Processing (NLP) pipeline fused with a Double Deep Q-Network (DQN) for online adaptive decision making.

## Features

- **Double Deep Q-Network (DQN)**: Decision core trained via PyTorch with an adaptive replay buffer to handle complex, high-dimensional state vectors.
- **Context-Aware Temporal Decay**: Calculates real waiting times (from arrival to action) and intelligently pivots policy weights as emails grow stale. Priority-dependent thresholds guarantee responsiveness.
- **Session-Scoped Sender Memory**: Dynamically updates the "trust" factor of specific senders based on ongoing agent interactions using an exponential decay memory buffer.
- **Micro-NLP Extractor**: Extracts priority, urgency, and domain trust explicitly through heuristic term density to feed clean state vectors to the RL agent. 
- **OLED "Pro-Max" Dashboard**: Stunning, high-density glassmorphism UI offering live inference previews, Q-value action distributions, online learning epsilon telemetry, and historical episode tracking.

## Architecture & Logic Flow

1. **State Vector Representation**: 
   `[Priority, Sender_Importance, Waiting_Time, Workload, Time_Of_Day]`
2. **Double DQN Policy**: Maps continuous state dimensions to specific triage actions:
   * `Reply_Now` (Immediate attention required)
   * `Delay_Reply` (Follow-up needed, but not urgent)
   * `Mark_Important` (Waited too long, or needs manual review)
   * `Archive` (Low priority / Safe to ignore)
3. **Online Learning Loop**: Every decision fed through the UI incurs a gradient update step against the replay buffer. The agent literally learns and adapts to its environment continuously. Epsilon decay manages background exploration without surfacing suboptimal decisions to the UI.

## Getting Started

### Prerequisites

Ensure you have Python 3.10+ installed.

### Installation

1. Cleanly pull the repository.
2. Initialize and open a virtual environment:
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```
3. Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Running the App

Start the Flask inference server and Neural Dashboard:

```bash
python ui/web_ui.py
```

The application will launch on port `5000`. Navigate to `http://127.0.0.1:5000` to interact with the Neural Agent.

### Training the Agent from Scratch

If you wish to reset or train the DQN agent yourself, we've included the training harnesses:

1. **Local Training**: Run `python train_now.py`. 
2. **Colab / Remote**: Use the `train_colab.ipynb` notebook to export the base `dqn_weights.pt` file.

## Troubleshooting

- **Degenerate "Archive Always" policies**: If you retrain the agent and find it acts conservatively, review the penalty scalars in `environment/reward.py`. 
- **Q-Value Explosion**: The dashboard surfaces live Q-values. If values exceed 400+, the learning rate is likely mismatched or the buffer is over-fitting.
