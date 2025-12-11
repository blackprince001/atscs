# ATSCS Documentation

## Overview

ATSCS (Adaptive Traffic Signal Control System) is a reinforcement learning-based traffic signal control system that uses Proximal Policy Optimization (PPO) to manage traffic intersections. The system learns optimal traffic light timing strategies through simulation and can handle multiple scenarios from single intersections to complex grid networks.

## What Was Built

### Core Components

1. **Traffic Simulation Engine** (`atscs/core.py`)
   - Discrete-time physics simulation with realistic vehicle dynamics
   - Intelligent Driver Model (IDM) for car-following behavior
   - Lane-based traffic flow with vehicle spawning and despawning
   - Intersection management with phase-based traffic light control

2. **Reinforcement Learning Environment** (`atscs/envs.py`)
   - Gymnasium-compatible environment for RL training
   - Multi-component reward system balancing throughput, delay, and queue management
   - Fixed-size observation space for consistent learning across scenarios
   - Support for three distinct traffic scenarios

3. **Traffic Scenarios**
   - **Scenario A**: Single 4-way intersection (baseline/validation)
   - **Scenario B**: Two intersections connected by arterial road (coordination challenge)
   - **Scenario C**: 2x2 grid with 4 intersections (network-level optimization)

4. **Visualization System** (`atscs/renderer.py`)
   - Real-time Pygame-based rendering
   - Auto-scaling viewport for different scenario sizes
   - Color-coded vehicle states (moving, stopped, slow)
   - Traffic light visualization

5. **Training Infrastructure**
   - Curriculum learning with progressive traffic density
   - Wandb integration for experiment tracking
   - Model versioning and artifact management
   - Comprehensive metrics logging

## Why It Was Built This Way

### Design Decisions

1. **Hybrid Reward System**
   - Combines queue length penalties with delay change rewards
   - Prevents the agent from simply minimizing queues at the cost of throughput
   - Encourages proactive traffic management

2. **Queue Constraints**
   - Minimum and maximum queue limits per lane
   - Ensures realistic traffic flow regardless of spawn rate
   - Prevents unrealistic scenarios (no traffic or infinite queues)

3. **Random Vehicle Speeds**
   - Vehicles spawn with random speeds within a narrow range
   - Mimics real-world variation while maintaining traffic rule compliance
   - Adds realism to the simulation

4. **Phase Timing Rewards**
   - Rewards for maintaining green lights in an ideal time window
   - Penalties for switching too early (safety) or too late (starvation)
   - Encourages efficient phase management

5. **Scenario-Specific Logic**
   - **Scenario B**: Automatic coordination between intersections (10s delay)
   - **Scenario C**: Gridlock detection and prevention
   - Each scenario tests different aspects of traffic management

6. **Fixed Observation Space**
   - All scenarios use the same observation size (20 values)
   - Enables curriculum learning across scenarios
   - Simplifies model transfer between scenarios

## How to Use the System

### Installation

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### Training

#### Single Scenario Training

```bash
# Train on Scenario A (single intersection)
python -m atscs.scripts.train_scenario_a --timesteps 100000

# Train on Scenario B (arterial road)
python -m atscs.scripts.train_scenario_b --timesteps 150000

# Train on Scenario C (2x2 grid)
python -m atscs.scripts.train_scenario_c --timesteps 200000
```

#### Curriculum Learning (All Scenarios)

```bash
# Train on all scenarios progressively (A → B → C)
python -m atscs.scripts.train_all_scenarios --timesteps 300000

# Custom timesteps per scenario
python -m atscs.scripts.train_all_scenarios \
  --timesteps 300000 \
  --scenario-a 50000 \
  --scenario-b 100000 \
  --scenario-c 150000
```

#### Training Options

All training scripts support these options:

- `--timesteps`: Total training timesteps (default: 100000)
- `--spawn-rate`: Fixed spawn rate (overrides curriculum if set)
- `--low-traffic`: Low traffic spawn rate (default: 0.003)
- `--medium-traffic`: Medium traffic spawn rate (default: 0.01)
- `--heavy-traffic`: Heavy traffic spawn rate (default: 0.02)
- `--no-curriculum`: Disable curriculum learning (use fixed spawn rate)
- `--project`: Wandb project name (default: traffic_control_rl)
- `--name`: Wandb run name (default: auto-generated)

### Evaluation

```bash
# Evaluate latest model for a scenario
python -m atscs.scripts.evaluate --scenario A

# Evaluate specific run
python -m atscs.scripts.evaluate --scenario B --run-name abc123xyz

# List all available models
python -m atscs.scripts.evaluate --list-models

# Control evaluation speed
python -m atscs.scripts.evaluate --scenario A --speed 0.5  # Half speed
python -m atscs.scripts.evaluate --scenario A --speed 2.0  # Double speed

# Custom episode length
python -m atscs.scripts.evaluate --scenario A --max-steps 10000
```

**Evaluation Controls:**

- `ESC` or close window: Stop evaluation
- Simulation runs at configurable speed (default: maximum, matches training)

## Configuration

### Reward System Configuration

Edit `atscs/config.py` to adjust reward weights:

```python
# Core reward components
REWARD_QUEUE_WEIGHT = 0.1          # Queue length penalty weight
REWARD_DELAY_WEIGHT = 1.0          # Delay change reward weight
REWARD_USE_HYBRID = True           # Enable hybrid reward system

# Throughput and efficiency
REWARD_THROUGHPUT_WEIGHT = 0.5     # Reward per vehicle that exits
REWARD_EFFICIENCY_BONUS = 1.0      # Bonus for maintaining good queue levels

# Queue constraints
MIN_QUEUE_PER_LANE = 0             # Minimum acceptable queue
MAX_QUEUE_PER_LANE = 3             # Maximum acceptable queue per lane
REWARD_QUEUE_VIOLATION_PENALTY = 1.0  # Penalty when queue exceeds max

# Phase timing
MIN_GREEN_TIME = 5.0               # Minimum green time (safety)
MAX_GREEN_TIME = 60.0              # Maximum green time (prevents starvation)
IDEAL_GREEN_TIME = 15.0            # Ideal green time window
REWARD_PHASE_TIMING_WEIGHT = 0.5   # Phase timing reward weight
REWARD_PHASE_TIMING_BASE = 0.5     # Base reward for ideal timing
REWARD_EARLY_SWITCH_PENALTY = 2.0  # Penalty for switching too early
REWARD_LONG_GREEN_PENALTY = 0.1    # Penalty per second for long green (no traffic)

# Scenario-specific
REWARD_COORDINATION_WEIGHT = 0.1    # Reward for arterial coordination (Scenario B)
REWARD_GRIDLOCK_PENALTY = 5.0      # Penalty for gridlock (Scenario C)
```

### Simulation Configuration

```python
# Physics
DT = 0.1                            # Simulation timestep (seconds)
MAX_SPEED = 7.0                     # Maximum vehicle speed (m/s, ~32 km/h)
MIN_SPAWN_SPEED = 5.5               # Minimum spawn speed (m/s)
MAX_SPAWN_SPEED = 7.0               # Maximum spawn speed (m/s)

# IDM Car Following Model
IDM_A = 1.5                         # Max acceleration (m/s²)
IDM_B = 2.5                         # Max deceleration (m/s²)
IDM_T = 1.0                         # Time headway (s)
IDM_S0 = 2.0                        # Minimum gap (m)
IDM_DELTA = 4.0                     # Exponent

# Rendering
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
FPS = 10                            # Rendering FPS
```

## Training with Different Configurations

### Example 1: High Throughput Focus

Increase throughput reward and reduce queue penalties:

```python
# In atscs/config.py
REWARD_THROUGHPUT_WEIGHT = 1.0      # Increased from 0.5
REWARD_QUEUE_WEIGHT = 0.05          # Reduced from 0.1
```

### Example 2: Queue Management Focus

Emphasize queue control:

```python
REWARD_QUEUE_WEIGHT = 0.2           # Increased from 0.1
MAX_QUEUE_PER_LANE = 2              # Reduced from 3
REWARD_QUEUE_VIOLATION_PENALTY = 2.0  # Increased from 1.0
```

### Example 3: Aggressive Phase Switching

Allow faster phase changes:

```python
MIN_GREEN_TIME = 3.0                 # Reduced from 5.0
IDEAL_GREEN_TIME = 10.0             # Reduced from 15.0
REWARD_EARLY_SWITCH_PENALTY = 1.0   # Reduced from 2.0
```

### Example 4: Conservative Phase Management

Encourage longer green phases:

```python
MIN_GREEN_TIME = 10.0                # Increased from 5.0
IDEAL_GREEN_TIME = 20.0             # Increased from 15.0
REWARD_LONG_GREEN_PENALTY = 0.05    # Reduced from 0.1
```

## System Architecture

### Observation Space

Fixed-size vector (20 values) containing:

- Queue lengths for each direction (North, South, East, West) per intersection
- Current phase index (normalized) per intersection
- Padded with zeros for scenarios with fewer intersections

### Action Space

Discrete actions:

- `0`: Keep current phase
- `1`: Switch to next phase

### Reward Components

1. **Throughput Reward**: Positive reward for each vehicle that successfully exits
2. **Delay Change**: Reward based on reduction in cumulative delay
3. **Queue Penalty**: Negative reward proportional to queue lengths
4. **Queue Violation Penalty**: Additional penalty when queues exceed maximum
5. **Phase Timing Reward**: Reward for maintaining green in ideal time window
6. **Early Switch Penalty**: Penalty for switching before minimum green time
7. **Long Green Penalty**: Penalty for keeping green too long with no traffic
8. **Efficiency Bonus**: Bonus when all queues are within acceptable limits
9. **Coordination Reward** (Scenario B): Reward for vehicles on arterial road
10. **Gridlock Penalty** (Scenario C): Large penalty for detected gridlock

### Training Process

1. **Environment Setup**: Create TrafficEnv with specified scenario and spawn rate
2. **Model Initialization**: PPO agent with default hyperparameters
3. **Curriculum Learning**: Gradually increase traffic density over time
4. **Metrics Logging**: Track rewards, queues, delays, and phase durations
5. **Model Saving**: Save checkpoints and final models to disk and Wandb

## Model Management

### Model Storage

Models are saved in:

- `models/scenario_{name}_{run_id}/model.zip`: Versioned models by scenario
- `final_model_scenario_{name}.zip`: Latest model for each scenario
- Wandb artifacts: Cloud storage with versioning

### Loading Models

```python
from stable_baselines3 import PPO
from atscs.envs import TrafficEnv

# Create environment
env = TrafficEnv(render_mode=None, scenario_name="A")

# Load model
model = PPO.load("models/scenario_a_abc123/model.zip", env=env)
```

## Troubleshooting

### Model Not Learning

- Check reward scales: Ensure rewards are balanced (not dominated by one component)
- Adjust learning rate: Default PPO learning rate may need tuning
- Increase training time: Complex scenarios may need more timesteps
- Verify observation: Check that observations are being generated correctly

### Poor Performance

- Review reward configuration: May need to adjust weights for your use case
- Check traffic spawn rates: Too high/low can make learning difficult
- Verify scenario setup: Ensure lanes and intersections are connected correctly
- Monitor metrics: Use Wandb to track training progress

### Evaluation Issues

- Ensure model matches scenario: Don't evaluate Scenario A model on Scenario B
- Check coordination logic: Scenario B requires special coordination handling
- Verify reset logic: Episodes should reset after max_steps

## Advanced Usage

### Custom Scenarios

Create new scenarios by implementing a scenario creation function:

```python
def create_scenario_d():
    sim = TrafficSim()
    # ... create lanes and intersections ...
    return sim
```

Register in `atscs/scenarios/__init__.py`:

```python
SCENARIOS = {
    "A": create_scenario_a,
    "B": create_scenario_b,
    "C": create_scenario_c,
    "D": create_scenario_d,  # New scenario
}
```

### Custom Reward Functions

Modify `atscs/envs.py` `step()` method to add custom reward components:

```python
# In TrafficEnv.step()
custom_reward = calculate_custom_reward(self.sim)
reward += custom_reward
```

### Integration with Other RL Algorithms

The environment is Gymnasium-compatible, so it works with any RL algorithm:

```python
from stable_baselines3 import DQN, A2C, SAC

# Use with DQN
model = DQN("MlpPolicy", env)

# Use with A2C
model = A2C("MlpPolicy", env)

# Use with SAC
model = SAC("MlpPolicy", env)
```

## References

- **PPO Algorithm**: [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)
- **IDM Model**: [Intelligent Driver Model](https://en.wikipedia.org/wiki/Intelligent_driver_model)
- **Gymnasium**: [Gymnasium Documentation](https://gymnasium.farama.org/)
- **Stable-Baselines3**: [SB3 Documentation](https://stable-baselines3.readthedocs.io/)

## License

See project license file for details.
