# ATSCS Commands Reference

Complete reference for all available commands in the traffic control RL system.

## Table of Contents

- [Training Commands](#training-commands)
- [Evaluation Commands](#evaluation-commands)
- [Testing Commands](#testing-commands)
- [Model Management](#model-management)

---

## Training Commands

### Train on Scenario A (Single Intersection)

```bash
# Basic training with default settings
python -m atscs.scripts.train_scenario_a

# Custom timesteps
python -m atscs.scripts.train_scenario_a --timesteps 200000

# Fixed spawn rate (no curriculum learning)
python -m atscs.scripts.train_scenario_a --timesteps 100000 --spawn-rate 0.01 --no-curriculum

# Custom traffic rates for curriculum
python -m atscs.scripts.train_scenario_a --timesteps 150000 --low-traffic 0.005 --medium-traffic 0.015 --heavy-traffic 0.025

# Custom run name and wandb project
python -m atscs.scripts.train_scenario_a --timesteps 100000 --name "baseline_v1" --project "my_traffic_project"
```

**Options:**

- `--timesteps`: Total training timesteps (default: 100000)
- `--spawn-rate`: Fixed spawn rate, overrides curriculum if set
- `--low-traffic`: Low traffic spawn rate (default: 0.03)
- `--medium-traffic`: Medium traffic spawn rate (default: 0.075)
- `--heavy-traffic`: Heavy traffic spawn rate (default: 0.2)
- `--no-curriculum`: Disable curriculum learning
- `--project`: Wandb project name (default: traffic_control_rl)
- `--name`: Wandb run name (default: auto-generated)

---

### Train on Scenario B (Arterial Road)

```bash
# Basic training
python -m atscs.scripts.train_scenario_b

# Custom timesteps
python -m atscs.scripts.train_scenario_b --timesteps 200000

# Fixed spawn rate
python -m atscs.scripts.train_scenario_b --timesteps 100000 --spawn-rate 0.01 --no-curriculum

# Custom run name
python -m atscs.scripts.train_scenario_b --timesteps 150000 --name "arterial_baseline"
```

**Options:** Same as Scenario A

---

### Train on Scenario C (2x2 Grid)

```bash
# Basic training
python -m atscs.scripts.train_scenario_c

# Custom timesteps
python -m atscs.scripts.train_scenario_c --timesteps 200000

# Fixed spawn rate
python -m atscs.scripts.train_scenario_c --timesteps 100000 --spawn-rate 0.01 --no-curriculum

# Custom run name
python -m atscs.scripts.train_scenario_c --timesteps 150000 --name "grid_baseline"
```

**Options:** Same as Scenario A

---

### Train on All Scenarios (Curriculum: A → B → C)

```bash
# Basic training with default timesteps (equal split)
python -m atscs.scripts.train_all_scenarios

# Custom total timesteps
python -m atscs.scripts.train_all_scenarios --timesteps 300000

# Custom timesteps per scenario
python -m atscs.scripts.train_all_scenarios --timesteps 300000 --scenario-a 50000 --scenario-b 100000 --scenario-c 150000

# Custom traffic rates
python -m atscs.scripts.train_all_scenarios --timesteps 300000 --low-traffic 0.005 --medium-traffic 0.015 --heavy-traffic 0.025

# Custom run name
python -m atscs.scripts.train_all_scenarios --timesteps 300000 --name "full_curriculum_v1"
```

**Options:**

- `--timesteps`: Total training timesteps (default: 100000)
- `--scenario-a`: Timesteps for Scenario A (default: timesteps/3)
- `--scenario-b`: Timesteps for Scenario B (default: timesteps/3)
- `--scenario-c`: Timesteps for Scenario C (default: remaining timesteps)
- `--low-traffic`: Low traffic spawn rate (default: 0.003)
- `--medium-traffic`: Medium traffic spawn rate (default: 0.01)
- `--heavy-traffic`: Heavy traffic spawn rate (default: 0.02)
- `--project`: Wandb project name (default: traffic_control_rl)
- `--name`: Wandb run name (default: auto-generated)

---

## Evaluation Commands

### Evaluate Model

```bash
# Evaluate latest model for Scenario A
python -m atscs.scripts.evaluate --scenario A

# Evaluate latest model for Scenario B
python -m atscs.scripts.evaluate --scenario B

# Evaluate latest model for Scenario C
python -m atscs.scripts.evaluate --scenario C

# Evaluate specific run's model
python -m atscs.scripts.evaluate --scenario A --run-name abc123xyz

# List all available models
python -m atscs.scripts.evaluate --list-models
```

**Options:**

- `--scenario`: Scenario to evaluate - "A", "B", or "C" (default: "A")
- `--run-name`: Specific run name/ID to load model from (default: latest)
- `--list-models`: List all available models and exit

**Controls:**

- `ESC` or close window: Stop evaluation
- The simulation runs at 20 FPS for human-readable visualization

---

## Testing Commands

### Run All Tests

```bash
# Run all scenario tests
python tests/test_scenario_a.py
python tests/test_scenario_b.py
python tests/test_scenario_c.py
python tests/test_all_scenarios.py

# Or use pytest if available
pytest tests/ -v
```

### Test Simple Traffic (Visual Test)

```bash
# Run the simple traffic visualization test
python tests/test_simple_traffic.py
```

---

## Model Management

### List Available Models

```bash
# Using evaluate script
python -m atscs.scripts.evaluate --list-models

# Or programmatically
python -c "from atscs.scripts.model_utils import list_available_models; import json; print(json.dumps(list_available_models(), indent=2, default=str))"
```

### Model File Locations

Models are saved in the following locations:

**By Scenario:**

- `models/scenario_a_{run_id}/model.zip`
- `models/scenario_b_{run_id}/model.zip`
- `models/scenario_c_{run_id}/model.zip`
- `models/all_scenarios_{run_id}/model.zip`

**Final Models (Latest):**

- `final_model_scenario_a.zip`
- `final_model_scenario_b.zip`
- `final_model_scenario_c.zip`
- `final_model.zip`

**Named Final Models:**

- `final_model_scenario_a_{run_id}.zip`
- `final_model_scenario_b_{run_id}.zip`
- `final_model_scenario_c_{run_id}.zip`
- `final_model_all_{run_id}.zip`

---

## Common Workflows

### Workflow 1: Train and Evaluate Single Scenario

```bash
# 1. Train on Scenario A
python -m atscs.scripts.train_scenario_a --timesteps 100000 --name "scenario_a_baseline"

# 2. Evaluate the trained model
python -m atscs.scripts.evaluate --scenario A --run-name scenario_a_baseline
```

### Workflow 2: Full Curriculum Training

```bash
# 1. Train on all scenarios with curriculum
python -m atscs.scripts.train_all_scenarios --timesteps 300000 --name "full_curriculum"

# 2. Evaluate on each scenario
python -m atscs.scripts.evaluate --scenario A --run-name full_curriculum
python -m atscs.scripts.evaluate --scenario B --run-name full_curriculum
python -m atscs.scripts.evaluate --scenario C --run-name full_curriculum
```

### Workflow 3: Compare Different Runs

```bash
# 1. Train multiple runs
python -m atscs.scripts.train_scenario_a --timesteps 100000 --name "run_1"
python -m atscs.scripts.train_scenario_a --timesteps 100000 --name "run_2" --spawn-rate 0.015 --no-curriculum

# 2. List available models
python -m atscs.scripts.evaluate --list-models

# 3. Evaluate each run
python -m atscs.scripts.evaluate --scenario A --run-name run_1
python -m atscs.scripts.evaluate --scenario A --run-name run_2
```

---

## Environment Variables

The system respects the following environment variables:

- `PYTHONWARNINGS`: Used to suppress pygame warnings
- Wandb configuration (via `wandb login` or environment variables)

---

## Configuration Files

### Reward System Configuration

Edit `atscs/config.py` to adjust reward weights:

```python
REWARD_QUEUE_WEIGHT = 0.1      # Weight for queue length penalty
REWARD_DELAY_WEIGHT = 1.0      # Weight for delay change reward
REWARD_USE_HYBRID = True       # Enable/disable hybrid reward system
```

### Simulation Configuration

Edit `atscs/config.py` to adjust simulation parameters:

```python
FPS = 10                        # Rendering FPS
DT = 0.1                        # Simulation timestep (s)
MAX_SPEED = 7.0                 # Maximum vehicle speed (m/s)
SPAWN_RATE = 0.01               # Default spawn rate
```

---

## Troubleshooting

### Model Not Found

If evaluation can't find a model:

```bash
# List all available models
python -m atscs.scripts.evaluate --list-models

# Check if model exists
ls -la models/scenario_a_*/
ls -la final_model*.zip
```

### Import Errors

If you encounter import errors:

```bash
# Make sure you're in the project root
cd /path/to/ATSCS

# Install dependencies
pip install -e .

# Or use uv
uv sync
```

### Wandb Issues

If wandb artifacts aren't uploading:

```bash
# Check wandb login
wandb login

# Check wandb status
wandb status
```

---

## Quick Reference

| Command | Description |
|---------|-------------|
| `train_scenario_a` | Train on single intersection |
| `train_scenario_b` | Train on arterial road |
| `train_scenario_c` | Train on 2x2 grid |
| `train_all_scenarios` | Train on all scenarios (curriculum) |
| `evaluate --scenario X` | Evaluate model for scenario X |
| `evaluate --list-models` | List all available models |
| `evaluate --scenario X --run-name Y` | Evaluate specific run |

---

## Examples

### Example 1: Quick Training and Evaluation

```bash
# Train for 50k timesteps
python -m atscs.scripts.train_scenario_a --timesteps 50000

# Evaluate immediately
python -m atscs.scripts.evaluate --scenario A
```

### Example 2: Long Training Run

```bash
# Train for 500k timesteps with custom name
python -m atscs.scripts.train_scenario_a \
  --timesteps 500000 \
  --name "long_training_v1" \
  --project "traffic_control_experiments"
```

### Example 3: Compare Fixed vs Curriculum

```bash
# Train with curriculum
python -m atscs.scripts.train_scenario_a --timesteps 100000 --name "with_curriculum"

# Train without curriculum
python -m atscs.scripts.train_scenario_a \
  --timesteps 100000 \
  --name "no_curriculum" \
  --spawn-rate 0.01 \
  --no-curriculum

# Evaluate both
python -m atscs.scripts.evaluate --scenario A --run-name with_curriculum
python -m atscs.scripts.evaluate --scenario A --run-name no_curriculum
```

---

For more information, see the main README.md file.
