# ATSCS: Adaptive Traffic Signal Control System

Reinforcement Learning-based traffic signal control system for managing intersections using PPO (Proximal Policy Optimization).

## Quick Start

```bash
# Train on Scenario A (single intersection)
python -m atscs.scripts.train_scenario_a --timesteps 100000

# Evaluate the trained model
python -m atscs.scripts.evaluate --scenario A

# List all available models
python -m atscs.scripts.evaluate --list-models
```

## Documentation

- **[DOCUMENTATION.md](DOCUMENTATION.md)** - Comprehensive system documentation covering what was built, why design decisions were made, and how to use and configure the system
- **[COMMANDS.md](COMMANDS.md)** - Complete command reference with examples and all available options

## Features

- **Multiple Scenarios**: Single intersection, arterial road, and 2x2 grid
- **Curriculum Learning**: Progressive training from simple to complex scenarios (A → B → C)
- **Hybrid Reward System**: Combines queue length penalty and delay change reward
- **Wandb Integration**: Model versioning, experiment tracking, and artifact logging
- **Flexible Model Management**: Easy model discovery and loading by scenario or run name
- **Human-Readable Visualization**: 20 FPS rendering for evaluation and testing

## Scenarios

- **Scenario A**: Single intersection (baseline/unit test)
- **Scenario B**: Arterial road with 2 intersections (green wave coordination)
- **Scenario C**: 2x2 grid with 4 intersections (network-level optimization)

## Installation

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```
