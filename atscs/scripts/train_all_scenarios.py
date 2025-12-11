"""
Train on all scenarios with curriculum learning (A → B → C)

Usage:
    python -m atscs.scripts.train_all_scenarios --timesteps 100000
    python -m atscs.scripts.train_all_scenarios --timesteps 300000 --scenario-a 100000 --scenario-b 100000 --scenario-c 100000
"""

import argparse
import warnings
from pathlib import Path

# Suppress pkg_resources deprecation warning from pygame
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from wandb.integration.sb3 import WandbCallback

import wandb
from atscs.callbacks import (
  CurriculumLearningCallback,
  ScenarioCurriculumCallback,
  TrafficMetricsCallback,
)
from atscs.envs import TrafficEnv


def main():
  parser = argparse.ArgumentParser(
    description="Train RL agent on all scenarios with curriculum learning (A → B → C)"
  )
  parser.add_argument(
    "--timesteps",
    type=int,
    default=100_000,
    help="Total training timesteps (default: 100000)",
  )
  parser.add_argument(
    "--scenario-a",
    type=int,
    default=None,
    help="Timesteps for Scenario A (default: timesteps/3)",
  )
  parser.add_argument(
    "--scenario-b",
    type=int,
    default=None,
    help="Timesteps for Scenario B (default: timesteps/3)",
  )
  parser.add_argument(
    "--scenario-c",
    type=int,
    default=None,
    help="Timesteps for Scenario C (default: timesteps/3)",
  )
  parser.add_argument(
    "--low-traffic",
    type=float,
    default=0.003,
    help="Low traffic spawn rate (default: 0.003)",
  )
  parser.add_argument(
    "--medium-traffic",
    type=float,
    default=0.01,
    help="Medium traffic spawn rate (default: 0.01)",
  )
  parser.add_argument(
    "--heavy-traffic",
    type=float,
    default=0.02,
    help="Heavy traffic spawn rate (default: 0.02)",
  )
  parser.add_argument(
    "--project",
    type=str,
    default="traffic_control_rl",
    help="Wandb project name (default: traffic_control_rl)",
  )
  parser.add_argument(
    "--name",
    type=str,
    default=None,
    help="Wandb run name (default: auto-generated)",
  )

  args = parser.parse_args()

  # Calculate scenario timesteps
  if args.scenario_a is None:
    args.scenario_a = args.timesteps // 3
  if args.scenario_b is None:
    args.scenario_b = args.timesteps // 3
  if args.scenario_c is None:
    args.scenario_c = args.timesteps - args.scenario_a - args.scenario_b

  total_calculated = args.scenario_a + args.scenario_b + args.scenario_c
  if total_calculated != args.timesteps:
    print(
      f"Warning: Scenario timesteps ({total_calculated}) don't match total ({args.timesteps})"
    )
    print(
      f"Adjusting Scenario C to: {args.timesteps - args.scenario_a - args.scenario_b}"
    )
    args.scenario_c = args.timesteps - args.scenario_a - args.scenario_b

  run = wandb.init(
    project=args.project,
    name=args.name or f"all_scenarios_{args.timesteps}",
    config={
      "algorithm": "PPO",
      "total_timesteps": args.timesteps,
      "policy": "MlpPolicy",
      "scenario": "ALL",
      "scenario_a_timesteps": args.scenario_a,
      "scenario_b_timesteps": args.scenario_b,
      "scenario_c_timesteps": args.scenario_c,
      "low_traffic_rate": args.low_traffic,
      "medium_traffic_rate": args.medium_traffic,
      "heavy_traffic_rate": args.heavy_traffic,
      "curriculum_learning": True,
      "scenario_curriculum": True,
    },
    sync_tensorboard=True,
    monitor_gym=True,
    save_code=True,
  )

  # Start with Scenario A and low traffic for curriculum learning
  def make_env(scenario_name="A", spawn_rate=args.low_traffic):
    env = TrafficEnv(
      render_mode=None, spawn_rate=spawn_rate, scenario_name=scenario_name
    )
    return Monitor(env)

  env = DummyVecEnv([lambda: make_env(scenario_name="A", spawn_rate=args.low_traffic)])

  wandb_callback = WandbCallback(
    gradient_save_freq=1000,
    model_save_path=f"models/{run.id}",
    verbose=2,
  )
  traffic_callback = TrafficMetricsCallback()

  # Traffic curriculum learning: Gradually increase traffic difficulty
  # Use average timesteps per phase across all scenarios
  avg_timesteps_per_scenario = args.timesteps // 3
  timesteps_per_traffic_phase = avg_timesteps_per_scenario // 3
  curriculum_callback = CurriculumLearningCallback(
    env=env,
    low_traffic_rate=args.low_traffic,
    medium_traffic_rate=args.medium_traffic,
    heavy_traffic_rate=args.heavy_traffic,
    timesteps_per_phase=timesteps_per_traffic_phase,
    verbose=1,
  )

  # Scenario curriculum learning: Switch scenarios A → B → C
  scenario_curriculum_callback = ScenarioCurriculumCallback(
    env=env,
    scenario_a_timesteps=args.scenario_a,
    scenario_b_timesteps=args.scenario_b,
    scenario_c_timesteps=args.scenario_c,
    verbose=1,
  )

  callbacks = CallbackList(
    [
      wandb_callback,
      traffic_callback,
      curriculum_callback,
      scenario_curriculum_callback,
    ]
  )

  model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=f"runs/{run.id}",
  )

  print(f"Training all scenarios. View logs at: {run.url}")
  print(f"Total timesteps: {args.timesteps}")
  print("\nScenario Curriculum Schedule:")
  print(f"  Timesteps 0-{args.scenario_a}: Scenario A (Low → Medium → Heavy traffic)")
  print(
    f"  Timesteps {args.scenario_a}-{args.scenario_a + args.scenario_b}: Scenario B (Low → Medium → Heavy traffic)"
  )
  print(
    f"  Timesteps {args.scenario_a + args.scenario_b}-{args.timesteps}: Scenario C (Low → Medium → Heavy traffic)"
  )
  print()

  model.learn(total_timesteps=args.timesteps, callback=callbacks)

  run_name = args.name or f"all_scenarios_{args.timesteps}"
  model_dir = Path(f"models/all_scenarios_{run.id}")
  model_dir.mkdir(parents=True, exist_ok=True)

  # Save with run ID
  model_path = model_dir / "model"
  model.save(str(model_path))
  model_zip_path = Path(f"{model_path}.zip")

  # Save as final model for easy access
  final_model_path = f"final_model_all_{run.id}"
  model.save(final_model_path)

  # Also save as generic final if this is the latest
  model.save("final_model")

  # Log model as wandb artifact (if file exists)
  if model_zip_path.exists():
    artifact = wandb.Artifact(
      name=f"model_all_scenarios_{run.id}",
      type="model",
      description=f"PPO model trained on all scenarios (A→B→C) for {args.timesteps} timesteps",
      metadata={
        "scenario": "ALL",
        "timesteps": args.timesteps,
        "run_name": run_name,
        "scenario_a_timesteps": args.scenario_a,
        "scenario_b_timesteps": args.scenario_b,
        "scenario_c_timesteps": args.scenario_c,
      },
    )
    artifact.add_file(str(model_zip_path), name="model.zip")
    run.log_artifact(artifact)

  run.finish()

  print("\n✅ Training complete!")
  print(f"  Model saved to: {model_zip_path}")
  print(f"  Final model: {final_model_path}.zip")
  print(f"  Wandb artifact: model_all_scenarios_{run.id}")


if __name__ == "__main__":
  main()
