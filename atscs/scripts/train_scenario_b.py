"""
Train on Scenario B: Arterial Road (Green Wave)

Usage:
    python -m atscs.scripts.train_scenario_b --timesteps 100000
    python -m atscs.scripts.train_scenario_b --timesteps 50000 --spawn-rate 0.01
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
from atscs.callbacks import CurriculumLearningCallback, TrafficMetricsCallback
from atscs.envs import TrafficEnv


def main():
  parser = argparse.ArgumentParser(
    description="Train RL agent on Scenario B (Arterial Road with 2 intersections)"
  )
  parser.add_argument(
    "--timesteps",
    type=int,
    default=100_000,
    help="Total training timesteps (default: 100000)",
  )
  parser.add_argument(
    "--spawn-rate",
    type=float,
    default=None,
    help="Fixed spawn rate (overrides curriculum learning if set)",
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
    "--no-curriculum",
    action="store_true",
    help="Disable curriculum learning (use fixed spawn rate)",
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

  # Determine spawn rate strategy
  use_curriculum = not args.no_curriculum and args.spawn_rate is None
  if args.spawn_rate is not None:
    fixed_spawn_rate = args.spawn_rate
  else:
    fixed_spawn_rate = args.low_traffic

  run = wandb.init(
    project=args.project,
    name=args.name or f"scenario_b_{args.timesteps}",
    config={
      "algorithm": "PPO",
      "total_timesteps": args.timesteps,
      "policy": "MlpPolicy",
      "scenario": "B",
      "low_traffic_rate": args.low_traffic,
      "medium_traffic_rate": args.medium_traffic,
      "heavy_traffic_rate": args.heavy_traffic,
      "curriculum_learning": use_curriculum,
      "fixed_spawn_rate": fixed_spawn_rate if not use_curriculum else None,
    },
    sync_tensorboard=True,
    monitor_gym=True,
    save_code=True,
  )

  def make_env(spawn_rate=fixed_spawn_rate):
    env = TrafficEnv(render_mode=None, spawn_rate=spawn_rate, scenario_name="B")
    return Monitor(env)

  env = DummyVecEnv([lambda: make_env(spawn_rate=fixed_spawn_rate)])

  wandb_callback = WandbCallback(
    gradient_save_freq=1000,
    model_save_path=f"models/{run.id}",
    verbose=2,
  )
  traffic_callback = TrafficMetricsCallback()

  callbacks = [wandb_callback, traffic_callback]

  # Add curriculum learning if enabled
  if use_curriculum:
    timesteps_per_phase = args.timesteps // 3
    curriculum_callback = CurriculumLearningCallback(
      env=env,
      low_traffic_rate=args.low_traffic,
      medium_traffic_rate=args.medium_traffic,
      heavy_traffic_rate=args.heavy_traffic,
      timesteps_per_phase=timesteps_per_phase,
      verbose=1,
    )
    callbacks.append(curriculum_callback)

  callbacks = CallbackList(callbacks)

  model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=f"runs/{run.id}",
  )

  print(f"Training Scenario B (Arterial Road). View logs at: {run.url}")
  print(f"Total timesteps: {args.timesteps}")
  if use_curriculum:
    timesteps_per_phase = args.timesteps // 3
    print("\nCurriculum Learning Schedule:")
    print(
      f"  Timesteps 0-{timesteps_per_phase}: Low traffic (spawn_rate={args.low_traffic})"
    )
    print(
      f"  Timesteps {timesteps_per_phase}-{2 * timesteps_per_phase}: Medium traffic (spawn_rate={args.medium_traffic})"
    )
    print(
      f"  Timesteps {2 * timesteps_per_phase}-{args.timesteps}: Heavy traffic (spawn_rate={args.heavy_traffic})"
    )
  else:
    print(f"\nFixed spawn rate: {fixed_spawn_rate}")
  print()

  model.learn(total_timesteps=args.timesteps, callback=callbacks)

  run_name = args.name or f"scenario_b_{args.timesteps}"
  model_dir = Path(f"models/scenario_b_{run.id}")
  model_dir.mkdir(parents=True, exist_ok=True)

  # Save with run ID
  model_path = model_dir / "model"
  model.save(str(model_path))
  model_zip_path = Path(f"{model_path}.zip")

  # Save as final model for easy access
  final_model_path = f"final_model_scenario_b_{run.id}"
  model.save(final_model_path)

  # Also save as generic final if this is the latest
  model.save("final_model_scenario_b")

  # Log model as wandb artifact (if file exists)
  if model_zip_path.exists():
    artifact = wandb.Artifact(
      name=f"model_scenario_b_{run.id}",
      type="model",
      description=f"PPO model trained on Scenario B for {args.timesteps} timesteps",
      metadata={
        "scenario": "B",
        "timesteps": args.timesteps,
        "run_name": run_name,
        "curriculum_learning": use_curriculum,
        "spawn_rate": fixed_spawn_rate if not use_curriculum else None,
      },
    )
    artifact.add_file(str(model_zip_path), name="model.zip")
    run.log_artifact(artifact)

  run.finish()

  print("\n✅ Training complete!")
  print(f"  Model saved to: {model_zip_path}")
  print(f"  Final model: {final_model_path}.zip")
  print(f"  Wandb artifact: model_scenario_b_{run.id}")


if __name__ == "__main__":
  main()
