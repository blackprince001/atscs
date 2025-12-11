import argparse
import os
import warnings

# Suppress pkg_resources deprecation warning BEFORE importing pygame
# Set environment variable to suppress the warning at import time
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

from pathlib import Path

import numpy as np
import pygame
from stable_baselines3 import PPO

from atscs.config import DT
from atscs.renderer import TrafficRenderer
from atscs.scenarios import get_scenario, spawn_traffic

# Import model utilities
try:
  from atscs.scripts.model_utils import get_model_path, list_available_models
except ImportError:
  # Fallback for direct script execution
  import sys

  sys.path.insert(0, str(Path(__file__).parent))
  from atscs.scripts.model_utils import get_model_path, list_available_models

# Human-readable FPS for visualization (similar to test_simple_traffic.py)
VISUALIZATION_FPS = 20

# RL step configuration (matches TrafficEnv)
PHYSICS_TICKS_PER_RL_STEP = 50  # Number of physics ticks per RL decision
SPAWN_RATE = 0.01  # Vehicle spawn rate per tick per lane

# Speed multiplier for evaluation (1.0 = real-time, >1.0 = faster)
# Set to None to run as fast as possible (like training)
SPEED_MULTIPLIER = None  # None = max speed, or set to 1.0, 2.0, etc.


def find_latest_model(scenario_name=None, run_name=None):
  """
  Find the most recently saved model.

  Args:
    scenario_name: "A", "B", "C", or None for all scenarios
    run_name: Specific run name/ID, or None for latest

  Returns:
    Path to model file, or None if not found
  """
  return get_model_path(scenario_name=scenario_name, run_name=run_name)


def get_observation(sim, scenario_name="A"):
  """
  Extract observation from simulation (same format as TrafficEnv._get_obs).
  Returns: Fixed-size observation array (20 values max)
  """
  from atscs.scenarios import get_max_observation_size

  max_obs_size = get_max_observation_size()
  obs = []

  # Extract observations for each intersection
  for intersection in sim.intersections:
    # Get queue lengths for each direction
    # Order: North, South, East, West
    direction_patterns = [
      ("n_south", "north"),  # Northbound
      ("s_north", "south"),  # Southbound
      ("e_west", "east"),  # Eastbound
      ("w_east", "west"),  # Westbound
    ]

    for pattern, _ in direction_patterns:
      found = False
      # Search intersection's lane_map for matching lane
      for lane_name, lane in intersection.lane_map.items():
        if pattern in lane_name.lower():
          q = sum(1 for v in lane.vehicles if v.speed < 1.0)
          obs.append(min(q / 20.0, 1.0))
          found = True
          break

      if not found:
        # If not found in lane_map, search all lanes (fallback)
        for lane in sim.lanes:
          if pattern in lane.name.lower() and "_in" in lane.name:
            # Check if this lane is associated with this intersection
            for phase in intersection.phases:
              if lane.name in phase:
                q = sum(1 for v in lane.vehicles if v.speed < 1.0)
                obs.append(min(q / 20.0, 1.0))
                found = True
                break
            if found:
              break

      if not found:
        obs.append(0.0)

    # Add phase (normalized to [0, 1])
    phase_normalized = intersection.curr_phase / max(len(intersection.phases) - 1, 1)
    obs.append(phase_normalized)

  # Pad to fixed size
  while len(obs) < max_obs_size:
    obs.append(0.0)

  # Truncate if somehow larger
  obs = obs[:max_obs_size]

  return np.array(obs, dtype=np.float32)


def get_phase_name(phase_idx, scenario_name="A"):
  """Get human-readable phase name."""
  if scenario_name == "A":
    names = ["N/S (North-South)", "E/W (East-West)"]
  elif scenario_name == "B":
    names = ["Eastbound", "Westbound"]
  else:  # Scenario C
    names = ["N/S (North-South)", "E/W (East-West)"]
  return names[phase_idx] if 0 <= phase_idx < len(names) else "Unknown"


def main():
  parser = argparse.ArgumentParser(description="Evaluate trained traffic control model")
  parser.add_argument(
    "--scenario",
    type=str,
    default="A",
    choices=["A", "B", "C"],
    help="Scenario to evaluate: A (single intersection), B (arterial road), or C (grid)",
  )
  parser.add_argument(
    "--run-name",
    type=str,
    default=None,
    help="Specific run name/ID to load model from (default: latest)",
  )
  parser.add_argument(
    "--list-models",
    action="store_true",
    help="List all available models and exit",
  )
  parser.add_argument(
    "--speed",
    type=float,
    default=None,
    help="Speed multiplier for evaluation (1.0 = real-time, 2.0 = 2x speed, None = max speed like training)",
  )
  parser.add_argument(
    "--max-steps",
    type=int,
    default=10000,
    help="Maximum number of RL steps per episode (default: 10000)",
  )
  args = parser.parse_args()

  # List models if requested
  if args.list_models:
    print("Available Models:\n")
    models = list_available_models()
    for scenario, model_list in models.items():
      if model_list:
        print(f"Scenario {scenario}:")
        for model_info in model_list:
          print(f"  - {model_info['run_id']}: {model_info['path']}")
        print()
    return

  scenario_name = args.scenario.upper()

  # Calculate speed multiplier and effective DT first
  speed_mult = args.speed if args.speed is not None else SPEED_MULTIPLIER
  if speed_mult is None:
    effective_dt = DT
  else:
    effective_dt = DT * speed_mult

  print("Starting Model Evaluation with Direct TrafficSim Control")
  print(f"Scenario: {scenario_name}")
  print(f"Visualization FPS: {VISUALIZATION_FPS}")
  print(f"Physics ticks per RL step: {PHYSICS_TICKS_PER_RL_STEP}")
  print(f"Spawn rate: {SPAWN_RATE * 100}% per tick")
  print(f"Max steps per episode: {args.max_steps}")
  if speed_mult is None:
    print("Speed: Maximum (matches training speed)")
    print(f"Simulation DT: {DT}s (normal)")
  else:
    print(f"Speed: {speed_mult}x real-time")
    print(f"Simulation DT: {effective_dt}s (scaled from {DT}s)")
  print("Press ESC or close window to stop.\n")

  scenario_creator = get_scenario(scenario_name)
  sim = scenario_creator()

  renderer = TrafficRenderer(sim)

  clock = pygame.time.Clock()
  model_path = find_latest_model(scenario_name=scenario_name, run_name=args.run_name)
  model = None

  if model_path:
    try:
      print(f"Loading model from: {model_path}")
      if args.run_name:
        print(f"  Run name: {args.run_name}")
      # Create a dummy env just to load the model (needed for PPO.load)
      from atscs.envs import TrafficEnv

      dummy_env = TrafficEnv(render_mode=None, scenario_name=scenario_name)
      model = PPO.load(model_path, env=dummy_env)
      dummy_env.close()
      print("Loaded trained model successfully.\n")
    except Exception as e:
      print(f"Error loading model: {e}")
      print("\nAvailable models:")
      models = list_available_models()
      if models[scenario_name]:
        print(f"  For scenario {scenario_name}:")
        for model_info in models[scenario_name][:5]:  # Show first 5
          print(f"    - {model_info['run_id']}: {model_info['path']}")
      print("\nUse --list-models to see all available models.")
      print("Cannot evaluate without a trained model. Exiting.")
      return
  else:
    print(f"No model found for scenario {scenario_name}.")
    if args.run_name:
      print(f"  (Looking for run: {args.run_name})")
    print("\nAvailable models:")
    models = list_available_models()
    if models[scenario_name]:
      print(f"  For scenario {scenario_name}:")
      for model_info in models[scenario_name][:5]:  # Show first 5
        print(f"    - {model_info['run_id']}: {model_info['path']}")
    print("\nUse --list-models to see all available models.")
    print("Cannot evaluate without a trained model. Exiting.")
    return

  font = pygame.font.SysFont("Arial", 14)
  bold_font = pygame.font.SysFont("Arial", 16, bold=True)
  running = True
  rl_step_count = 0
  physics_tick_count = 0
  last_phase = sim.intersections[0].curr_phase
  last_action = None
  current_reward = 0.0
  last_rl_step_processed = -1  # Track which RL step we've processed

  # Coordination tracking for Scenario B (arterial road)
  i1_last_switch_time = None
  coordination_delay = 10.0  # 10 seconds delay for Scenario B (in simulation time)

  # Speed control - calculate target FPS for rendering
  if speed_mult is None:
    target_fps = None  # No FPS limit (max speed)
  else:
    # Smooth rendering FPS (adjust based on speed if needed)
    target_fps = 20  # Smooth rendering FPS

  # Get initial observation
  obs = get_observation(sim, scenario_name)

  try:
    while running:
      # Handle events
      for event in pygame.event.get():
        if event.type == pygame.QUIT:
          running = False
        elif event.type == pygame.KEYDOWN:
          if event.key == pygame.K_ESCAPE:
            running = False

      if not running:
        break

      # Every PHYSICS_TICKS_PER_RL_STEP ticks, get a new action and run physics batch
      # This matches the training environment structure exactly
      # We run all 50 ticks atomically (like training) to ensure identical timing
      current_rl_step = physics_tick_count // PHYSICS_TICKS_PER_RL_STEP
      if current_rl_step > last_rl_step_processed:
        # Get action from model
        action, _ = model.predict(obs, deterministic=True)
        last_action = action

        # Apply action based on scenario
        if scenario_name == "A":
          # Scenario A: Control single intersection
          if action == 1:
            sim.intersections[0].switch()
        elif scenario_name == "B":
          # Scenario B: Control Intersection 1, Intersection 2 auto-coordinates
          if action == 1:
            sim.intersections[0].switch()  # Intersection 1
            i1_last_switch_time = sim.time  # Track when I1 switches
        elif scenario_name == "C":
          # Scenario C: Single action coordinates all 4 intersections
          if action == 1:
            for intersection in sim.intersections:
              intersection.switch()

        # Check if phase changed (for first intersection)
        if sim.intersections:
          new_phase = sim.intersections[0].curr_phase
          if new_phase != last_phase:
            print(
              f"Phase changed to: {get_phase_name(new_phase, scenario_name)} (Phase {new_phase})"
            )
            last_phase = new_phase

        # Run physics ticks in batch (matching training environment exactly)
        # This ensures identical timing behavior to training
        for _ in range(PHYSICS_TICKS_PER_RL_STEP):
          # Handle Scenario B coordination (check if Intersection 2 should switch)
          # This matches the exact logic from envs.py step() function
          if scenario_name == "B":
            if (
              i1_last_switch_time is not None
              and len(sim.intersections) >= 2
              and sim.time - i1_last_switch_time >= coordination_delay
              and not sim.intersections[1].in_transition
            ):
              # Intersection 2 switches after delay
              sim.intersections[1].switch()
              i1_last_switch_time = None  # Reset to prevent multiple switches
              print(
                f"Intersection 2 auto-switched (coordination delay: {coordination_delay}s)"
              )

          # Spawn traffic (same as training)
          spawn_traffic(sim, spawn_rate=SPAWN_RATE)

          # Step simulation (one physics tick) with scaled DT
          sim.step(effective_dt)
          physics_tick_count += 1

        # Calculate reward (same as env)
        current_queue = 0
        for lane in sim.lanes:
          for v in lane.vehicles:
            if v.speed < 1.0:
              current_queue += 1
        current_reward = -current_queue * 0.1

        # Get new observation for next RL step
        obs = get_observation(sim, scenario_name)

        rl_step_count += 1

        # Mark this RL step as processed
        last_rl_step_processed = current_rl_step

        # Reset episode after max_steps RL steps
        if rl_step_count >= args.max_steps:
          print(f"\nEpisode ended (step {rl_step_count}). Resetting...\n")
          sim = scenario_creator()
          renderer.update_sim(sim)  # Use update_sim to properly reset viewport
          obs = get_observation(sim, scenario_name)
          rl_step_count = 0
          physics_tick_count = 0
          last_phase = sim.intersections[0].curr_phase if sim.intersections else 0
          last_action = None
          i1_last_switch_time = None  # Reset coordination tracking
          last_rl_step_processed = -1  # Reset RL step tracking
          # Continue to next iteration to start fresh episode
          continue

      # Render after each iteration (for smooth visualization)
      # In max speed mode, this will be throttled by the FPS limiter
      renderer.draw()

      # Display additional information on screen
      screen_height = renderer.screen.get_height()

      # Phase information
      if sim.intersections:
        current_phase = sim.intersections[0].curr_phase
        phase_text = (
          f"Phase: {get_phase_name(current_phase, scenario_name)} ({current_phase})"
        )
      else:
        phase_text = "Phase: N/A"
      phase_surface = bold_font.render(phase_text, True, (255, 255, 0))
      renderer.screen.blit(phase_surface, (10, screen_height - 120))

      # Action information
      if last_action is not None:
        action_text = f"Action: {'SWITCH' if last_action == 1 else 'KEEP'}"
        action_color = (255, 200, 100) if last_action == 1 else (100, 255, 100)
        action_surface = bold_font.render(action_text, True, action_color)
        renderer.screen.blit(action_surface, (10, screen_height - 100))

      # RL step and physics tick info
      rl_step_text = f"RL Step: {rl_step_count}"
      physics_tick_text = f"Physics Tick: {physics_tick_count}"
      reward_text = f"Reward: {current_reward:.2f}"
      rl_step_surface = font.render(rl_step_text, True, (255, 255, 255))
      physics_tick_surface = font.render(physics_tick_text, True, (255, 255, 255))
      reward_surface = font.render(reward_text, True, (255, 255, 255))
      renderer.screen.blit(rl_step_surface, (10, screen_height - 80))
      renderer.screen.blit(physics_tick_surface, (10, screen_height - 60))
      renderer.screen.blit(reward_surface, (10, screen_height - 40))

      # Queue information from observation
      queue_info = (
        f"Queues - N:{obs[0] * 20:.0f} S:{obs[1] * 20:.0f} "
        f"E:{obs[2] * 20:.0f} W:{obs[3] * 20:.0f}"
      )
      queue_surface = font.render(queue_info, True, (200, 200, 255))
      renderer.screen.blit(queue_surface, (10, screen_height - 20))

      # Update display
      pygame.display.flip()

      # Cap FPS for visualization (or use calculated target FPS)
      if target_fps is None:
        # Max speed: no FPS limit, but still process events
        clock.tick()
      else:
        clock.tick(target_fps)

  except KeyboardInterrupt:
    print("\nInterrupted by user.")
  except Exception as e:
    print(f"\nError during simulation: {e}")
    import traceback

    traceback.print_exc()
  finally:
    # Cleanup
    pygame.quit()
    print("Simulation ended.")


if __name__ == "__main__":
  main()
