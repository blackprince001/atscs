import argparse
import os
import warnings
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

# Suppress warnings
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"
warnings.filterwarnings("ignore", message=".*pkg_resources.*", category=UserWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pygame")

from atscs.config import DT
from atscs.controllers import FixedTimeController
from atscs.envs import TrafficEnv
from atscs.scenarios import get_scenario, spawn_traffic

# Import model utilities
try:
  from atscs.scripts.model_utils import get_model_path
except ImportError:
  import sys

  sys.path.insert(0, str(Path(__file__).parent))
  from atscs.scripts.model_utils import get_model_path

# RL step configuration (matches TrafficEnv)
PHYSICS_TICKS_PER_RL_STEP = 50  # Number of physics ticks per RL decision


def convert_veh_per_hour_to_spawn_rate(veh_per_hour):
  """
  Convert vehicles per hour to spawn rate per tick per lane.

  Args:
    veh_per_hour: Vehicles per hour per lane

  Returns:
    Spawn rate per tick per lane
  """
  # Each tick is DT seconds (0.1s)
  # 1 hour = 3600 seconds = 36000 ticks
  # Spawn rate = (veh_per_hour / 36000) per tick
  return veh_per_hour / 36000.0


def get_observation(sim, scenario_name="A"):
  """Extract observation from simulation (same format as TrafficEnv._get_obs)."""
  from atscs.scenarios import get_max_observation_size

  max_obs_size = get_max_observation_size()
  obs = []

  for intersection in sim.intersections:
    direction_patterns = [
      ("n_south", "north"),
      ("s_north", "south"),
      ("e_west", "east"),
      ("w_east", "west"),
    ]

    for pattern, _ in direction_patterns:
      found = False
      for lane_name, lane in intersection.lane_map.items():
        if pattern in lane_name.lower():
          q = sum(1 for v in lane.vehicles if v.speed < 1.0)
          obs.append(min(q / 20.0, 1.0))
          found = True
          break

      if not found:
        for lane in sim.lanes:
          if pattern in lane.name.lower() and "_in" in lane.name:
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

    phase_normalized = intersection.curr_phase / max(len(intersection.phases) - 1, 1)
    obs.append(phase_normalized)

  while len(obs) < max_obs_size:
    obs.append(0.0)

  obs = obs[:max_obs_size]
  return np.array(obs, dtype=np.float32)


def run_episode_fixed_time(sim, controller, spawn_rate, max_steps, scenario_name="A"):
  """
  Run a single episode with fixed-time controller.

  Returns:
    Dictionary with metrics: avg_waiting_time, max_queue_length, throughput
  """
  controller.reset()
  sim = get_scenario(scenario_name)()
  controller.phase_timer = 0.0
  controller.current_phase = 0
  controller.in_yellow = False

  # Initialize intersection
  intersection = sim.intersections[0]
  intersection.curr_phase = 0
  intersection.apply_phase()

  # Metrics tracking
  avg_wait_times = []  # Average wait time at each step
  max_queue_length = 0
  vehicles_exited = 0

  # Run episode
  for _ in range(max_steps):
    # Track vehicle count before spawning
    vehicles_before_spawn = sum(len(lane.vehicles) for lane in sim.lanes)

    # Run physics ticks
    for _ in range(PHYSICS_TICKS_PER_RL_STEP):
      # Update controller
      controller.step(intersection, DT)

      # Spawn traffic
      spawn_traffic(sim, spawn_rate=spawn_rate)

      # Step simulation
      sim.step(DT)

      # Track metrics
      current_queue = 0
      for lane in sim.lanes:
        lane_queue = sum(1 for v in lane.vehicles if v.speed < 1.0)
        current_queue += lane_queue

      max_queue_length = max(max_queue_length, current_queue)

      # Calculate average wait time at this step
      total_vehicles = sum(len(lane.vehicles) for lane in sim.lanes)
      if total_vehicles > 0:
        cumulative_wait_time = sum(
          v.wait_time for lane in sim.lanes for v in lane.vehicles
        )
        avg_wait_at_step = cumulative_wait_time / total_vehicles
        avg_wait_times.append(avg_wait_at_step)

    # Count vehicles that exited (same method as env)
    vehicle_count_end = sum(len(lane.vehicles) for lane in sim.lanes)
    vehicles_after_spawn = sum(len(lane.vehicles) for lane in sim.lanes)
    vehicles_spawned = vehicles_after_spawn - vehicles_before_spawn
    vehicles_exited += vehicles_before_spawn + vehicles_spawned - vehicle_count_end

  # Calculate average waiting time (average of step-wise averages)
  avg_waiting_time = np.mean(avg_wait_times) if len(avg_wait_times) > 0 else 0.0

  # Throughput: vehicles per hour
  # Each RL step = 50 * DT = 5 seconds
  episode_duration_hours = (max_steps * PHYSICS_TICKS_PER_RL_STEP * DT) / 3600.0
  throughput = (
    vehicles_exited / episode_duration_hours if episode_duration_hours > 0 else 0.0
  )

  return {
    "avg_waiting_time": avg_waiting_time,
    "max_queue_length": max_queue_length,
    "throughput": throughput,
  }


def run_episode_ppo(sim, model, spawn_rate, max_steps, scenario_name="A"):
  """
  Run a single episode with PPO agent.

  Returns:
    Dictionary with metrics: avg_waiting_time, max_queue_length, throughput
  """
  sim = get_scenario(scenario_name)()
  obs = get_observation(sim, scenario_name)

  # Metrics tracking
  avg_wait_times = []  # Average wait time at each step
  max_queue_length = 0
  vehicles_exited = 0

  # Run episode
  for _ in range(max_steps):
    # Get action from model
    action, _ = model.predict(obs, deterministic=True)

    # Apply action
    if action == 1:
      sim.intersections[0].switch()

    # Track vehicle count before spawning
    vehicles_before_spawn = sum(len(lane.vehicles) for lane in sim.lanes)

    # Run physics ticks
    for _ in range(PHYSICS_TICKS_PER_RL_STEP):
      # Spawn traffic
      spawn_traffic(sim, spawn_rate=spawn_rate)

      # Step simulation
      sim.step(DT)

      # Track metrics
      current_queue = 0
      for lane in sim.lanes:
        lane_queue = sum(1 for v in lane.vehicles if v.speed < 1.0)
        current_queue += lane_queue

      max_queue_length = max(max_queue_length, current_queue)

      # Calculate average wait time at this step
      total_vehicles = sum(len(lane.vehicles) for lane in sim.lanes)
      if total_vehicles > 0:
        cumulative_wait_time = sum(
          v.wait_time for lane in sim.lanes for v in lane.vehicles
        )
        avg_wait_at_step = cumulative_wait_time / total_vehicles
        avg_wait_times.append(avg_wait_at_step)

    # Count vehicles that exited (same method as env)
    vehicle_count_end = sum(len(lane.vehicles) for lane in sim.lanes)
    vehicles_after_spawn = sum(len(lane.vehicles) for lane in sim.lanes)
    vehicles_spawned = vehicles_after_spawn - vehicles_before_spawn
    vehicles_exited += vehicles_before_spawn + vehicles_spawned - vehicle_count_end

    # Get next observation
    obs = get_observation(sim, scenario_name)

  # Calculate average waiting time (average of step-wise averages)
  avg_waiting_time = np.mean(avg_wait_times) if len(avg_wait_times) > 0 else 0.0

  # Throughput: vehicles per hour
  episode_duration_hours = (max_steps * PHYSICS_TICKS_PER_RL_STEP * DT) / 3600.0
  throughput = (
    vehicles_exited / episode_duration_hours if episode_duration_hours > 0 else 0.0
  )

  return {
    "avg_waiting_time": avg_waiting_time,
    "max_queue_length": max_queue_length,
    "throughput": throughput,
  }


def run_benchmark(
  scenario_name="A",
  num_episodes=100,
  min_spawn_rate=400,
  max_spawn_rate=1000,
  max_steps=200,
  run_name=None,
):
  """
  Run benchmark comparing fixed-time controller vs PPO agent.

  Args:
    scenario_name: Scenario to benchmark (default: "A")
    num_episodes: Number of episodes to run (default: 100)
    min_spawn_rate: Minimum spawn rate in vehicles/hour (default: 400)
    max_spawn_rate: Maximum spawn rate in vehicles/hour (default: 1000)
    max_steps: Maximum RL steps per episode (default: 200)
    run_name: Specific run name/ID to load model from (default: latest)

  Returns:
    Dictionary with comparison results
  """
  print("=" * 80)
  print("ATSCS Benchmark: Fixed-Time Controller vs PPO Agent")
  print("=" * 80)
  print(f"Scenario: {scenario_name}")
  print(f"Episodes: {num_episodes}")
  print(f"Spawn Rate Range: {min_spawn_rate}-{max_spawn_rate} veh/hr")
  print(f"Max Steps per Episode: {max_steps}")
  print()

  # Load PPO model
  print("Loading PPO model...")
  model_path = get_model_path(scenario_name=scenario_name, run_name=run_name)
  if not model_path:
    print(f"ERROR: No model found for scenario {scenario_name}")
    if run_name:
      print(f"  (Looking for run: {run_name})")
    return None

  print(f"Model path: {model_path}")
  dummy_env = TrafficEnv(render_mode=None, scenario_name=scenario_name)
  model = PPO.load(model_path, env=dummy_env)
  dummy_env.close()
  print("Model loaded successfully.\n")

  # Initialize fixed-time controller
  controller = FixedTimeController(cycle_length=60.0, green_time=27.0, yellow_time=3.0)
  print("Fixed-Time Controller: 60s cycle (27s Green, 3s Yellow per phase)\n")

  # Initialize scenario
  scenario_creator = get_scenario(scenario_name)
  sim = scenario_creator()

  # Storage for metrics
  fixed_time_metrics = {
    "avg_waiting_time": [],
    "max_queue_length": [],
    "throughput": [],
  }
  ppo_metrics = {
    "avg_waiting_time": [],
    "max_queue_length": [],
    "throughput": [],
  }

  # Run episodes
  print("Running benchmark episodes...")
  for episode in range(num_episodes):
    if (episode + 1) % 10 == 0:
      print(f"  Episode {episode + 1}/{num_episodes}...")

    # Random spawn rate for this episode
    veh_per_hour = np.random.uniform(min_spawn_rate, max_spawn_rate)
    spawn_rate = convert_veh_per_hour_to_spawn_rate(veh_per_hour)

    # Run fixed-time controller
    ft_results = run_episode_fixed_time(
      sim, controller, spawn_rate, max_steps, scenario_name
    )
    for key in fixed_time_metrics:
      fixed_time_metrics[key].append(ft_results[key])

    # Run PPO agent
    ppo_results = run_episode_ppo(sim, model, spawn_rate, max_steps, scenario_name)
    for key in ppo_metrics:
      ppo_metrics[key].append(ppo_results[key])

  print("Benchmark complete!\n")

  # Calculate statistics
  def calc_stats(values):
    return {
      "mean": np.mean(values),
      "std": np.std(values),
      "min": np.min(values),
      "max": np.max(values),
    }

  fixed_time_stats = {
    key: calc_stats(values) for key, values in fixed_time_metrics.items()
  }
  ppo_stats = {key: calc_stats(values) for key, values in ppo_metrics.items()}

  # Calculate improvements
  improvements = {}
  for key in fixed_time_stats:
    ft_mean = fixed_time_stats[key]["mean"]
    ppo_mean = ppo_stats[key]["mean"]
    if key == "avg_waiting_time" or key == "max_queue_length":
      # Lower is better
      improvement = ((ft_mean - ppo_mean) / ft_mean) * 100
    else:
      # Higher is better (throughput)
      improvement = ((ppo_mean - ft_mean) / ft_mean) * 100
    improvements[key] = improvement

  # Print results
  print("=" * 80)
  print("BENCHMARK RESULTS")
  print("=" * 80)
  print()
  print(
    f"{'Metric':<25} {'Fixed-Time Controller':<25} {'ATSCS (PPO)':<25} {'Improvement':<15}"
  )
  print("-" * 90)

  # Average Waiting Time
  ft_awt = fixed_time_stats["avg_waiting_time"]
  ppo_awt = ppo_stats["avg_waiting_time"]
  imp_awt = improvements["avg_waiting_time"]
  print(
    f"{'Avg Waiting Time':<25} "
    f"${ft_awt['mean']:.1f} \\pm {ft_awt['std']:.1f}$ s{'':<10} "
    f"${ppo_awt['mean']:.1f} \\pm {ppo_awt['std']:.1f}$ s{'':<10} "
    f"{imp_awt:.1f}%"
  )

  # Max Queue Length
  ft_mql = fixed_time_stats["max_queue_length"]
  ppo_mql = ppo_stats["max_queue_length"]
  imp_mql = improvements["max_queue_length"]
  print(
    f"{'Max Queue Length':<25} "
    f"{ft_mql['mean']:.0f} vehicles{'':<15} "
    f"{ppo_mql['mean']:.0f} vehicles{'':<15} "
    f"{imp_mql:.1f}%"
  )

  # Throughput
  ft_thru = fixed_time_stats["throughput"]
  ppo_thru = ppo_stats["throughput"]
  imp_thru = improvements["throughput"]
  print(
    f"{'Throughput':<25} "
    f"{ft_thru['mean']:.0f} veh/hr{'':<17} "
    f"{ppo_thru['mean']:.0f} veh/hr{'':<17} "
    f"{imp_thru:.1f}%"
  )

  print()
  print("=" * 80)

  # Return results for further processing
  return {
    "fixed_time": fixed_time_stats,
    "ppo": ppo_stats,
    "improvements": improvements,
    "raw_fixed_time": fixed_time_metrics,
    "raw_ppo": ppo_metrics,
  }


def main():
  parser = argparse.ArgumentParser(
    description="Benchmark PPO agent against fixed-time controller baseline"
  )
  parser.add_argument(
    "--scenario",
    type=str,
    default="A",
    choices=["A", "B", "C"],
    help="Scenario to benchmark (default: A)",
  )
  parser.add_argument(
    "--episodes",
    type=int,
    default=100,
    help="Number of episodes to run (default: 100)",
  )
  parser.add_argument(
    "--min-spawn-rate",
    type=float,
    default=400,
    help="Minimum spawn rate in vehicles/hour (default: 400)",
  )
  parser.add_argument(
    "--max-spawn-rate",
    type=float,
    default=1000,
    help="Maximum spawn rate in vehicles/hour (default: 1000)",
  )
  parser.add_argument(
    "--max-steps",
    type=int,
    default=200,
    help="Maximum RL steps per episode (default: 200)",
  )
  parser.add_argument(
    "--run-name",
    type=str,
    default=None,
    help="Specific run name/ID to load model from (default: latest)",
  )

  args = parser.parse_args()

  results = run_benchmark(
    scenario_name=args.scenario.upper(),
    num_episodes=args.episodes,
    min_spawn_rate=args.min_spawn_rate,
    max_spawn_rate=args.max_spawn_rate,
    max_steps=args.max_steps,
    run_name=args.run_name,
  )

  if results:
    print("\nBenchmark completed successfully!")
    print("Results can be used for comparison tables in reports.")


if __name__ == "__main__":
  main()
