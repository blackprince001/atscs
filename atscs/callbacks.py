import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

import wandb


class TrafficMetricsCallback(BaseCallback):
  """
  Custom callback for plotting additional values in wandb.
  """

  def __init__(self, verbose=0):
    super(TrafficMetricsCallback, self).__init__(verbose)
    self.queues = []
    self.waits = []
    self.delay_changes = []
    self.cumulative_delays = []
    self.phase_durations = []
    self.queue_violations = []
    self.max_queue_per_lane = []
    self.reward_components = {
      "queue": [],
      "delay": [],
      "early_switch": [],
      "long_green": [],
      "phase_timing": [],
      "throughput": [],
      "efficiency": [],
      "coordination": [],
      "gridlock": [],
      "queue_violation": [],
      "total": [],
    }

  def _on_step(self) -> bool:
    # Access the info dict of the current step
    # 'infos' is a list of info dicts (one per env)
    infos = self.locals.get("infos", [{}])

    for info in infos:
      if "traffic/avg_queue_length" in info:
        self.queues.append(info["traffic/avg_queue_length"])
      if "traffic/max_wait_time" in info:
        self.waits.append(info["traffic/max_wait_time"])
      if "traffic/delay_change" in info:
        self.delay_changes.append(info["traffic/delay_change"])
      if "traffic/cumulative_delay" in info:
        self.cumulative_delays.append(info["traffic/cumulative_delay"])
      if "traffic/avg_phase_duration" in info:
        self.phase_durations.append(info["traffic/avg_phase_duration"])
      if "traffic/queue_violations" in info:
        self.queue_violations.append(info["traffic/queue_violations"])
      if "traffic/max_queue_per_lane" in info:
        self.max_queue_per_lane.append(info["traffic/max_queue_per_lane"])
      if "traffic/reward_queue_component" in info:
        self.reward_components["queue"].append(info["traffic/reward_queue_component"])
      if "traffic/reward_delay_component" in info:
        self.reward_components["delay"].append(info["traffic/reward_delay_component"])
      if "traffic/reward_early_switch_penalty" in info:
        self.reward_components["early_switch"].append(
          info["traffic/reward_early_switch_penalty"]
        )
      if "traffic/reward_long_green_penalty" in info:
        self.reward_components["long_green"].append(
          info["traffic/reward_long_green_penalty"]
        )
      if "traffic/reward_phase_timing" in info:
        self.reward_components["phase_timing"].append(
          info["traffic/reward_phase_timing"]
        )
      if "traffic/reward_throughput" in info:
        self.reward_components["throughput"].append(info["traffic/reward_throughput"])
      if "traffic/reward_efficiency_bonus" in info:
        self.reward_components["efficiency"].append(
          info["traffic/reward_efficiency_bonus"]
        )
      if "traffic/reward_coordination" in info:
        self.reward_components["coordination"].append(
          info["traffic/reward_coordination"]
        )
      if "traffic/reward_gridlock_penalty" in info:
        self.reward_components["gridlock"].append(
          info["traffic/reward_gridlock_penalty"]
        )
      if "traffic/reward_queue_violation" in info:
        self.reward_components["queue_violation"].append(
          info["traffic/reward_queue_violation"]
        )
      if "traffic/reward_total" in info:
        self.reward_components["total"].append(info["traffic/reward_total"])

    return True

  def _on_rollout_end(self) -> None:
    # Log average metrics at the end of a rollout (before optimization)
    if self.queues:
      avg_queue = np.mean(self.queues)
      avg_wait = np.mean(self.waits)
      metrics = {
        "traffic/avg_queue_length": avg_queue,
        "traffic/max_wait_time": avg_wait,
      }

      # Add delay metrics if available
      if self.delay_changes:
        metrics["traffic/avg_delay_change"] = np.mean(self.delay_changes)
      if self.cumulative_delays:
        metrics["traffic/cumulative_delay"] = np.mean(self.cumulative_delays)
      if self.phase_durations:
        metrics["traffic/avg_phase_duration"] = np.mean(self.phase_durations)
      if self.queue_violations:
        metrics["traffic/avg_queue_violations"] = np.mean(self.queue_violations)
      if self.max_queue_per_lane:
        metrics["traffic/max_queue_per_lane"] = np.mean(self.max_queue_per_lane)

      # Add reward component metrics
      if self.reward_components["queue"]:
        metrics["reward/queue_component"] = np.mean(self.reward_components["queue"])
      if self.reward_components["delay"]:
        metrics["reward/delay_component"] = np.mean(self.reward_components["delay"])
      if self.reward_components["early_switch"]:
        metrics["reward/early_switch_penalty"] = np.mean(
          self.reward_components["early_switch"]
        )
      if self.reward_components["long_green"]:
        metrics["reward/long_green_penalty"] = np.mean(
          self.reward_components["long_green"]
        )
      if self.reward_components["phase_timing"]:
        metrics["reward/phase_timing"] = np.mean(self.reward_components["phase_timing"])
      if self.reward_components["throughput"]:
        metrics["reward/throughput"] = np.mean(self.reward_components["throughput"])
      if self.reward_components["efficiency"]:
        metrics["reward/efficiency_bonus"] = np.mean(
          self.reward_components["efficiency"]
        )
      if self.reward_components["coordination"]:
        metrics["reward/coordination"] = np.mean(self.reward_components["coordination"])
      if self.reward_components["gridlock"]:
        metrics["reward/gridlock_penalty"] = np.mean(self.reward_components["gridlock"])
      if self.reward_components["queue_violation"]:
        metrics["reward/queue_violation"] = np.mean(
          self.reward_components["queue_violation"]
        )
      if self.reward_components["total"]:
        metrics["reward/total"] = np.mean(self.reward_components["total"])

      # Log to tensorboard (for SB3 internal logging)
      for key, value in metrics.items():
        self.logger.record(key, value)

      # Also log directly to wandb for immediate visibility
      if wandb.run is not None:
        wandb.log(metrics, commit=False)

      # Clear buffers
      self.queues = []
      self.waits = []
      self.delay_changes = []
      self.cumulative_delays = []
      self.phase_durations = []
      self.queue_violations = []
      self.max_queue_per_lane = []
      self.reward_components = {
        "queue": [],
        "delay": [],
        "early_switch": [],
        "long_green": [],
        "phase_timing": [],
        "throughput": [],
        "efficiency": [],
        "coordination": [],
        "gridlock": [],
        "queue_violation": [],
        "total": [],
      }


class CurriculumLearningCallback(BaseCallback):
  """
  Curriculum learning callback that changes spawn rate over time.
  Gradually increases traffic difficulty from low -> medium -> heavy.
  """

  def __init__(
    self,
    env,
    low_traffic_rate=0.003,
    medium_traffic_rate=0.01,
    heavy_traffic_rate=0.02,
    timesteps_per_phase=33_000,  # 1/3 of total training for each phase
    verbose=0,
  ):
    super(CurriculumLearningCallback, self).__init__(verbose)
    self.env = env
    self.low_traffic_rate = low_traffic_rate
    self.medium_traffic_rate = medium_traffic_rate
    self.heavy_traffic_rate = heavy_traffic_rate
    self.timesteps_per_phase = timesteps_per_phase
    self.current_phase = 0
    self.current_spawn_rate = low_traffic_rate

  def _on_step(self) -> bool:
    num_timesteps = self.num_timesteps

    # Determine current phase based on timesteps
    if num_timesteps < self.timesteps_per_phase:
      # Phase 0: Low traffic
      new_phase = 0
      new_spawn_rate = self.low_traffic_rate
    elif num_timesteps < 2 * self.timesteps_per_phase:
      # Phase 1: Medium traffic
      new_phase = 1
      new_spawn_rate = self.medium_traffic_rate
    else:
      # Phase 2: Heavy traffic
      new_phase = 2
      new_spawn_rate = self.heavy_traffic_rate

    # Update spawn rate if phase changed
    if new_phase != self.current_phase:
      self.current_phase = new_phase
      self.current_spawn_rate = new_spawn_rate
      # Update environment spawn rate
      # For DummyVecEnv: env.envs[0] -> Monitor -> TrafficEnv
      if hasattr(self.env, "envs") and len(self.env.envs) > 0:
        # For vectorized environments (DummyVecEnv)
        for env_wrapper in self.env.envs:
          # Unwrap Monitor to get TrafficEnv
          # env_wrapper is Monitor, env_wrapper.env is TrafficEnv
          if hasattr(env_wrapper, "env") and hasattr(env_wrapper.env, "spawn_rate"):
            env_wrapper.env.spawn_rate = new_spawn_rate
          elif hasattr(env_wrapper, "spawn_rate"):
            env_wrapper.spawn_rate = new_spawn_rate
      elif hasattr(self.env, "spawn_rate"):
        # For single environment
        self.env.spawn_rate = new_spawn_rate

      phase_names = ["Low", "Medium", "Heavy"]
      if self.verbose > 0:
        print(
          f"\n[Curriculum] Switching to {phase_names[new_phase]} traffic "
          f"(spawn_rate={new_spawn_rate:.4f}) at timestep {num_timesteps}"
        )

      # Log to tensorboard (for SB3 internal logging)
      self.logger.record("curriculum/spawn_rate", new_spawn_rate)
      self.logger.record("curriculum/phase", new_phase)

      # Also log directly to wandb for immediate visibility
      if wandb.run is not None:
        wandb.log(
          {
            "curriculum/spawn_rate": new_spawn_rate,
            "curriculum/phase": new_phase,
            "curriculum/phase_name": phase_names[new_phase],
          },
          commit=False,
        )

    return True


class ScenarioCurriculumCallback(BaseCallback):
  """
  Curriculum learning callback that switches scenarios over time.
  Gradually progresses from Scenario A → B → C.
  """

  def __init__(
    self,
    env,
    scenario_a_timesteps=33_000,
    scenario_b_timesteps=33_000,
    scenario_c_timesteps=34_000,
    verbose=0,
  ):
    super(ScenarioCurriculumCallback, self).__init__(verbose)
    self.env = env
    self.scenario_a_timesteps = scenario_a_timesteps
    self.scenario_b_timesteps = scenario_b_timesteps
    self.scenario_c_timesteps = scenario_c_timesteps
    self.current_scenario = "A"
    self.scenario_a_end = scenario_a_timesteps
    self.scenario_b_end = scenario_a_timesteps + scenario_b_timesteps

  def _on_step(self) -> bool:
    num_timesteps = self.num_timesteps

    # Determine current scenario based on timesteps
    if num_timesteps < self.scenario_a_end:
      new_scenario = "A"
    elif num_timesteps < self.scenario_b_end:
      new_scenario = "B"
    else:
      new_scenario = "C"

    # Update scenario if changed
    if new_scenario != self.current_scenario:
      self.current_scenario = new_scenario
      # Update environment scenario
      # For DummyVecEnv: env.envs[0] -> Monitor -> TrafficEnv
      if hasattr(self.env, "envs") and len(self.env.envs) > 0:
        # For vectorized environments (DummyVecEnv)
        for env_wrapper in self.env.envs:
          # Unwrap Monitor to get TrafficEnv
          if hasattr(env_wrapper, "env") and hasattr(env_wrapper.env, "scenario_name"):
            from atscs.scenarios import get_scenario

            env_wrapper.env.scenario_name = new_scenario
            # Reset environment with new scenario
            env_wrapper.env.scenario_creator = get_scenario(new_scenario)
            env_wrapper.env.sim = env_wrapper.env.scenario_creator()
            if hasattr(env_wrapper.env, "renderer") and env_wrapper.env.renderer:
              env_wrapper.env.renderer.sim = env_wrapper.env.sim
      elif hasattr(self.env, "scenario_name"):
        # For single environment
        from atscs.scenarios import get_scenario

        self.env.scenario_name = new_scenario
        self.env.scenario_creator = get_scenario(new_scenario)
        self.env.sim = self.env.scenario_creator()
        if hasattr(self.env, "renderer") and self.env.renderer:
          self.env.renderer.sim = self.env.sim

      scenario_names = {"A": "Single Intersection", "B": "Arterial Road", "C": "Grid"}
      if self.verbose > 0:
        print(
          f"\n[Scenario Curriculum] Switching to Scenario {new_scenario} "
          f"({scenario_names[new_scenario]}) at timestep {num_timesteps}"
        )

      # Log to tensorboard (for SB3 internal logging)
      self.logger.record("scenario_curriculum/scenario", ord(new_scenario) - ord("A"))
      self.logger.record("scenario_curriculum/scenario_name", new_scenario)

      # Also log directly to wandb for immediate visibility
      if wandb.run is not None:
        wandb.log(
          {
            "scenario_curriculum/scenario": ord(new_scenario) - ord("A"),
            "scenario_curriculum/scenario_name": new_scenario,
            "scenario_curriculum/scenario_display": scenario_names[new_scenario],
          },
          commit=False,
        )

    return True
