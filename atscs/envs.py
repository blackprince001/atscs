import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import (
  DT,
  FPS,
  IDEAL_GREEN_TIME,
  MAX_GREEN_TIME,
  MAX_QUEUE_PER_LANE,
  MIN_GREEN_TIME,
  REWARD_COORDINATION_WEIGHT,
  REWARD_DELAY_WEIGHT,
  REWARD_EARLY_SWITCH_PENALTY,
  REWARD_EFFICIENCY_BONUS,
  REWARD_GRIDLOCK_PENALTY,
  REWARD_LONG_GREEN_PENALTY,
  REWARD_PHASE_TIMING_BASE,
  REWARD_PHASE_TIMING_WEIGHT,
  REWARD_QUEUE_VIOLATION_PENALTY,
  REWARD_QUEUE_WEIGHT,
  REWARD_THROUGHPUT_WEIGHT,
  REWARD_USE_HYBRID,
)
from .renderer import TrafficRenderer
from .scenarios import get_max_observation_size, get_scenario, spawn_traffic


class TrafficEnv(gym.Env):
  metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

  def __init__(self, render_mode=None, spawn_rate=0.01, scenario_name="A"):
    self.scenario_name = scenario_name
    self.scenario_creator = get_scenario(scenario_name)
    self.sim = self.scenario_creator()
    self.spawn_rate = spawn_rate
    self.action_space = spaces.Discrete(2)

    max_obs_size = get_max_observation_size()
    self.observation_space = spaces.Box(0, 1, shape=(max_obs_size,), dtype=np.float32)

    self.render_mode = render_mode
    self.renderer = None
    self.step_count = 0

    # Coordination tracking for Scenario B (arterial road)
    # Track when Intersection 1 switches, Intersection 2 will switch after delay
    self.i1_last_switch_time = None
    self.coordination_delay = 10.0  # 10 seconds delay for Scenario B

    # Reward system tracking
    self.prev_cumulative_delay = 0.0  # Track cumulative delay from previous step
    self.prev_vehicle_count = 0  # Track vehicle count for throughput calculation
    # Phase timing tracking
    self.phase_switch_times = {}
    for i in range(len(self.sim.intersections)):
      self.phase_switch_times[i] = 0.0

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.sim = self.scenario_creator()
    self.step_count = 0
    self.i1_last_switch_time = None
    self.prev_cumulative_delay = 0.0
    self.prev_vehicle_count = sum(len(lane.vehicles) for lane in self.sim.lanes)
    self.phase_switch_times = {}
    for i in range(len(self.sim.intersections)):
      self.phase_switch_times[i] = 0.0
      self.sim.intersections[i].phase_start_time = 0.0
      self.sim.intersections[i].phase_duration = 0.0
    # Update renderer's sim reference if it exists
    if self.renderer is not None:
      self.renderer.update_sim(self.sim)
    return self._get_obs(), {}

  def step(self, action):
    # Apply action based on scenario
    early_switch_penalty = 0.0
    if self.scenario_name == "A":
      # Scenario A: Control single intersection
      if action == 1:
        intersection = self.sim.intersections[0]
        # Check if switching too early
        if intersection.phase_duration < MIN_GREEN_TIME:
          early_switch_penalty = REWARD_EARLY_SWITCH_PENALTY
        intersection.switch()
        self.phase_switch_times[0] = self.sim.time

    elif self.scenario_name == "B":
      # Scenario B: Control Intersection 1, Intersection 2 auto-coordinates
      if action == 1:
        intersection = self.sim.intersections[0]
        # Check if switching too early
        if intersection.phase_duration < MIN_GREEN_TIME:
          early_switch_penalty = REWARD_EARLY_SWITCH_PENALTY
        intersection.switch()
        self.phase_switch_times[0] = self.sim.time
        self.i1_last_switch_time = self.sim.time

    elif self.scenario_name == "C":
      # Scenario C: Single action coordinates all 4 intersections
      if action == 1:
        for i, intersection in enumerate(self.sim.intersections):
          # Check if switching too early
          if intersection.phase_duration < MIN_GREEN_TIME:
            early_switch_penalty += REWARD_EARLY_SWITCH_PENALTY
          intersection.switch()
          self.phase_switch_times[i] = self.sim.time

    # Calculate cumulative delay at start of step (Da_t)
    # This is the cumulative delay from the END of the previous step
    cumulative_delay_start = self.prev_cumulative_delay

    # Track vehicle count at start for throughput calculation
    vehicle_count_start = sum(len(lane.vehicles) for lane in self.sim.lanes)
    vehicles_spawned = 0

    reward = 0
    total_queue_len = 0
    max_wait_time = 0
    queue_violations = 0  # Track number of lanes exceeding MAX_QUEUE_PER_LANE
    max_queue_per_lane = 0  # Track maximum queue length in any lane
    total_excess_queue = 0  # Track total excess queue for per-step penalty
    all_lanes_within_limit = True  # Track if all lanes are within queue limits

    # Run Physics (50 ticks per RL step)
    for _ in range(50):
      # Handle Scenario B coordination (check if Intersection 2 should switch)
      if self.scenario_name == "B":
        if (
          self.i1_last_switch_time is not None
          and len(self.sim.intersections) >= 2
          and self.sim.time - self.i1_last_switch_time >= self.coordination_delay
          and not self.sim.intersections[1].in_transition
        ):
          # Intersection 2 switches after delay
          self.sim.intersections[1].switch()
          self.i1_last_switch_time = None  # Reset to prevent multiple switches

      # Count spawns before spawning
      vehicles_before_spawn = sum(len(lane.vehicles) for lane in self.sim.lanes)
      spawn_traffic(self.sim, spawn_rate=self.spawn_rate)
      vehicles_after_spawn = sum(len(lane.vehicles) for lane in self.sim.lanes)
      vehicles_spawned += vehicles_after_spawn - vehicles_before_spawn

      self.sim.step(DT)

      # Calculate metrics for this tick
      current_queue = 0
      # Track queue per lane for constraint checking
      for lane in self.sim.lanes:
        lane_queue = sum(1 for v in lane.vehicles if v.speed < 1.0)
        current_queue += lane_queue
        max_queue_per_lane = max(max_queue_per_lane, lane_queue)

        # Check if lane exceeds MAX_QUEUE_PER_LANE
        if lane_queue > MAX_QUEUE_PER_LANE:
          queue_violations += 1
          all_lanes_within_limit = False
          # Track excess queue for per-step penalty (not per-tick)
          excess_queue = lane_queue - MAX_QUEUE_PER_LANE
          total_excess_queue = max(total_excess_queue, excess_queue)

        # Track wait times
        for v in lane.vehicles:
          max_wait_time = max(max_wait_time, v.wait_time)

      total_queue_len += current_queue

    # Calculate cumulative delay at end of step (Da_t+1)
    # Sum of all wait_times of all vehicles currently in the system
    cumulative_delay_end = sum(
      v.wait_time for lane in self.sim.lanes for v in lane.vehicles
    )

    # Calculate vehicle count at end for throughput
    vehicle_count_end = sum(len(lane.vehicles) for lane in self.sim.lanes)
    vehicles_exited = vehicle_count_start + vehicles_spawned - vehicle_count_end

    # Delay change reward: r_t = Da_t - Da_t+1
    # Positive reward when delay decreases (Da_t > Da_t+1)
    # Negative reward when delay increases (Da_t < Da_t+1)
    delay_change = cumulative_delay_start - cumulative_delay_end

    throughput_reward = vehicles_exited * REWARD_THROUGHPUT_WEIGHT
    reward += throughput_reward

    if REWARD_USE_HYBRID:
      reward += delay_change * REWARD_DELAY_WEIGHT

    avg_queue = total_queue_len / 50.0
    reward -= avg_queue * REWARD_QUEUE_WEIGHT * 50

    if total_excess_queue > 0:
      reward -= total_excess_queue * REWARD_QUEUE_VIOLATION_PENALTY

    # Phase timing reward component
    phase_timing_reward = 0.0
    long_green_penalty = 0.0

    for intersection in self.sim.intersections:
      if not intersection.in_transition:
        phase_duration = intersection.phase_duration

        # Penalty for keeping green too long when there's no traffic
        # Check if there's traffic waiting for this phase
        active_lanes = intersection.phases[intersection.curr_phase]
        has_traffic = False
        for lane_name in active_lanes:
          if lane_name in intersection.lane_map:
            lane = intersection.lane_map[lane_name]
            if any(v.speed < 1.0 for v in lane.vehicles):
              has_traffic = True
              break

        # If no traffic and green has been on too long, apply penalty
        if not has_traffic and phase_duration > IDEAL_GREEN_TIME:
          excess_time = min(
            phase_duration - IDEAL_GREEN_TIME, MAX_GREEN_TIME - IDEAL_GREEN_TIME
          )
          long_green_penalty += excess_time * REWARD_LONG_GREEN_PENALTY

        # Reward for keeping green in the ideal window (when there's traffic)
        if has_traffic and MIN_GREEN_TIME <= phase_duration <= IDEAL_GREEN_TIME:
          phase_timing_reward += REWARD_PHASE_TIMING_BASE

    reward -= early_switch_penalty * REWARD_PHASE_TIMING_WEIGHT
    reward -= long_green_penalty * REWARD_PHASE_TIMING_WEIGHT
    reward += phase_timing_reward * REWARD_PHASE_TIMING_WEIGHT

    if all_lanes_within_limit and avg_queue > 0:
      reward += REWARD_EFFICIENCY_BONUS
    gridlock_detected = False
    coordination_reward = 0.0

    if self.scenario_name == "B":
      # Scenario B: Coordination reward for vehicles on arterial road
      arterial_vehicles = 0
      for lane in self.sim.lanes:
        if "arterial" in lane.name.lower():
          arterial_vehicles += len(lane.vehicles)
      coordination_reward = min(arterial_vehicles * REWARD_COORDINATION_WEIGHT, 2.0)
      reward += coordination_reward

    elif self.scenario_name == "C":
      # Scenario C: Gridlock detection and penalty
      # Gridlock occurs when all intersections have queues but none can proceed
      # (all phases are red or all have queues waiting)
      if len(self.sim.intersections) >= 4:
        all_intersections_blocked = True
        for intersection in self.sim.intersections:
          if not intersection.in_transition:
            # Check if current phase has no traffic waiting
            active_lanes = intersection.phases[intersection.curr_phase]
            has_traffic_in_active = False
            for lane_name in active_lanes:
              if lane_name in intersection.lane_map:
                lane = intersection.lane_map[lane_name]
                if any(v.speed < 1.0 for v in lane.vehicles):
                  has_traffic_in_active = True
                  break

            # Check if other phases have queues
            has_queues_elsewhere = False
            for phase_idx, phase_lanes in enumerate(intersection.phases):
              if phase_idx != intersection.curr_phase:
                for lane_name in phase_lanes:
                  if lane_name in intersection.lane_map:
                    lane = intersection.lane_map[lane_name]
                    if any(v.speed < 1.0 for v in lane.vehicles):
                      has_queues_elsewhere = True
                      break
                  if has_queues_elsewhere:
                    break

            # If current phase has no traffic but other phases have queues, not blocked
            if not has_traffic_in_active and not has_queues_elsewhere:
              all_intersections_blocked = False
              break
            elif has_traffic_in_active:
              # Current phase has traffic, can proceed
              all_intersections_blocked = False
              break

        gridlock_detected = all_intersections_blocked

      if gridlock_detected:
        reward -= REWARD_GRIDLOCK_PENALTY

    # Update for next step (end of this step becomes start of next)
    self.prev_cumulative_delay = cumulative_delay_end
    self.prev_vehicle_count = vehicle_count_end

    # Render once per RL step (after all physics ticks) for clearer observation
    if self.render_mode == "human":
      self.render()

    self.step_count += 1
    terminated = False
    truncated = self.step_count > 100

    # --- LOGGING METRICS ---
    # We pass these in the 'info' dict.
    # The Monitor wrapper will pick these up if configured,
    # or we access them via custom callback.
    avg_queue = total_queue_len / 50.0
    avg_phase_duration = sum(
      i.phase_duration for i in self.sim.intersections if not i.in_transition
    ) / max(len(self.sim.intersections), 1)

    # Calculate average queue violations per tick
    avg_queue_violations = queue_violations / 50.0

    info = {
      "traffic/avg_queue_length": avg_queue,
      "traffic/max_wait_time": max_wait_time,
      "traffic/cumulative_delay": cumulative_delay_end,
      "traffic/delay_change": delay_change,
      "traffic/avg_phase_duration": avg_phase_duration,
      "traffic/max_queue_per_lane": max_queue_per_lane,
      "traffic/queue_violations": avg_queue_violations,
      "traffic/vehicles_exited": vehicles_exited,
      "traffic/vehicles_spawned": vehicles_spawned,
      "traffic/reward_throughput": throughput_reward,
      "traffic/reward_queue_component": -avg_queue * REWARD_QUEUE_WEIGHT * 50,
      "traffic/reward_queue_violation": -total_excess_queue
      * REWARD_QUEUE_VIOLATION_PENALTY
      if total_excess_queue > 0
      else 0.0,
      "traffic/reward_delay_component": delay_change * REWARD_DELAY_WEIGHT
      if REWARD_USE_HYBRID
      else 0.0,
      "traffic/reward_efficiency_bonus": REWARD_EFFICIENCY_BONUS
      if all_lanes_within_limit and avg_queue > 0
      else 0.0,
      "traffic/reward_early_switch_penalty": -early_switch_penalty
      * REWARD_PHASE_TIMING_WEIGHT,
      "traffic/reward_long_green_penalty": -long_green_penalty
      * REWARD_PHASE_TIMING_WEIGHT,
      "traffic/reward_phase_timing": phase_timing_reward * REWARD_PHASE_TIMING_WEIGHT,
      "traffic/reward_coordination": coordination_reward,
      "traffic/reward_gridlock_penalty": -REWARD_GRIDLOCK_PENALTY
      if gridlock_detected
      else 0.0,
      "traffic/reward_total": reward,
      "scenario": self.scenario_name,
    }

    return self._get_obs(), reward, terminated, truncated, info

  def _get_obs(self):
    """
    Extract observation from simulation.
    Format: [I1_N_Queue, I1_S_Queue, I1_E_Queue, I1_W_Queue, I1_Phase,
             I2_N_Queue, I2_S_Queue, I2_E_Queue, I2_W_Queue, I2_Phase,
             ...]
    Fixed size: 20 values (4 intersections × 5 values each)
    """
    max_obs_size = get_max_observation_size()
    obs = []

    # Extract observations for each intersection
    for intersection in self.sim.intersections:
      # Get queue lengths for each direction
      # Order: North, South, East, West
      # Direction patterns to search for in lane_map (order matters)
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
          for lane in self.sim.lanes:
            if pattern in lane.name.lower() and "_in" in lane.name:
              # Check if this lane is associated with this intersection
              # by checking if it's in any of the intersection's phases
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

    # Truncate if somehow larger (shouldn't happen)
    obs = obs[:max_obs_size]

    return np.array(obs, dtype=np.float32)

  def render(self):
    if self.renderer is None:
      self.renderer = TrafficRenderer(self.sim)
    else:
      # Update sim reference and recalculate viewport if needed
      if self.renderer.sim != self.sim:
        self.renderer.update_sim(self.sim)
    self.renderer.draw()

  def close(self):
    if self.renderer:
      import pygame

      # Only quit if pygame is initialized
      if pygame.get_init():
        pygame.quit()
      self.renderer = None
