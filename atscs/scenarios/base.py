"""
Base utilities and helpers for scenario creation.
"""

import numpy as np

from ..config import MAX_SPAWN_SPEED, MIN_SPAWN_SPEED
from ..core import Vehicle


def spawn_traffic(sim, spawn_rate=0.01):
  """
  Spawn vehicles probabilistically on incoming lanes.

  Args:
    sim: TrafficSim instance
    spawn_rate: Probability of spawning per tick per lane (default: 0.01 = 1%)
                - Low traffic: 0.003 (~2 cars/min/lane)
                - Medium traffic: 0.01 (~6 cars/min/lane)
                - Heavy traffic: 0.02 (~12 cars/min/lane)
  """
  for lane in sim.lanes:
    # Only spawn on incoming lanes (those that enter the intersection)
    if "_in" in lane.name and np.random.rand() < spawn_rate:
      # Check overlap - don't spawn if there's a vehicle within 10m
      if not any(v.position < 10 for v in lane.vehicles):
        # Spawn with random speed in range [MIN_SPAWN_SPEED, MAX_SPAWN_SPEED]
        spawn_speed = np.random.uniform(MIN_SPAWN_SPEED, MAX_SPAWN_SPEED)
        # Use spawn_speed as both initial speed and max_speed for the vehicle
        lane.add(Vehicle(lane, 0, spawn_speed, max_speed=spawn_speed))


def create_standard_intersection_lanes(
  intersection_center, road_length, lane_offset, half_size
):
  """
  Helper function to create standard 4-way intersection lanes.

  Args:
    intersection_center: (x, y) tuple for intersection center
    road_length: Length of road from intersection to edge
    lane_offset: Offset for lanes (typically LANE_WIDTH / 2)
    half_size: Half of intersection size

  Returns:
    Dictionary with lane objects keyed by name
  """
  cx, cy = intersection_center

  # HORIZONTAL ROAD (East-West)
  # Eastbound lane (left to right) - offset upward (positive y)
  e_west_in = Lane(
    "e_west_in",
    road_length - half_size,
    (cx - road_length, cy + lane_offset),
    (cx - half_size, cy + lane_offset),
  )
  e_west_out = Lane(
    "e_west_out",
    road_length - half_size,
    (cx + half_size, cy + lane_offset),
    (cx + road_length, cy + lane_offset),
  )
  e_west_in.next_lane = e_west_out

  # Westbound lane (right to left) - offset downward (negative y)
  w_east_in = Lane(
    "w_east_in",
    road_length - half_size,
    (cx + road_length, cy - lane_offset),
    (cx + half_size, cy - lane_offset),
  )
  w_east_out = Lane(
    "w_east_out",
    road_length - half_size,
    (cx - half_size, cy - lane_offset),
    (cx - road_length, cy - lane_offset),
  )
  w_east_in.next_lane = w_east_out

  # VERTICAL ROAD (North-South)
  # Northbound lane (bottom to top, going up) - offset right (positive x)
  n_south_in = Lane(
    "n_south_in",
    road_length - half_size,
    (cx + lane_offset, cy - road_length),
    (cx + lane_offset, cy - half_size),
  )
  n_south_out = Lane(
    "n_south_out",
    road_length - half_size,
    (cx + lane_offset, cy + half_size),
    (cx + lane_offset, cy + road_length),
  )
  n_south_in.next_lane = n_south_out

  # Southbound lane (top to bottom, going down) - offset left (negative x)
  s_north_in = Lane(
    "s_north_in",
    road_length - half_size,
    (cx - lane_offset, cy + road_length),
    (cx - lane_offset, cy + half_size),
  )
  s_north_out = Lane(
    "s_north_out",
    road_length - half_size,
    (cx - lane_offset, cy - half_size),
    (cx - lane_offset, cy - road_length),
  )
  s_north_in.next_lane = s_north_out

  return {
    "e_west_in": e_west_in,
    "e_west_out": e_west_out,
    "w_east_in": w_east_in,
    "w_east_out": w_east_out,
    "n_south_in": n_south_in,
    "n_south_out": n_south_out,
    "s_north_in": s_north_in,
    "s_north_out": s_north_out,
  }


# Import Lane here to avoid circular imports
from ..core import Lane
