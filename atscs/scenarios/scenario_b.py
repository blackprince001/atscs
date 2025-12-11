from ..config import LANE_WIDTH
from ..core import Intersection, Lane, TrafficSim


def create_scenario_b():
  sim = TrafficSim()

  intersection_size = 10.0
  half_size = intersection_size / 2
  road_length = 100.0
  arterial_length = 200.0
  lane_offset = LANE_WIDTH / 2

  i1_center_x = -arterial_length / 2
  i1_center_y = 0.0
  i2_center_x = arterial_length / 2
  i2_center_y = 0.0
  i1_e_west_in = Lane(
    "i1_e_west_in",
    road_length - half_size,
    (i1_center_x - road_length, i1_center_y + lane_offset),
    (i1_center_x - half_size, i1_center_y + lane_offset),
  )
  i1_e_west_out = Lane(
    "i1_e_west_out",
    road_length - half_size,
    (i1_center_x + half_size, i1_center_y + lane_offset),
    (i1_center_x + arterial_length / 2, i1_center_y + lane_offset),
  )
  i1_e_west_in.next_lane = i1_e_west_out

  i1_w_east_in = Lane(
    "i1_w_east_in",
    road_length - half_size,
    (i1_center_x + arterial_length / 2, i1_center_y - lane_offset),
    (i1_center_x + half_size, i1_center_y - lane_offset),
  )
  i1_w_east_out = Lane(
    "i1_w_east_out",
    road_length - half_size,
    (i1_center_x - half_size, i1_center_y - lane_offset),
    (i1_center_x - road_length, i1_center_y - lane_offset),
  )
  i1_w_east_in.next_lane = i1_w_east_out

  # Connecting arterial road (between intersections)
  arterial_east = Lane(
    "arterial_east",
    arterial_length,
    (i1_center_x + half_size, i1_center_y + lane_offset),
    (i2_center_x - half_size, i2_center_y + lane_offset),
  )
  arterial_west = Lane(
    "arterial_west",
    arterial_length,
    (i2_center_x + half_size, i2_center_y - lane_offset),
    (i1_center_x - half_size, i1_center_y - lane_offset),
  )

  # Connect arterial road
  i1_e_west_out.next_lane = arterial_east
  arterial_east.next_lane = None  # Will connect to I2
  arterial_west.next_lane = i1_w_east_in

  # INTERSECTION 2 (Right) - Horizontal road only (East-West)
  # Eastbound lane (left to right) - offset upward
  i2_e_west_in = Lane(
    "i2_e_west_in",
    road_length - half_size,
    (i2_center_x - arterial_length / 2, i2_center_y + lane_offset),
    (i2_center_x - half_size, i2_center_y + lane_offset),
  )
  i2_e_west_out = Lane(
    "i2_e_west_out",
    road_length - half_size,
    (i2_center_x + half_size, i2_center_y + lane_offset),
    (i2_center_x + road_length, i2_center_y + lane_offset),
  )
  i2_e_west_in.next_lane = i2_e_west_out

  # Westbound lane (right to left) - offset downward
  i2_w_east_in = Lane(
    "i2_w_east_in",
    road_length - half_size,
    (i2_center_x + road_length, i2_center_y - lane_offset),
    (i2_center_x + half_size, i2_center_y - lane_offset),
  )
  i2_w_east_out = Lane(
    "i2_w_east_out",
    road_length - half_size,
    (i2_center_x - half_size, i2_center_y - lane_offset),
    (i2_center_x - arterial_length / 2, i2_center_y - lane_offset),
  )
  i2_w_east_in.next_lane = i2_w_east_out

  # Connect arterial road to Intersection 2
  arterial_east.next_lane = i2_e_west_in
  i2_w_east_out.next_lane = arterial_west

  # All lanes
  sim.lanes = [
    # Intersection 1 lanes
    i1_e_west_in,
    i1_e_west_out,
    i1_w_east_in,
    i1_w_east_out,
    # Arterial road
    arterial_east,
    arterial_west,
    # Intersection 2 lanes
    i2_e_west_in,
    i2_e_west_out,
    i2_w_east_in,
    i2_w_east_out,
  ]

  # Intersection 1: Phase 0 = Eastbound, Phase 1 = Westbound
  i1_phases = [
    ["i1_e_west_in"],  # Phase 0: Eastbound
    ["i1_w_east_in"],  # Phase 1: Westbound
  ]
  i1_lane_map = {
    "i1_e_west_in": i1_e_west_in,
    "i1_w_east_in": i1_w_east_in,
  }
  sim.intersections.append(Intersection("intersection_1", i1_phases, i1_lane_map))

  # Intersection 2: Phase 0 = Eastbound, Phase 1 = Westbound
  i2_phases = [
    ["i2_e_west_in"],  # Phase 0: Eastbound
    ["i2_w_east_in"],  # Phase 1: Westbound
  ]
  i2_lane_map = {
    "i2_e_west_in": i2_e_west_in,
    "i2_w_east_in": i2_w_east_in,
  }
  sim.intersections.append(Intersection("intersection_2", i2_phases, i2_lane_map))

  return sim
