from ..config import LANE_WIDTH
from ..core import Intersection, TrafficSim


def create_scenario_a():
  sim = TrafficSim()

  intersection_size = 10.0
  half_size = intersection_size / 2
  road_length = 100.0
  lane_offset = LANE_WIDTH / 2
  e_west_in = Lane(
    "e_west_in",
    road_length - half_size,
    (-road_length, lane_offset),
    (-half_size, lane_offset),
  )
  e_west_out = Lane(
    "e_west_out",
    road_length - half_size,
    (half_size, lane_offset),
    (road_length, lane_offset),
  )
  e_west_in.next_lane = e_west_out

  w_east_in = Lane(
    "w_east_in",
    road_length - half_size,
    (road_length, -lane_offset),
    (half_size, -lane_offset),
  )
  w_east_out = Lane(
    "w_east_out",
    road_length - half_size,
    (-half_size, -lane_offset),
    (-road_length, -lane_offset),
  )
  w_east_in.next_lane = w_east_out

  n_south_in = Lane(
    "n_south_in",
    road_length - half_size,
    (lane_offset, -road_length),
    (lane_offset, -half_size),
  )
  n_south_out = Lane(
    "n_south_out",
    road_length - half_size,
    (lane_offset, half_size),
    (lane_offset, road_length),
  )
  n_south_in.next_lane = n_south_out

  s_north_in = Lane(
    "s_north_in",
    road_length - half_size,
    (-lane_offset, road_length),
    (-lane_offset, half_size),
  )
  s_north_out = Lane(
    "s_north_out",
    road_length - half_size,
    (-lane_offset, -half_size),
    (-lane_offset, -road_length),
  )
  s_north_in.next_lane = s_north_out

  sim.lanes = [
    e_west_in,
    e_west_out,
    w_east_in,
    w_east_out,
    n_south_in,
    n_south_out,
    s_north_in,
    s_north_out,
  ]

  phases = [
    ["n_south_in", "s_north_in"],
    ["e_west_in", "w_east_in"],
  ]

  lane_map = {
    "n_south_in": n_south_in,
    "s_north_in": s_north_in,
    "e_west_in": e_west_in,
    "w_east_in": w_east_in,
  }

  sim.intersections.append(Intersection("center", phases, lane_map))

  return sim


from ..core import Lane
