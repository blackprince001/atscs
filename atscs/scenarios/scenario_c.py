from ..config import LANE_WIDTH
from ..core import Intersection, Lane, TrafficSim


def create_scenario_c():
  sim = TrafficSim()

  # Intersection boundaries (10m x 10m intersection)
  intersection_size = 10.0
  half_size = intersection_size / 2

  # Road length from intersection to edge
  road_length = 100.0

  # Distance between intersections
  grid_spacing = 200.0

  # Lane offset
  lane_offset = LANE_WIDTH / 2

  # Calculate intersection centers
  # I1: Top-left
  i1_center = (-grid_spacing / 2, grid_spacing / 2)
  # I2: Top-right
  i2_center = (grid_spacing / 2, grid_spacing / 2)
  # I3: Bottom-left
  i3_center = (-grid_spacing / 2, -grid_spacing / 2)
  # I4: Bottom-right
  i4_center = (grid_spacing / 2, -grid_spacing / 2)

  def create_intersection_lanes(center, prefix, road_length, half_size, lane_offset):
    """Create lanes for a single intersection."""
    cx, cy = center

    # Eastbound (left to right)
    e_west_in = Lane(
      f"{prefix}_e_west_in",
      road_length - half_size,
      (cx - road_length, cy + lane_offset),
      (cx - half_size, cy + lane_offset),
    )
    e_west_out = Lane(
      f"{prefix}_e_west_out",
      road_length - half_size,
      (cx + half_size, cy + lane_offset),
      (cx + road_length, cy + lane_offset),
    )
    e_west_in.next_lane = e_west_out

    # Westbound (right to left)
    w_east_in = Lane(
      f"{prefix}_w_east_in",
      road_length - half_size,
      (cx + road_length, cy - lane_offset),
      (cx + half_size, cy - lane_offset),
    )
    w_east_out = Lane(
      f"{prefix}_w_east_out",
      road_length - half_size,
      (cx - half_size, cy - lane_offset),
      (cx - road_length, cy - lane_offset),
    )
    w_east_in.next_lane = w_east_out

    # Northbound (bottom to top)
    n_south_in = Lane(
      f"{prefix}_n_south_in",
      road_length - half_size,
      (cx + lane_offset, cy - road_length),
      (cx + lane_offset, cy - half_size),
    )
    n_south_out = Lane(
      f"{prefix}_n_south_out",
      road_length - half_size,
      (cx + lane_offset, cy + half_size),
      (cx + lane_offset, cy + road_length),
    )
    n_south_in.next_lane = n_south_out

    # Southbound (top to bottom)
    s_north_in = Lane(
      f"{prefix}_s_north_in",
      road_length - half_size,
      (cx - lane_offset, cy + road_length),
      (cx - lane_offset, cy + half_size),
    )
    s_north_out = Lane(
      f"{prefix}_s_north_out",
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

  # Create lanes for each intersection
  i1_lanes = create_intersection_lanes(
    i1_center, "i1", road_length, half_size, lane_offset
  )
  i2_lanes = create_intersection_lanes(
    i2_center, "i2", road_length, half_size, lane_offset
  )
  i3_lanes = create_intersection_lanes(
    i3_center, "i3", road_length, half_size, lane_offset
  )
  i4_lanes = create_intersection_lanes(
    i4_center, "i4", road_length, half_size, lane_offset
  )

  # Connect intersections horizontally
  # I1 to I2 (eastbound)
  connecting_h_12 = Lane(
    "connecting_h_12",
    grid_spacing - intersection_size,
    (i1_center[0] + half_size, i1_center[1] + lane_offset),
    (i2_center[0] - half_size, i2_center[1] + lane_offset),
  )
  i1_lanes["e_west_out"].next_lane = connecting_h_12
  connecting_h_12.next_lane = i2_lanes["e_west_in"]

  # I2 to I1 (westbound)
  connecting_h_21 = Lane(
    "connecting_h_21",
    grid_spacing - intersection_size,
    (i2_center[0] + half_size, i2_center[1] - lane_offset),
    (i1_center[0] - half_size, i1_center[1] - lane_offset),
  )
  i2_lanes["w_east_out"].next_lane = connecting_h_21
  connecting_h_21.next_lane = i1_lanes["w_east_in"]

  # I3 to I4 (eastbound)
  connecting_h_34 = Lane(
    "connecting_h_34",
    grid_spacing - intersection_size,
    (i3_center[0] + half_size, i3_center[1] + lane_offset),
    (i4_center[0] - half_size, i4_center[1] + lane_offset),
  )
  i3_lanes["e_west_out"].next_lane = connecting_h_34
  connecting_h_34.next_lane = i4_lanes["e_west_in"]

  # I4 to I3 (westbound)
  connecting_h_43 = Lane(
    "connecting_h_43",
    grid_spacing - intersection_size,
    (i4_center[0] + half_size, i4_center[1] - lane_offset),
    (i3_center[0] - half_size, i3_center[1] - lane_offset),
  )
  i4_lanes["w_east_out"].next_lane = connecting_h_43
  connecting_h_43.next_lane = i3_lanes["w_east_in"]

  # Connect intersections vertically
  # I1 to I3 (southbound)
  connecting_v_13 = Lane(
    "connecting_v_13",
    grid_spacing - intersection_size,
    (i1_center[0] - lane_offset, i1_center[1] + half_size),
    (i3_center[0] - lane_offset, i3_center[1] - half_size),
  )
  i1_lanes["s_north_out"].next_lane = connecting_v_13
  connecting_v_13.next_lane = i3_lanes["s_north_in"]

  # I3 to I1 (northbound)
  connecting_v_31 = Lane(
    "connecting_v_31",
    grid_spacing - intersection_size,
    (i3_center[0] + lane_offset, i3_center[1] + half_size),
    (i1_center[0] + lane_offset, i1_center[1] - half_size),
  )
  i3_lanes["n_south_out"].next_lane = connecting_v_31
  connecting_v_31.next_lane = i1_lanes["n_south_in"]

  # I2 to I4 (southbound)
  connecting_v_24 = Lane(
    "connecting_v_24",
    grid_spacing - intersection_size,
    (i2_center[0] - lane_offset, i2_center[1] + half_size),
    (i4_center[0] - lane_offset, i4_center[1] - half_size),
  )
  i2_lanes["s_north_out"].next_lane = connecting_v_24
  connecting_v_24.next_lane = i4_lanes["s_north_in"]

  # I4 to I2 (northbound)
  connecting_v_42 = Lane(
    "connecting_v_42",
    grid_spacing - intersection_size,
    (i4_center[0] + lane_offset, i4_center[1] + half_size),
    (i2_center[0] + lane_offset, i2_center[1] - half_size),
  )
  i4_lanes["n_south_out"].next_lane = connecting_v_42
  connecting_v_42.next_lane = i2_lanes["n_south_in"]

  # Collect all lanes
  all_lanes = (
    list(i1_lanes.values())
    + list(i2_lanes.values())
    + list(i3_lanes.values())
    + list(i4_lanes.values())
    + [
      connecting_h_12,
      connecting_h_21,
      connecting_h_34,
      connecting_h_43,
      connecting_v_13,
      connecting_v_31,
      connecting_v_24,
      connecting_v_42,
    ]
  )
  sim.lanes = all_lanes

  # Create intersections with standard phases
  # Phase 0: Vertical (North/South), Phase 1: Horizontal (East/West)
  standard_phases = [
    ["n_south_in", "s_north_in"],  # Vertical
    ["e_west_in", "w_east_in"],  # Horizontal
  ]

  i1_lane_map = {
    "n_south_in": i1_lanes["n_south_in"],
    "s_north_in": i1_lanes["s_north_in"],
    "e_west_in": i1_lanes["e_west_in"],
    "w_east_in": i1_lanes["w_east_in"],
  }
  sim.intersections.append(Intersection("i1", standard_phases, i1_lane_map))

  i2_lane_map = {
    "n_south_in": i2_lanes["n_south_in"],
    "s_north_in": i2_lanes["s_north_in"],
    "e_west_in": i2_lanes["e_west_in"],
    "w_east_in": i2_lanes["w_east_in"],
  }
  sim.intersections.append(Intersection("i2", standard_phases, i2_lane_map))

  i3_lane_map = {
    "n_south_in": i3_lanes["n_south_in"],
    "s_north_in": i3_lanes["s_north_in"],
    "e_west_in": i3_lanes["e_west_in"],
    "w_east_in": i3_lanes["w_east_in"],
  }
  sim.intersections.append(Intersection("i3", standard_phases, i3_lane_map))

  i4_lane_map = {
    "n_south_in": i4_lanes["n_south_in"],
    "s_north_in": i4_lanes["s_north_in"],
    "e_west_in": i4_lanes["e_west_in"],
    "w_east_in": i4_lanes["w_east_in"],
  }
  sim.intersections.append(Intersection("i4", standard_phases, i4_lane_map))

  return sim
