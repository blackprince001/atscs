"""
Simple Traffic Light Test

This script demonstrates automatic traffic light cycling with:
- 4 individual phases (North, South, East, West)
- 10 seconds green per direction
- 10x slower speeds for better observation
- Reduced spawn rates for manageable traffic
"""

import sys
from pathlib import Path

# Add parent directory to path to import atscs
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pygame

from atscs.config import (
  DT,
  IDM_DELTA,
  IDM_S0,
  IDM_T,
  LANE_WIDTH,
)
from atscs.core import Intersection, Lane, TrafficSim, Vehicle
from atscs.renderer import TrafficRenderer

# Test-specific configuration
# Realistic city intersection speeds (28-36 km/h) - observable but realistic
TEST_MAX_SPEED = 9.0  # m/s (~32 km/h, realistic city speed)
TEST_SPAWN_SPEED = 7.0  # m/s (initial spawn speed, slightly below max)
TEST_SPAWN_RATE = 0.008  # 0.8% per tick (~5 cars/min/lane - moderate traffic)
TEST_PHASE_DURATION = 10.0  # seconds per phase
# Reduced but still realistic acceleration/deceleration
TEST_IDM_A = 1.5  # m/s² (realistic car acceleration, reduced from typical 2-3)
TEST_IDM_B = 2.5  # m/s² (realistic car deceleration, reduced from typical 3-5)


def create_test_intersection():
  """
  Creates a two-way intersection with 4 individual phases.
  Each phase activates only one direction's light.
  """
  sim = TrafficSim()

  # Intersection boundaries (10m x 10m intersection)
  intersection_size = 10.0
  half_size = intersection_size / 2

  # Road length from intersection to edge
  road_length = 100.0

  # Lane offset: offset lanes by half lane width so they're side by side
  lane_offset = LANE_WIDTH / 2

  # HORIZONTAL ROAD (East-West)
  # Eastbound lane (left to right) - offset upward (positive y)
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

  # Westbound lane (right to left) - offset downward (negative y)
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

  # VERTICAL ROAD (North-South)
  # Northbound lane (bottom to top, going up) - offset right (positive x)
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

  # Southbound lane (top to bottom, going down) - offset left (negative x)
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

  # All lanes
  sim.lanes = [
    e_west_in,
    e_west_out,  # Eastbound
    w_east_in,
    w_east_out,  # Westbound
    n_south_in,
    n_south_out,  # Northbound
    s_north_in,
    s_north_out,  # Southbound
  ]

  # Intersection Logic - 4 individual phases
  # Phase 0: North only
  # Phase 1: South only
  # Phase 2: East only
  # Phase 3: West only
  phases = [
    ["n_south_in"],  # Phase 0: North only
    ["s_north_in"],  # Phase 1: South only
    ["e_west_in"],  # Phase 2: East only
    ["w_east_in"],  # Phase 3: West only
  ]

  # Map of incoming lanes to their lane objects
  lane_map = {
    "n_south_in": n_south_in,
    "s_north_in": s_north_in,
    "e_west_in": e_west_in,
    "w_east_in": w_east_in,
  }

  sim.intersections.append(Intersection("center", phases, lane_map))

  return sim


class TestVehicle(Vehicle):
  """Vehicle with modified speed limits for test."""

  def update(self, dt, leader_info):
    # IDM Logic with test speed limits
    gap = leader_info[0] if leader_info else 1000.0
    v_lead = leader_info[1] if leader_info else 0.0
    delta_v = self.speed - v_lead

    s_star = IDM_S0 + max(
      0,
      self.speed * IDM_T
      + (self.speed * delta_v) / (2 * np.sqrt(TEST_IDM_A * TEST_IDM_B)),
    )
    accel = TEST_IDM_A * (
      1 - (self.speed / TEST_MAX_SPEED) ** IDM_DELTA - (s_star / max(gap, 0.1)) ** 2
    )

    self.speed += accel * dt
    self.speed = max(0.0, min(self.speed, TEST_MAX_SPEED))  # Cap at test max speed
    self.position += self.speed * dt

    if self.speed < 0.1:
      self.wait_time += dt


def spawn_test_traffic(sim):
  """Spawn vehicles with reduced rate for test."""
  for lane in sim.lanes:
    # Only spawn on incoming lanes (those that enter the intersection)
    if "_in" in lane.name and np.random.rand() < TEST_SPAWN_RATE:
      # Check overlap - don't spawn if there's a vehicle within 10m
      if not any(v.position < 10 for v in lane.vehicles):
        # Create test vehicle with slower initial speed
        veh = TestVehicle(lane, 0, TEST_SPAWN_SPEED)
        lane.add(veh)


def get_phase_name(phase_idx):
  """Get human-readable phase name."""
  names = ["North", "South", "East", "West"]
  return names[phase_idx] if 0 <= phase_idx < len(names) else "Unknown"


def main():
  """Main test loop with automatic light cycling."""
  print("Starting Simple Traffic Light Test")
  print(f"Max Speed: {TEST_MAX_SPEED} m/s")
  print(f"Spawn Rate: {TEST_SPAWN_RATE * 100}% per tick")
  print(f"Phase Duration: {TEST_PHASE_DURATION} seconds")
  print("Press ESC or close window to exit\n")

  # Create simulation
  sim = create_test_intersection()

  # Initialize renderer
  renderer = TrafficRenderer(sim)

  # Initialize pygame clock
  clock = pygame.time.Clock()

  # Phase tracking
  phase_timer = 0.0
  current_phase = 0
  intersection = sim.intersections[0]

  # Set initial phase
  intersection.curr_phase = 0
  intersection.apply_phase()

  print(f"Phase {current_phase}: {get_phase_name(current_phase)} - GREEN")
  print("Other directions: RED\n")

  running = True
  while running:
    # Handle events
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        running = False
      elif event.type == pygame.KEYDOWN:
        if event.key == pygame.K_ESCAPE:
          running = False

    # Update phase timer
    phase_timer += DT

    # Check if we need to switch phases
    if phase_timer >= TEST_PHASE_DURATION:
      phase_timer = 0.0
      current_phase = (current_phase + 1) % 4
      intersection.curr_phase = current_phase
      intersection.apply_phase()
      print(f"Phase {current_phase}: {get_phase_name(current_phase)} - GREEN")
      print("Other directions: RED\n")

    # Spawn traffic
    spawn_test_traffic(sim)

    # Step simulation
    sim.step(DT)

    # Render
    renderer.draw()

    # Display phase info on screen
    phase_text = f"Phase: {get_phase_name(current_phase)} ({current_phase})"
    time_remaining = TEST_PHASE_DURATION - phase_timer
    timer_text = f"Time Remaining: {time_remaining:.1f}s"

    font = pygame.font.SysFont("Arial", 16, bold=True)
    phase_surface = font.render(phase_text, True, (255, 255, 0))
    timer_surface = font.render(timer_text, True, (255, 255, 0))

    renderer.screen.blit(phase_surface, (10, renderer.screen.get_height() - 60))
    renderer.screen.blit(timer_surface, (10, renderer.screen.get_height() - 40))

    pygame.display.flip()

    # Cap FPS (use higher FPS for smoother observation)
    clock.tick(20)  # 20 FPS for smoother visualization

  # Cleanup
  pygame.quit()
  print("\nTest completed. Goodbye!")


if __name__ == "__main__":
  main()
