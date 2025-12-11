import math

import pygame

from .config import (
  ASPHALT,
  BLACK,
  CAR_COLOR,
  CAR_LENGTH,
  CAR_SLOW,
  CAR_STOPPED,
  GREEN,
  GREY,
  INTERSECTION_AREA,
  LANE_WIDTH,
  MAX_SPEED,
  PIXELS_PER_METER,
  RED,
  ROAD_EDGE,
  ROAD_MARKING,
  SCREEN_HEIGHT,
  SCREEN_WIDTH,
  WHITE,
  YELLOW,
)


class TrafficRenderer:
  def __init__(self, sim):
    # Initialize pygame if not already initialized
    if not pygame.get_init():
      pygame.init()
    self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Traffic Signal Control - RL Training")
    self.sim = sim
    self.font = pygame.font.SysFont("Arial", 14)
    self.bold_font = pygame.font.SysFont("Arial", 16, bold=True)

    # Calculate viewport bounds and scaling
    self._calculate_viewport()

  def update_sim(self, sim):
    """Update the simulation reference and recalculate viewport."""
    self.sim = sim
    self._calculate_viewport()

  def _calculate_viewport(self):
    """Calculate viewport bounds and scaling to fit all lanes."""
    if not self.sim.lanes:
      # Default viewport
      self.view_min_x = -100.0
      self.view_max_x = 100.0
      self.view_min_y = -100.0
      self.view_max_y = 100.0
    else:
      # Find bounds of all lanes
      all_x = []
      all_y = []
      for lane in self.sim.lanes:
        all_x.extend([lane.start_pos[0], lane.end_pos[0]])
        all_y.extend([lane.start_pos[1], lane.end_pos[1]])

      # Add padding (10% on each side)
      x_range = max(all_x) - min(all_x)
      y_range = max(all_y) - min(all_y)
      padding_x = max(x_range * 0.1, 20.0)
      padding_y = max(y_range * 0.1, 20.0)

      self.view_min_x = min(all_x) - padding_x
      self.view_max_x = max(all_x) + padding_x
      self.view_min_y = min(all_y) - padding_y
      self.view_max_y = max(all_y) + padding_y

    # Calculate scaling to fit screen
    world_width = self.view_max_x - self.view_min_x
    world_height = self.view_max_y - self.view_min_y

    # Use smaller scale to fit both dimensions
    scale_x = (SCREEN_WIDTH * 0.95) / world_width  # 95% of screen to leave margin
    scale_y = (SCREEN_HEIGHT * 0.95) / world_height
    self.pixels_per_meter = min(scale_x, scale_y)

    # Calculate center offset
    world_center_x = (self.view_min_x + self.view_max_x) / 2
    world_center_y = (self.view_min_y + self.view_max_y) / 2
    self.screen_center_x = SCREEN_WIDTH // 2
    self.screen_center_y = SCREEN_HEIGHT // 2
    self.world_center_x = world_center_x
    self.world_center_y = world_center_y

  def _to_screen(self, x, y):
    """Convert physics meters to screen pixels with auto-scaling."""
    # Translate to world center, scale, then translate to screen center
    dx = (x - self.world_center_x) * self.pixels_per_meter
    dy = (y - self.world_center_y) * self.pixels_per_meter
    sx = self.screen_center_x + dx
    sy = self.screen_center_y - dy  # Y flip for physics -> screen
    return int(sx), int(sy)

  def _draw_road_surface(self, start, end, width):
    """Draw road surface with proper width."""
    # Calculate perpendicular vector for road width
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length == 0:
      return

    # Perpendicular vector (normalized)
    perp_x = -dy / length
    perp_y = dx / length

    # Half width in world units (meters)
    half_width = width / 2

    # Calculate corners of road rectangle
    corners = [
      (start[0] + perp_x * half_width, start[1] + perp_y * half_width),
      (start[0] - perp_x * half_width, start[1] - perp_y * half_width),
      (end[0] - perp_x * half_width, end[1] - perp_y * half_width),
      (end[0] + perp_x * half_width, end[1] + perp_y * half_width),
    ]

    # Convert to screen coordinates
    screen_corners = [self._to_screen(x, y) for x, y in corners]

    # Draw road surface
    pygame.draw.polygon(self.screen, ASPHALT, screen_corners)
    # Draw road edges
    pygame.draw.polygon(
      self.screen,
      ROAD_EDGE,
      screen_corners,
      max(1, int(2 * self.pixels_per_meter / PIXELS_PER_METER)),
    )

  def _draw_lane_markings(self, start, end):
    """Draw dashed center line for lane markings."""
    # Calculate direction vector
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.sqrt(dx * dx + dy * dy)
    if length == 0:
      return

    # Normalize direction
    dx /= length
    dy /= length

    # Draw dashed line (dash length: 2m, gap: 2m) in world coordinates
    dash_length = 2.0  # meters
    gap_length = 2.0  # meters
    current_pos = 0.0

    while current_pos < length:
      # Start of dash
      dash_start_x = start[0] + dx * current_pos
      dash_start_y = start[1] + dy * current_pos
      dash_start = self._to_screen(dash_start_x, dash_start_y)

      # End of dash
      dash_end_pos = min(current_pos + dash_length, length)
      dash_end_x = start[0] + dx * dash_end_pos
      dash_end_y = start[1] + dy * dash_end_pos
      dash_end = self._to_screen(dash_end_x, dash_end_y)

      line_width = max(1, int(2 * self.pixels_per_meter / PIXELS_PER_METER))
      pygame.draw.line(self.screen, ROAD_MARKING, dash_start, dash_end, line_width)
      current_pos += dash_length + gap_length

  def _draw_intersection(self, center_x, center_y):
    """Draw intersection area as a square at the given position."""
    intersection_size = 10.0  # meters
    center = self._to_screen(center_x, center_y)
    half_size_px = (intersection_size / 2) * self.pixels_per_meter

    # Draw intersection area
    rect = pygame.Rect(
      center[0] - half_size_px,
      center[1] - half_size_px,
      2 * half_size_px,
      2 * half_size_px,
    )
    pygame.draw.rect(self.screen, INTERSECTION_AREA, rect)
    edge_width = max(2, int(3 * self.pixels_per_meter / PIXELS_PER_METER))
    pygame.draw.rect(self.screen, ROAD_EDGE, rect, edge_width)

  def _get_intersection_center(self, intersection):
    """Calculate intersection center from incoming lane positions."""
    if not intersection.lane_map:
      return (0.0, 0.0)

    # Calculate center as average of incoming lane end positions
    x_sum = 0.0
    y_sum = 0.0
    count = 0

    for lane_name, lane in intersection.lane_map.items():
      if "_in" in lane_name:
        x_sum += lane.end_pos[0]
        y_sum += lane.end_pos[1]
        count += 1

    if count > 0:
      return (x_sum / count, y_sum / count)
    return (0.0, 0.0)

  def _draw_traffic_light(self, lane, position):
    """Draw traffic light signal at intersection edge."""
    # Determine light state
    if lane.is_red_light:
      light_color = RED
    else:
      light_color = GREEN

    # Draw light pole (small rectangle)
    pole_width = 4
    pole_height = 15
    screen_pos = self._to_screen(*position)

    # Calculate direction from lane (normalized)
    dx = lane.end_pos[0] - lane.start_pos[0]
    dy = lane.end_pos[1] - lane.start_pos[1]
    length = math.sqrt(dx * dx + dy * dy)

    if length > 0:
      # Normalize direction
      dx_norm = dx / length
      dy_norm = dy / length

      # Position light at intersection edge, slightly offset perpendicular to lane
      # Offset distance: 1.5 meters from the intersection edge
      offset_dist = 1.5

      # Perpendicular vector (for side positioning)
      perp_x = -dy_norm
      perp_y = dx_norm

      # Position: at intersection edge, offset perpendicular to show which lane it controls
      # Move slightly back along the lane direction and to the side
      light_x = position[0] - dx_norm * 0.5 + perp_x * offset_dist
      light_y = position[1] - dy_norm * 0.5 + perp_y * offset_dist
      light_pos = self._to_screen(light_x, light_y)
    else:
      light_pos = screen_pos

    # Draw pole
    pole_rect = pygame.Rect(
      light_pos[0] - pole_width // 2,
      light_pos[1] - pole_height,
      pole_width,
      pole_height,
    )
    pygame.draw.rect(self.screen, GREY, pole_rect)

    # Draw light circle (larger and more visible)
    light_radius = 8
    light_center = (light_pos[0], light_pos[1] - pole_height + light_radius + 2)
    pygame.draw.circle(self.screen, light_color, light_center, light_radius)
    pygame.draw.circle(self.screen, WHITE, light_center, light_radius, 2)

    # Draw a glow effect for better visibility
    if light_color == GREEN:
      glow_color = (0, 200, 0)
    else:
      glow_color = (200, 0, 0)
    pygame.draw.circle(self.screen, glow_color, light_center, light_radius + 2, 1)

  def _draw_vehicle(self, vehicle, lane):
    """Draw vehicle as a proper car shape with direction."""
    # Calculate position along lane
    t = vehicle.position / lane.length
    lx = lane.start_pos[0] + (lane.end_pos[0] - lane.start_pos[0]) * t
    ly = lane.start_pos[1] + (lane.end_pos[1] - lane.start_pos[1]) * t

    # Calculate direction (angle) of lane
    dx = lane.end_pos[0] - lane.start_pos[0]
    dy = lane.end_pos[1] - lane.start_pos[1]
    angle = math.atan2(dy, dx)

    screen_pos = self._to_screen(lx, ly)

    # Determine vehicle color based on speed
    if vehicle.speed < 0.5:
      color = CAR_STOPPED
    elif vehicle.speed < MAX_SPEED * 0.5:
      color = CAR_SLOW
    else:
      color = CAR_COLOR

    # Car dimensions in pixels (scaled)
    car_length_px = int(CAR_LENGTH * self.pixels_per_meter)
    car_width_px = int((CAR_LENGTH * 0.6) * self.pixels_per_meter)

    # Create car rectangle points (rotated)
    half_length = car_length_px / 2
    half_width = car_width_px / 2

    # Car corners (before rotation)
    corners = [
      (-half_length, -half_width),  # Front left
      (half_length, -half_width),  # Front right
      (half_length, half_width),  # Back right
      (-half_length, half_width),  # Back left
    ]

    # Rotate corners
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    rotated_corners = []
    for x, y in corners:
      rx = x * cos_a - y * sin_a
      ry = x * sin_a + y * cos_a
      rotated_corners.append((screen_pos[0] + rx, screen_pos[1] - ry))

    # Draw car body
    pygame.draw.polygon(self.screen, color, rotated_corners)
    pygame.draw.polygon(self.screen, BLACK, rotated_corners, 2)

    # Draw direction indicator (small triangle at front)
    front_center = (
      screen_pos[0] + half_length * cos_a,
      screen_pos[1] - half_length * sin_a,
    )
    indicator_size = 3
    indicator_points = [
      front_center,
      (
        front_center[0] - indicator_size * cos_a + indicator_size * sin_a,
        front_center[1] + indicator_size * sin_a + indicator_size * cos_a,
      ),
      (
        front_center[0] - indicator_size * cos_a - indicator_size * sin_a,
        front_center[1] + indicator_size * sin_a - indicator_size * cos_a,
      ),
    ]
    pygame.draw.polygon(self.screen, WHITE, indicator_points)

  def _draw_dividers(self):
    """Draw center dividers between opposite-direction lanes."""
    # Group lanes by road segment (opposite direction lanes on same road)
    # For horizontal roads: lanes with similar y coordinates
    # For vertical roads: lanes with similar x coordinates

    processed_roads = set()

    for lane1 in self.sim.lanes:
      for lane2 in self.sim.lanes:
        if lane1 == lane2:
          continue

        # Create a unique key for this road pair
        road_key = tuple(sorted([lane1.name, lane2.name]))
        if road_key in processed_roads:
          continue

        # Check if lanes are on the same horizontal road (similar y, different x)
        y_diff = abs(lane1.start_pos[1] - lane2.start_pos[1])
        if (
          y_diff < LANE_WIDTH and abs(lane1.end_pos[1] - lane2.end_pos[1]) < LANE_WIDTH
        ):
          # Horizontal road - draw divider at y midpoint
          mid_y = (lane1.start_pos[1] + lane2.start_pos[1]) / 2
          # Find road extent
          all_x = [
            lane1.start_pos[0],
            lane1.end_pos[0],
            lane2.start_pos[0],
            lane2.end_pos[0],
          ]
          min_x, max_x = min(all_x), max(all_x)

          # Draw continuous divider line
          start_screen = self._to_screen(min_x, mid_y)
          end_screen = self._to_screen(max_x, mid_y)
          line_width = max(2, int(4 * self.pixels_per_meter / PIXELS_PER_METER))
          pygame.draw.line(self.screen, YELLOW, start_screen, end_screen, line_width)
          processed_roads.add(road_key)

        # Check if lanes are on the same vertical road (similar x, different y)
        elif (
          abs(lane1.start_pos[0] - lane2.start_pos[0]) < LANE_WIDTH
          and abs(lane1.end_pos[0] - lane2.end_pos[0]) < LANE_WIDTH
        ):
          # Vertical road - draw divider at x midpoint
          mid_x = (lane1.start_pos[0] + lane2.start_pos[0]) / 2
          # Find road extent
          all_y = [
            lane1.start_pos[1],
            lane1.end_pos[1],
            lane2.start_pos[1],
            lane2.end_pos[1],
          ]
          min_y, max_y = min(all_y), max(all_y)

          # Draw continuous divider line
          start_screen = self._to_screen(mid_x, min_y)
          end_screen = self._to_screen(mid_x, max_y)
          line_width = max(2, int(4 * self.pixels_per_meter / PIXELS_PER_METER))
          pygame.draw.line(self.screen, YELLOW, start_screen, end_screen, line_width)
          processed_roads.add(road_key)

  def draw(self):
    """Main draw function."""
    # Clear screen with dark background
    self.screen.fill(BLACK)

    for lane in self.sim.lanes:
      start = lane.start_pos
      end = lane.end_pos
      self._draw_road_surface(start, end, LANE_WIDTH)

    self._draw_dividers()

    for intersection in self.sim.intersections:
      center_x, center_y = self._get_intersection_center(intersection)
      self._draw_intersection(center_x, center_y)

    for lane in self.sim.lanes:
      start = lane.start_pos
      end = lane.end_pos
      self._draw_lane_markings(start, end)

    # Draw 4 traffic lights: one for each direction (North, South, East, West)
    for intersection in self.sim.intersections:
      for lane_name, lane in intersection.lane_map.items():
        # Draw light at the intersection edge for each incoming lane
        # This gives us 4 lights: n_south_in, s_north_in, e_west_in, w_east_in
        if "_in" in lane_name:
          # Position light at the intersection edge where the lane meets it
          self._draw_traffic_light(lane, lane.end_pos)

    for lane in self.sim.lanes:
      for vehicle in lane.vehicles:
        self._draw_vehicle(vehicle, lane)

    for lane in self.sim.lanes:
      if "_in" in lane.name:
        stop_line_pos = self._to_screen(*lane.end_pos)
        # Draw perpendicular stop line
        dx = lane.end_pos[0] - lane.start_pos[0]
        dy = lane.end_pos[1] - lane.start_pos[1]
        length = math.sqrt(dx * dx + dy * dy)
        if length > 0:
          perp_x = -dy / length
          perp_y = dx / length
          line_length = LANE_WIDTH * self.pixels_per_meter
          line_start = (
            stop_line_pos[0] - perp_x * line_length / 2,
            stop_line_pos[1] + perp_y * line_length / 2,
          )
          line_end = (
            stop_line_pos[0] + perp_x * line_length / 2,
            stop_line_pos[1] - perp_y * line_length / 2,
          )
          line_color = RED if lane.is_red_light else YELLOW
          line_width = max(2, int(3 * self.pixels_per_meter / PIXELS_PER_METER))
          pygame.draw.line(self.screen, line_color, line_start, line_end, line_width)

    total_vehicles = sum(len(lane.vehicles) for lane in self.sim.lanes)
    stopped_vehicles = sum(
      1 for lane in self.sim.lanes for v in lane.vehicles if v.speed < 0.5
    )

    stats_text = [
      f"Time: {self.sim.time:.1f}s",
      f"Vehicles: {total_vehicles}",
      f"Stopped: {stopped_vehicles}",
    ]

    y_offset = 10
    for text in stats_text:
      rendered = self.font.render(text, True, WHITE)
      self.screen.blit(rendered, (10, y_offset))
      y_offset += 20

    # Draw phase indicator
    if self.sim.intersections:
      phase = self.sim.intersections[0].curr_phase
      phase_text = f"Phase: {phase} ({'N/S' if phase == 0 else 'E/W'})"
      phase_rendered = self.bold_font.render(phase_text, True, YELLOW)
      self.screen.blit(phase_rendered, (SCREEN_WIDTH - 200, 10))

    pygame.display.flip()

    # Event pump to prevent freezing
    # Process events but don't quit pygame here - let the main loop handle it
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        # The event will be handled by the main evaluation loop
        pass
