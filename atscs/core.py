import uuid

import numpy as np

from .config import (
  CAR_LENGTH,
  IDM_A,
  IDM_B,
  IDM_DELTA,
  IDM_S0,
  IDM_T,
  MAX_SPEED,
)


class Vehicle:
  def __init__(self, lane, position, speed, max_speed=None):
    self.id = str(uuid.uuid4())[:8]
    self.lane = lane
    self.position = position
    self.speed = speed
    self.wait_time = 0.0
    self.max_speed = max_speed if max_speed is not None else MAX_SPEED

  def update(self, dt, leader_info):
    gap = leader_info[0] if leader_info else 1000.0
    v_lead = leader_info[1] if leader_info else 0.0
    delta_v = self.speed - v_lead

    s_star = IDM_S0 + max(
      0, self.speed * IDM_T + (self.speed * delta_v) / (2 * np.sqrt(IDM_A * IDM_B))
    )
    accel = IDM_A * (
      1 - (self.speed / self.max_speed) ** IDM_DELTA - (s_star / max(gap, 0.1)) ** 2
    )

    self.speed += accel * dt
    self.speed = max(0.0, min(self.speed, self.max_speed))
    self.position += self.speed * dt

    if self.speed < 0.1:
      self.wait_time += dt


class Lane:
  def __init__(self, name, length, start_pos, end_pos):
    self.name = name
    self.length = length
    self.start_pos = start_pos
    self.end_pos = end_pos
    self.vehicles = []
    self.next_lane = None
    self.is_red_light = False

  def get_leader(self, vehicle):
    try:
      idx = self.vehicles.index(vehicle)
      if idx > 0:
        leader = self.vehicles[idx - 1]
        return (leader.position - vehicle.position - CAR_LENGTH, leader.speed)
    except ValueError:
      pass

    if self.is_red_light:
      return (self.length - vehicle.position, 0.0)
    return None

  def add(self, v):
    v.lane = self
    self.vehicles.append(v)
    self.vehicles.sort(key=lambda x: x.position, reverse=True)


class Intersection:
  def __init__(self, name, phases, lane_map):
    self.name = name
    self.phases = phases
    self.lane_map = lane_map
    self.curr_phase = 0
    self.yellow_timer = 0
    self.in_transition = False
    self.phase_start_time = 0.0
    self.phase_duration = 0.0

  def update(self, dt):
    if self.in_transition:
      self.yellow_timer -= dt
      if self.yellow_timer <= 0:
        self.in_transition = False
        self.apply_phase()
        self.phase_start_time = 0.0
        self.phase_duration = 0.0
    else:
      self.apply_phase()
      if self.phase_start_time == 0.0:
        self.phase_start_time = 0.0
      self.phase_duration += dt

  def apply_phase(self):
    active_lanes = self.phases[self.curr_phase]
    for name, lane in self.lane_map.items():
      lane.is_red_light = self.in_transition or (name not in active_lanes)

  def switch(self):
    if not self.in_transition:
      self.in_transition = True
      self.yellow_timer = 3.0
      self.curr_phase = (self.curr_phase + 1) % len(self.phases)


class TrafficSim:
  def __init__(self):
    self.lanes = []
    self.intersections = []
    self.time = 0.0

  def step(self, dt):
    self.time += dt
    for i in self.intersections:
      if i.phase_start_time == 0.0 and not i.in_transition:
        i.phase_start_time = self.time
      i.update(dt)

    for lane in self.lanes:
      lane.vehicles.sort(key=lambda x: x.position, reverse=True)
      for _, veh in enumerate(lane.vehicles):
        leader_info = lane.get_leader(veh)
        veh.update(dt, leader_info)

        if veh.position > lane.length:
          if lane.next_lane:
            lane.vehicles.remove(veh)
            veh.position = 0
            lane.next_lane.add(veh)
          else:
            lane.vehicles.remove(veh)
