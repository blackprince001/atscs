class FixedTimeController:
  """
  Fixed-time traffic signal controller with configurable cycle length and phase durations.

  This is a standard civil engineering baseline for traffic signal control.
  """

  def __init__(self, cycle_length=60.0, green_time=27.0, yellow_time=3.0):
    """
    Initialize fixed-time controller.

    Args:
      cycle_length: Total cycle length in seconds (default: 60.0)
      green_time: Green time per phase in seconds (default: 27.0)
      yellow_time: Yellow time per phase in seconds (default: 3.0)
    """
    self.cycle_length = cycle_length
    self.green_time = green_time
    self.yellow_time = yellow_time
    self.phase_timer = 0.0
    self.current_phase = 0
    self.in_yellow = False

  def reset(self):
    """Reset the controller to initial state."""
    self.phase_timer = 0.0
    self.current_phase = 0
    self.in_yellow = False

  def step(self, intersection, dt):
    """
    Update controller and apply phase changes to intersection.

    Note: This does NOT call intersection.update(dt) - that should be done
    by the simulation's step() method. This only manages phase switching logic.

    Args:
      intersection: Intersection object to control
      dt: Time step in seconds
    """
    self.phase_timer += dt

    # Check if we need to switch phases
    if not self.in_yellow:
      # We're in green phase
      if self.phase_timer >= self.green_time:
        # Time to switch - enter yellow phase
        self.in_yellow = True
        self.phase_timer = 0.0
        intersection.switch()  # This triggers yellow transition (3s yellow)
    else:
      # We're in yellow phase (handled by intersection's yellow_timer via sim.step())
      # Check if yellow phase is complete
      if not intersection.in_transition:
        # Yellow phase complete, switch to next green phase
        self.in_yellow = False
        self.phase_timer = 0.0
        self.current_phase = (self.current_phase + 1) % len(intersection.phases)
        intersection.curr_phase = self.current_phase
        intersection.apply_phase()
