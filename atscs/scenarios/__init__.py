from .scenario_a import create_scenario_a
from .scenario_b import create_scenario_b
from .scenario_c import create_scenario_c

SCENARIOS = {
  "A": create_scenario_a,
  "B": create_scenario_b,
  "C": create_scenario_c,
}

OBSERVATION_SIZES = {
  "A": 5,
  "B": 10,
  "C": 20,
}

MAX_OBSERVATION_SIZE = 20


def get_scenario(scenario_name):
  if scenario_name not in SCENARIOS:
    raise ValueError(
      f"Unknown scenario: {scenario_name}. Available: {list(SCENARIOS.keys())}"
    )
  return SCENARIOS[scenario_name]


def get_observation_size(scenario_name):
  return OBSERVATION_SIZES.get(scenario_name, MAX_OBSERVATION_SIZE)


def get_max_observation_size():
  return MAX_OBSERVATION_SIZE


from .base import spawn_traffic

__all__ = [
  "get_scenario",
  "get_observation_size",
  "get_max_observation_size",
  "SCENARIOS",
  "OBSERVATION_SIZES",
  "MAX_OBSERVATION_SIZE",
  "spawn_traffic",
  "create_scenario_a",
  "create_scenario_b",
  "create_scenario_c",
]
