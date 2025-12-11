"""
Utility functions for model saving and loading.
"""

from pathlib import Path


def get_model_path(scenario_name=None, run_name=None, model_type="final"):
  """
  Get model path based on scenario and run name.

  Args:
    scenario_name: "A", "B", "C", or None for all scenarios
    run_name: Specific run name/ID, or None for latest
    model_type: "final" or "best"

  Returns:
    Path to model file, or None if not found
  """
  models_dir = Path("models")

  if not models_dir.exists():
    return None

  # If run_name is specified, look for that specific run
  if run_name:
    if scenario_name:
      pattern = f"scenario_{scenario_name.lower()}_{run_name}"
    else:
      pattern = f"all_scenarios_{run_name}"

    model_dir = models_dir / pattern
    if model_dir.exists():
      model_file = model_dir / "model.zip"
      if model_file.exists():
        return str(model_file)
    return None

  # If scenario_name is specified, look for latest model for that scenario
  if scenario_name:
    # Check for final_model_scenario_X.zip in root
    final_model = Path(f"final_model_scenario_{scenario_name.lower()}.zip")
    if final_model.exists():
      return str(final_model)

    # Look in models directory
    pattern = f"scenario_{scenario_name.lower()}_*/model.zip"
    model_files = list(models_dir.glob(pattern))
    if model_files:
      # Sort by modification time, return most recent
      latest = max(model_files, key=lambda p: p.stat().st_mtime)
      return str(latest)
  else:
    # Look for all scenarios model
    final_model = Path("final_model.zip")
    if final_model.exists():
      return str(final_model)

    # Look in models directory
    pattern = "all_scenarios_*/model.zip"
    model_files = list(models_dir.glob(pattern))
    if model_files:
      # Sort by modification time, return most recent
      latest = max(model_files, key=lambda p: p.stat().st_mtime)
      return str(latest)

  return None


def list_available_models():
  """
  List all available models.

  Returns:
    Dictionary mapping scenario names to available models
  """
  models = {
    "A": [],
    "B": [],
    "C": [],
    "ALL": [],
  }

  models_dir = Path("models")
  if models_dir.exists():
    # Find scenario-specific models
    for scenario in ["a", "b", "c"]:
      pattern = f"scenario_{scenario}_*/model.zip"
      model_files = list(models_dir.glob(pattern))
      for model_file in sorted(
        model_files, key=lambda p: p.stat().st_mtime, reverse=True
      ):
        run_id = model_file.parent.name.split("_")[-1]
        models[scenario.upper()].append(
          {
            "path": str(model_file),
            "run_id": run_id,
            "scenario": scenario.upper(),
            "modified": model_file.stat().st_mtime,
          }
        )

    # Find all-scenarios models
    pattern = "all_scenarios_*/model.zip"
    model_files = list(models_dir.glob(pattern))
    for model_file in sorted(
      model_files, key=lambda p: p.stat().st_mtime, reverse=True
    ):
      run_id = model_file.parent.name.split("_")[-1]
      models["ALL"].append(
        {
          "path": str(model_file),
          "run_id": run_id,
          "scenario": "ALL",
          "modified": model_file.stat().st_mtime,
        }
      )

  # Check for final_model files in root
  for scenario in ["A", "B", "C"]:
    final_model = Path(f"final_model_scenario_{scenario.lower()}.zip")
    if final_model.exists():
      models[scenario].insert(
        0,
        {
          "path": str(final_model),
          "run_id": "final",
          "scenario": scenario,
          "modified": final_model.stat().st_mtime,
        },
      )

  final_model = Path("final_model.zip")
  if final_model.exists():
    models["ALL"].insert(
      0,
      {
        "path": str(final_model),
        "run_id": "final",
        "scenario": "ALL",
        "modified": final_model.stat().st_mtime,
      },
    )

  return models
