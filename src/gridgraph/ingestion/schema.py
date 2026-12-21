"""Expected schemas of the raw tables (verified against the real generated files)."""
from typing import Dict
RAW_SCHEMAS: Dict[str, Dict[str, str]] = {
    "observations": {"obs_id": "int", "episode_id": "int", "step": "int", "timestamp": "timestamp"},
    "episodes": {"episode_id": "int", "episode_index": "int", "perturb_step": "int",
                 "n_lines_perturbed": "int", "game_over_step": "float", "n_steps_played": "int"},
    "events": {"episode_id": "int", "step": "int", "event_type": "str", "line_id": "int"},
    "line_obs": {"obs_id": "int", "line_id": "int", "rho": "float", "status": "int", "p_or": "float",
                 "q_or": "float", "v_or": "float", "a_or": "float", "timestep_overflow": "int"},
    "gen_obs": {"obs_id": "int", "gen_id": "int", "p": "float", "q": "float", "v": "float"},
    "load_obs": {"obs_id": "int", "load_id": "int", "p": "float", "q": "float", "v": "float"},
    "storage_obs": {"obs_id": "int", "storage_id": "int", "p": "float"},
    "static_substations": {"sub_id": "int", "name": "str", "n_elements": "int", "x": "float", "y": "float"},
    "static_lines": {"line_id": "int", "name": "str", "sub_or": "int", "sub_ex": "int"},
    "static_loads": {"load_id": "int", "name": "str", "sub_id": "int"},
    "static_gens": {"gen_id": "int", "name": "str", "sub_id": "int", "type": "str", "pmax": "float", "pmin": "float"},
    "static_storage": {"storage_id": "int", "name": "str", "sub_id": "int"},
}
KEYS = {"observations": ["obs_id"], "episodes": ["episode_id"], "line_obs": ["obs_id", "line_id"],
        "gen_obs": ["obs_id", "gen_id"], "load_obs": ["obs_id", "load_id"],
        "storage_obs": ["obs_id", "storage_id"], "static_lines": ["line_id"], "static_substations": ["sub_id"]}
TABLES_CSV = ["observations", "episodes", "events", "static_substations", "static_lines",
              "static_loads", "static_gens", "static_storage"]
TABLES_PARQUET = ["line_obs", "gen_obs", "load_obs", "storage_obs"]
