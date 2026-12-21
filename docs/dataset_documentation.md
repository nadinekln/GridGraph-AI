# Dataset documentation
## What was used
`grid2op.make("l2rpn_wcci_2022", test=True)` — the `l2rpn_wcci_2022_dev` data folder distributed inside the grid2op 1.13.0 wheel: `grid.json` (118 substations / 186 lines / 91 loads / 62 generators / 7 storage units), `grid_layout.json`, load/generator characteristics, **one** chronic (`2050-02-14_0`, 288 steps, 5 min) with forecasts. Env parameters read from `env.parameters`: NB_TIMESTEP_OVERFLOW_ALLOWED=2, SOFT_OVERFLOW_THRESHOLD=1.0, HARD_OVERFLOW_THRESHOLD=2.0, NB_TIMESTEP_COOLDOWN_LINE=0.
## What was NOT used and why
The Zenodo record 10.5281/zenodo.13948340 is unreachable from the development sandbox. Its files, schema, labels and prediction horizons were therefore never inspected, and nothing here claims to reproduce its task. `scripts/download_data.py --source zenodo` fetches it (with MD5 verification) where network access exists; adapting loaders to its real schema is future work.
## Generated raw tables (`scripts/download_data.py`)
observations(obs_id, episode_id, step, timestamp) · episodes(perturb_step, n_lines_perturbed, game_over_step, n_steps_played) · events(INJECTED line disconnections, GAME_OVER) · line_obs(rho, status, p_or, q_or, v_or, a_or, timestep_overflow) · gen_obs / load_obs(p, q, v) · storage_obs(p) · static_* topology tables. Identifiers are Grid2Op element indices; the mapping to substations comes from `line_or_to_subid`, `line_ex_to_subid`, `load_to_subid`, `gen_to_subid`, `storage_to_subid` (no identifier is invented).
## Scenario generation
Random warm-up (0–149 do-nothing steps) → with p=0.85 inject k∈{1,2,3} random in-service line disconnections (`set_line_status`) → do-nothing until game over. Every one of the 300 episodes ended in game over (including unperturbed ones, ≈ step 224). Observations recorded every 3rd step. Seeds fixed (config `seed: 42`).
## Label
`y = 1` iff game over happens within H=12 steps after the observation (H in `configs/dataset.yaml`). Episodes ending without game over would be censored when fewer than H steps remain (none occurred). Time features (step/timestamp) are never model inputs.
## Quality results
Raw validation and Spark silver validation passed (no nulls, duplicates, malformed timestamps or out-of-range rho): `reports/results/data_validation_raw.json`, `data_quality_silver.json`.
## Known data properties
Storage power is always 0 (excluded). rho ≥ 1 occurs only in observations that end in failure; max rho observed 1.98.
