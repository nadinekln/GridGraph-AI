"""Generate the raw operational dataset by simulating the official Grid2Op
``l2rpn_wcci_2022`` environment with a *do-nothing* agent.

Scenario generation (documented in docs/dataset_documentation.md):
  * the env's real chronic (load / generation time series) is replayed;
  * after a random warm-up an *N-k contingency* (k random in-service lines are
    disconnected via the official Grid2Op ``set_line_status`` action) is injected
    (or not, with probability ``p_no_perturbation``);
  * the do-nothing agent then plays until the chronic ends or the grid collapses
    (Grid2Op "game over": blackout / non-convergence).
Raw outputs are CSV (small tables) and Parquet (large per-entity measurement tables).
No labels are written here: label derivation happens in the Spark silver/gold stage.
"""
from __future__ import annotations
import json, time, warnings
from pathlib import Path
from typing import Dict, Any
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
warnings.filterwarnings("ignore")
from gridgraph.utils.config import get_logger, set_seed

log = get_logger("simulate")


def make_env(env_name: str = "l2rpn_wcci_2022", test: bool = True):
    import grid2op
    try:
        from lightsim2grid import LightSimBackend
        backend = LightSimBackend()
    except Exception:  # pragma: no cover
        from grid2op.Backend import PandaPowerBackend
        backend = PandaPowerBackend()
    return grid2op.make(env_name, test=test, backend=backend)


def export_static(env, out: Path) -> Dict[str, Any]:
    """Write static topology tables straight from the Grid2Op environment."""
    out.mkdir(parents=True, exist_ok=True)
    layout = {}
    try:
        layout = dict(env.grid_layout or {})
    except Exception:
        pass
    subs = pd.DataFrame({"sub_id": range(env.n_sub), "name": env.name_sub,
                         "n_elements": env.sub_info})
    subs["x"] = [layout.get(n, [np.nan, np.nan])[0] for n in env.name_sub]
    subs["y"] = [layout.get(n, [np.nan, np.nan])[1] for n in env.name_sub]
    subs.to_csv(out / "static_substations.csv", index=False)
    pd.DataFrame({"line_id": range(env.n_line), "name": env.name_line,
                  "sub_or": env.line_or_to_subid, "sub_ex": env.line_ex_to_subid}
                 ).to_csv(out / "static_lines.csv", index=False)
    pd.DataFrame({"load_id": range(env.n_load), "name": env.name_load,
                  "sub_id": env.load_to_subid}).to_csv(out / "static_loads.csv", index=False)
    pd.DataFrame({"gen_id": range(env.n_gen), "name": env.name_gen, "sub_id": env.gen_to_subid,
                  "type": [str(t) for t in getattr(env, "gen_type", [None] * env.n_gen)],
                  "pmax": env.gen_pmax, "pmin": env.gen_pmin}).to_csv(out / "static_gens.csv", index=False)
    pd.DataFrame({"storage_id": range(env.n_storage), "name": env.name_storage,
                  "sub_id": env.storage_to_subid}).to_csv(out / "static_storage.csv", index=False)
    return {"n_sub": env.n_sub, "n_line": env.n_line, "n_load": env.n_load,
            "n_gen": env.n_gen, "n_storage": env.n_storage}


def simulate(cfg: Dict[str, Any], dcfg: Dict[str, Any], out: Path, seed: int = 42) -> Dict[str, Any]:
    """Run the episodes and write raw tables to ``out``. Returns a summary dict."""
    set_seed(seed)
    sim = dcfg["simulation"][cfg.get("mode", "lite")]
    n_ep, stride = sim["n_episodes"], sim["stride"]
    env = make_env(dcfg["source"]["grid2op_env"], dcfg["source"]["grid2op_test_variant"])
    summary = export_static(env, out)
    rng = np.random.default_rng(seed)
    dn = env.action_space({})
    writers: Dict[str, pq.ParquetWriter] = {}

    def write(name: str, df: pd.DataFrame):
        tbl = pa.Table.from_pandas(df, preserve_index=False)
        if name not in writers:
            writers[name] = pq.ParquetWriter(out / f"{name}.parquet", tbl.schema)
        writers[name].write_table(tbl)

    obs_rows, ep_rows, ev_rows = [], [], []
    obs_id = 0; t0_all = time.perf_counter(); n_steps_total = 0
    for ep in range(n_ep):
        obs = env.reset()
        warm = int(rng.integers(0, dcfg["simulation"]["max_warmup_steps"]))
        step = 0; done = False
        while step < warm and not done:
            obs, _, done, _ = env.step(dn); step += 1
        perturbed: list = []
        if not done and rng.random() > dcfg["simulation"]["p_no_perturbation"]:
            k = int(rng.choice(dcfg["simulation"]["perturbation_lines"]))
            cand = np.flatnonzero(obs.line_status)
            perturbed = [int(x) for x in rng.choice(cand, size=k, replace=False)]
            act = env.action_space({"set_line_status": [(l, -1) for l in perturbed]})
            for l in perturbed:
                ev_rows.append((ep, step, "LINE_DISCONNECTION_INJECTED", l))
            obs, _, done, _ = env.step(act); step += 1
        game_over_step = None
        ep_obs = []
        while True:
            if done:
                break
            if step % stride == 0:
                ep_obs.append((step, obs))
            obs, _, done, info = env.step(dn); step += 1
        exc = info.get("exception") if isinstance(info, dict) else None
        last_valid = step - 1
        if exc:  # grid collapse -> Grid2Op "game over" at this step index
            game_over_step = step
            for e in (exc if isinstance(exc, (list, tuple)) else [exc]):
                ev_rows.append((ep, step, "GAME_OVER", -1))
        # per-obs tables
        L, G, D, S = [], [], [], []
        for (st, o) in ep_obs:
            ts = pd.Timestamp(o.get_time_stamp())
            obs_rows.append((obs_id, ep, st, ts))
            L.append(pd.DataFrame({"obs_id": obs_id, "line_id": np.arange(env.n_line, dtype="int32"),
                "rho": o.rho.astype("float32"), "status": o.line_status.astype("int8"),
                "p_or": o.p_or.astype("float32"), "q_or": o.q_or.astype("float32"),
                "v_or": o.v_or.astype("float32"), "a_or": o.a_or.astype("float32"),
                "timestep_overflow": o.timestep_overflow.astype("int32")}))
            G.append(pd.DataFrame({"obs_id": obs_id, "gen_id": np.arange(env.n_gen, dtype="int32"),
                "p": o.gen_p.astype("float32"), "q": o.gen_q.astype("float32"), "v": o.gen_v.astype("float32")}))
            D.append(pd.DataFrame({"obs_id": obs_id, "load_id": np.arange(env.n_load, dtype="int32"),
                "p": o.load_p.astype("float32"), "q": o.load_q.astype("float32"), "v": o.load_v.astype("float32")}))
            S.append(pd.DataFrame({"obs_id": obs_id, "storage_id": np.arange(env.n_storage, dtype="int32"),
                "p": o.storage_power.astype("float32")}))
            obs_id += 1
        if L:
            write("line_obs", pd.concat(L)); write("gen_obs", pd.concat(G))
            write("load_obs", pd.concat(D)); write("storage_obs", pd.concat(S))
        ep_rows.append((ep, ep, warm, len(perturbed),
                        game_over_step, step))
        n_steps_total += step
        if (ep + 1) % 10 == 0:
            log.info("episode %d/%d, obs so far %d, game_overs so far %d", ep + 1, n_ep, obs_id,
                     sum(1 for r in ep_rows if r[4] is not None))
    for w in writers.values():
        w.close()
    pd.DataFrame(obs_rows, columns=["obs_id", "episode_id", "step", "timestamp"]).to_csv(out / "observations.csv", index=False)
    pd.DataFrame(ep_rows, columns=["episode_id", "episode_index", "perturb_step", "n_lines_perturbed",
                                   "game_over_step", "n_steps_played"]).to_csv(out / "episodes.csv", index=False)
    pd.DataFrame(ev_rows, columns=["episode_id", "step", "event_type", "line_id"]).to_csv(out / "events.csv", index=False)
    summary.update({"n_episodes": n_ep, "n_observations": obs_id, "env_steps": n_steps_total,
                    "seconds": time.perf_counter() - t0_all, "grid2op_version": __import__("grid2op").__version__})
    (out / "simulation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
