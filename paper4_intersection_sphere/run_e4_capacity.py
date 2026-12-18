"""E4 — capacity sweep in the R6 corner room (±3 m): how many drones fit, and how many can be solved.

Part 1 (``placement``): for N = 2, 3, ... find start/target sets in the room where every drone's safety sphere
(radius r) lies inside the room at start and target and no two spheres overlap. Targets are the starts mirrored at the
room centre (as in the corner scenarios), so every route crosses the shared centre. Positions come from
``tools/utility/generate_sphere_positions.py``: its random sampler gives the varied sets, its HCP lattice the dense
ones. N_pos is the largest N for which any valid set exists. Up to ``--combos`` distinct sets are kept per N (at large N
usually only one is left).

Part 2 (``queue`` / ``worker`` / ``local``): every (arm, N, combo, seed) is one trial of sim_runner.run_trial with the
R6 settings (safety_zone 0.6, V_max = U_max = 3, H = 8, room ±3). Seed 0 uses the set unchanged, seeds 1.. jitter the
starts (and with them the mirrored targets) and keep the jitter only if the set stays valid; a seed with no valid
jitter is dropped, since it would repeat seed 0. Once an arm solved
nothing in ``--stop-after-zero`` consecutive finished N, its larger N are marked SKIPPED instead of run.

Placement radius: drones start at rest, so the adaptive radius at t = 0 equals the safety zone. The default
``--placement-radius safety_zone`` (0.6 m) is therefore valid for fixed and adaptive arms alike, and every arm sees the
same positions. ``--placement-radius r_max`` uses the adaptive radius at V_max (0.6 + 0.33 * 3^2/(2*3) = 1.095 m)
for all arms; a number sets r directly.

Same tasks, two ways to run them:

  Local (CSV, resumable; reruns skip rows already in the CSV):
    python -m paper4_intersection_sphere.run_e4_capacity placement
    python -m paper4_intersection_sphere.run_e4_capacity local --arms A1 A3 --jobs 6
    python -m paper4_intersection_sphere.run_e4_capacity plot

  Hetzner (own table paper4_capacity_runs in the same Postgres database, does not touch scenario_runs):
    DRONESIM_DATABASE_URL=... python -m paper4_intersection_sphere.run_e4_capacity queue --dry-run
    DRONESIM_DATABASE_URL=... python -m paper4_intersection_sphere.run_e4_capacity queue
    python -m paper4_intersection_sphere.run_e4_capacity queue --sql e4_queue.sql     # no DB access, script for psql
    DRONESIM_DATABASE_URL=... python -m paper4_intersection_sphere.run_e4_capacity worker --n-workers -1   # on each server
    DRONESIM_DATABASE_URL=... python -m paper4_intersection_sphere.run_e4_capacity status
    DRONESIM_DATABASE_URL=... python -m paper4_intersection_sphere.run_e4_capacity export
    python -m paper4_intersection_sphere.run_e4_capacity plot

The worker imports paper4_intersection_sphere/ and src/ only (not tools/); the positions travel in the task rows.
"""
from __future__ import annotations

import os

# One BLAS thread per process: without it SLSQP runs far slower on many-core servers (see Hetzner notes).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
   os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import shlex  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from paper4_intersection_sphere.sim_runner import ALPHA, ARMS, SAFETY_ZONE, U_MAX, V_MAX  # noqa: E402

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_RES = _HERE / "results"
PLACEMENTS_JSON = _RES / "e4_placements.json"
RESULTS_CSV = _RES / "e4_capacity.csv"
FIGURE = _RES / "figures" / "e4_capacity.png"

ROOM_HALF = 3.0         # R6 corner room
WALL_EPS = 0.05         # extra wall clearance of the safety sphere (as in sim_runner._starts_targets)
PAIR_EPS = 0.001        # extra pair clearance beyond 2 r
MIN_TRAVEL = 1.0        # start-target distance; excludes drones parked near the centre (target = start)
JITTER = SAFETY_ZONE * 0.2  # seed jitter, same scale as sim_runner
DEFAULT_CAMPAIGN = "e4"
TABLE = "paper4_capacity_runs"


def placement_radius(mode: str) -> float:
   """Sphere radius used for validity: 'safety_zone', 'r_max' or a number."""
   if mode == "safety_zone":
      return SAFETY_ZONE
   if mode == "r_max":
      return SAFETY_ZONE + ALPHA * V_MAX ** 2 / (2.0 * U_MAX)
   return float(mode)


# ---------------------------------------------------------------------------
# Part 1: placement
# ---------------------------------------------------------------------------
def is_valid(starts: np.ndarray, targets: np.ndarray, r: float, *, room_half: float = ROOM_HALF,
             min_travel: float = MIN_TRAVEL) -> bool:
   """Safety spheres inside the room at start and target, pairwise disjoint at start and at target, and every drone
   travels at least min_travel."""
   lim = room_half - r - WALL_EPS
   if np.any(np.abs(starts) > lim + 1e-9) or np.any(np.abs(targets) > lim + 1e-9):
      return False
   if np.any(np.linalg.norm(targets - starts, axis=1) < min_travel):
      return False
   d_min = 2.0 * r + PAIR_EPS - 1e-9
   for pts in (starts, targets):
      diff = pts[:, None, :] - pts[None, :, :]
      dist = np.linalg.norm(diff, axis=-1)
      np.fill_diagonal(dist, np.inf)
      if np.min(dist) < d_min:
         return False
   return True


def _key(starts: np.ndarray) -> tuple:
   return tuple(sorted(tuple(np.round(p, 3)) for p in starts))


def _random_set(n: int, r: float, seed: int, max_attempts: int) -> np.ndarray | None:
   """One random set from the tools sampler; None if it fails or returns an invalid fallback pattern."""
   from tools.utility.generate_sphere_positions import DronePlacementError, generate_positions
   np.random.seed(seed)
   with contextlib.redirect_stdout(io.StringIO()):  # the tools sampler prints its fallbacks
      try:
         pattern = generate_positions(n_drones=n, room_min=[-ROOM_HALF] * 3, room_max=[ROOM_HALF] * 3,
                                      min_pair_distance=2.0 * r + PAIR_EPS, wall_margin=r + WALL_EPS,
                                      max_attempts=max_attempts)
      except DronePlacementError:
         return None
   if not pattern or len(pattern) != n:
      return None
   starts = np.array([s for s, _ in pattern], dtype=float)
   # The tools fallbacks (predefined 8 m patterns, HCP anchored at 0) are not centred for this room: validate.
   return starts if is_valid(starts, -starts, r) else None


def lattice_points(r: float) -> np.ndarray:
   """HCP lattice of the tools script, shifted into the centred room, without points closer than MIN_TRAVEL/2 to
   the centre."""
   from tools.utility.generate_sphere_positions import _calc_best_format
   lim = ROOM_HALF - r - WALL_EPS
   r_eff = r + PAIR_EPS / 2.0
   _, pts = _calc_best_format(room_size=2.0 * lim + 2.0 * r_eff, r=r_eff)
   if len(pts) == 0:
      return pts
   pts = pts - (lim + r_eff)
   pts = pts[np.all(np.abs(pts) <= lim + 1e-9, axis=1)]
   return pts[np.linalg.norm(pts, axis=1) >= MIN_TRAVEL / 2.0]


def find_placements(r: float, combos: int, *, n_limit: int = 300, random_attempts: int = 20000) -> dict[str, Any]:
   """Part 1: up to `combos` distinct valid sets per N, for N = 2 .. N_pos (+ the first failing N)."""
   lattice = lattice_points(r)
   by_n: dict[int, list[dict[str, Any]]] = {}
   random_alive = True   # once the sampler fails for every try at some N, it fails for larger N too
   n_pos = 1
   for n in range(2, n_limit + 1):
      found: list[dict[str, Any]] = []
      seen: set[tuple] = set()
      if random_alive:
         for t in range(combos + 2):
            if len(found) >= combos:
               break
            starts = _random_set(n, r, seed=100_000 * t + n, max_attempts=random_attempts)
            if starts is not None and _key(starts) not in seen:
               seen.add(_key(starts))
               found.append({"method": "random", "starts": starts})
         random_alive = bool(found)
      if len(lattice) >= n:
         rng = np.random.default_rng(1000 * n)
         for _ in range(4 * combos):
            if len(found) >= combos:
               break
            idx = np.sort(rng.choice(len(lattice), size=n, replace=False))
            starts = lattice[idx]
            if _key(starts) not in seen and is_valid(starts, -starts, r):
               seen.add(_key(starts))
               found.append({"method": "hcp", "starts": starts})
      log.info("N=%3d: %d set(s) %s", n, len(found), [f["method"] for f in found])
      if not found:
         break
      n_pos = n
      by_n[n] = [{"combo": i, "method": f["method"], "starts": f["starts"].round(4).tolist(),
                  "targets": (-f["starts"]).round(4).tolist()} for i, f in enumerate(found)]
   return {"room_half": ROOM_HALF, "r": r, "wall_eps": WALL_EPS, "pair_eps": PAIR_EPS, "min_travel": MIN_TRAVEL,
           "combos_requested": combos, "lattice_size": int(len(lattice)), "n_pos": n_pos,
           "by_n": {str(n): sets for n, sets in by_n.items()}}


def load_or_make_placements(path: Path, radius_mode: str, combos: int) -> dict[str, Any]:
   r = placement_radius(radius_mode)
   if path.exists():
      data = json.loads(path.read_text())
      if abs(data["r"] - r) < 1e-9 and data["combos_requested"] >= combos:
         return data
      log.warning("%s was made for r=%.3f / %d combos; recomputing for r=%.3f / %d combos",
                  path, data["r"], data["combos_requested"], r, combos)
   data = find_placements(r, combos)
   path.parent.mkdir(parents=True, exist_ok=True)
   path.write_text(json.dumps(data, indent=1))
   return data


# ---------------------------------------------------------------------------
# Part 2: tasks
# ---------------------------------------------------------------------------
JITTER_HALVINGS = 5     # scales JITTER, JITTER/2, ..., JITTER/16
JITTER_REDRAWS = 200    # fresh noise draws once the first draw fails at every scale


def _jittered(starts: np.ndarray, r: float, seed: int, n: int, combo: int) -> tuple[np.ndarray, float] | None:
   """Seed 0: unchanged. Otherwise jitter, halving the scale until the set stays valid. If the first noise draw fails
   at every scale, draw fresh noise (up to JITTER_REDRAWS times). None if nothing valid is found: the seed is dropped,
   because the unjittered set would only repeat seed 0 (run_trial uses the seed for nothing else)."""
   if seed == 0:
      return starts, 0.0
   rng = np.random.default_rng([seed, n, combo])
   for _ in range(1 + JITTER_REDRAWS):  # the first draw gives the same sets as before the redraws were added
      noise = rng.normal(size=starts.shape)
      scale = JITTER
      for _ in range(JITTER_HALVINGS):
         cand = starts + scale * noise
         if is_valid(cand, -cand, r):
            return cand, scale
         scale /= 2.0
   return None


def build_tasks(placements: dict[str, Any], *, arms: list[str], ns: list[int], combos: int, seeds: int,
                campaign: str, max_steps: int, max_wall_s: float | None) -> list[dict[str, Any]]:
   r = placements["r"]
   tasks = []
   for n in ns:
      for entry in placements["by_n"].get(str(n), [])[:combos]:
         base = np.asarray(entry["starts"], dtype=float)
         for seed in range(seeds):
            jittered = _jittered(base, r, seed, n, entry["combo"])
            if jittered is None:
               log.warning("N=%d combo=%d seed=%d: no valid jitter found, seed dropped", n, entry["combo"], seed)
               continue
            starts, jitter = jittered
            for arm in arms:
               tasks.append({"campaign": campaign, "arm": arm, "n_drones": n, "combo": entry["combo"], "seed": seed,
                             "placement_method": entry["method"], "placement_r": r, "jitter": jitter,
                             "room_half": placements["room_half"], "max_steps": max_steps, "max_wall_s": max_wall_s,
                             "starts": json.dumps(starts.round(4).tolist()),
                             "targets": json.dumps((-starts).round(4).tolist())})
   tasks.sort(key=lambda t: (t["n_drones"], t["arm"], t["combo"], t["seed"]))
   return tasks


def describe(tasks: list[dict[str, Any]]) -> str:
   cells: dict[tuple, list] = defaultdict(lambda: [0, set(), set()])
   for t in tasks:
      c = cells[(t["n_drones"], t["arm"])]
      c[0] += 1
      c[1].add(t["combo"])
      c[2].add(t["placement_method"])
   lines = [f"{'N':>3} {'arm':<4} {'combos':>6} {'trials':>6} methods"]
   for (n, arm), (count, cmb, meth) in sorted(cells.items()):
      lines.append(f"{n:>3} {arm:<4} {len(cmb):>6} {count:>6} {','.join(sorted(meth))}")
   lines.append(f"{len(tasks)} tasks")
   return "\n".join(lines)


def is_arm_dead(groups: list[tuple[int, int, int]], k: int) -> bool:
   """groups: (total, finished, completed) of the arm's next-smaller N values, largest N first.
   Dead if the k largest of them are all finished with zero completions."""
   if k <= 0 or len(groups) < k:
      return False
   return all(total == finished and ok == 0 for total, finished, ok in groups[:k])


# ---------------------------------------------------------------------------
# Trial execution (shared by local and worker)
# ---------------------------------------------------------------------------
RESULT_FIELDS = ["outcome", "completed", "reached", "energy", "makespan_s", "min_margin", "violation_steps",
                 "min_body_margin", "collision_steps", "peak_spheres", "peak_waiting", "n_parked", "steps",
                 "wall_time_s"]
TASK_FIELDS = ["campaign", "arm", "n_drones", "combo", "seed", "placement_method", "placement_r", "jitter",
               "room_half", "max_steps", "max_wall_s"]
CSV_FIELDS = TASK_FIELDS + ["mode", "sequencing", "zone"] + RESULT_FIELDS


def execute(task: dict[str, Any]) -> dict[str, Any]:
   """Run one trial; returns the result columns."""
   import warnings
   from paper4_intersection_sphere.sim_runner import Scenario, run_trial
   starts = np.asarray(json.loads(task["starts"]) if isinstance(task["starts"], str) else task["starts"], dtype=float)
   targets = np.asarray(json.loads(task["targets"]) if isinstance(task["targets"], str) else task["targets"], dtype=float)
   n = int(task["n_drones"])
   scn = Scenario(f"E4-N{n}-c{task['combo']}", n, kind="corners", room_half=float(task["room_half"]))
   with warnings.catch_warnings():
      warnings.simplefilter("ignore")
      res = run_trial(ARMS[task["arm"]], scn, int(task["seed"]), max_steps=int(task["max_steps"]),
                      positions=(starts, targets),
                      max_wall_s=None if task.get("max_wall_s") in (None, "") else float(task["max_wall_s"]))
   d = asdict(res)
   # plain Python types: numpy scalars are not adapted by psycopg2
   return {k: (d[k].item() if isinstance(d[k], np.generic) else d[k]) for k in RESULT_FIELDS}


# ---------------------------------------------------------------------------
# Local runner
# ---------------------------------------------------------------------------
def _task_key(t: dict[str, Any]) -> tuple:
   return (t["campaign"], t["arm"], int(t["n_drones"]), int(t["combo"]), int(t["seed"]))


def _local_init(nice: int) -> None:
   if not logging.getLogger().handlers:  # spawned children (macOS) do not inherit the parent's logging setup
      logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%d.%m %H:%M:%S")
   if nice:
      with contextlib.suppress(OSError):
         os.nice(nice)
   logging.getLogger("drone_sim").setLevel(logging.CRITICAL)


def _fmt(v: Any) -> Any:
   if isinstance(v, bool):
      return int(v)
   if isinstance(v, float):
      return "inf" if math.isinf(v) else f"{v:.4f}"
   return "" if v is None else v


def run_local(tasks: list[dict[str, Any]], out: Path, *, jobs: int, nice: int, stop_after_zero: int) -> None:
   out.parent.mkdir(parents=True, exist_ok=True)
   done_rows: list[dict[str, str]] = []
   if out.exists():
      with out.open(newline="", encoding="utf-8") as f:
         done_rows = list(csv.DictReader(f))
   done = {_task_key(r) for r in done_rows}

   # (campaign, arm, N) -> [total, finished, completed]
   stats: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0])
   for t in tasks:
      stats[(t["campaign"], t["arm"], t["n_drones"])][0] += 1
   for r in done_rows:
      key = (r["campaign"], r["arm"], int(r["n_drones"]))
      if key in stats:
         stats[key][1] += 1
         stats[key][2] += int(r["completed"])

   pending = [t for t in tasks if _task_key(t) not in done]
   log.info("%d tasks, %d already in %s, %d to run", len(tasks), len(tasks) - len(pending), out, len(pending))
   new_file = not out.exists() or out.stat().st_size == 0
   f = out.open("a", newline="", encoding="utf-8")
   writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
   if new_file:
      writer.writeheader()

   def write(task: dict[str, Any], result: dict[str, Any]) -> None:
      arm = ARMS[task["arm"]]
      row = {k: task[k] for k in TASK_FIELDS} | {"mode": arm.mode, "sequencing": int(arm.sequencing),
                                                 "zone": arm.zone} | result
      writer.writerow({k: _fmt(row[k]) for k in CSV_FIELDS})
      f.flush()
      s = stats[(task["campaign"], task["arm"], task["n_drones"])]
      s[1] += 1
      s[2] += int(bool(result["completed"]))

   def dead(task: dict[str, Any]) -> bool:
      smaller = sorted((n for (c, a, n) in stats if c == task["campaign"] and a == task["arm"] and n < task["n_drones"]),
                       reverse=True)
      return is_arm_dead([tuple(stats[(task["campaign"], task["arm"], n)]) for n in smaller], stop_after_zero)

   skipped = {k: None for k in RESULT_FIELDS} | {"outcome": "SKIPPED", "completed": False}
   i = 0
   with ProcessPoolExecutor(max_workers=jobs, initializer=_local_init, initargs=(nice,)) as ex:
      running: dict = {}
      while pending or running:
         while pending and len(running) < jobs:
            t = pending.pop(0)
            if dead(t):
               write(t, skipped)
               continue
            running[ex.submit(execute, t)] = t
         if not running:
            continue
         finished, _ = wait(running, return_when=FIRST_COMPLETED)
         for fut in finished:
            t = running.pop(fut)
            i += 1
            try:
               res = fut.result()
            except Exception as e:  # keep going; the row is missing from the CSV and will be retried on rerun
               log.exception("N=%d %s combo=%d seed=%d failed: %s", t["n_drones"], t["arm"], t["combo"], t["seed"], e)
               continue
            write(t, res)
            log.info("[%d] N=%d %s combo=%d seed=%d -> %s (%.1fs)", i, t["n_drones"], t["arm"], t["combo"], t["seed"],
                     res["outcome"], res["wall_time_s"])
   f.close()


# ---------------------------------------------------------------------------
# Database (Hetzner)
# ---------------------------------------------------------------------------
_SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    id               SERIAL PRIMARY KEY,
    campaign         TEXT NOT NULL,
    arm              TEXT NOT NULL,
    n_drones         INTEGER NOT NULL,
    combo            INTEGER NOT NULL,
    seed             INTEGER NOT NULL,
    placement_method TEXT,
    placement_r      DOUBLE PRECISION,
    jitter           DOUBLE PRECISION,
    room_half        DOUBLE PRECISION NOT NULL,
    max_steps        INTEGER NOT NULL,
    max_wall_s       DOUBLE PRECISION,
    starts           TEXT NOT NULL,
    targets          TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',
    claimed_by       TEXT,
    claimed_at       TIMESTAMPTZ,
    completed_at     TIMESTAMPTZ,
    error_message    TEXT,
    outcome          TEXT,
    completed        BOOLEAN,
    reached          INTEGER,
    energy           DOUBLE PRECISION,
    makespan_s       DOUBLE PRECISION,
    min_margin       DOUBLE PRECISION,
    violation_steps  INTEGER,
    min_body_margin  DOUBLE PRECISION,
    collision_steps  INTEGER,
    peak_spheres     INTEGER,
    peak_waiting     INTEGER,
    n_parked         INTEGER,
    steps            INTEGER,
    wall_time_s      DOUBLE PRECISION,
    UNIQUE (campaign, arm, n_drones, combo, seed)
);
"""
_INSERT_COLS = TASK_FIELDS + ["starts", "targets"]


def _connect():
   import psycopg2
   from paper2_tools.distributed.config import get_database_url
   return psycopg2.connect(get_database_url())


def db_ensure_schema() -> None:
   with _connect() as conn, conn.cursor() as cur:
      cur.execute(_SCHEMA_SQL)


def db_insert(tasks: list[dict[str, Any]]) -> int:
   import psycopg2.extras
   sql = (f"INSERT INTO {TABLE} ({', '.join(_INSERT_COLS)}) VALUES ({', '.join(['%s'] * len(_INSERT_COLS))}) "
          "ON CONFLICT (campaign, arm, n_drones, combo, seed) DO NOTHING")
   inserted = 0
   with _connect() as conn, conn.cursor() as cur:
      for t in tasks:  # row by row so rowcount counts the real inserts
         cur.execute(sql, [t[c] for c in _INSERT_COLS])
         inserted += cur.rowcount
   return inserted


def _sql_literal(v: Any) -> str:
   if v is None:
      return "NULL"
   if isinstance(v, (int, float)) and not isinstance(v, bool):
      return repr(v)
   return "'" + str(v).replace("'", "''") + "'"


_SQL_TYPES = {"campaign": "text", "n_drones": "integer", "combo": "integer", "seed": "integer",
              "placement_method": "text", "placement_r": "double precision", "jitter": "double precision",
              "room_half": "double precision", "max_steps": "integer", "max_wall_s": "double precision",
              "starts": "text", "targets": "text"}


def _sql_statements(tasks: list[dict[str, Any]], max_bytes: int) -> list[str]:
   """INSERT statements, one placement row per (N, combo, seed) cross-joined with its arms, so positions are written
   once instead of once per arm. A statement is closed before it grows past max_bytes."""
   cols = [c for c in _INSERT_COLS if c != "arm"]
   groups: dict[tuple, list[str]] = {}
   rows: dict[tuple, dict[str, Any]] = {}
   for t in tasks:
      key = tuple(t[c] for c in cols)
      groups.setdefault(key, []).append(t["arm"])
      rows[key] = t
   by_arms: dict[tuple, list[str]] = defaultdict(list)
   for key, arms in groups.items():
      by_arms[tuple(arms)].append("(" + ", ".join(_sql_literal(rows[key][c]) for c in cols) + ")")
   stmts = []
   for arms, values in by_arms.items():
      head = (f"INSERT INTO {TABLE} ({', '.join(['arm'] + cols)})\n"
              f"SELECT a.arm, {', '.join(f'v.{c}::{_SQL_TYPES[c]}' for c in cols)}\n"
              f"FROM (VALUES\n")
      tail = (f"\n) AS v({', '.join(cols)})\n"
              f"CROSS JOIN unnest(ARRAY[{', '.join(_sql_literal(a) for a in arms)}]) AS a(arm)\n"
              f"ON CONFLICT DO NOTHING;")
      chunk: list[str] = []
      size = len(head) + len(tail)
      for v in values:
         if chunk and size + len(v) + 2 > max_bytes:
            stmts.append(head + ",\n".join(chunk) + tail)
            chunk, size = [], len(head) + len(tail)
         chunk.append(v)
         size += len(v) + 2
      if chunk:
         stmts.append(head + ",\n".join(chunk) + tail)
   return stmts


def tasks_sql(tasks: list[dict[str, Any]], command: str, max_kb: int = 0) -> list[str]:
   """SQL script(s) for psql or a SQL console. max_kb > 0 splits into parts of about that size; every part is
   self-contained (own transaction, creates the table if needed) and may be run in any order or twice."""
   max_bytes = max_kb * 1024 if max_kb > 0 else 1 << 62
   stmts = _sql_statements(tasks, max(max_bytes - 4096, 1))
   parts: list[list[str]] = [[]]
   size = 0
   for s in stmts:
      if parts[-1] and size + len(s) > max_bytes - 4096:
         parts.append([])
         size = 0
      parts[-1].append(s)
      size += len(s) + 1
   out = []
   for i, body in enumerate(parts, 1):
      head = [f"-- Generated by: python -m paper4_intersection_sphere.run_e4_capacity {command}",
              f"-- part {i} of {len(parts)}; {len(tasks)} tasks in all parts; rows whose key exists already are "
              f"left alone."]
      if i == 1:
         head += ["--", *("-- " + line for line in describe(tasks).splitlines())]
      head += ["", "BEGIN;", _SCHEMA_SQL.strip()]
      tail = ["COMMIT;", f"SELECT campaign, status, count(*) FROM {TABLE} GROUP BY 1, 2 ORDER BY 1, 2;", ""]
      out.append("\n".join(head + body + tail))
   return out


def db_claim(campaign: str | None) -> dict[str, Any] | None:
   import psycopg2.extras
   where = "status = 'pending'" + (" AND campaign = %s" if campaign else "")
   sql = f"""
      UPDATE {TABLE} SET status = 'running', claimed_by = %s, claimed_at = now()
      WHERE id = (SELECT id FROM {TABLE} WHERE {where}
                  ORDER BY n_drones, arm, combo, seed, id FOR UPDATE SKIP LOCKED LIMIT 1)
      RETURNING *;
   """
   params = [socket.gethostname()] + ([campaign] if campaign else [])
   with _connect() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
      cur.execute(sql, params)
      row = cur.fetchone()
   return dict(row) if row else None


def db_arm_dead(task: dict[str, Any], k: int) -> bool:
   if k <= 0:
      return False
   sql = f"""
      SELECT count(*), count(*) FILTER (WHERE status IN ('done', 'skipped')), count(*) FILTER (WHERE completed)
      FROM {TABLE} WHERE campaign = %s AND arm = %s AND n_drones < %s
      GROUP BY n_drones ORDER BY n_drones DESC LIMIT %s
   """
   with _connect() as conn, conn.cursor() as cur:
      cur.execute(sql, (task["campaign"], task["arm"], task["n_drones"], k))
      groups = [tuple(int(x) for x in row) for row in cur.fetchall()]
   return is_arm_dead(groups, k)


def db_finish(task_id: int, status: str, result: dict[str, Any] | None = None, error: str | None = None) -> None:
   cols = ["status = %s", "completed_at = now()", "error_message = %s"]
   params: list[Any] = [status, error]
   for k, v in (result or {}).items():
      cols.append(f"{k} = %s")
      params.append(v)
   params.append(task_id)
   with _connect() as conn, conn.cursor() as cur:
      cur.execute(f"UPDATE {TABLE} SET {', '.join(cols)} WHERE id = %s", params)


def _worker_loop(campaign: str | None, stop_after_zero: int, nice: int) -> int:
   _local_init(nice)
   handled = 0
   while (task := db_claim(campaign)) is not None:
      handled += 1
      tid = task["id"]
      try:
         if db_arm_dead(task, stop_after_zero):
            db_finish(tid, "skipped", {"outcome": "SKIPPED", "completed": False})
            log.info("Task %d N=%d %s skipped (arm solved nothing in the last %d N)", tid, task["n_drones"],
                     task["arm"], stop_after_zero)
            continue
         log.info("Task %d: N=%d %s combo=%d seed=%d", tid, task["n_drones"], task["arm"], task["combo"], task["seed"])
         res = execute(task)
         db_finish(tid, "done", res)
         log.info("Task %d -> %s (%.1fs)", tid, res["outcome"], res["wall_time_s"])
      except Exception as e:
         log.exception("Task %d failed", tid)
         db_finish(tid, "error", error=str(e)[:500])
   return handled


def db_status() -> list[tuple]:
   with _connect() as conn, conn.cursor() as cur:
      cur.execute(f"SELECT campaign, status, count(*) FROM {TABLE} GROUP BY 1, 2 ORDER BY 1, 2")
      return cur.fetchall()


def db_export(out: Path, campaign: str | None) -> int:
   import psycopg2.extras
   cols = [c for c in CSV_FIELDS if c not in ("mode", "sequencing", "zone")]
   where = "status IN ('done', 'skipped')" + (" AND campaign = %s" if campaign else "")
   with _connect() as conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
      cur.execute(f"SELECT {', '.join(cols)} FROM {TABLE} WHERE {where} ORDER BY n_drones, arm, combo, seed",
                  [campaign] if campaign else [])
      rows = [dict(r) for r in cur.fetchall()]
   out.parent.mkdir(parents=True, exist_ok=True)
   with out.open("w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
      w.writeheader()
      for r in rows:
         arm = ARMS[r["arm"]]
         r |= {"mode": arm.mode, "sequencing": int(arm.sequencing), "zone": arm.zone}
         w.writerow({k: _fmt(r[k]) for k in CSV_FIELDS})
   return len(rows)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
# Colour = (sequencing, zone), fixed order; line style = sequencing (dashed off, solid on).
_STYLE = {(False, "fixed"): ("#257de0", "--", "o"), (False, "adaptive"): ("#f47230", "--", "s"),
          (True, "fixed"): ("#00b894", "-", "o"), (True, "adaptive"): ("#6a4ce2", "-", "s")}
_ARM_LABEL = {"A1": "A1 base / fixed", "A2": "A2 base / adaptive", "A3": "A3 seq / fixed", "A4": "A4 seq / adaptive",
              "A5": "A5 base / fixed", "A6": "A6 base / adaptive", "A7": "A7 seq / fixed", "A8": "A8 seq / adaptive"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
   if n == 0:
      return 0.0, 1.0
   p = k / n
   den = 1 + z * z / n
   c = (p + z * z / (2 * n)) / den
   h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
   return max(0.0, c - h), min(1.0, c + h)


def success_table(rows: list[dict[str, str]]) -> dict[str, dict[int, tuple[int, int, bool]]]:
   """arm -> N -> (completed, trials run, skipped).

   Accepts the `export` CSV and a raw table dump (e.g. from a SQL console): rows without a result (pending,
   running, or any other status than done/skipped) are ignored, and `completed` may be 1/0 or true/false."""
   acc: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0, False]))
   for r in rows:
      if r.get("status", "done") not in ("done", "skipped"):
         continue
      if r["outcome"] == "SKIPPED":
         acc[r["arm"]][int(r["n_drones"])][2] = True
      elif r["outcome"]:
         c = acc[r["arm"]][int(r["n_drones"])]
         c[0] += str(r["completed"]).strip().lower() in ("1", "true", "t")
         c[1] += 1
   return {a: {n: tuple(v) for n, v in d.items()} for a, d in acc.items()}


def summarize(table: dict[str, dict[int, tuple[int, int, bool]]], threshold: float) -> str:
   lines = []
   for arm in sorted(table):
      ok_ns = [n for n, (k, m, _) in table[arm].items() if m and k / m >= threshold]
      best = max(ok_ns) if ok_ns else None
      rates = ", ".join(f"{n}:{k}/{m}" if m else f"{n}:skip" for n, (k, m, _) in sorted(table[arm].items()))
      lines.append(f"{arm} ({ARMS[arm].mode}, {'seq' if ARMS[arm].sequencing else 'base'}, {ARMS[arm].zone}): "
                   f"P(solved) >= {threshold:.0%} up to N = {best}   [{rates}]")
   return "\n".join(lines)


def plot(csv_path: Path, out: Path, threshold: float, *, arms: list[str] | None = None) -> Path:
   import matplotlib
   matplotlib.use("Agg")
   import matplotlib.pyplot as plt
   from matplotlib.ticker import MaxNLocator

   with csv_path.open(newline="", encoding="utf-8") as f:
      rows = list(csv.DictReader(f))
   table = success_table(rows)
   if arms:
      table = {a: d for a, d in table.items() if a in arms}
      if not table:
         raise SystemExit(f"no results for arms {' '.join(arms)} in {csv_path}")
   print(summarize(table, threshold))

   modes = [m for m in ("central", "distributed") if any(ARMS[a].mode == m for a in table)]
   fig, axes = plt.subplots(1, len(modes), figsize=(5.2 * len(modes), 3.8), sharey=True, squeeze=False)
   n_run_max = max((n for d in table.values() for n in d), default=2)
   for ax, mode in zip(axes[0], modes):
      for arm in sorted(a for a in table if ARMS[a].mode == mode):
         color, ls, marker = _STYLE[(ARMS[arm].sequencing, ARMS[arm].zone)]
         ns = sorted(table[arm])
         ran = [n for n in ns if table[arm][n][1]]
         p = [table[arm][n][0] / table[arm][n][1] for n in ran]
         lo, hi = zip(*(wilson(*table[arm][n][:2]) for n in ran)) if ran else ((), ())
         ax.fill_between(ran, lo, hi, color=color, alpha=0.12, linewidth=0)
         ax.plot(ran, p, ls=ls, marker=marker, color=color, lw=2, ms=6, label=_ARM_LABEL[arm])
         skipped = [n for n in ns if not table[arm][n][1] and table[arm][n][2]]
         if skipped:
            ax.plot(skipped, [0.0] * len(skipped), ls="none", marker=marker, mfc="none", color=color, ms=6)
      ax.axhline(threshold, color="0.6", lw=0.8, ls=":")
      ax.set_title(f"{mode.capitalize()} MPC, R6 room (±{ROOM_HALF:g} m)", fontsize=10)
      ax.set_xlabel("Number of drones N")
      ax.set_xlim(1.5, n_run_max + 0.5)
      ax.xaxis.set_major_locator(MaxNLocator(integer=True))
      ax.set_ylim(-0.03, 1.03)
      ax.grid(alpha=0.25, lw=0.6)
      for side in ("top", "right"):
         ax.spines[side].set_visible(False)
      ax.legend(fontsize=7.5, frameon=False, loc="lower left")
   axes[0][0].set_ylabel("Fraction of solved runs (95% Wilson CI)")
   fig.text(0.01, 0.01, "open markers: skipped after consecutive N with zero solved runs", fontsize=7, color="0.4")
   fig.tight_layout(rect=(0, 0.03, 1, 1))
   out.parent.mkdir(parents=True, exist_ok=True)
   fig.savefig(out, dpi=200)
   fig.savefig(out.with_suffix(".eps"))
   fig.savefig(out.with_suffix(".svg"))
   plt.close(fig)
   print(f"wrote {out}")
   return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_task_args(p: argparse.ArgumentParser) -> None:
   p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
   p.add_argument("--ns", nargs="+", type=int, default=None,
                  help="drone counts (default: 2 .. min(N_pos, --n-max))")
   p.add_argument("--n-max", type=int, default=30, help="upper end of the default N range (default 30)")
   p.add_argument("--combos", type=int, default=3, help="start/target sets per N (default 3, fewer if not possible)")
   p.add_argument("--seeds", type=int, default=10, help="seeds per set (default 10; seed 0 unjittered)")
   p.add_argument("--max-steps", type=int, default=800)
   p.add_argument("--max-wall-h", type=float, default=6.0, help="wall-clock limit per trial in hours (0 = none)")
   p.add_argument("--campaign", default=DEFAULT_CAMPAIGN)


def _tasks_from(args: argparse.Namespace) -> list[dict[str, Any]]:
   placements = load_or_make_placements(args.placements, args.placement_radius, args.combos)
   ns = args.ns or list(range(2, min(placements["n_pos"], args.n_max) + 1))
   return build_tasks(placements, arms=args.arms, ns=ns, combos=args.combos, seeds=args.seeds,
                      campaign=args.campaign, max_steps=args.max_steps,
                      max_wall_s=args.max_wall_h * 3600.0 if args.max_wall_h > 0 else None)


def main(argv: list[str] | None = None) -> None:
   parser = argparse.ArgumentParser(description="E4 capacity sweep in the R6 room (placement + solvability)")
   parser.add_argument("--placements", type=Path, default=PLACEMENTS_JSON)
   parser.add_argument("--placement-radius", default="safety_zone",
                       help="'safety_zone' (0.6, default), 'r_max' (1.095) or a number in metres")
   parser.add_argument("--log-level", default="INFO")
   sub = parser.add_subparsers(dest="cmd", required=True)

   p = sub.add_parser("placement", help="part 1: valid start/target sets per N, N_pos")
   p.add_argument("--combos", type=int, default=3)

   p = sub.add_parser("queue", help="fill the Hetzner table")
   _add_task_args(p)
   g = p.add_mutually_exclusive_group()
   g.add_argument("--dry-run", action="store_true")
   g.add_argument("--sql", metavar="FILE", help="write an SQL script for psql instead of touching the DB")
   p.add_argument("--sql-max-kb", type=int, default=0,
                  help="with --sql: split into self-contained parts FILE_01.sql, ... of about this size (0 = one file)")

   p = sub.add_parser("worker", help="claim and run tasks from the Hetzner table until it is empty")
   p.add_argument("--n-workers", type=int, default=-1)
   p.add_argument("--campaign", default=None, help="only this campaign (default: any)")
   p.add_argument("--stop-after-zero", type=int, default=2, help="skip an arm after K finished N with 0 solved (0 = off)")
   p.add_argument("--nice", type=int, default=0)

   p = sub.add_parser("local", help="run the same tasks locally into a CSV")
   _add_task_args(p)
   p.add_argument("--jobs", type=int, default=4)
   p.add_argument("--nice", type=int, default=15)
   p.add_argument("--stop-after-zero", type=int, default=2)
   p.add_argument("--out", type=Path, default=RESULTS_CSV)
   p.add_argument("--dry-run", action="store_true")

   sub.add_parser("status", help="task counts in the Hetzner table")

   p = sub.add_parser("export", help="Hetzner table -> CSV")
   p.add_argument("--out", type=Path, default=RESULTS_CSV)
   p.add_argument("--campaign", default=None)

   p = sub.add_parser("plot", help="success probability vs N")
   p.add_argument("--csv", type=Path, default=RESULTS_CSV)
   p.add_argument("--out", type=Path, default=FIGURE)
   p.add_argument("--threshold", type=float, default=0.5, help="success level for the 'solved up to N' summary")
   p.add_argument("--arms", nargs="+", choices=list(ARMS), default=None, help="only these arms (default: all in the CSV)")

   args = parser.parse_args(argv)
   logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s",
                       datefmt="%d.%m %H:%M:%S")
   logging.getLogger("drone_sim").setLevel(logging.CRITICAL)

   if args.cmd == "placement":
      r = placement_radius(args.placement_radius)
      data = find_placements(r, args.combos)
      args.placements.parent.mkdir(parents=True, exist_ok=True)
      args.placements.write_text(json.dumps(data, indent=1))
      counts = {int(n): len(s) for n, s in data["by_n"].items()}
      print(f"r = {r:.3f} m, room ±{ROOM_HALF:g} m, HCP lattice {data['lattice_size']} points")
      print(f"N_pos = {data['n_pos']} (largest N with a valid start/target set)")
      print("sets per N: " + ", ".join(f"{n}:{c}" for n, c in sorted(counts.items())))
      print(f"wrote {args.placements}")
   elif args.cmd in ("queue", "local"):
      tasks = _tasks_from(args)
      print(describe(tasks))
      if args.dry_run:
         return
      if args.cmd == "local":
         run_local(tasks, args.out, jobs=args.jobs, nice=args.nice, stop_after_zero=args.stop_after_zero)
      elif args.sql:
         parts = tasks_sql(tasks, shlex.join(sys.argv[1:] if argv is None else argv), args.sql_max_kb)
         sql = Path(args.sql)
         paths = [sql] if len(parts) == 1 else [sql.with_name(f"{sql.stem}_{i:02d}{sql.suffix}")
                                                for i in range(1, len(parts) + 1)]
         for path, text in zip(paths, parts):
            path.write_text(text)
            print(f"wrote {path} ({len(text.encode()) / 1024:.0f} KB)")
         print("run each with psql -U dronesim -d dronesim -f FILE, or paste it into a SQL console")
      else:
         db_ensure_schema()
         print(f"inserted {db_insert(tasks)} new tasks; status: {db_status()}")
   elif args.cmd == "worker":
      db_ensure_schema()
      n = args.n_workers if args.n_workers > 0 else multiprocessing.cpu_count()
      log.info("starting %d worker processes on table %s", n, TABLE)
      with ProcessPoolExecutor(max_workers=n) as ex:
         futs = [ex.submit(_worker_loop, args.campaign, args.stop_after_zero, args.nice) for _ in range(n)]
         total = sum(f.result() for f in futs)
      log.info("queue empty, %d tasks handled; status: %s", total, db_status())
   elif args.cmd == "status":
      for row in db_status():
         print(*row)
   elif args.cmd == "export":
      print(f"exported {db_export(args.out, args.campaign)} rows to {args.out}")
   elif args.cmd == "plot":
      plot(args.csv, args.out, args.threshold, arms=args.arms)


if __name__ == "__main__":
   main()
