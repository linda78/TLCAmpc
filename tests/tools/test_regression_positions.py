"""Tests for tools.regression_positions.

The script guards every later environment task (T1.2 to T2.2): a change to simulator.py, config.py or constraints.py
must leave the recorded positions bit-identical. So compare_runs must report every kind of difference, and
record_run must give the same CSV for the same seed.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from tools.regression_positions import FIELDS, compare_runs, main, record_run

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = REPO_ROOT / "configs/narrow_gap/NarrowGapBaseline.json"


def _write_csv(path: Path, rows: list[list[object]], header: list[str] | None = None) -> Path:
   with path.open("w", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      writer.writerow(FIELDS if header is None else header)
      writer.writerows(rows)
   return path


ROWS = [
   [0, 0.0, "drone-1", -3.4, -3.4, -3.4, 0.0, 0.0, 0.0],
   [0, 0.0, "drone-2", -3.4, 3.4, -3.4, 0.0, 0.0, 0.0],
   [1, 0.1, "drone-1", -3.385, -3.385, -3.385, 0.3, 0.3, 0.3],
   [1, 0.1, "drone-2", -3.385, 3.385, -3.385, 0.3, -0.3, 0.3],
]


class TestCompareRuns:
   """Tests for compare_runs (exit codes like cmp: 0 identical, 1 different, 2 unusable)."""

   def test_identical_files(self, tmp_path, capsys):
      a = _write_csv(tmp_path / "a.csv", ROWS)
      b = _write_csv(tmp_path / "b.csv", ROWS)

      assert compare_runs(a, b) == 0
      assert "IDENTICAL: 4 data rows, 9 columns" in capsys.readouterr().out

   def test_last_bit_difference_is_found(self, tmp_path, capsys):
      """0.1 + 0.2 and 0.3 differ only in the last bit; the text comparison must see that."""
      changed = [row[:] for row in ROWS]
      changed[2][6] = 0.1 + 0.2
      a = _write_csv(tmp_path / "a.csv", ROWS)
      b = _write_csv(tmp_path / "b.csv", changed)

      assert compare_runs(a, b) == 1
      out = capsys.readouterr().out
      assert "data row 3 (file line 4)" in out
      assert "step 1, drone drone-1" in out
      assert "column vx: 0.3 (A) vs 0.30000000000000004 (B)" in out

   def test_reports_only_the_first_difference(self, tmp_path, capsys):
      changed = [row[:] for row in ROWS]
      changed[1][3] = -3.5
      changed[3][3] = -3.5
      a = _write_csv(tmp_path / "a.csv", ROWS)
      b = _write_csv(tmp_path / "b.csv", changed)

      assert compare_runs(a, b) == 1
      out = capsys.readouterr().out
      assert "data row 2 " in out
      assert "data row 4 " not in out

   @pytest.mark.parametrize("short", ["a", "b"])
   def test_different_row_count(self, tmp_path, capsys, short):
      a = _write_csv(tmp_path / "a.csv", ROWS[:2] if short == "a" else ROWS)
      b = _write_csv(tmp_path / "b.csv", ROWS[:2] if short == "b" else ROWS)

      assert compare_runs(a, b) == 1
      assert "the common rows are identical" in capsys.readouterr().out

   def test_different_header_is_unusable(self, tmp_path):
      a = _write_csv(tmp_path / "a.csv", ROWS)
      b = _write_csv(tmp_path / "b.csv", ROWS, header=[*FIELDS[:-1], "speed"])

      assert compare_runs(a, b) == 2

   def test_missing_file_is_unusable(self, tmp_path, capsys):
      a = _write_csv(tmp_path / "a.csv", ROWS)

      assert compare_runs(a, tmp_path / "missing.csv") == 2
      assert "ERROR" in capsys.readouterr().err

   def test_empty_file_is_unusable(self, tmp_path, capsys):
      a = _write_csv(tmp_path / "a.csv", ROWS)
      empty = tmp_path / "empty.csv"
      empty.write_text("", encoding="utf-8")

      assert compare_runs(a, empty) == 2
      assert "empty" in capsys.readouterr().err


class TestRecordRun:
   """Tests for record_run on the real NarrowGapBaseline scenario (2 drones, a few steps)."""

   STEPS = 3

   def test_writes_one_row_per_drone_and_step(self, tmp_path):
      out = tmp_path / "run.csv"

      n_rows = record_run(BASELINE, steps=self.STEPS, out_csv=out, seed=0)

      with out.open(newline="", encoding="utf-8") as f:
         rows = list(csv.DictReader(f))
      assert n_rows == len(rows) == 2 * (self.STEPS + 1)
      assert list(rows[0]) == FIELDS
      assert [r["step"] for r in rows] == ["0", "0", "1", "1", "2", "2", "3", "3"]
      assert [float(rows[0][c]) for c in ("x", "y", "z")] == [-3.4, -3.4, -3.4]

   def test_same_seed_gives_identical_csv(self, tmp_path):
      a = tmp_path / "a.csv"
      b = tmp_path / "b.csv"

      record_run(BASELINE, steps=self.STEPS, out_csv=a, seed=0)
      record_run(BASELINE, steps=self.STEPS, out_csv=b, seed=0)

      assert compare_runs(a, b) == 0
      assert a.read_bytes() == b.read_bytes()

   def test_creates_missing_output_folder(self, tmp_path):
      out = tmp_path / "nested" / "dir" / "run.csv"

      record_run(BASELINE, steps=1, out_csv=out, seed=0)

      assert out.is_file()


class TestMain:
   """Tests for the command line entry point."""

   def test_record_then_compare(self, tmp_path, capsys):
      a = tmp_path / "a.csv"
      b = tmp_path / "b.csv"
      for out in (a, b):
         assert main(["record", "--config", str(BASELINE), "--steps", "2", "--seed", "0", "--out", str(out)]) == 0

      assert main(["compare", str(a), str(b)]) == 0
      assert "IDENTICAL" in capsys.readouterr().out

   def test_compare_returns_difference_code(self, tmp_path):
      changed = [row[:] for row in ROWS]
      changed[0][4] = 0.0
      a = _write_csv(tmp_path / "a.csv", ROWS)
      b = _write_csv(tmp_path / "b.csv", changed)

      assert main(["compare", str(a), str(b)]) == 1

   def test_missing_subcommand_exits(self):
      with pytest.raises(SystemExit):
         main([])
