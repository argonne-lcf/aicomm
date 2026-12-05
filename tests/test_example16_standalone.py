"""Repository acceptance for standalone example16 and supplied job12006 evidence."""
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from _example16_support import EXAMPLE, load_module


def test_layout_has_no_duplicate_example22_or_old_wrapper():
    examples = EXAMPLE.parent
    assert not list(examples.glob("22_*"))
    assert not (EXAMPLE / "jobscript_all_layers.sh").exists()
    assert not (EXAMPLE / "tara_nccl_env.sh").exists()
    for name in ["run.pbs", "config.yaml", "standalone.py", "collective_worker.py",
                 "fi_worker.py", "nixl_worker.py", "nixl_env.sh", "osu_env.sh",
                 "native/ccl_bench.cpp", "native/ccl_correctness.hpp", "native/pci_fixed_cuda.cu"]:
        assert (EXAMPLE / name).is_file()


def test_copied_example_plans_52_cases_without_repository_dependencies(tmp_path):
    isolated = tmp_path / "standalone-example"
    shutil.copytree(EXAMPLE, isolated, ignore=shutil.ignore_patterns("validation-results", "__pycache__", "results"))
    output = tmp_path / "out"
    result = subprocess.run([sys.executable, str(isolated / "standalone.py"), "--dry-run", "--hosts", "node-b,node-a", "--out", str(output)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "PLANNED 52 cases" in result.stdout
    assert "PASS" not in result.stdout
    cases = json.loads((output / "cases.json").read_text())
    assert len(cases) == 52
    assert len({(c["nodes"], c["layer"], c["cell"]) for c in cases}) == 52
    assert Counter(c["nodes"] for c in cases) == {1: 26, 2: 26}
    assert set(c["layer"] for c in cases) == load_module().LAYERS
    for case in cases:
        for argument in case["command"]:
            assert "tools/run_all_scales" not in argument
            assert "probe_tc03" not in argument
            assert "examples/21" not in argument
            assert "examples/22" not in argument
            if argument.endswith((".py", ".sh")):
                assert isolated in Path(argument).parents
                assert Path(argument).is_file()
    assert not (output / "summary.json").exists()
    assert not (output / "build").exists()
    assert not (output / "results_summary.csv").exists()


def test_supplied_job12006_evidence_is_complete_scoped_and_has_330_rows():
    evidence = EXAMPLE / "validation-results/job_12006"
    summary = json.loads((evidence / "summary.json").read_text())
    assert summary["verdict"] == "PASS_SUPPORTED"
    assert summary["expected_cases"] == summary["completed_cases"] == len(summary["cases"]) == 52
    counts = Counter(case["status"] for case in summary["cases"])
    assert counts == {"PASS": 33, "UNSUPPORTED": 15, "CAPABILITY": 4}
    assert summary["status_counts"] == counts
    with (evidence / "results_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (evidence / "launch_status.csv").open(newline="") as stream:
        launches = list(csv.DictReader(stream))
    assert len(rows) == 330
    assert len(launches) == 52
    assert Counter(row["status"] for row in launches) == counts
    identity = lambda row: (str(row["nodes"]), row["layer"], row["cell"])
    actual_rows = Counter(identity(row) for row in rows)
    assert all(row["status"] == "PASS" for row in rows)
    for case in summary["cases"]:
        assert actual_rows[identity(case)] == case["measurement_count"]
        assert len(case["measurements"]) == case["measurement_count"]
        if case["status"] != "PASS":
            assert case["measurement_count"] == 0
    assert sum(case["measurement_count"] for case in summary["cases"]) == 330
