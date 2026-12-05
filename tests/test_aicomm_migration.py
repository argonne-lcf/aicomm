"""Canonical and deprecated identities must share implementation state."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

def test_legacy_modules_identical():
    import aicomm_benchmark.analysis.bandwidth as new
    import dl_comm.analysis.bandwidth as old
    assert old is new
    assert old.__name__ == 'aicomm_benchmark.analysis.bandwidth'

def test_environment_precedence():
    env = dict(os.environ, DLCOMM_TEST='legacy', AICOMM_TEST='canonical')
    p = subprocess.run([sys.executable, '-c', "import aicomm_benchmark,os;assert os.environ['AICOMM_TEST']=='canonical'"], env=env)
    assert p.returncode == 0

def test_old_environment_mapped():
    env = dict(os.environ, DL_COMM_MIGRATION_TEST='legacy')
    env.pop('AICOMM_MIGRATION_TEST', None)
    p = subprocess.run([sys.executable, '-c', "import aicomm_benchmark,os;assert os.environ['AICOMM_MIGRATION_TEST']=='legacy'"], env=env)
    assert p.returncode == 0

def test_native_sources_present():
    from pathlib import Path
    import aicomm_benchmark
    root = Path(aicomm_benchmark.__file__).parent
    assert (root/'transfer/pci_fixed_cuda.cu').is_file()
    assert (root/'ccl/ccl_correctness.hpp').is_file()

def test_legacy_config_preserves_resources():
    import importlib.resources
    import aicomm_benchmark.config
    import dl_comm.config
    assert aicomm_benchmark.config.__spec__.name == 'aicomm_benchmark.config'
    assert importlib.resources.files('aicomm_benchmark.config').joinpath('config_spec.json').is_file()

def test_legacy_module_execution():
    for name in ['dl_comm', 'dl_comm.dl_comm_main']:
        p = subprocess.run([sys.executable, '-m', name, '--cfg', 'job'], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert 'framework: pytorch' in p.stdout

def test_legacy_import_before_hydra():
    script = "import dl_comm.config.validation,sys;sys.argv=['dlcomm','--cfg','job'];from dl_comm import main;main()"
    p = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr

def test_standalone_sources_and_plan_paths_are_example_local(tmp_path):
    from _example16_support import EXAMPLE, load_module
    driver = load_module()
    for relative in ["collective_worker.py", "fi_worker.py", "nixl_worker.py",
                     "native/ccl_bench.cpp", "native/ccl_correctness.hpp", "native/pci_fixed_cuda.cu"]:
        assert (EXAMPLE / relative).is_file()
    cases = driver.plan(driver.validate(driver.load_config(EXAMPLE / "config.yaml")), ["b", "a"], tmp_path)
    assert cases
    for case in cases:
        for argument in case["command"]:
            if argument.endswith((".py", ".sh")):
                assert EXAMPLE in Path(argument).parents
                assert Path(argument).is_file()


@pytest.mark.parametrize("mode", ["PBS_BATCH", "PBS_INTERACTIVE"])
@pytest.mark.parametrize("explicit_example", [False, True])
def test_spooled_launcher_resolves_example_and_explicit_python(tmp_path, mode, explicit_example):
    from _example16_support import EXAMPLE
    spool = tmp_path / "spool"; spool.mkdir()
    launcher = spool / "spooled-job.sh"
    launcher.write_text((EXAMPLE / "run.pbs").read_text())
    fake_python = tmp_path / "selected-python"
    # Only external module loading and execution are replaced; source the real launcher.
    fake_python.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$TARA_CAPTURE\"\n")
    fake_python.chmod(0o755)
    capture = tmp_path / "argv.txt"
    out = tmp_path / "out"
    env = dict(os.environ, PBS_O_WORKDIR=str(EXAMPLE), PBS_ENVIRONMENT=mode,
               PBS_JOBID="test", TARA_PYTHON=str(fake_python), TARA_OUT=str(out), TARA_CAPTURE=str(capture))
    env.pop("TARA_EXAMPLE", None); env.pop("TARA_CONFIG", None)
    if explicit_example:
        env["TARA_EXAMPLE"] = str(EXAMPLE)
        env["PBS_O_WORKDIR"] = str(spool)
    result = subprocess.run(["bash", "-c", 'module() { return 0; }; source "$1"', "bash", str(launcher)],
                            cwd=spool, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert capture.read_text().splitlines() == [str(EXAMPLE / "standalone.py"), "--config", str(EXAMPLE / "config.yaml"), "--out", str(out)]
    assert (out / "modules.txt").is_file()
    assert (out / "console.log").is_file()
