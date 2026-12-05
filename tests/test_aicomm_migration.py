"""Canonical and deprecated identities must share implementation state."""
import os
import subprocess
import sys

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

def test_launcher_paths_and_spooled_root(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    script = (root/'tools/run_all_scales.sh').read_text()
    assert 'cd aicomm' not in script
    assert '../probe_tc03.py' not in script
    assert '$REPO_ROOT/tools/probe_tc03.py' in script
    for relative in ['tools/probe_tc03.py', 'aicomm_benchmark/ccl/ccl_bench.cpp', 'aicomm_benchmark/transfer/pci_fixed.cpp']:
        assert (root/relative).is_file()
    prefix = script[script.index('REPO_ROOT='):script.index('RUN=')]
    env = dict(os.environ, PBS_O_WORKDIR=str(root))
    env.pop('AICOMM_REPO_ROOT', None)
    result = subprocess.run(['bash', '-c', prefix + '\npwd'], env=env, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(root)
    env['PBS_O_WORKDIR'] = str(tmp_path)
    result = subprocess.run(['bash', '-c', prefix], env=env, cwd=tmp_path, capture_output=True)
    assert result.returncode != 0

def test_example16_wrapper_exports_root(tmp_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    example = tmp_path/'examples/16_all_layers_comparison'
    example.mkdir(parents=True)
    tools = tmp_path/'tools'
    tools.mkdir()
    wrapper = example/'jobscript_all_layers.sh'
    wrapper.write_text((root/'examples/16_all_layers_comparison/jobscript_all_layers.sh').read_text())
    (tools/'run_all_scales.sh').write_text('test "$AICOMM_REPO_ROOT" = "' + str(tmp_path) + '"\n')
    for mode in ['PBS_BATCH', 'PBS_INTERACTIVE']:
        env = dict(os.environ, PBS_O_WORKDIR=str(example), PBS_ENVIRONMENT=mode)
        env.pop('AICOMM_REPO_ROOT', None)
        result = subprocess.run(['bash', str(wrapper)], cwd=example, env=env, capture_output=True)
        assert result.returncode == 0, result.stderr
