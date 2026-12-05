"""Regression coverage for job12004 raw-FI root causes."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).parent

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_fi_integrity_without_per_byte_debug():
    worker = load('fi_worker')
    for memory in ('host', 'device'):
        for rank in (0, 1):
            for iterations in (5, 20):
                args = worker.command('fi_pingpong', 'cxi', 'server', 1048576,
                                      iterations, memory, rank)
                assert '-c' in args
                assert '-v' not in args, 'per-byte debug floods logs and times out integrity runs'
                assert args[args.index('-I') + 1] == str(iterations)
                assert (args[-1] == 'server') == (rank == 1)
                assert ('cuda' in args) == (memory == 'device')
                assert '-S' in args

def run_device_cases(tmp_path, monkeypatch, help_text, help_rc=1):
    import json
    import sys
    driver = load('standalone')
    monkeypatch.setattr(driver, 'ROOT', tmp_path)
    (tmp_path / 'nixl_env.sh').write_text('#!/bin/bash\nexec "$@"\n')
    calls = tmp_path / 'calls.txt'
    binary = tmp_path / 'fi_pingpong'
    binary.write_text('#!' + sys.executable + '\nimport sys\nfrom pathlib import Path\n'
                      + 'with Path(' + repr(str(calls)) + ').open("a") as f: f.write(" ".join(sys.argv[1:]) + "\\n")\n'
                      + 'print(' + repr(help_text) + ', file=sys.stderr)\n'
                      + 'raise SystemExit(' + str(help_rc) + ')\n')
    binary.chmod(0o755)
    launcher = tmp_path / 'mpiexec'
    launcher.write_text('#!/bin/bash\nprintf "MPI\\n" >> ' + str(calls) + '\nexit 143\n')
    launcher.chmod(0o755)
    config = driver.load_config(Path(__file__).parent / 'config.yaml')
    config['layers'] = {key: key == 'fi' for key in config['layers']}
    config['site']['fi_bin'] = str(tmp_path)
    config['site']['mpiexec'] = str(launcher)
    out = tmp_path / 'out'; out.mkdir()
    cases = [case for case in driver.plan(config, ['a', 'b'], out)
             if case['nodes'] == 2 and case['cell'].startswith('device_')]
    rc = driver.run(config, cases, out)
    return rc, json.loads((out / 'summary.json').read_text()), calls.read_text(), out


def test_no_cuda_help_probed_once_before_device_mpiexec(tmp_path, monkeypatch):
    rc, summary, calls, out = run_device_cases(
        tmp_path, monkeypatch, 'Usage: fi_pingpong [OPTIONS]\n -d <domain> domain\n -c enables data_integrity checks\n -h display help\n')
    assert summary['status_counts'] == {'UNSUPPORTED': 3}
    assert rc == 0
    assert calls.splitlines() == ['-h'], 'probe once; never launch unsupported device ranks'
    assert (out / 'fi_device_probe' / 'command.json').exists()
    assert summary['completed_cases'] == 3
    assert all(case['measurement_count'] == 0 for case in summary['cases'])

def test_rank_workers_do_not_repeat_help_probe():
    source = (ROOT / 'fi_worker.py').read_text()
    assert 'help_result' not in source, 'help probe belongs to standalone driver before mpiexec'
    assert 'return 77' not in source, 'rank-local unsupported can be converted to PALS failure'


def test_probe_errors_preserved_as_failures(tmp_path, monkeypatch):
    rc, summary, calls, out = run_device_cases(
        tmp_path, monkeypatch, 'error while loading shared libraries: libcudart.so.12', 127)
    assert rc == 1
    assert summary['status_counts'] == {'FAIL': 3}
    assert calls.splitlines() == ['-h']
    assert all(case['reason'] == 'fi_device_capability_probe_failed' for case in summary['cases'])
    assert all(case['exit_code'] == 127 for case in summary['cases'])


def test_advertised_device_option_preserves_real_launcher_failures(tmp_path, monkeypatch):
    rc, summary, calls, out = run_device_cases(
        tmp_path, monkeypatch, 'Usage: fi_pingpong [OPTIONS]\n -c integrity\n -D <memory> cuda\n')
    assert rc == 1
    assert summary['status_counts'] == {'FAIL': 3}
    assert calls.splitlines() == ['-h', 'MPI', 'MPI', 'MPI']
    assert all(case['exit_code'] == 143 for case in summary['cases'])


def test_invalid_help_cannot_be_unsupported(tmp_path, monkeypatch):
    rc, summary, calls, out = run_device_cases(tmp_path, monkeypatch, 'unexpected empty help', 1)
    assert rc == 1
    assert summary['status_counts'] == {'FAIL': 3}
    assert calls.splitlines() == ['-h']


def test_seven_column_fi_verification_describes_integrity_flag():
    driver = load('standalone')
    result = driver.score('fi', '1m 20 40m 0.02 16.0 500.0 0.002', 0, 1,
                          cell='host_1048576')
    assert result['status'] == 'PASS'
    assert result['measurements'][0]['verification'] == 'fi_pingpong_-c_data_integrity'


def test_fi_corruption_is_never_passed():
    driver = load('standalone')
    result = driver.score('fi', 'CHECK FAILED\n1m 20 40m 0.02 16.0 500.0 0.002',
                          0, 1, cell='host_1048576')
    assert result['status'] == 'FAIL'

def test_retry_config_keeps_real_warmup_and_iterations():
    driver = load('standalone')
    config = driver.load_config(ROOT / 'config.yaml')
    assert config['sizes'] == [1048576, 2097152, 4194304]
    assert config['warmup'] == 5
    assert config['iterations'] == 20
    assert config['scales'] == [1, 2]
    assert len(driver.plan(config, ['a', 'b'], ROOT / 'planned')) == 52
    assert all(config['layers'].values())


def test_fi_uses_distinct_dynamic_control_ports():
    worker = load('fi_worker')
    class RankZero:
        def Get_rank(self): return 0
        def bcast(self, value, root):
            assert root == 0
            return value
    warm, timed = worker.control_ports(RankZero())
    assert 1024 <= warm <= 65535
    assert 1024 <= timed <= 65535
    assert warm != timed
    for rank in (0, 1):
        args = worker.command('binary', 'cxi', 'server', 1048576, 5, 'host', rank, warm)
        assert args[args.index('-B' if rank == 0 else '-P') + 1] == str(warm)
        assert '-c' in args and '-v' not in args
    source = (ROOT / 'fi_worker.py').read_text()
    assert '"47600"' not in source
    assert 'MPI.COMM_WORLD' in source
    assert 'os.execv' not in source
    assert 'comm.allgather(rc)' in source
    assert 'subprocess.run(args, timeout=120)' in source
    assert 'if a.warmup:' in source
    assert 'completed with data integrity requested' in source


def test_dynamic_ports_are_received_by_client_rank():
    worker = load('fi_worker')
    class RankOne:
        def Get_rank(self): return 1
        def bcast(self, value, root):
            assert value is None and root == 0
            return (32123, 32124)
    assert worker.control_ports(RankOne()) == (32123, 32124)


if __name__ == '__main__':
    raise SystemExit('Run with pytest')
