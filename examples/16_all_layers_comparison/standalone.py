#!/usr/bin/env python3
"""Standalone Tara seven-layer driver. Dry-run is planning, never measurement."""
import argparse
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
LAYERS = {"fi", "osu", "native_nccl", "cuda", "torch_dist", "torchcomms", "nixl"}

def load_config(path):
    import yaml
    c = yaml.safe_load(Path(path).read_text())
    def expand(x):
        if isinstance(x, str):
            return re.sub(r"\$\{(\w+):-([^}]*)\}", lambda m: os.environ.get(m[1], m[2]), x)
        if isinstance(x, dict): return {k: expand(v) for k, v in x.items()}
        if isinstance(x, list): return [expand(v) for v in x]
        return x
    return expand(c)

def plan(c, hosts, out):
    site = c["site"]; rows = []
    sizes = ",".join(map(str, c["sizes"]))
    for nodes in c["scales"]:
        nr = nodes * c["gpus_per_node"]; ppn = c["gpus_per_node"]
        chosen = hosts[:nodes]
        directory = Path(out) / f"{nodes}node"
        def add(layer, cell, cmd, expected, mem="device", ranks=nr, pernode=ppn, unsupported=None):
            if not c["layers"][layer]: return
            launch = [site["mpiexec"], "-n", str(ranks), "-ppn", str(pernode), "--hosts", ",".join(chosen)]
            rows.append(dict(layer=layer, cell=cell, nodes=nodes, ranks=ranks, memory=mem,
                             placement="cross-node" if nodes == 2 else "same-node",
                             command=launch + list(map(str, cmd)), expected=expected,
                             directory=str(directory / (layer + "_" + cell)), unsupported=unsupported))
        for mem in ("host", "device"):
            add("fi", "inventory_" + mem, ["bash", ROOT / "nixl_env.sh", site["fi_bin"] + "/fi_info", "-p", site["provider"], "-v"], 1, mem, nodes, 1)
            for size in c["sizes"]:
                args = [site["nixl_python"], ROOT / "fi_worker.py", "--warmup", c["warmup"], "--binary", site["fi_bin"] + "/fi_pingpong", "--provider", site["provider"], "--server", chosen[0], "--size", size, "--iters", c["iterations"], "--memory", mem]
                add("fi", f"{mem}_{size}", ["bash", ROOT / "nixl_env.sh", *args], 2, mem, 2, 1 if nodes == 2 else 2,
                    "CXI has no same-node loopback (fi_domain -38)" if nodes == 1 else None)
        for mem in ("host", "device"):
            for op in c["osu_collectives"]:
                args = ["bash", ROOT / "osu_env.sh", site["osu"] + "/collective/osu_" + op, "-m", f'{min(c["sizes"])}:{max(c["sizes"])}', "-i", c["iterations"], "-x", c["warmup"], "-c"]
                if mem == "device": args += ["-d", "cuda"]
                add("osu", mem + "_" + op, args, len(c["sizes"]), mem)
        add("native_nccl", "collectives", [Path(out) / "build/ccl_bench", c["iterations"]], len(c["sizes"]) * len(c["collectives"]))
        add("cuda", "copies", [Path(out) / "build/pci_fixed_cuda"], len(c["sizes"]) * 8, "host/device")
        for backend in ("torch_dist", "torchcomms"):
            add(backend, "collectives", [site["python"], ROOT / "collective_worker.py", "--backend", backend, "--sizes", sizes, "--ops", ",".join(c["collectives"]), "--warmup", c["warmup"], "--iters", c["iterations"]], len(c["sizes"]) * len(c["collectives"]) * 2)
        for mem in ("DRAM", "VRAM"):
            for op in ("READ", "WRITE"):
                args = ["bash", ROOT / "nixl_env.sh", site["nixl_python"], ROOT / "nixl_worker.py", "--rendezvous", "mpi", "--progress-mode", "manual", "--backend", site["nixl_backend"], "--op", op, "--mem", mem, "--sizes", sizes, "--warmup", c["warmup"], "--iters", c["iterations"], "--transfer-timeout", c["timeout"], "--expect", "cross-node", "--json-out", directory / ("nixl_" + mem + "_" + op) / "measurements.json"]
                why = "Tara LIBFABRIC WRITE unsupported; never substitute READ" if op == "WRITE" else ("remote NIC path requires two nodes; CXI has no loopback" if nodes == 1 else None)
                add("nixl", mem + "_" + op, args, len(c["sizes"]), mem, 2, 1 if nodes == 2 else 2, why)
    return rows

def validate(c):
    if set(c["layers"]) != LAYERS or any(type(v) is not bool for v in c["layers"].values()):
        raise ValueError("layers must explicitly enable/disable all seven categories")
    if not c["scales"] or len(set(c["scales"])) != len(c["scales"]) or any(n not in (1, 2) for n in c["scales"]):
        raise ValueError("scales must be unique 1/2 node values")
    for key in ("iterations", "gpus_per_node"):
        if type(c[key]) is not int or c[key] < 1: raise ValueError(key + " must be positive")
    if type(c["warmup"]) is not int or c["warmup"] < 0: raise ValueError("invalid warmup")
    import math
    if not math.isfinite(c["timeout"]) or c["timeout"] <= 0: raise ValueError("invalid timeout")
    sizes = c["sizes"]
    if not sizes or len(set(sizes)) != len(sizes) or any(type(n) is not int or n < 4 or n % (4 * 2 * c["gpus_per_node"]) for n in sizes):
        raise ValueError("sizes must be distinct positive multiples of max rank count * float32 bytes")
    if sizes != sorted(sizes) or any(b != 2*a for a,b in zip(sizes,sizes[1:])):
        raise ValueError("OSU shared sizes must form a doubling ladder")
    if c["site"]["nccl_proto"] not in ("Simple", "LL"):
        raise ValueError("Tara LL128 unresolved: explicit Simple/LL required")
    allowed = {"allreduce", "allgather", "broadcast", "reduce", "reduce_scatter", "sendrecv", "alltoall"}
    if not c["collectives"] or len(set(c["collectives"])) != len(c["collectives"]) or not set(c["collectives"]) <= allowed:
        raise ValueError("invalid collective list")
    if not c["osu_collectives"] or not set(c["osu_collectives"]) <= {"allreduce", "allgather", "alltoall", "bcast", "reduce"}:
        raise ValueError("invalid OSU list")
    if c["site"]["provider"] != "cxi" or c["site"]["nixl_backend"] != "LIBFABRIC":
        raise ValueError("Tara profile requires CXI/LIBFABRIC; no silent TCP substitution")
    return c

def execute(command, directory, timeout, env=None):
    import signal
    import subprocess
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    (directory / "command.json").write_text(json.dumps(command, indent=2))
    status = "EXECUTED"; rc = None
    with (directory / "stdout.log").open("w") as log:
        try:
            p = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except FileNotFoundError as exc:
            log.write(str(exc)); status = "UNAVAILABLE"
        else:
            try: rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try: p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL); p.wait()
                rc = p.returncode; status = "TIMEOUT"
    return dict(status=status, exit_code=rc, log=str(directory / "stdout.log"))

def score(layer, text, rc, expected, data=None, cell=""):
    import math
    def result(status, reason, rows=None):
        return dict(status=status, reason=reason, measurements=rows or [], measurement_count=len(rows or []))
    if rc != 0: return result("FAIL", "nonzero_exit")
    if re.search(r"MISMATCH|byte-exact.{0,20}FAIL|STATUS=FAILED|STATUS=FAIL\b|ERROR=|FAILURES=[1-9]|WRONG=[1-9]|CHECK FAILED|NIXL_ERR|Usage:|Traceback", text, re.I):
        return result("FAIL", "runtime_or_correctness_error")
    rows = []
    try:
        if layer == "fi" and cell.startswith("inventory"):
            providers = re.findall(r"(?:provider|prov_name):\s*cxi", text)
            if not providers: return result("FAIL", "no_CXI_provider")
            if cell.endswith("device") and "FI_HMEM" not in text:
                return result("UNSUPPORTED", "CXI inventory does not advertise FI_HMEM; device transfer not measured")
            return result("CAPABILITY", "CXI inventory only; not a performance measurement")
        if layer == "fi":
            for line in text.splitlines():
                tokens = line.split()
                if len(tokens) == 8 and re.match(r"^[0-9]", tokens[0]):
                    if "MB/sec" not in text: return result("FAIL", "unknown_FI_units")
                    rows.append(dict(raw=line, time_ms=float(tokens[6])/1000,
                                     aggregate_GBps=float(tokens[5])/1000,
                                     verification="fi_pingpong_-c_data_integrity"))
                elif len(tokens) == 7 and re.match(r"^[0-9]", tokens[0]):
                    # fabtests: bytes iters total time(s) Gb/sec usec/xfer Mxfers/sec.
                    # Fabtests bandwidth is gigabits/sec, divided by 8 for GB/sec.
                    rows.append(dict(raw=line, time_ms=float(tokens[5])/1000,
                                     aggregate_GBps=float(tokens[4])/8,
                                     verification="fi_pingpong_-c_data_integrity"))
        elif layer == "native_nccl":
            for line in text.splitlines():
                kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if "T_MED" not in kv: continue
                if int(kv.get("CHECKS", "0")) < 1 or int(kv.get("FAILURES", "-1")) != 0 or kv.get("STATUS") != "PASS" or int(kv.get("VERIFIED_ITERS", "0")) < 1:
                    return result("FAIL", "missing_native_verification")
                rows.append(dict(operation=kv["OP"], bytes=int(kv["BYTES"]), time_ms=float(kv["T_MED"])*1000, algbw_GBps=float(kv["ALGBW"])/1e9, busbw_GBps=float(kv["BUSBW"])/1e9, checks=int(kv["CHECKS"]), verified_iters=int(kv["VERIFIED_ITERS"])))
        elif layer == "cuda":
            verdict = re.search(r"CORRECTNESS checks=(\d+) failures=(\d+)", text)
            if not verdict or int(verdict[1]) < 1 or int(verdict[2]): return result("FAIL", "missing_cuda_verification")
            for line in text.splitlines():
                kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
                if "TIME_NS" not in kv: continue
                rows.append(dict(operation=kv["PATTERN"], host_memory=kv["HOSTMEM"], bytes=int(kv["BUF_BYTES"]), aggregate_bytes=int(kv["BYTES"]), time_ms=float(kv["TIME_NS"])/1e6, aggregate_GBps=float(kv["GBPS"]), per_rank_GBps=float(kv["LOCAL_GBPS_PER_RANK"])))
        elif layer in ("torch_dist", "torchcomms"):
            if not data or data.get("failures") != 0: return result("FAIL", "missing_collective_verification")
            rows = data.get("rows", [])
            if any(r.get("failures") != 0 or r.get("checks", 0) < 1 or r.get("verified_iters", 0) < 1 for r in rows):
                return result("FAIL", "bad_collective_checks")
        elif layer == "nixl":
            if not data or data.get("placement") != "cross-node" or data.get("backend") != "LIBFABRIC" or data.get("progress_mode") != "manual":
                return result("FAIL", "missing_remote_nixl_evidence")
            for row in data.get("rows", []):
                if row.get("byte_exact") is not True: return result("FAIL", "nixl_verification_failed")
                rows.append(dict(bytes=row["bytes"], operation=row["op"], time_ms=row["mean_s"]*1000, algbw_GBps=row["mean_gbps"], best_time_ms=row["best_s"]*1000, best_GBps=row["best_gbps"], verification="whole_buffer_after_size_loop_constant_pattern"))
        elif layer == "osu":
            for line in text.splitlines():
                vals = line.split()
                if len(vals) >= 2 and vals[0].isdigit():
                    rows.append(dict(bytes=int(vals[0]), time_ms=float(vals[1])/1000, verification="OSU_-c_validation"))
        if len(rows) != expected: return result("FAIL", f"measurement_count_{len(rows)}_expected_{expected}", rows)
        for row in rows:
            for key, val in row.items():
                if isinstance(val, float) and (not math.isfinite(val) or val <= 0): return result("FAIL", "nonfinite_or_zero_metric")
        return result("PASS", "measured_with_scoped_validation", rows)
    except (ValueError, KeyError, TypeError) as exc:
        return result("FAIL", "malformed_measurement:" + str(exc))

def environment(c, case=None):
    site = c["site"]; env = os.environ.copy()
    # Never leak a globally set GTL toggle into non-GTL NCCL workers.
    env.pop("MPICH_GPU_SUPPORT_ENABLED", None)
    env.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", FI_PROVIDER="cxi",
               NCCL_PROTO=site["nccl_proto"], NCCL_SOCKET_IFNAME="hsn", NCCL_DEBUG="INFO",
               NCCL_DEBUG_SUBSYS="INIT,NET", NCCL_NET_PLUGIN=site["nccl_plugin"]+"/libnccl-net.so",
               TARA_NIXL_ROOT=site["nixl_root"], TARA_NIXL_CUDA_LIB=site["nixl_cuda_lib"], TARA_MPI4PY=site["mpi4py"],
               PYTHONPATH=site["mpi4py"], LD_LIBRARY_PATH=":".join([site["nccl_root"]+"/lib",site["nccl_plugin"],"/opt/cray/libfabric/2.3.1/lib64",site["cuda_root"]+"/lib64",os.environ.get("LD_LIBRARY_PATH","")]),
               AICOMM_SIZES=",".join(map(str,c["sizes"])), AICOMM_OPS=",".join(c["collectives"]),
               AICOMM_WARMUP=str(c["warmup"]), AICOMM_TRANSFER_BYTES=",".join(map(str,c["sizes"])),
               AICOMM_TRANSFER_ITERS=str(c["iterations"]), AICOMM_TRANSFER_WARMUP=str(c["warmup"]))
    if site["nccl_algo"] != "default": env["NCCL_ALGO"]=site["nccl_algo"]
    else: env.pop("NCCL_ALGO",None)
    if case and case["layer"] == "osu" and case["memory"] == "device": env["MPICH_GPU_SUPPORT_ENABLED"]="1"
    if case:
        if case["nodes"] == 1 and case["layer"] in ("native_nccl", "torch_dist", "torchcomms"):
            env["NCCL_NET"] = "Socket"  # CXI cannot construct local-only access domains
            env.pop("NCCL_NET_PLUGIN", None)
        else: env.pop("NCCL_NET", None)
        env["MASTER_ADDR"] = case["command"][6].split(",")[0]
        env["MASTER_PORT"] = str(29550 + (case["layer"] == "torchcomms"))
        env["NCCL_DEBUG_FILE"] = str(Path(case["directory"])/"nccl.%h.%p.log")
    return env

def build(c, out):
    site=c["site"]; directory=Path(out)/"build"; directory.mkdir(parents=True,exist_ok=True)
    commands = {
        "native_nccl": [site["cxx"],"-std=c++17","-O2","-DAICOMM_NCCL",str(ROOT/"native/ccl_bench.cpp"),"-I"+site["cuda_root"]+"/include","-I"+site["nccl_root"]+"/include","-L"+site["cuda_root"]+"/lib64","-L"+site["nccl_root"]+"/lib","-lcudart","-lnccl","-o",str(directory/"ccl_bench")],
        "cuda": [site["cxx"],"-x","c++","-std=c++17","-O2",str(ROOT/"native/pci_fixed_cuda.cu"),"-I"+site["cuda_root"]+"/include","-L"+site["cuda_root"]+"/lib64","-lcudart","-o",str(directory/"pci_fixed_cuda")]
    }
    results={}
    for layer, command in commands.items():
        if not c["layers"][layer]: continue
        r=execute(command,directory/(layer+"_compile"),c["timeout"],environment(c))
        if r["status"] == "EXECUTED": r["status"] = "BUILT" if r["exit_code"] == 0 else "BUILD_FAILED"
        results[layer]=r
    (directory/"build.json").write_text(json.dumps(results,indent=2))
    return results

def write_tables(records, out):
    """Keep actual measurement rows separate from launch/capability statuses."""
    import csv
    out = Path(out)
    metrics = []
    statuses = []
    for record in records:
        context = {key: record.get(key, "") for key in
                   ("layer", "cell", "nodes", "ranks", "memory", "placement", "status", "reason")}
        statuses.append({**context, "exit_code": record.get("exit_code"),
                         "measurement_count": record.get("measurement_count", 0)})
        for measurement in record.get("measurements", []):
            metrics.append({**context, **measurement})
    for filename, rows in (("results_summary.csv", metrics), ("launch_status.csv", statuses)):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        if not fields:
            fields = ["layer", "cell", "status"]
        target = out / filename
        temporary = target.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(target)


def probe_fi_device(c, out):
    """Probe once outside PALS, in the same isolated FI environment as workers."""
    command = ["bash", str(ROOT / "nixl_env.sh"),
               c["site"]["fi_bin"] + "/fi_pingpong", "-h"]
    status = execute(command, Path(out) / "fi_device_probe", min(c["timeout"], 15), environment(c))
    text = Path(status["log"]).read_text(errors="replace")
    valid = (status["status"] == "EXECUTED" and status["exit_code"] in (0, 1)
             and "Usage:" in text and re.search(r"^\s+-[ch]\s", text, re.M)
             and not re.search(r"invalid option|error while loading|Traceback", text, re.I))
    if not valid:
        return dict(status="FAIL", reason="fi_device_capability_probe_failed",
                    exit_code=status["exit_code"], log=status["log"], measurements=[], measurement_count=0)
    if not re.search(r"^\s+-D(?:\s|[=,])", text, re.M):
        return dict(status="UNSUPPORTED", reason="installed_fi_pingpong_has_no_device_memory_option; FI_HMEM capability is not a transfer",
                    exit_code=None, log=status["log"], measurements=[], measurement_count=0)
    return None  # An advertised device CLI is attempted; runtime failures remain failures.


def run(c, cases, out):
    builds=build(c,out); results=[]
    device_probe = None
    if any(case["layer"] == "fi" and case["cell"].startswith("device_")
           and not case["unsupported"] for case in cases):
        device_probe = probe_fi_device(c, out)
    for case in cases:
        directory=Path(case["directory"]); directory.mkdir(parents=True,exist_ok=True)
        if case["unsupported"]:
            result=dict(status="UNSUPPORTED",reason=case["unsupported"],measurements=[],measurement_count=0,exit_code=None)
        elif case["layer"] == "fi" and case["cell"].startswith("device_") and device_probe is not None:
            result = dict(device_probe)
        elif case["layer"] in builds and builds[case["layer"]]["status"] != "BUILT":
            result=dict(status=builds[case["layer"]]["status"],reason="native_compile_did_not_succeed",measurements=[],measurement_count=0,exit_code=builds[case["layer"]]["exit_code"])
        else:
            status=execute(case["command"],directory,c["timeout"],environment(c,case))
            text=Path(status["log"]).read_text(errors="replace")
            data=None
            if (directory/"measurements.json").exists():
                try: data=json.loads((directory/"measurements.json").read_text())
                except (ValueError,OSError): pass
            if status["status"] != "EXECUTED":
                result=dict(**status,reason=status["status"].lower(),measurements=[],measurement_count=0)
            elif re.search(r"ModuleNotFoundError|cannot open shared object|No such file or directory|command not found",text):
                result=dict(status="UNAVAILABLE",reason="missing_runtime_dependency",measurements=[],measurement_count=0,exit_code=status["exit_code"])
            elif case["layer"] == "fi" and "UNSUPPORTED raw_FI_device" in text and status["exit_code"] == 77:
                result=dict(status="UNSUPPORTED",reason="installed_fi_pingpong_has_no_device_memory_option; FI_HMEM capability is not a transfer",measurements=[],measurement_count=0,exit_code=77)
            else:
                result=score(case["layer"],text,status["exit_code"],case["expected"],data,case["cell"])
                result["exit_code"]=status["exit_code"]
            # Preserve transport strings, never infer NIC use from a correct answer.
            debug="\n".join(p.read_text(errors="replace") for p in directory.glob("nccl.*.log"))
            result["transport_evidence"]=list(dict.fromkeys(re.findall(r"[^\n]*(?:Selected Provider|Selected provider|NET/OFI|NET/Socket|Using network|LIBFABRIC|FI_HMEM)[^\n]*",text+"\n"+debug)))[:40]
        record={**case,**result}; results.append(record)
        write_tables(results, out)
        (directory/"status.json").write_text(json.dumps(record,indent=2))
        (Path(out)/"summary.json").write_text(json.dumps(dict(expected_cases=len(cases),completed_cases=len(results),cases=results),indent=2))
        print(f'{case["nodes"]}node {case["layer"]}/{case["cell"]}: {result["status"]} rows={result["measurement_count"]} {result["reason"]}',flush=True)
    complete=len(results)==len(cases)
    failures=[r for r in results if r["status"] not in ("PASS", "CAPABILITY", "UNSUPPORTED", "UNAVAILABLE")]
    unavailable=[r for r in results if r["status"]=="UNAVAILABLE"]
    # Unsupported is explicit scope, unavailable never counts as all-layer success.
    verdict="PASS_SUPPORTED" if complete and not failures and not unavailable else "INCOMPLETE_OR_FAILED"
    summary=dict(verdict=verdict,expected_cases=len(cases),completed_cases=len(results),cases=results,
                 status_counts={s:sum(r["status"]==s for r in results) for s in sorted({r["status"] for r in results})})
    (Path(out)/"summary.json").write_text(json.dumps(summary,indent=2))
    return 0 if verdict=="PASS_SUPPORTED" else 1

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",default=str(ROOT/"config.yaml"))
    ap.add_argument("--out",default=str(ROOT/"results"))
    ap.add_argument("--hosts",default="")
    ap.add_argument("--dry-run",action="store_true")
    a=ap.parse_args(); c=validate(load_config(a.config)); out=Path(a.out).resolve()
    if a.hosts: hosts=list(dict.fromkeys(a.hosts.split(",")))
    elif os.environ.get("PBS_NODEFILE"):
        hosts=list(dict.fromkeys(Path(os.environ["PBS_NODEFILE"]).read_text().split()))
    else: ap.error("--hosts or PBS_NODEFILE required (no guessed placement)")
    if len(hosts)<max(c["scales"]): ap.error("not enough distinct allocated hosts")
    # A prior run's measurements must never be reused as current evidence.
    allowed_launcher_files = {"modules.txt", "console.log"}
    if out.exists() and any(p.name not in allowed_launcher_files for p in out.iterdir()):
        ap.error("output directory already contains artifacts; use a fresh empty output directory")
    out.mkdir(parents=True,exist_ok=True); cases=plan(c,hosts,out)
    (out/"effective_config.json").write_text(json.dumps(c,indent=2))
    (out/"cases.json").write_text(json.dumps(cases,indent=2))
    if a.dry_run:
        print(f"PLANNED {len(cases)} cases; no measurements executed; {out}/cases.json")
        return 0
    import hashlib
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in str(p) and out not in p.parents}
    (out/"source_hashes.json").write_text(json.dumps(hashes,indent=2))
    return run(c,cases,out)
if __name__=="__main__": raise SystemExit(main())
