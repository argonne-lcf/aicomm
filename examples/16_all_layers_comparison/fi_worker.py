#!/usr/bin/env python3
"""fabtests raw FI pingpong: MPI provides rank identity only, not payload."""
import argparse
import os
import time

def control_ports(comm):
    """Rank zero chooses two free control ports; MPI exchanges metadata only."""
    import socket
    ports = None
    if comm.Get_rank() == 0:
        # Hold both sockets until both ports are selected, avoiding duplicate reuse.
        with socket.socket() as warm, socket.socket() as timed:
            warm.bind(("", 0)); timed.bind(("", 0))
            ports = (warm.getsockname()[1], timed.getsockname()[1])
    # Closing before fabtests binds leaves a small unavoidable race; bind errors
    # stay real failures. Never kill another process or reuse fixed shared ports.
    return comm.bcast(ports, root=0)


def command(binary, provider, server, size, iters, memory, rank, port=None):
    args = [binary, "-e", "rdm", "-p", provider, "-S", str(size), "-I", str(iters), "-c"]
    if port is not None: args += ["-B" if rank == 0 else "-P", str(port)]
    if memory == "device": args += ["-D", "cuda"]
    if rank == 1: args += [server]
    return args

def main():
    ap = argparse.ArgumentParser()
    for key in ("binary", "provider", "server", "memory"): ap.add_argument("--"+key, required=True)
    for key in ("size", "iters"): ap.add_argument("--"+key, required=True, type=int)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if comm.Get_size() != 2: raise ValueError("FI requires exactly two ranks")
    if rank not in (0,1): raise ValueError("FI requires exactly two ranks")
    import subprocess
    warm_port, timed_port = control_ports(comm)
    print(f"FI control warm_port={warm_port} timed_port={timed_port} rank={rank}", flush=True)
    if rank == 1: time.sleep(2)  # TCP control listen startup, external launcher timeout applies
    if a.warmup:
        warm = command(a.binary, a.provider, a.server, a.size, a.warmup, a.memory, rank, warm_port)
        try:
            probe = subprocess.run(warm, capture_output=True, text=True, timeout=120)
            rc = probe.returncode
            if rc: print(probe.stdout + probe.stderr, flush=True)
        except subprocess.TimeoutExpired:
            print("FI warmup subprocess timed out", flush=True); rc = 124
        codes = comm.allgather(rc)  # Synchronize stage transition, including failures.
        if any(codes): return next(code for code in codes if code)
        print(f"FI warmup={a.warmup} completed with data integrity requested", flush=True)
    args = command(a.binary, a.provider, a.server, a.size, a.iters, a.memory, rank, timed_port)
    print(f"FI memory={a.memory} rank={rank} host={os.uname().nodename} provider={a.provider} validation=requested", flush=True)
    if rank == 1: time.sleep(2)
    # Normal return lets mpi4py finalize; exec after MPI init loses cleanup.
    try: return subprocess.run(args, timeout=120).returncode
    except subprocess.TimeoutExpired:
        print("FI timed subprocess timed out", flush=True); return 124
if __name__ == "__main__": raise SystemExit(main())
