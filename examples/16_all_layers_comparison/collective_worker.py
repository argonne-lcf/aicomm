#!/usr/bin/env python3
"""Verified CUDA collectives through actual torch.distributed/torchcomms NCCL.

Every warmup/timed iteration resets rank/index/iteration-distinct inputs,
waits asynchronous completion then synchronizes CUDA. Whole-output checks
and MPI control/check aggregation are outside timing. MPI never carries the
benchmark tensor. Both sync/async API modes are explicit measured cases.
"""
import argparse
import json
import os
import statistics
import time
from datetime import timedelta

def pattern(rank, index, iteration):
    return 128 * (iteration) + 32 * rank + index % 17

def expected(op, rank, world, index, iteration, count):
    if op in ("allreduce", "reduce"):
        return sum(pattern(r,index,iteration) for r in range(world))
    if op == "allgather": return pattern(index // count, index % count, iteration)
    if op == "broadcast": return pattern(0,index,iteration)
    if op == "sendrecv": return pattern(rank ^ 1,index,iteration)
    if op == "reduce_scatter":
        return sum(pattern(r,rank*count+index,iteration) for r in range(world))
    if op == "alltoall":
        per = count // world
        return pattern(index // per, rank*per + index%per, iteration)
    raise ValueError(op)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("torch_dist", "torchcomms"), required=True)
    ap.add_argument("--sizes", required=True); ap.add_argument("--ops", required=True)
    ap.add_argument("--warmup", type=int, required=True); ap.add_argument("--iters", type=int, required=True)
    a = ap.parse_args()
    from mpi4py import MPI
    import torch
    import torch.distributed as td
    control = MPI.COMM_WORLD; rank = control.rank; world = control.size
    local_comm = control.Split_type(MPI.COMM_TYPE_SHARED); local = local_comm.rank
    if world < 2 or world % 2: raise ValueError("even >=2 ranks required")
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    torch.cuda.set_device(local); device = torch.device("cuda",local)
    print(f"MAP backend={a.backend} rank={rank} local={local} host={os.uname().nodename} device={local}",flush=True)
    if a.backend == "torch_dist":
        td.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=device)
        comm = None
    else:
        import torchcomms as tc
        comm = tc.new_comm("nccl", device, "tara-standalone", timeout=timedelta(seconds=120))
    def operation(op, x, y, asynchronous):
        if comm is None:
            kwargs = dict(async_op=asynchronous)
            if op == "allreduce": w = td.all_reduce(x, **kwargs)
            elif op == "broadcast": w = td.broadcast(x,0,**kwargs)
            elif op == "reduce": w = td.reduce(x,0,**kwargs)
            elif op == "allgather": w = td.all_gather_into_tensor(y,x,**kwargs)
            elif op == "reduce_scatter": w = td.reduce_scatter_tensor(y,x,**kwargs)
            elif op == "alltoall": w = td.all_to_all_single(y,x,**kwargs)
            elif op == "sendrecv":
                peer = rank ^ 1
                if asynchronous:
                    works = td.batch_isend_irecv([td.P2POp(td.isend,x,peer), td.P2POp(td.irecv,y,peer)])
                    for work in works: work.wait()
                elif rank % 2 == 0: td.send(x,peer); td.recv(y,peer)
                else: td.recv(y,peer); td.send(x,peer)
                return
            if asynchronous: w.wait()
        else:
            if op == "allreduce": w = comm.all_reduce(x, tc.ReduceOp.SUM, asynchronous)
            elif op == "broadcast": w = comm.broadcast(x,0,asynchronous)
            elif op == "reduce": w = comm.reduce(x,0,tc.ReduceOp.SUM,asynchronous)
            elif op == "allgather": w = comm.all_gather(list(y.chunk(world)),x,asynchronous)
            elif op == "reduce_scatter": w = comm.reduce_scatter(y,list(x.chunk(world)),tc.ReduceOp.SUM,asynchronous)
            elif op == "alltoall": w = comm.all_to_all_single(y,x,asynchronous)
            elif op == "sendrecv":
                peer = rank ^ 1
                if asynchronous:
                    batch = comm.batch_op_create()
                    batch.send(x, peer); batch.recv(y, peer)
                    work = batch.issue(True); work.wait()
                elif rank % 2 == 0: comm.send(x,peer,False); comm.recv(y,peer,False)
                else: comm.recv(y,peer,False); comm.send(x,peer,False)
                return
            if asynchronous: w.wait()
    rows = []; total_failures = 0
    for size in map(int, a.sizes.split(",")):
        count = size // 4
        for op in a.ops.split(","):
            for asynchronous in (False, True):
                xcount = count
                ycount = count*world if op == "allgather" else (count//world if op == "reduce_scatter" else count)
                x = torch.empty(xcount, device=device, dtype=torch.float32)
                y = torch.empty(ycount, device=device, dtype=torch.float32)
                idx = torch.arange(xcount, device=device, dtype=torch.float32).remainder_(17)
                yi = torch.arange(ycount, device=device, dtype=torch.int64)
                times=[]; checks=0; failures=0
                for iteration in range(a.warmup+a.iters):
                    x.copy_(idx + float(128*(iteration)+32*rank)); y.fill_(float("nan"))
                    torch.cuda.synchronize(); control.Barrier()
                    t0=time.perf_counter(); operation(op,x,y,asynchronous); torch.cuda.synchronize()
                    elapsed=time.perf_counter()-t0
                    worst = control.allreduce(elapsed,op=MPI.MAX)
                    if iteration >= a.warmup: times.append(worst)
                    output = x if op in ("allreduce","broadcast","reduce") else y
                    valid = op != "reduce" or rank == 0
                    if valid:
                        if op in ("allreduce","reduce"):
                            want=world*(128*(iteration)+yi.remainder(17))+32*(world*(world-1)//2)
                        elif op == "broadcast": want=128*(iteration)+yi.remainder(17)
                        elif op == "allgather": want=128*(iteration)+32*(yi//count)+(yi%count).remainder(17)
                        elif op == "reduce_scatter": want=world*(128*(iteration)+(rank*ycount+yi).remainder(17))+32*(world*(world-1)//2)
                        elif op == "alltoall":
                            per=count//world
                            want=128*(iteration)+32*(yi//per)+(rank*per+yi%per).remainder(17)
                        elif op == "sendrecv": want=128*(iteration)+32*(rank^1)+yi.remainder(17)
                        if os.environ.get("TARA_INJECT_CORRUPTION") == "1" and iteration == 0 and rank == 0: output[-1]=float("nan")
                        bad=int((~torch.isfinite(output) | (output != want)).sum().item())
                        failures += control.allreduce(bad,op=MPI.SUM)
                        checks += control.allreduce(output.numel(),op=MPI.SUM)
                    else:
                        failures += control.allreduce(0,op=MPI.SUM); checks += control.allreduce(0,op=MPI.SUM)
                moved = size*world if op == "allgather" else size
                factor=2*(world-1)/world if op=="allreduce" else ((world-1)/world if op in ("allgather","reduce_scatter","alltoall") else 1)
                t=statistics.median(times); total_failures += failures
                row=dict(operation=op, bytes=size, input_bytes=xcount*4, output_bytes=ycount*4, participants=world, moved_bytes=moved, async_op=asynchronous,
                         time_ms=t*1000, algbw_GBps=moved/t/1e9, busbw_GBps=moved/t/1e9*factor,
                         checks=checks, failures=failures, verified_iters=a.warmup+a.iters)
                if rank == 0: print("MEASUREMENT "+json.dumps(row),flush=True)
                rows.append(row)
                del x,y,idx,yi
    if rank == 0:
        with open("measurements.json","w") as f: json.dump(dict(layer=a.backend, rows=rows, failures=total_failures),f,indent=2)
    if comm is None: td.destroy_process_group()
    else: comm.finalize()
    return int(total_failures != 0)
if __name__ == "__main__":
    try: raise SystemExit(main())
    except Exception:
        import traceback; traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
