"""Root-suite helpers; hardware doubles execute the shipped worker main loop."""
import importlib.util
import math
import sys
import types
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/16_all_layers_comparison"


def load_module(name="standalone"):
    spec = importlib.util.spec_from_file_location("example16_" + name, EXAMPLE / (name + ".py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tensor:
    """Small CPU tensor implementing only operations used by collective_worker."""
    def __init__(self, values):
        self.values = list(values)

    def _binary(self, other, operation):
        rhs = other.values if isinstance(other, Tensor) else [other] * len(self.values)
        assert len(rhs) == len(self.values)
        return Tensor(operation(a, b) for a, b in zip(self.values, rhs))

    def __add__(self, other): return self._binary(other, lambda a, b: a + b)
    __radd__ = __add__
    def __mul__(self, other): return self._binary(other, lambda a, b: a * b)
    __rmul__ = __mul__
    def __floordiv__(self, other): return self._binary(other, lambda a, b: a // b)
    def __mod__(self, other): return self._binary(other, lambda a, b: a % b)
    def __ne__(self, other): return self._binary(other, lambda a, b: a != b)
    def __or__(self, other): return self._binary(other, lambda a, b: a or b)
    def __invert__(self): return Tensor(not a for a in self.values)
    def __setitem__(self, key, value): self.values[key] = value
    def remainder(self, divisor): return self % divisor
    def remainder_(self, divisor): self.values = (self % divisor).values; return self
    def copy_(self, other): self.values = list(other.values); return self
    def fill_(self, value): self.values = [value] * len(self.values); return self
    def sum(self): return Tensor([sum(self.values)])
    def item(self): return self.values[0]
    def numel(self): return len(self.values)


def run_collective_worker(monkeypatch, tmp_path, op, corruption=None, corrupt_iteration=0):
    """Run real reset/collective/check/aggregation/report paths without GPUs.

    Only the external CUDA/NCCL/MPI interfaces are doubled. Each operation
    supplies a whole-output oracle from the worker's independent scalar model.
    """
    worker = load_module("collective_worker")
    calls = []
    waits = []
    control = types.SimpleNamespace(rank=0, size=2, Barrier=lambda: None,
                                   allreduce=lambda value, op: value,
                                   Split_type=lambda kind: types.SimpleNamespace(rank=0))
    mpi = types.SimpleNamespace(COMM_WORLD=control, COMM_TYPE_SHARED=0, MAX=1, SUM=2)
    monkeypatch.setitem(sys.modules, "mpi4py", types.SimpleNamespace(MPI=mpi))
    torch = types.ModuleType("torch")
    torch.float32 = "float32"; torch.int64 = "int64"
    torch.device = lambda *args: args
    torch.cuda = types.SimpleNamespace(set_device=lambda local: None, synchronize=lambda: None)
    torch.empty = lambda count, **kwargs: Tensor([float("nan")] * count)
    torch.arange = lambda count, **kwargs: Tensor(range(count))
    torch.isfinite = lambda tensor: Tensor(math.isfinite(x) for x in tensor.values)
    td = types.ModuleType("torch.distributed")
    td.init_process_group = lambda *args, **kwargs: None
    td.destroy_process_group = lambda: None

    def collective(name, x, y=None, **kwargs):
        iteration = int(x.values[0] // 128)
        asynchronous = kwargs.get("async_op", False)
        calls.append((name, iteration, asynchronous))
        output = x if y is None else y
        count = len(x.values)
        # reduce_scatter's scalar helper takes the output chunk count.
        model_count = len(output.values) if name == "reduce_scatter" else count
        output.values = [worker.expected(name, 0, 2, i, iteration, model_count)
                         for i in range(len(output.values))]
        if corruption is not None and iteration == corrupt_iteration:
            output.values[-1] = corruption
        return types.SimpleNamespace(wait=lambda: waits.append((name, iteration)))

    td.all_reduce = lambda x, **kw: collective("allreduce", x, **kw)
    td.broadcast = lambda x, root, **kw: collective("broadcast", x, **kw)
    td.reduce = lambda x, root, **kw: collective("reduce", x, **kw)
    td.all_gather_into_tensor = lambda y, x, **kw: collective("allgather", x, y, **kw)
    td.reduce_scatter_tensor = lambda y, x, **kw: collective("reduce_scatter", x, y, **kw)
    td.all_to_all_single = lambda y, x, **kw: collective("alltoall", x, y, **kw)
    # sendrecv's input is otherwise unavailable to recv; retain it via send.
    sent = []
    td.send = lambda x, peer: sent.append(x)
    td.recv = lambda y, peer: collective("sendrecv", sent[-1], y)
    td.isend = lambda *args: None; td.irecv = lambda *args: None
    td.P2POp = lambda fn, tensor, peer: (fn, tensor)
    td.batch_isend_irecv = lambda pairs: [collective("sendrecv", pairs[0][1], pairs[1][1], async_op=True)]
    torch.distributed = td
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", td)
    monkeypatch.setattr(sys, "argv", ["collective_worker.py", "--backend", "torch_dist",
                                      "--sizes", "32", "--ops", op, "--warmup", "1", "--iters", "2"])
    monkeypatch.delenv("TARA_INJECT_CORRUPTION", raising=False)
    monkeypatch.chdir(tmp_path)
    return worker.main(), calls, waits
