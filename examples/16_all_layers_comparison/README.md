# Example 16: standalone Tara all-layer comparison

Everything needed at runtime is in this folder, apart from explicitly configured
site compilers, Python environments, libraries and OSU/fabtests binaries. No
sibling examples or tools harness is called. Based on upstream example16 at
`3dcc8bebe793f920860985e611f142d5615422d9` and its Tara validation profile.

This replaces the old example16 wrapper, shared `run_all_scales.sh` harness,
and `probe_tc03.py` dependency. Its default configuration targets Tara CUDA/NCCL;
it is not an Aurora/Sunspot XPU launcher. Other platform-specific examples and
shared library implementations remain unchanged.

```bash
python3 -m pytest . -q          # includes all 28 example tests; needs pytest + PyYAML
python3 standalone.py --dry-run --hosts node0,node1 --out /tmp/tara-plan
qsub run.pbs                   # submit from this folder
# Existing two-node PBS allocation:
python standalone.py --out results/manual
```

Driver needs PyYAML. The supplied PBS script loads the Tara GNU/MPI/CUDA13
modules; configure site paths via `config.yaml` or its documented `TARA_*`
environment overrides. Do not install/replace source packages to run it.
CUDA13 torch/NCCL and CUDA12 NIXL remain separate subprocess environments.
NIXL requires PBS `select=2:ngpus=4` for SLINGSHOT_VNIS. Natural nodefile order
is preserved. The allocation runs both one-node/four-GPU and two-node/eight-GPU
scales. GTL is enabled only for OSU device cases. NCCL Simple is explicit:
LL128 is known to corrupt on Tara; this restriction is not a vendor repair.

Default deterministic plan: 52 launch/capability/status cases, 26 at each
scale. Enabled categories: raw FI, host/device OSU/MPI, native C++ NCCL,
native CUDA copies, torch.distributed NCCL, torchcomms NCCL, NIXL DRAM/VRAM.
Seven collectives and both Python sync/async API modes use the same common
1/2/4 MiB sizes, five warmups and twenty timed iterations. Both Python
backends check every output after every iteration, outside timing, waiting
work handles and synchronizing CUDA. Native sources retain upstream whole-
output validation. Native ccl source only changes configurable warmup.

Outputs: `cases.json` (exact commands), `effective_config.json`, source hashes,
build logs, full per-case stdout and NCCL transport logs, `status.json`,
`summary.json`, `results_summary.csv` (actual metrics), and
`launch_status.csv` (separate capability/unsupported/launch ledger). Existing
output artifacts are rejected before execution; use a fresh output folder. Incremental summaries survive interruption. No-data exit 0,
nonfinite metrics, corruption and incorrect row counts fail. Timeout is a
separate status, not missing support. Missing dependencies are UNAVAILABLE.
Unsupported cases remain explicit: one-node CXI remote transfers and current
Tara LIBFABRIC WRITE; WRITE is never silently replaced by READ. FI inventory
is CAPABILITY, never a bandwidth result. FI device transfer must actually
execute with a CUDA-memory-capable executable; the installed pingpong lacks `-D` and is explicitly UNSUPPORTED, not silently host-staged. Advertising FI_HMEM alone is not a pass.

## Verified validation

Job `12006` finished `PASS_SUPPORTED`: 52/52 cases, 33 PASS, 15 explicitly
UNSUPPORTED, 4 CAPABILITY, no failures or timeouts. See `VALIDATION.md` and the
included `validation-results/job_12006/` small real evidence (330 metric rows).
Full raw evidence remains in the shared immutable v4-evidence directory.

Raw FI host throughput is approximately 0.70–0.72 GB/s **including `-c` integrity
fill/check work in the timed loop**, not wire-speed bandwidth. The actual CSV
labels these rows `fi_pingpong_-c_data_integrity`. It is not comparable to v1's
roughly20GB/s debug-only/no-`-c` workload. Dynamic distinct warm/timed control
ports are communicated via MPI metadata only; FI carries payload. Driver device
help probing occurs once outside mpiexec in the isolated FI environment;
failed probes remain failures, not unsupported verdicts.

## Scope and units

All times in normalized rows are ms; bandwidth is decimal GB/s, algorithm and
bus bandwidth are distinct. Installed fi_pingpong MB/sec is divided by 1000; seven-column Gb/s format is divided by eight; raw lines
are retained. OSU latency uses us internally and is converted to ms; validation
is requested with `-c`. CUDA reports aggregate and per-rank throughput,
pinned/pageable memory and four copy families (with pinned/pageable bidirectional variants); these are local GPU
copies, not NIC tests. NCCL transport logs are evidence, not inferred from
performance. No whole environment dump is collected.

`bytes` means per-rank float32 input bytes for collectives; allgather has
world-size output, reduce_scatter has input/world output. Python JSON also
records input/output/moved bytes. Native sendrecv uses only ranks 0 and 1;
Python sendrecv runs disjoint rank pairs. Do not compare those rows as equal
traffic. No ratio table across unlike host/device or algorithm contracts.

NIXL MPI rendezvous carries metadata/control only; LIBFABRIC READ carries
payload, with manual bounded progress and whole-buffer byte-exact verification
after each size's transfer loop. Constant-pattern checks are not permutation
certification or per-iteration certification. Registration/metadata time is
separate from transfer time. Unsupported/unavailable cases contain no synthetic
performance. `PASS_SUPPORTED` means every supported configured case completed;
raw results must still be read for precise platform/operation scope.
