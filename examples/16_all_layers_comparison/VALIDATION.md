# Validation record — verified finished Tara run

Source base: `3dcc8bebe793f920860985e611f142d5615422d9`.

## Final real execution

Job `12006.tara-north-pbs-01`, immutable implementation v4:
- PBS `job_state=F`, `Exit_status=0`, walltime `00:04:58`.
- Started 2026-12-05 07:28:39 UTC; finished 07:33:41 UTC.
- `workq`, `tara_deployment`, `select=2:ngpus=4`, requested one hour.
- Nodes `x4819c4s1b0n0` and `x4819c4s1b1n0`.
- Verdict **PASS_SUPPORTED**. Exactly **52/52 cases: 33 PASS, 15 UNSUPPORTED,
  4 CAPABILITY, 0 FAIL, 0 TIMEOUT, 0 UNAVAILABLE**.
- Both 1-node/4-GPU and 2-node/8-GPU scales, 1/2/4 MiB, five warmups,
  twenty timed iterations, all seven configured categories retained.
- Exactly **330 actual metric rows**: OSU 60, native NCCL 42, CUDA 48,
  torch.distributed 84, torchcomms 84, raw FI 6, NIXL 6.

All supported OSU host/device, native NCCL, CUDA copies, torch.distributed and
 torchcomms cases passed on both scales. Cross-node raw FI host and NIXL
DRAM/VRAM READ passed. Unsupported scope remains explicit: same-node CXI raw
FI and NIXL READ, installed raw FI device CLI, and NIXL WRITE on both scales.
Four FI inventory cases are capability evidence, never performance passes.

## Raw FI performance scope

The real cross-node host results include `-c` integrity fill/check work inside
the fabtests timed loop. They are **integrity-checked workload throughput, not
wire-speed link bandwidth**. The CSV retains
`verification=fi_pingpong_-c_data_integrity`; message sizes are in `cell`
(`host_<bytes>`) and raw lines, not the CSV's blank FI `bytes` field.

| Size | Server GB/s | Client GB/s | Warmup port | Timed port |
|---|---:|---:|---:|---:|
| 1 MiB | 0.72153 | 0.71293 | 37771 | 47131 |
| 2 MiB | 0.71894 | 0.71022 | 47769 | 40501 |
| 4 MiB | 0.71047 | 0.70187 | 40651 | 51845 |

Do not compare these numbers to job12003's roughly20GB/s debug-only/no-`-c`
results as equivalent workloads. No unvalidated wire-speed result was added.
NIXL verification remains whole-buffer constant-pattern checks after each
size's loop, not permutation or per-iteration certification.

## Fixes and regression history

Strict RED/GREEN reproduced and fixed:
1. `-c -v` caused per-byte debug floods (650–770 MB logs) and timed-run timeouts.
   Dropped only `-v`, retained `-c`; job12004 warmup actually succeeded.
2. Rank-local device unsupported rc77 became PALS rc143. Driver now probes
   help once before mpiexec, through the isolated compatible NIXL/FI wrapper.
   Valid help rc0/1 plus Usage/c/h with no uppercase `-D` means UNSUPPORTED;
   malformed/failed probes remain FAIL. FI_HMEM alone does not certify transfer.
3. Job12005 then exposed actual fixed warmup-port EADDRINUSE. V4 rank0 selects
   distinct free warm/timed ports and broadcasts MPI metadata only, with explicit
   server `-B` / client `-P`. Stage transitions synchronize and subprocesses
   return normally for MPI cleanup, not exec after MPI initialization. The small
   free-port race remains fail-closed; no other process was killed.

Historical completed runs, not final certificates:
- Job12003: 52 cases, 24 PASS / 16 FAIL / 12 UNSUPPORTED.
- Job12004: 52 cases, 30 PASS / 12 UNSUPPORTED / 4 CAPABILITY / 3 FAIL / 3 TIMEOUT.
- Job12005: 52 cases, 30 PASS / 15 UNSUPPORTED / 4 CAPABILITY / 3 FAIL.
  Three host FI warmup bind errors; port ownership was not established.

## Tests and provenance

Local established reference subset: **135 passed + 18 subtests**.
Example-only pytest: **28 passed**, independently rerun by Tara peer using
existing pytest; unittest collects only17 and is not the complete example suite.
Whole-repository collection in the PyYAML-only test environment is blocked by
unrelated absent torch/mpi4py/omegaconf; no whole-repo pass is claimed.

Execution bundle:
`/mnt/shared/executions/tara-all-layers-standalone-impl-v4/`
- MANIFEST SHA256 `de12b8e470db77208d6a7ca2505f5d4b04b709124a6a4630506149130a3dd99b`
- Source SHA256SUMS SHA256 `921c5063ded0854b30c1bfafc383d191a9239d9da86608a9dcbb0b35a51ebd51`

Full raw finished evidence:
`/mnt/shared/executions/tara-all-layers-standalone-impl-v4-evidence/`
- All212 relative SHA256SUMS entries verified locally.
- Evidence SHA256SUMS SHA256 `ef029ff7e93caf2b7fecb99ab65bd1b82e7f4d532f2791d580008ba7b897b9fd`
- All17 bundled sources match executed `source_hashes.json`. That file also
  contains one generated PBS output-file hash; it is not a source-bundle entry.
- Counts and metric CSV were recomputed from summary; all agree.

`validation-results/job_12006/` contains byte-for-byte small finished evidence:
summary, metric/status CSVs, effective config, executed source hashes, qstat,
probe and host FI logs, pytest result, READY/provenance manifests and caveat.
README/this record are post-run documentation updates; runtime code matches v4.
No build binaries, giant logs or caches are included in the deliverable zip.
No push, merge, independent review, package replacement or extra job was done.
