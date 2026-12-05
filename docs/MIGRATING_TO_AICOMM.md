# Migrating DLcomm to AIComm

AIComm 0.5.0 renames the distribution to `aicomm-benchmark`, Python namespace to `aicomm`, CLI to `aicomm`, and repository to `argonne-lcf/aicomm`. Benchmark algorithms and dependency constraints are unchanged.

```bash
python -m pip uninstall dlcomm
python -m pip install aicomm-benchmark
# Before PyPI publication, install the release wheel instead.
aicomm --help
python -m aicomm_benchmark --help
```

Do not keep the old `dlcomm` distribution installed alongside AIComm: both may own legacy command/module files. Uninstall the old distribution first. AIComm supplies a deprecated `dlcomm` command and `dl_comm` import bridge during the 0.5 series. New scripts must use canonical names. Removal is planned for 0.6. Old DLCOMM_* and DL_COMM_* Python-runtime environment settings map to AICOMM_*; explicit AICOMM_* values win. External native executables and shell-only settings require updated scripts rather than relying on Python aliases.

Historical logs, old releases and findings are not rewritten. Generated assets have AIComm filenames but legacy artwork may remain until redesigned. Existing clones should update their origin URL to https://github.com/argonne-lcf/aicomm-benchmark.git; GitHub redirects are not a substitute for updating scripts. Existing published dlcomm versions remain separate and unchanged.

The renamed OSU comparison fields/keywords use `aicomm_bps` and `aicomm_buffer`; update consumers that used their old `dlcomm_*` spellings. Legacy import compatibility does not preserve every output schema or keyword spelling. No separate dlcomm PyPI bridge is published by this change.

PyPI availability must be confirmed separately from a GitHub push. A successful source build does not imply publication.

## Consistent identity (0.5.1)

Repository: `argonne-lcf/aicomm-benchmark`. Install: `pip install aicomm-benchmark`. Import: `import aicomm_benchmark`. Canonical command: `aicomm-benchmark`. `import aicomm`, `aicomm`, `dl_comm`, and `dlcomm` remain temporary compatibility aliases. Update the PyPI publisher repository field to `argonne-lcf/aicomm-benchmark`; workflow `publish.yml` and environment `pypi` are unchanged.
