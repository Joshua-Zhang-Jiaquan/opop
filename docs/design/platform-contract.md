# Platform Support Contract

Status: authoritative for the `opop-integrated-research-completion` plan.

## Official execution platforms

- **Linux** and **WSL2** are the official platforms for solver campaigns, GPU
  kernel execution, and any result that feeds a thesis verdict or a public
  claim.
- The authoritative dependency resolution is the committed `uv.lock`. CPU/BO
  environments install from it (`uv sync --locked --extra <name>`); GPU
  execution additionally requires the reviewed WSL2 toolchain lock
  (`gpu-env/lock.json`).

## Windows host: diagnostic only

- A native Windows checkout is supported for **diagnostics and graceful
  degradation**, not as a solver or GPU guarantee.
- Windows-only failures must surface as typed outcomes (for example
  `NATIVE_CRASH`, `DEPENDENCY_UNAVAILABLE`, `LOCAL_EXECUTION_UNAVAILABLE`),
  never as silent passes, silent skips, or native process aborts.
- Generated GPU code must not execute unsandboxed on a native Windows host.

## Line-ending and byte-stability policy

- Content-hashed data (benchmark fixtures and sealed registry/lock data) is
  declared `-text` in `.gitattributes` so checkouts are byte-identical to the
  SHA-256 catalogs on every platform.
- A checksum-catalog mismatch is an integrity failure. It is fixed by restoring
  the canonical bytes, never by re-stamping the catalog to match drifted bytes.

## Known platform degradations to keep typed

- Native MIQP solving can abort the interpreter on some Windows wheels; such
  paths must be isolated so a crash is a typed failure, not a suite-wide abort.
- Optional solver backends (HiGHS, CBC, GCG, SMAC, BoTorch) that are absent
  must skip with a reason, and their absence must never be reported as a pass.
