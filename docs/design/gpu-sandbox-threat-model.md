# GPU Runtime Sandbox Threat Model

- **Status**: Implemented boundary; local execution capability unavailable
- **Runtime**: WSL2, Bubblewrap 0.11.2, non-setuid mode
- **Policy**: Fail closed to `emit_only`

## Security objective

The GPU runtime may execute only an audited worker selected through a closed,
typed request protocol. Untrusted callers cannot provide source code, shell
commands, host paths, environment variables, executable names, or arbitrary
collections. The boundary protects host files, repository state, credentials,
network access, and unrelated processes from worker behavior.

The sandbox does not make arbitrary native GPU code safe. It limits the host
resources visible to a reviewed worker and refuses execution unless the entire
reviewed capability is present.

## Protected assets

- Repository source, version-control metadata, home directories, and host
  secrets.
- Host network access and network-reachable services.
- Host process namespace and processes outside the sandbox.
- Integrity of the audited worker, read-only inputs, and GPU toolchain.
- Availability of the host through bounded CPU, memory, file size, process,
  descriptor, output, and wall-clock use.
- Accuracy of capability reports. An unavailable boundary must never be
  represented as successful execution.

## Trust assumptions

Execution requires all of the following:

1. The host is WSL2 with unprivileged user namespaces enabled.
2. `/usr/bin/bwrap` is Bubblewrap 0.11.2, root-owned, a regular file, not
   group/world writable, and has no setuid, setgid, or file capabilities.
3. Bubblewrap and the worker match reviewed SHA-256 identities supplied by the
   trusted application configuration. Environment variables and request data
   cannot provide these identities.
4. The audited worker and toolchain are root-owned and not group/world
   writable. Inputs are supplied through the designated read-only tree.
5. `/dev/dxg` and the WSL GPU libraries are the intended host GPU interface.
6. The WSL kernel, host Windows kernel, Bubblewrap, and reviewed worker are not
   already compromised.

Any failed or indeterminate assumption denies execution.

## Boundary controls

### Request boundary

`SandboxRequest` accepts only an audited `TemplateId` and its typed scalar
parameters. JSON parsing requires exact field sets and rejects unknown fields,
type coercion, arbitrary paths, commands, source text, and nested collections.

### Namespace and privilege boundary

Bubblewrap receives both `--unshare-all` and explicit `--unshare-user`.
The explicit user namespace makes inability to create the namespace fatal
rather than silently continuing. The process also uses a new session,
dies with its parent, drops all capabilities, and never uses `--share-net`.

### Filesystem and environment boundary

The sandbox receives read-only binds for `/usr`, the audited worker, inputs,
toolchain, and WSL GPU libraries. `/dev/dxg` is the only explicit GPU device
bind. `/tmp` and `/output` are tmpfs mounts. The repository, host home,
credentials, and `/etc` are not bound.

The environment is cleared and replaced with fixed `PATH`, `HOME`, `TMPDIR`,
and CUDA cache values. Standard input is closed, inherited descriptors are
closed, and no shell parses the argv.

### Resource boundary

`prlimit` bounds CPU time, address space, output-file size, process count, open
descriptors, and core dumps. A host watchdog independently enforces wall-clock
time and a shared stdout/stderr byte budget. Timeout or output overflow kills
the whole sandbox process group and returns `emit_only`.

## Attack analysis

| Attack | Expected result |
|---|---|
| Submit source, a command, path, unknown field, or wrong scalar type | Rejected by the request parser before capability assessment |
| Write repository or host files | No writable host bind; output is tmpfs |
| Read `/etc/shadow`, home, credentials, or repository data | Paths are absent from the mount namespace |
| Reach the network | Network namespace is unshared and no network is shared |
| Signal or inspect unrelated processes | PID namespace and new process session isolate the worker |
| Recover host secrets from environment or inherited descriptors | Environment is cleared; stdin and inherited descriptors are closed |
| Fork, allocate, write, or run indefinitely | `prlimit`, output budget, and host timeout terminate or bound the run |
| Replace Bubblewrap or the worker | Ownership, mode, capability, version, and reviewed digest checks deny execution |
| Rely on setuid Bubblewrap behavior | Setuid, setgid, and file-capability binaries are rejected before execution |

## Fail-closed behavior

Missing WSL2, Bubblewrap, reviewed digests, user namespaces, `prlimit`, worker,
inputs, toolchain, GPU device, or GPU libraries produces a machine-readable
`CapabilityMode.EMIT_ONLY` result. Bubblewrap is not launched when capability
assessment fails. Worker errors, output overflow, and timeout also return
`emit_only`; there is no ordinary subprocess fallback.

Run the honest local probe with:

```bash
python scripts/gpu/sandbox_probe.py --all --json sandbox-probe.json
```

The probe does not accept approval digests. Until reviewed identities are
provisioned by trusted application configuration, it reports `unavailable`,
`emit_only`, and `execution_attempted: false`.

## Out of scope and residual risk

- GPU firmware, Windows GPU stack, WSL kernel, Linux kernel, or GPU driver
  compromise is out of scope. `/dev/dxg` necessarily exposes a complex kernel
  and driver attack surface.
- A Bubblewrap or kernel namespace escape is not mitigated by this layer.
- A malicious host administrator can replace the runtime and its trust data.
- Microarchitectural and GPU side channels are not addressed.
- GPU memory exhaustion and device-wide denial of service are not fully
  controlled by process address-space limits.
- The worker remains trusted code. The sandbox limits accidental or bounded
  adversarial behavior; it is not an authorization mechanism for arbitrary
  native programs.

These residual risks are why execution capability is explicit, reviewed, and
absent by default.

## Verification

- `tests/gpu/runtime/test_sandbox_protocol.py` covers closed request parsing.
- `tests/gpu/runtime/test_sandbox_boundary.py` covers binary classification,
  namespace flags, mounts, environment, descriptors, resource limits, output
  overflow, timeout, and fail-closed results.
- `tests/gpu/runtime/test_sandbox_probe.py` drives the real CLI and verifies
  that the local unavailable state is reported without an execution attempt.
