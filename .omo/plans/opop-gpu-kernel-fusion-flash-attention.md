# OPOP GPU: Kernel Fusion + Flash-Attention Generation — Research Plan

Status: DRAFT (pending user approval). Supersedes/absorbs the GPU-execution tasks
(28-33, 36) of `opop-integrated-research-completion`, which were recorded
terminal-blocked on the WSL2 GPU environment. This plan executes task 28 (the
SM89 vertical slice) as its environment gate.

## TL;DR

Two research directions on the isolated `opop.gpu` domain, built on the large
amount of infrastructure that already exists (SDPA frontend, Triton tiled-schedule
generation, budgeted search loop, paired A/B measurement, differential verification,
flash_attn baseline vault):

- **Direction 1 — Kernel fusion + schedule optimization.** Can OPOP fuse multiple
  GPU ops into fewer kernels and optimize kernel schedules, beating unfused/eager
  baselines under a fixed budget?
- **Direction 2 — Flash-attention generation.** Can OPOP generate a correct
  flash-attention-style kernel (verified against the torch-SDPA reference) and how
  does it perform vs the `flash_attn:2.8.3.post1` baseline on SM89?

The bulk of the machinery already exists. What is missing: (a) a fusion contract +
eager baseline runner + fusion suite; (b) wiring the search loop to the real
schedule/generation/verification/measurement stack (it currently runs on a synthetic
evaluator); (c) an analytical (roofline) cost model so search has a GPU-free signal;
(d) a GPU executor seam (Triton JIT compile + run) behind the sandbox; and (e) the
GPU execution environment itself (WSL2 + torch+CUDA), which is the critical blocker.

Everything that can run WITHOUT a GPU (contracts, emit-only generation, static
verification, analytical search, journal/replay/freeze mechanics, CPU numerics) is
scheduled to run NOW. Everything that requires a GPU (compilation, on-GPU
differential checks, all timing, flash_attn comparison) is gated behind environment
provisioning (Wave 4). Blocked science is recorded as blocked, never as pass.

## Scope

### Must have
- Fusion contract + eager baseline runner + fusion suite (Direction 1).
- Schedule-space bridge connecting the search loop to real `SdpaSchedule`/
  `Rwkv7Schedule` generation + static verification.
- Analytical roofline cost model (GPU-free search signal, clearly labeled analytical).
- Capability-aware evaluator seam (emit → static → [compile → differential → measure])
  with typed stage degradation when no GPU is present.
- Flash-attention generation campaign (emit + static census + analytical search now;
  differential + timing gated on GPU).
- Environment-provisioning gate (WSL2 network repair + pinned-stack install +
  reviewed sandbox identities + SM89 vertical slice).
- GPU final evaluations gated on provisioning: FA vs flash_attn one-shot vault,
  fusion A/B timing, schedule-optimization comparison.
- Pre-registered theses FT1-FT4 with thresholds frozen before any GPU campaign.
- Tier-aware evidence + fail-closed claims audit; blocked branches recorded as blocked.

### Must NOT have
- Presenting analytical/roofline/emit-only/static-only results as performance.
- Tuning on the held-out final 128 vault cases (one-shot only).
- Aggregating SM89 with any other architecture (SM89 only; H100/H200 Qz out of scope).
- Bypassing fail-closed admission (`admit_timing`/`admit_promotion`).
- New GPU modules importing CO/IP or breaking import-isolation tests.
- Auto-installing the GPU stack (`gpu-env/lock.json` has `automatic_install=false`).
- Re-running failed scientific outcomes to chase a preferred result.
- Marking blocked science as pass.
- Editing sealed Triton templates to chase performance after freeze.
- Weakening differential tolerances to force a pass.

## Research theses (pre-registered; thresholds frozen in todo 2 before any GPU campaign)

- **FT1 (fusion benefit).** On the held-out fusion suite, OPOP-best fused kernel
  beats the eager (unfused) baseline: geomean speedup LCB (index-499, 10k bootstrap)
  >= pre-registered threshold (proposed 1.20) AND strictly fewer kernel launches on
  >= 75% of cases. Falsified if LCB < threshold.
- **FT2 (search benefit).** OPOP-guided schedule search reaches an incumbent at least
  as good as random search at <= 70% of the budget (anytime efficiency) and a final
  incumbent >= a Triton-autotune-style baseline at matched budget, on >= 2 of 3 seeds.
- **FT3 (generation correctness).** 100% of timing-admitted FA candidates pass
  differential verification against the torch-SDPA reference (admission is
  structurally fail-closed); >= 90% of statically-passing emitted candidates compile
  on the provisioned stack; all failures recorded.
- **FT4 (flash-attn parity).** OPOP-best kernel geomean timing ratio vs
  `flash_attn:2.8.3.post1` on the 128 vault cases; PASS iff LCB >= 1.0. Expected
  honest outcome: likely < 1.0 (hand-tuned CUDA library beats templated Triton) — the
  ratio + per-axis breakdown (GQA/causal/head_dim/phase) IS the scientific result.

## GPU environment blocker — two tracks + a gate

| Work | Runs NOW (no GPU) | Gated on provisioning |
|---|---|---|
| Contracts / frontends / codecs | yes | — |
| Emit-only candidate generation | yes | — |
| Static verification (13 checks) | yes | — |
| Roofline / analytical cost model | yes | — |
| Search campaign (STATIC stage) | yes | — |
| Journal / replay / freeze mechanics | yes | — |
| Eager-runner numerics (CPU torch) | yes (fixture tier) | — |
| Triton compilation | — | yes |
| On-GPU differential verification | — | yes |
| All timing / A/B pairs | — | yes |
| flash_attn comparison | — | yes |

Track A (CPU-safe now): Waves 1-3. Track E (environment): Wave 4. Track B (GPU
campaigns): Wave 5, gated on Wave 4. If provisioning fails, Wave 5 becomes typed
blocker receipts and the plan still completes Track A honestly.

## Verification strategy

- TDD mandatory: RED failing test → GREEN implementation → surface evidence. One
  atomic conventional commit per todo (code+test together).
- CPU-safe gate for every code change: `pytest tests/gpu -q` + `ruff check` + `mypy`.
- GPU-requiring tests use `@pytest.mark.gpu` + internal `torch.cuda` skip.
- Evidence receipts: `.omo/evidence/opop-gpu-kernel-fusion-flash-attention/task-N-....json`
  (create-once). Campaign outputs under repo-local `runs/gpu-fa-fusion/` (resolve
  repo root via `Path(__file__).parents`, NOT the parent[4] AR-root hazard).
- Evidence tiers T0-T8: T0-T4 no performance claims; T5-T7 exploratory (real GPU
  timing); T8 production (sealed vault). Analytical/emit-only/static = T2/T3 only.

## Execution strategy — waves + dependencies

Waves: 0 authority/prereg/blocker-diagnosis (3) · 1 shared CPU-safe foundation (6) ·
2 Direction-2 FA generation (5) · 3 Direction-1 fusion+opt (5) · 4 environment
provisioning gate (4) · 5 GPU final evals (4) · 6 closure (2) · F1-F4 final audits.

Key parallelism: todo 3 (WSL2 network diagnosis) starts IMMEDIATELY in parallel with
all CPU-safe work (it is on the GPU critical path but independent). Waves 2 and 3 run
mostly in parallel (both consume Wave 1). Within Wave 1, todos 4/6/7 parallelize.

## Todos

### Wave 0 — Authority, preregistration, blocker diagnosis
- [x] 1. Plan authority; record absorb/supersede relationship to integration-plan
  tasks 28-33/36; refuse concurrent GPU campaign plans.
- [x] 2. Preregistration manifest (both directions): theses FT1-FT4, thresholds,
  budgets (ENTITLEMENTS 192/96/48/24/8/3600 gpu-s), seeds (17,29,43), splits
  (tuning vs held-out final=sdpa-final-v1 128 cases), claim-tier mapping; sealed
  hash + drift-rejection test. Blocks: all.
- [x] 3. WSL2 network diagnosis + bounded repair attempts (typed; user-intervention
  point). Deliverable: network-functional receipt OR typed EXTERNAL_BLOCKER receipt.
  Parallel with Waves 1-3. Blocks: 20-26.
  OUTCOME: EXTERNAL_BLOCKER (WSL2 outbound internet blocked; user intervention required).

### Wave 1 — Shared CPU-safe foundation
- [x] 4. Fusion contracts: `RegionKind.EPILOGUE_CHAIN` + `EagerPlanSpec` +
  `FusionMetrics` (kernel_count, estimated_bytes_moved) + codec union extension +
  decode-rejection + enum-exhaustiveness tests. (contracts/fusion.py)
- [x] 5. Epilogue frontend: `EpilogueProblem` + `lower_epilogue`/`parse_epilogue`
  (matmul→scale→softmax chain; canonical roundtrip) + extend verify `_semantics` for
  the new region kind (fail-closed). (frontends/epilogue.py)
  OUTCOME: frontend + FP32 reference oracle + exhaustive verify wiring (checks_static,
  checks_differential, corpus, executor, admission); 16 new tests; full GPU suite 808 green.
- [x] 6. Analytical roofline cost model: FLOPs/bytes/arithmetic-intensity/kernel-count/
  launch-overhead for SDPA, epilogue, RWKV7, eager plans; deterministic; hand-computed
  tests; labeled analytical-only. (search/roofline.py)
  OUTCOME: SM89-only fail-closed model; 20 hand-computed tests; search suite 194 green;
  full GPU suite 828 green; every cost record labeled evidence_label='analytical_only'.
- [x] 7. Schedule bridge: `CandidateParameters` ↔ `SdpaSchedule`/`Rwkv7Schedule`
  (backward-compatible; no regression in existing search tests); rewrite eligibility
  via `assess_*_schedule`. (search/schedule_bridge.py)
  OUTCOME: fail-closed exact mapping + typed ScheduleBridgeError; 16 new tests;
  search suite 210 green (no regression); full GPU suite 844 green.
- [x] 8. Capability-aware schedule evaluator: `SearchEvaluator` over
  emit→static→[compile→differential→measure] with typed stage degradation
  (UNAVAILABLE without GPU); CPU runs STATIC stage on real emitted candidates;
  isolation test. (evaluator/ subpackage)
  OUTCOME: src/opop/gpu/evaluator (capability matrix + ScheduleEvaluator); 23 tests;
  STATIC runs on CPU over real emitted Triton source; GPU stages fail-closed with
  typed StageUnavailableError; full GPU suite 867 green.
- [x] 9. Eager baseline runner: per-op torch execution with materialized intermediates
  + kernel-count accounting; CPU numerical-equivalence fixture tests vs
  `execute_sdpa`/`execute_rwkv7`; timing path GPU-gated. (bench/eager.py)
  OUTCOME: eager runners for epilogue/SDPA-forward/RWKV7 with kernel accounting
  matching the roofline model; 12 equivalence fixture tests; timing GPU-gated;
  bench/__init__ kept torch-free (direct-import module); full GPU suite 879 green.

### Wave 2 — Direction 2: flash-attention generation
- [x] 10. FA suite + split manifest: tuning suite (public axes subset) + held-out
  final = sdpa-final-v1 (128 cases, one-shot); seal + leakage audit between tuning
  and final axes.
  OUTCOME: fa_split.py — sealed SplitManifest binding the preregistration, 5-check
  fail-closed leakage audit, 128 tuning cases materialized protocol-order; 14 tests;
  full GPU suite 893 green.
- [x] 11. FA emit + static census on tuning suite (T2 evidence):
  `generate_sdpa_candidates` × `static_checks`; rejection taxonomy; census receipt.
  Runs now.
  OUTCOME: fa_census.py + resolve_corpus_id memoization seam (40x speedup, equivalence-
  tested); full census sealed: 128 cases, 4608/4608 static_pass, 0 fail, 0 denied;
  hash a6bad6ef... matches artifact on disk; GPU suite 903 green. T2 evidence only.
- [x] 12. FA analytical search campaign: `run_search` with schedule evaluator
  (STATIC mode) + roofline + acquisition ablations (EI/UCB/RANDOM/ANALYTICAL_ONLY)
  × seeds 17/29/43; journal/replay/freeze; T2/T3 protocol evidence. Runs now.
  OUTCOME: AnalyticalScheduleEvaluator (real STATIC + roofline/wave score) + fa_search
  runner; 12 campaigns x 192 proposals each, all replayed; summary sealed 5f5a950b...;
  honest finding: RANDOM outperformed EI/UCB on the ridge landscape; GPU suite 917 green.
- [ ] 13. (GPU-gated) FA differential verification + timing admission on SM89:
  compile top-k per case; `differential_checks` vs `execute_sdpa`; `admit_timing`;
  T4-T5 exploratory.
- [ ] 14. (Stretch, go/no-go) De-novo template synthesis behind the same gate
  (bounded mutations; static+differential fail-closed). Requires user approval +
  todos 11-13 green.

### Wave 3 — Direction 1: fusion + schedule optimization
- [x] 15. Fusion suite + eager plans: chains (SDPA flagship, matmul→scale→softmax
  epilogue, RWKV7 core vs host composition), case axes, splits, sealed manifest.
  OUTCOME: fusion_suite.py — 3 chains x 20 cases (10 tuning / 10 held-out, disjoint
  censuses), eager plans + byte models + FusionMetrics per case, sealed manifest +
  fail-closed 4-check split audit; 11 tests; GPU suite 928 green.
- [x] 16. Fusion analytical campaign: fuse-or-not + schedule decisions driven by
  roofline; journal/replay; T2. Runs now.
  OUTCOME: fusion_campaign.py — 10 tuning cases all decide FUSE analytically
  (speedups 3.5x-160x roofline; flagship block_m=32 wave-optimal); journal + strict
  replay + sealed summary b909e3d5...; 7 tests; GPU suite 935 green. T2 evidence only.
- [ ] 17. (GPU-gated) Fusion A/B timing vs eager: `measure_case` paired protocol
  (candidate=fused, baseline=eager); FT1 input; exploratory T5-T6.
- [ ] 18. (GPU-gated) Schedule-optimization matched-budget comparison: OPOP-guided
  vs RANDOM_SEARCH vs TRITON_AUTOTUNE; FT2 input.
- [ ] 19. Fusion/FA portfolio freeze + dispatch: `freeze_campaign`,
  `optimize_portfolio` over verified winners, `audit_freeze`; mechanics CPU-tested,
  GPU content gated.

### Wave 4 — Environment provisioning gate (Track E)
- [ ] 20. Provision pinned stack in WSL per `gpu-env/lock.json` (manual, SHA-256
  verified; `bootstrap_wsl.sh --verify-only` → artifact_provenance + runtime_smoke
  true). Depends: 3.
- [ ] 21. Reviewed sandbox identities: bwrap 0.11.2 + worker digests → committed
  `SandboxApproval`; `assess_capability` reaches EXECUTE in WSL. Depends: 20.
- [ ] 22. GPU executor integration on SM89: Triton JIT compiler adapter +
  `GpuCandidateExecutor` through the sandbox route; VERTICAL SLICE = compile + run +
  differentially verify + time ONE SDPA forward candidate (= integration task 28);
  T3-T5 artifacts. Depends: 8, 9, 21.
- [ ] 23. Capability re-attestation: environment_probe WSL2_WORKER receipt, RG-0 open
  fact, updated preflight capability report binding the new evidence. Depends: 22.

### Wave 5 — GPU final evaluations (all gated by 22/23)
- [ ] 24. (Gated) FA exploratory measurement on tuning axes (T5-T6) + selection of
  the confirmatory candidate set (frozen separation). Depends: 13, 23.
- [ ] 25. (Gated) One-shot vault evaluation vs flash_attn:2.8.3.post1 (128 cases;
  `FreezeProof`; `ExternalVault.consume`; `evaluate_final`) → FT4/T8. Consume once;
  never rerun. Depends: 19, 24.
- [ ] 26. (Gated) Fusion held-out final + leakage audit → FT1/FT2 verdicts.
  Depends: 17, 18, 23.
- [ ] 27. Thesis verdicts + tier-aware report + claims ledger (FT1-FT4; blocked →
  blocked; fail-closed audit). Depends: 24-26 or their blocker receipts.

### Wave 6 — Closure
- [ ] 28. Evidence ledger seal + strict replay of all campaign journals + completion
  report separating software completion / scientific verdicts / blockers. Depends: 27.
- [ ] 29. Documentation + public surface: docs/gpu/ tree (architecture-fusion,
  flash-attention-generation, evidence-tiers, provisioning-runbook), README status
  row, claims audit clean. Depends: 27, 28.

## Final verification wave
> Runs after ALL todos. ALL must APPROVE. Surface results and wait for the user's
> explicit okay before declaring complete.
- [ ] F1. Plan compliance audit — map every Must Have / Must NOT and todo to source,
  exact command output, and create-once evidence. Output `MustHave N/N | MustNot N/N
  | Todos 29/29-or-terminal | VERDICT`.
- [ ] F2. Code quality — locked Ruff, mypy, full CPU/protocol suites, capability-gated
  GPU suites, import-boundary/tamper tests, LOC/exhaustiveness audits.
- [ ] F3. Real manual QA — replay campaign journals, run the vertical slice or typed
  blocker, vault consumption, every failure-path scenario.
- [ ] F4. Scope fidelity — GPU/CO-IP isolation intact, sealed templates unchanged,
  tolerances unweakened, claims match evidence tiers, blocked science not marked pass.

## Commit strategy
One atomic conventional commit per todo (code+test together), scopes
`gpu-contracts`/`gpu-search`/`gpu-bench`/`gpu-runtime`/`exp(fa)`/`exp(fusion)`/
`docs`/`chore`. RED-first. Never split test from implementation across commits.
Experimental data commits carry compact manifests/reports, never raw blobs/secrets.

## Success criteria
- Track A (CPU-safe) completes fully regardless of GPU provisioning: contracts,
  emit-only generation, static census, analytical search campaigns, journal/replay/
  freeze mechanics, eager-runner CPU numerics — all with create-once evidence.
- Environment gate either provisions the SM89 stack (vertical slice green) or records
  a typed EXTERNAL_BLOCKER with exact root cause.
- If provisioned: FA differential + timing, fusion A/B timing, schedule-optimization
  comparison, and the one-shot flash_attn vault evaluation run with honest FT1-FT4
  verdicts (FT4 likely a negative/parity-below-1 result, reported as such).
- No analytical/emit-only/static result is presented as performance; no tuning on the
  final 128 cases; GPU domain stays import-isolated; blocked science recorded as
  blocked; F1-F4 all approve; user gives explicit final okay.
