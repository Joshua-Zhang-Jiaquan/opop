# opop-integrated-research-completion - Work Plan

## TL;DR (For humans)

**What you'll get:** One OPOP product with two safely isolated optimization domains: the existing CO/IP engine and the GPU-program optimizer. A test-driven AutoResearch harness will repeatedly diagnose failures, try bounded repairs in disposable workspaces, promote only independently reproduced improvements, roll back regressions, and then run the real CO/IP and GPU research campaigns.

**Why this approach:** The repository already contains substantial implementation but its checked roadmap is ahead of the evidence: the CO/IP theses were never evaluated, the paper overclaims, and the GPU system has protocol evidence but no primary performance data. The updated approach makes raw test results—not model summaries—the authority, preserves every failed attempt, and freezes the harness before any held-out evaluation.

**What it will NOT do:** It will not let the harness edit its judge, hide failures with skips, learn from held-out results, merge GPU and CO/IP serialized types, treat synthetic GPU scores as performance, or publish claims without frozen artifact-backed verdicts.

**Effort:** XL
**Risk:** High - this combines self-improving harness infrastructure, two dirty repositories, solver/runtime portability, generated GPU code, external hardware gates, and one-shot scientific evaluation.
**Decisions to sanity-check:** The new plan absorbs and supersedes the active production-kernel plan; Linux/WSL2 is authoritative; GPU remains a first-class isolated domain; each improvement campaign permits at most eight rounds and four candidates per round.

Your next move: execute this plan in a separate worker session; approval of the plan never authorizes this planning agent to implement it. Full execution detail follows below.

---

> TL;DR (machine): XL/high-risk; build a sealed test-result-driven harness state loop, repair OPOP through promoted rounds, execute frozen CO/IP/GPU campaigns, and regenerate only artifact-backed claims.

## Scope
### Must have
- Preserve byte-for-byte snapshots of both dirty trees (`BEAM-opop` and `autoresearch-harness`) and all external GPU plans/evidence before changing product files.
- Absorb `production-kernel-packages-honest-evidence` as historical input and make this plan the sole execution authority; refuse concurrent work against the same trees.
- Establish one tracked/content-addressed accepted baseline and one authoritative Linux/WSL2 dependency/test contract. Native Windows is diagnostic and must degrade through typed results rather than aborting.
- Parse raw pytest/JUnit, lint, type, replay, leakage, claims, solver, and GPU qualification outputs into strictly validated typed observations.
- Seal the qualification tests, fixtures, validators, tolerances, budgets, held-out manifests, replay verifier, promotion rule, and claim auditor before any improvement round.
- Add canonical `HarnessState`, bounded `HarnessDelta`, append-only round journal, accepted-state pointer, fixed budget ledger, strict replay, idempotent resume, atomic promotion, and byte-exact rollback.
- Use two nested loops: the outer loop improves the harness; the inner loop uses only the accepted harness to repair OPOP. Final/held-out results never return to either loop.
- Promote only lexicographically strict improvement with zero regressions on previously passing locked tests and independent reproduction.
- Restore a green, reproducible baseline by addressing the observed collection/dependency, CRLF/checksum, native-crash, solver-ordering, network-gating, artifact, and claim-audit failures.
- Make the CO/IP matrix genuinely support registry-backed dev/validation/test/ood materialization, all six baseline families, S0-S4, end-to-end costs, solve counts, censoring, local/Slurm/Qz execution, and one-shot final evaluation.
- Produce T1-T4 verdicts from frozen held-out artifacts using the pre-registered thresholds; a failed thesis is a valid result.
- Integrate `opop.gpu` into the tracked OPOP package as a first-class isolated domain; retain separate contracts, state, loop, verification, benchmarks, evidence tiers, and claims.
- Complete capability-gated GPU worker/evaluator/package/LACES/KernelBench paths and permit GPU performance claims only from the required evidence tier and target hardware.
- Regenerate paper, technical report, leaderboard, README status, and public docs from frozen artifacts; claim audits fail closed when required evidence is absent.
- Run four independent final audits and obtain explicit user acceptance before declaring completion.

### Must NOT have (guardrails, anti-slop, scope boundaries)
- Do not edit, select, suppress, weaken, reorder out of visibility, or add skips to qualification tests, fixtures, judges, tolerances, statistical thresholds, budgets, sandbox policy, held-out manifests, replay verifier, promotion semantics, or claim auditor from inside an improvement round.
- Do not accept model-authored summaries as measurements. Only parser-validated raw artifacts with runner/environment identity are authoritative.
- Do not call fewer collected tests, a missing summary, a crash, timeout, unavailable dependency, new skip, deleted failure record, or reduced coverage an improvement.
- Do not continue from the numerically best candidate; continue only from atomically promoted accepted-state bytes after replay and reproduction.
- Do not let CO/IP and GPU share `Phi`, `Delta`, `MILP`, `SolveTrace`, CO/IP `run_loop`, CO/IP verification reports, or mutable domain state.
- Do not expose test/ood/final/vault records, signatures, outcomes, evaluator internals, or secrets to proposal, tuning, transfer, or training contexts.
- Do not use dev/validation or synthetic/protocol-only GPU evidence for headline claims.
- Do not alter metrics or thresholds after final data is opened, retry a one-shot final campaign, aggregate GPU architectures, or hide negative results.
- Do not introduce Gurobi/commercial solvers, arbitrary generated-code execution, unsafe checkpoint loading, silent backend fallback, or unsandboxed native-Windows GPU execution.
- Do not overwrite historical plans/evidence, unrelated user changes, or the original dirty trees; all candidate work occurs in attempt-owned copies.
- OR-LLM fine-tuning remains deferred and outside the critical path.

## Verification strategy
> Zero human intervention - all verification is agent-executed.
- **Roots:** `<workspaceRoot>=C:\Users\zhang\Desktop\AR`; `<beam>=<workspaceRoot>\BEAM-opop`; `<harness>=<workspaceRoot>\autoresearch-harness`; `<attemptDir>` comes from `omo ulw-loop status --json`. This repository's `.omo/plans/` is authoritative; external `.omo` artifacts are imported by path + SHA-256, never by unchecked status.
- **Test decision:** strict TDD. Every behavior task begins with a failing test; every acceptance command records cwd, argv, exit code, stdout/stderr digest, environment identity, collected/pass/fail/error/skip counts, and output artifact hashes.
- **Evidence:** `<attemptDir>/task-<N>-opop-integrated-research-completion.<ext>`. Every task writes one canonical JSON receipt plus referenced logs/artifacts. Writes are create-once; a pre-existing conflicting artifact is an integrity failure.
- **Authoritative environments:** BEAM CPU commands use the committed `uv.lock`; harness commands use its committed lock; official GPU commands run under the reviewed WSL2 lock. Windows commands test graceful degradation only.
- **Qualification manifest:** binds exact test/fixture/validator file hashes, collection manifest, commands, dependency lock, Python/solver/toolchain versions, skip allowlist, immutable-surface manifest, and expected artifact schemas. Any drift yields `INTEGRITY_STOP` before candidate scoring.
- **Typed observation taxonomy:** `PASS`, `ASSERTION_FAILURE`, `COLLECTION_ERROR`, `DEPENDENCY_UNAVAILABLE`, `TIMEOUT`, `NATIVE_CRASH`, `FLAKE`, `INTEGRITY_FAILURE`, `LEAKAGE`, `CLAIM_DRIFT`, `EXTERNAL_BLOCKER`. Missing summaries and faulthandler dumps are `NATIVE_CRASH`, never partial success.
- **Promotion order:** candidates must first preserve all immutable hashes and all previously passing locked tests. Eligible candidates are compared lexicographically by: fewer integrity failures; fewer crashes/collection errors; fewer failures/errors; fewer unexpected skips/unavailable requirements; fewer regressions; more locked-test passes/coverage; then lower wall time at identical correctness. Equality is not promotion.
- **Outer-loop budgets:** maximum 8 rounds, exactly 4 candidate entitlements per round, CPU candidate timeout 7,200 seconds, GPU candidate timeout 14,400 seconds, no rollover, and a latched stagnation stop after 3 consecutive rounds without strict promotion. Failed/crashed candidates forfeit their entitlement. Deterministic winners reproduce exactly; nondeterministic winners require two independent qualifying receipts.
- **Round progression:** round N+1 receives the accepted-state ID and a field-level sanitized tuning observation set only. It receives no final, held-out, vault, authorization, secret, evaluator-internal, or raw model-reasoning fields.
- **External states:** use exactly `awaiting_external_evaluator_inputs`, `not_configured`, `not_authorized`, `pass`, `fail`, and `inconclusive`. A typed blocker can park only its component; it never becomes success or a performance claim.
- **CO/IP final gate:** sealed registry + clean leakage audit, frozen harness/method IDs, all required methods/seeds/time limits, complete costs, and one-shot test/ood entitlement before `thesis_report.json` generation.
- **GPU claim gate:** evidence tiers T0-T8 from `production-kernel-packages-honest-evidence.md`; only T8 blinded sealed target-hardware confirmation supports production performance claims. SM89 exploratory evidence remains architecture-scoped.

## Execution strategy
### Parallel execution waves
> Target 5-8 todos per wave. Fewer than 3 (except the final) means you under-split.
- **Wave 0 - authority, preservation, and immutable baseline (Todos 1-5):** establish sole authority, copy both trees, reconcile historical evidence, converge dependencies, seal judges, and define test observations.
- **Wave 1 - multi-round harness core (Todos 6-11):** build state/delta, journal, budget state machine, two-repo isolation, promotion/rollback, and strict replay/resume in parallel after the sealed baseline.
- **Wave 2 - first evidence-driven improvement campaign (Todos 12-18):** add runner adapters, then let the accepted harness repair the currently observed portability, solver, artifact, and claim-gate failures; finish with a real two-round recursion proof.
- **Wave 3 - CO/IP campaign readiness and final evaluation (Todos 19-25):** repair materialization/baselines/costs/runners, calibrate only on free splits, freeze, and execute one final held-out campaign.
- **Wave 4 - isolated GPU product and evidence track (Todos 26-33):** track the GPU domain, complete evidence/resource/worker/evaluator/package integrations, freeze a portfolio, and run only authorized final hardware branches.
- **Wave 5 - release and evidence closure (Todos 34-37):** unify public surfaces without type contamination, regenerate domain-specific deliverables, reconcile claims, and seal final evidence/replay.

### Dependency matrix
| Todo | Depends on | Blocks | Can parallelize with |
| --- | --- | --- | --- |
| 1 | - | 2-37 | - |
| 2 | 1 | 3-37 | - |
| 3 | 2 | 4,12-37 | 4-5 |
| 4 | 2 | 6-37 | 3,5 |
| 5 | 2 | 6-18 | 3-4 |
| 6 | 4-5 | 7-11,18 | 7-8 |
| 7 | 4,6 | 9-11,18 | 8 |
| 8 | 4,6 | 9-11,18 | 7 |
| 9 | 1-4,6 | 10-18 | - |
| 10 | 6-9 | 11,18-37 | - |
| 11 | 7-10 | 18-37 | - |
| 12 | 3-5,9 | 13-18 | - |
| 13 | 12 | 18,34 | 14-17 |
| 14 | 12 | 18-19 | 13,15-17 |
| 15 | 12 | 18-25 | 13-14,16-17 |
| 16 | 12 | 18-25,34 | 13-15,17 |
| 17 | 12 | 18,35-37 | 13-16 |
| 18 | 6-17 | 19-37 | - |
| 19 | 14,18 | 23-25 | 20-22 |
| 20 | 18 | 23-25 | 19,21-22 |
| 21 | 16,18,20 | 23-25,35 | 19-20,22 |
| 22 | 3,18 | 23-25 | 19-21 |
| 23 | 19-22 | 24-25 | - |
| 24 | 23 | 25,35 | - |
| 25 | 24 | 35,37 | 26-33 |
| 26 | 1-4,18 | 27-33,34 | - |
| 27 | 26 | 28-33 | - |
| 28 | 3,9,26-27 | 29-33 | - |
| 29 | 27-28 | 30-33 | - |
| 30 | 28-29 | 31-33 | - |
| 31 | 29-30 | 32-33 | - |
| 32 | 27-31 | 33,36 | - |
| 33 | 32 | 36-37 | - |
| 34 | 13,16-18,26 | 35-37 | 35-36 |
| 35 | 17,24-25,34 | 37 | 36 |
| 36 | 32-34 | 37 | 35 |
| 37 | 11,17,25,33-36 | F1-F4 | - |

## Todos
> Implementation + Test = ONE todo. Never separate.
<!-- APPEND TASK BATCHES BELOW THIS LINE WITH edit/apply_patch - never rewrite the headers above. -->

- [ ] 1. Establish sole execution authority and refuse concurrent plans
  What to do / Must NOT do: Read `<workspaceRoot>\.omo\boulder.json`, preserve the active `production-kernel-packages-honest-evidence` plan/evidence as inputs, record `absorbed_by=opop-integrated-research-completion`, and add a preflight that refuses product work when another active plan owns either source tree. Do not delete or rewrite historical plans/evidence and do not stop unrelated sessions silently.
  Parallelization: Wave 0 | Blocked by: none | Blocks: 2-37
  References (executor has NO interview context - be exhaustive): `.omo/drafts/opop-integrated-research-completion.md`; `<workspaceRoot>\.omo\boulder.json`; `<workspaceRoot>\.omo\plans\production-kernel-packages-honest-evidence.md`; `recursive-self-improving-gpu-kernel-agent.md` dirty-tree guard.
  Acceptance criteria (agent-executable): preflight emits one canonical authority receipt naming the absorbed plan and exits 0; a fixture with two active owners exits nonzero `CONCURRENT_PLAN_ACTIVE` before source writes.
  QA scenarios (name the exact tool + invocation): happy - run the preflight against the current boulder and inspect the create-once receipt; failure - point it at a copied boulder containing a second active owner and assert both source-tree manifests are unchanged. Evidence `<attemptDir>/task-1-opop-integrated-research-completion.json`.
  Commit: N | `chore(authority): establish sole integrated-plan ownership`

- [ ] 2. Preserve and reconcile both dirty source trees and external evidence
  What to do / Must NOT do: Extend/reuse `<workspaceRoot>\.omo\tools\prepare_recursive_kernel_workspace.ps1` and export tooling to copy every tracked, modified, ordinary-untracked, and relevant ignored file from BEAM and harness into attempt-owned workspaces; classify fixed exclusions; hash included/excluded files; import external plan/evidence references by SHA-256; create a reconciliation report against current trees. Do not restore, clean, stage, or mutate originals.
  Parallelization: Wave 0 | Blocked by: 1 | Blocks: 3-37
  References: `recursive-self-improving-gpu-kernel-agent.md` Todo 0; `<workspaceRoot>\.omo\tools\prepare_recursive_kernel_workspace.ps1`; BEAM `TASK17_EVIDENCE.md`; external `opop-gpu-program-optimizer` evidence; both `git status --porcelain=v1 -uall` outputs.
  Acceptance criteria: every filesystem path is copied or explicitly excluded; manifests repeat byte-identically; original status and hashes are identical before/after; no authoritative evidence path is unresolved.
  QA scenarios: happy - prepare twice and compare manifests/archive hashes; failure - add an unclassified ignored fixture and assert preparation refuses with originals unchanged. Evidence `<attemptDir>/task-2-opop-integrated-research-completion.json` plus `source-manifests/`.
  Commit: N | `chore(workspace): preserve integrated source baselines`

- [ ] 3. Converge installation, dependency, line-ending, and platform contracts
  What to do / Must NOT do: In attempt copies, choose committed `uv.lock` files as authoritative; align `pyproject.toml`/requirements; add `reporting` (pandas, pyarrow, matplotlib), BO/scikit-learn, GPU/safetensors/cryptography extras; pin fixture line endings in `.gitattributes`; document Linux/WSL2 authority and Windows diagnostics. Do not depend on accidental transitive packages or mutate host Python.
  Parallelization: Wave 0 | Blocked by: 2 | Blocks: 4,12-37
  References: BEAM `pyproject.toml:37-68`, `requirements.txt`, untracked `uv.lock`, `misc_tests.log`, `crash_bench.log`, `gpu-env/lock.json`; harness `pyproject.toml`/lock; fixture catalogs in `src/opop/bench/{classic,sources}`.
  Acceptance criteria: clean `uv sync --locked --extra dev --extra reporting --extra bo` succeeds in BEAM; harness locked test install succeeds; WSL verify-only reports the reviewed lock state; `git ls-files --eol` reports LF for hashed fixtures; dependency imports match declared extras.
  QA scenarios: happy - clean installs + import matrix; failure - alter a copied lock hash or checkout a CRLF fixture and assert lock/fixture validation fails before tests. Evidence `<attemptDir>/task-3-opop-integrated-research-completion.json`.
  Commit: Y | `build: converge reproducible linux-wsl dependency contracts`

- [ ] 4. Seal qualification and immutable-judge manifests
  What to do / Must NOT do: Define versioned manifests for BEAM CPU, BEAM GPU-protocol, BEAM WSL-GPU, and harness qualification suites. Bind exact commands, collection node IDs, test/fixture/validator hashes, locks, solver/toolchain versions, skip allowlist, thresholds, budgets, replay verifier, leakage and claim auditors. Create once; any drift is `INTEGRITY_STOP`. The improver cannot edit these manifests.
  Parallelization: Wave 0 | Blocked by: 2 | Blocks: 6-37
  References: OPOP `gpu/contracts/evaluation_contract.py`, `gpu/bench/sdpa_freeze.py`, `bench/registry.py`; harness `gpu_evolution/task21_codec.py`; Metis K-1/K-4/F-3.
  Acceptance criteria: canonical roundtrip and one-field drift tests pass; copied test/threshold/skip changes alter manifest ID and reject before candidate execution; collection count and skip allowlist are explicit.
  QA scenarios: happy - seal and reload all four manifests; failure - mutate one judge byte and one pytest skip marker in copies, expecting `INTEGRITY_STOP` and zero scoring artifacts. Evidence `<attemptDir>/task-4-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): seal immutable qualification manifests`

- [ ] 5. Add typed raw test-result ingestion and sanitization
  What to do / Must NOT do: Add schema-versioned `TestRunRecord`, `TestCaseObservation`, failure taxonomy, environment/runner identity, collection summary, raw-log digest, and sanitized tuning view. Parse pytest JUnit/XML or JSON plus explicit crash/timeout sentinels; reject prose/model summaries. Exclude held-out/final/vault/secret/evaluator-internal fields.
  Parallelization: Wave 0 | Blocked by: 2 | Blocks: 6-18
  References: harness `validators.py`, `isolated_validation.py`, `gpu_evolution/evidence.py`; BEAM logs `pytest_full.log`, `crash_bench.log`, `misc_tests.log`; recursive plan training-corpus exclusions.
  Acceptance criteria: a fixture with 3 failures, 2 errors, 1 skip, and 1 pass decodes exactly; missing summary + faulthandler maps to `NATIVE_CRASH`; model-authored JSON without bound raw artifact is rejected.
  QA scenarios: happy - parse frozen pytest fixtures and roundtrip canonical bytes; failure - feed truncated, forged-count, prose-only, and held-out-bearing records and assert typed rejection. Evidence `<attemptDir>/task-5-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): ingest authoritative typed test observations`

- [ ] 6. Define canonical harness states, bounded deltas, and immutable/editable surfaces
  What to do / Must NOT do: Create content-addressed `HarnessStateV1` spanning both repo revisions, workflow/prompt/routing/failure-classifier/registered-repair configuration, parent state, and qualification IDs. Define closed `HarnessDelta` variants. Editable surfaces exclude judges, promotion/rollback/stagnation thresholds, budgets, held-out data, replay, sandbox, and claims gates.
  Parallelization: Wave 1 | Blocked by: 4-5 | Blocks: 7-11,18
  References: harness `gpu_evolution/models.py`, `policy.py`, planned `EditableSearchProfileV1`; OPOP GPU import-boundary tests; draft immutable list.
  Acceptance criteria: canonical equality/ID stability; every allowed delta changes expected semantics; paths/source/shell/judge fields and unknown variants reject; CO/IP/GPU type import boundaries remain intact.
  QA scenarios: happy - apply one registered routing and repair-strategy delta; failure - propose a test edit, threshold change, skip addition, or arbitrary patch and assert rejection before workspace creation. Evidence `<attemptDir>/task-6-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): define accepted states and bounded deltas`

- [ ] 7. Implement a tamper-evident multi-round journal and accepted-state ledger
  What to do / Must NOT do: Add hash-chained create-once records for campaign/round/candidate start, observations, budget debit/forfeit, evaluation, reproduction, promotion/rollback, stagnation/integrity stop, and finalization. Persist an atomic accepted-state pointer and trusted head checkpoint; never rewrite failure history.
  Parallelization: Wave 1 | Blocked by: 4,6 | Blocks: 9-11,18
  References: harness `gpu_evolution/task21_codec.py`, `task21_fold.py`, `test_task21_journal_tamper.py`; OPOP GPU campaign journal/replay; non-stop recursive ledger plan.
  Acceptance criteria: append/replay/fold reproduces every state; reordering, duplication, truncation, re-chaining changed evidence, unknown version, and pointer/journal mismatch reject.
  QA scenarios: happy - write two rounds and replay the accepted pointer; failure - forge a re-chained promotion and truncate the suffix, expecting `JOURNAL_TAMPERED`. Evidence `<attemptDir>/task-7-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): add multi-round accepted-state ledger`

- [ ] 8. Implement fixed-entitlement budgets and the round state machine
  What to do / Must NOT do: Encode max 8 rounds, exactly 4 candidates/round, CPU/GPU timeouts, no rollover, forfeiture on failure, and stagnation after 3 non-promoting rounds. States are proposed, evaluating, reproduced, promoted, rolled_back, integrity_stop, stagnated, external_blocked, finalized. The harness cannot edit these values.
  Parallelization: Wave 1 | Blocked by: 4,6 | Blocks: 9-11,18
  References: harness `gpu_evolution/capability.py`, `opop_workflow_types.py`, `task21_fold.py`; OPOP GPU `search/budget.py`; Metis K-2/K-3.
  Acceptance criteria: exact debit/forfeit accounting, zero terminal reservations, no cross-candidate/round transfer; every cap independently stops; three unchanged rounds latch stagnation until an explicit supervisor event.
  QA scenarios: happy - complete one mixed-success round with exact ledger totals; failure - duplicate debit, rollover, overspend, or fourth candidate rejects and cannot promote. Evidence `<attemptDir>/task-8-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): enforce bounded iterative campaigns`

- [ ] 9. Build two-repository isolated candidate workspaces and bounded application
  What to do / Must NOT do: Materialize each candidate from accepted parent bytes into attempt-owned BEAM+harness copies, apply only decoded deltas/registered repair plans, scrub environment, and prove original/judge immutability. No direct original-tree, arbitrary shell, path, or unbounded patch execution.
  Parallelization: Wave 1 | Blocked by: 1-4,6 | Blocks: 10-18
  References: harness `isolation.py`, `gpu_evolution/validation.py`; recursive workspace scripts; OPOP GPU sandbox threat model.
  Acceptance criteria: candidate workspace IDs bind both repo manifests; source originals and judges remain byte-identical; command/env/path injection fixtures reject; timeout cleans children/temp files.
  QA scenarios: happy - apply a registered workflow delta and run a validation; failure - request original path, overlap artifact/source, mutate judge, or spawn an unregistered command and assert no source mutation. Evidence `<attemptDir>/task-9-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): isolate bounded cross-repo candidates`

- [ ] 10. Implement deterministic promotion, rollback, and independent reproduction
  What to do / Must NOT do: Implement the locked lexicographic score, no-regression eligibility, deterministic tie rejection, exact reproduction for deterministic tests, two receipts for nondeterministic metrics, temp/fsync/atomic pointer promotion, and byte-exact rollback. Evidence presentation cannot change score inputs.
  Parallelization: Wave 1 | Blocked by: 6-9 | Blocks: 11,18-37
  References: harness `opop_workflow_execution.py::run_final`, recursive controller plan; OPOP GPU paired statistics; Metis F-4.
  Acceptance criteria: planted strict improvement promotes; equality and hidden skip do not; planted regression rolls back with accepted bytes unchanged; crash before/after rename resumes to exactly one accepted pointer.
  QA scenarios: happy - promote a candidate reducing a collection error without regressions; failure - faster candidate with one regression/new skip is rejected and preserved. Evidence `<attemptDir>/task-10-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): promote only reproduced strict improvements`

- [ ] 11. Add strict campaign replay, resume, and accepted-state conditioning
  What to do / Must NOT do: Replay every observation, score, budget, decision, state hash, and pointer without invoking candidate agents; resume each crash phase idempotently; require parent accepted-state ID on all rounds after zero; reject stale observations/context.
  Parallelization: Wave 1 | Blocked by: 7-10 | Blocks: 18-37
  References: harness `opop_workflow_resume.py`, `task21_fold.py`; OPOP GPU `search/replay.py`, `search/state.py`; Metis F-5.
  Acceptance criteria: two-round replay yields byte-identical accepted state and ledger; resumed execution charges once; round 2 demonstrably receives round 1 accepted state; stale parent or tuning hash rejects.
  QA scenarios: happy - interrupt at every journal/pointer boundary and resume; failure - change accepted parent while rebinding candidate IDs and assert replay rejection before work. Evidence `<attemptDir>/task-11-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): replay and resume accepted-state rounds`

- [ ] 12. Add trusted qualification runner adapters and crash-safe result capture
  What to do / Must NOT do: Implement registered runners for pytest, Ruff, mypy, package install, replay, leakage, claims, solver smoke, WSL probes, and GPU qualification. Commands come only from sealed manifests; capture complete logs and process trees; missing pytest summary/faulthandler is crash.
  Parallelization: Wave 2 | Blocked by: 3-5,9 | Blocks: 13-18
  References: harness `isolated_validation.py`; BEAM verification commands; current logs; qualification manifests.
  Acceptance criteria: adapters emit canonical records with exact collection totals; exit 124/126/127, killed process, missing summary, and child leak are failures; agent-supplied reproduce command is never used.
  QA scenarios: happy - run tiny registered suites for both repos; failure - crash, hang, truncate XML, and inject command fixtures, asserting typed outcomes and cleanup. Evidence `<attemptDir>/task-12-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): execute sealed qualification runners`

- [ ] 13. Run improvement rounds for dependency, collection, and test-partition failures
  What to do / Must NOT do: Seed observations from current GPU collection errors and missing pandas/pyarrow/sklearn/safetensors. Let the accepted harness propose/verify declared extras, `tests` package boundary, and CPU/protocol/GPU/integration collection policy. Do not hide tests with blanket ignore or new unapproved skips.
  Parallelization: Wave 2 | Blocked by: 12 | Blocks: 18,34
  References: `pyproject.toml`, `misc_tests.log`, tests/gpu import errors, marker audit, Todo 3 locks.
  Acceptance criteria: default CPU/protocol manifest collects expected nodes with zero errors; GPU-required tests are explicitly marked/capability-gated; clean extras run docs/controller/GPU collection; total locked coverage does not decrease.
  QA scenarios: happy - accepted round closes dependency/collection observations; failure - candidate using `--ignore=tests/gpu` or broad skip is rejected as regression. Evidence `<attemptDir>/task-13-opop-integrated-research-completion.json`.
  Commit: Y | `fix(test): make collection and dependency contracts explicit`

- [ ] 14. Run improvement rounds for fixture, registry, and benchmark acquisition integrity
  What to do / Must NOT do: Repair CRLF drift via committed attributes/normalized bytes, replace fragile symlink distribution with packaged/copied canonical data, and make network acquisition hermetic through local cache fixtures and typed `DEPENDENCY_UNAVAILABLE`. Do not re-stamp expected hashes to match mutated fixtures or call stale audits fresh.
  Parallelization: Wave 2 | Blocked by: 12 | Blocks: 18-19
  References: fixture catalog hashes, `crash_bench.log`, `bench/registry.py`, `bench/audit.py`, MIPLIB tests, Metis F1/F5.
  Acceptance criteria: raw fixture hashes match catalogs on Windows and WSL; registry/lock bytes match package data; clean offline tests pass; corrupted cache/fixture/lock fails closed.
  QA scenarios: happy - run bench suite offline in both host/WSL contexts; failure - one-byte fixture, lock, and cache corruptions each produce distinct integrity errors. Evidence `<attemptDir>/task-14-opop-integrated-research-completion.json`.
  Commit: Y | `fix(bench): make sealed data portable and hermetic`

- [ ] 15. Run improvement rounds for native solver crashes and backend portability
  What to do / Must NOT do: Isolate native MIQP solves in a supervised subprocess on Windows diagnostics, move pure parameter/whitelist rejection before optional backend imports, align CBC/HiGHS APIs/pins, and retain timeout/censoring semantics. Do not swallow solver crashes or report unavailable as optimal.
  Parallelization: Wave 2 | Blocked by: 12 | Blocks: 18-25
  References: `src/opop/solver/miqp.py:200`, `highs.py`, `cbc.py`, solver tests, `pytest_full.log`, `TASK17_EVIDENCE.md`.
  Acceptance criteria: Windows crash fixture yields typed `NATIVE_CRASH` without killing pytest; Linux/WSL solver agreement passes; absent HiGHS rejects illegal params before import; CBC deprecation path is resolved/tested.
  QA scenarios: happy - solve representative MILP/MIQP fixtures; failure - crash child, missing backend, illegal param, timeout, and corrupt result each fail distinctly. Evidence `<attemptDir>/task-15-opop-integrated-research-completion.json`.
  Commit: Y | `fix(solver): contain native failures and stabilize backends`

- [ ] 16. Run improvement rounds for CLI, results, manifest, and replay contracts
  What to do / Must NOT do: Propagate CLI exit codes; wire replay/bench commands; choose Parquet as canonical final artifact with explicit JSON smoke fallback; reconcile top-level/per-instance manifest schemas; support or correctly document multi-instance replay; harden synthetic registry ID audit mapping. Do not claim byte-identical replay when only objective/count are checked.
  Parallelization: Wave 2 | Blocked by: 12 | Blocks: 18-25,34
  References: `src/opop/{cli,run,replay}.py`; `orchestrator/repro.py`; `docs/tech-report/reproducibility.md`; artifact mismatch report from explorer.
  Acceptance criteria: CLI failure returns nonzero; canonical artifact contract validates; documented replay commands execute; manifest required fields/digests exist; planted synthetic held-out ID is caught.
  QA scenarios: happy - clean smoke + replay through console and module entrypoints; failure - missing solver, malformed manifest, top-level replay misuse, and planted leakage all fail clearly. Evidence `<attemptDir>/task-16-opop-integrated-research-completion.json`.
  Commit: Y | `fix(repro): align cli artifacts manifests and replay`

- [ ] 17. Make all public claim audits fail closed and artifact-bound
  What to do / Must NOT do: Write failing tests then change claims audit so missing/mismatched thesis or GPU claim receipts fail; extend audit to README badges, paper/report tables/captions, leaderboard, and evidence summaries; remove unsupported current claims/placeholders until regenerated. Do not hand-edit result numbers.
  Parallelization: Wave 2 | Blocked by: 12 | Blocks: 18,35-37
  References: `scripts/claims_audit.py:175-188,263-299,419-423`; `docs/paper/paper.md`; placeholder tables; current smoke report; GPU claim ledger.
  Acceptance criteria: absent `thesis_report.json` + thesis claim exits 1; orphan number/caption/dev headline/stale test count exits 1; explicit negative/blocked claims with valid receipts pass.
  QA scenarios: happy - audit an artifact-backed negative report; failure - insert “three of four theses” and synthetic GPU speedup without receipts, expecting exact findings. Evidence `<attemptDir>/task-17-opop-integrated-research-completion.json`.
  Commit: Y | `fix(claims): fail closed on missing scientific evidence`

- [ ] 18. Prove two real accepted-state harness-improvement rounds
  What to do / Must NOT do: Run the new outer loop against the sealed current-failure corpus: round 1 must promote a real diagnosis/repair improvement; round 2 must consume round 1's accepted state and promote or honestly roll back. Preserve four candidates/round and all failures. Do not use held-out/final data.
  Parallelization: Wave 2 integrator | Blocked by: 6-17 | Blocks: 19-37
  References: accepted-state/journal tasks; recursive plan two-round requirement; current failure fixtures.
  Acceptance criteria: journals show exact parent linkage, budgets, raw observations, independent recomputation, at least one strict promotion, rollback/no-promotion evidence where applicable, and byte-identical replay.
  QA scenarios: happy - execute two rounds and replay without agents; failure - attempt judge mutation, hidden skip, stale parent, and forged score, all rejected with accepted pointer unchanged. Evidence `<attemptDir>/task-18-opop-integrated-research-completion.json`.
  Commit: Y | `feat(harness): prove iterative accepted-state improvement`

- [x] 19. Add registry-driven materialization for every CO/IP campaign family
  What to do / Must NOT do: Replace synthetic-only driver materialization with loader registry dispatch for MIPLIB, Distributional MIPLIB, MILPBench, classic CO, QPLIB, modeling-agent, QUBO/MIQP, and supported MINLP adapters; bind instance IDs to split/leakage metadata; require sealed one-shot mode for held-out. Do not tune on test/ood.
  Parallelization: Wave 3 | Blocked by: 14,18 | Blocks: 23-25
  References: `experiments/driver.py:317-321,524`; `bench/sources/*`, `bench/classic/*`, registry entries; problem adapters.
  Acceptance criteria: dry materialization covers every registered source with declared supported/blocked outcome; unknown/checksum/license/split errors fail typed; test/ood refuses without one-shot token.
  QA scenarios: happy - materialize two fixtures per family; failure - wrong checksum, missing adapter, duplicate leakage group, and held-out access without entitlement reject. Evidence `<attemptDir>/task-19-opop-integrated-research-completion.json`.
  Commit: Y | `feat(experiments): materialize sealed benchmark families`

- [x] 20. Route all six fair baseline families through the matrix
  What to do / Must NOT do: Add static-default, SMAC/OAT tuning, params-only, modeling-agent-only, standalone matheuristics, and LLM-enhanced CO routes with identical instances/seeds/end-to-end budgets/artifact schema; keep S0-S4 ablations separate. Do not give OPOP or baselines hidden extra calls/data.
  Parallelization: Wave 3 | Blocked by: 18 | Blocks: 23-25
  References: `experiments/{baselines,baselines_34,baselines_56,modeling_agent,fairness}.py`; `driver.py` dispatch map; old tasks 36-38.
  Acceptance criteria: matrix dry-run includes all methods; fairness guard compares seeds/time/solve/LLM budgets before execution; T4 receives modeling-agent rows; unavailable LLM is explicit, not fallback contamination.
  QA scenarios: happy - tiny all-method matrix; failure - unequal seeds, missing cost, test tuning, and baseline invoking OPOP gate each fail. Evidence `<attemptDir>/task-20-opop-integrated-research-completion.json`.
  Commit: Y | `feat(experiments): execute all fair baseline families`

- [x] 21. Carry complete costs, method-tagged events, and solve counts into final results
  What to do / Must NOT do: Extend result/event schemas with split/problem_type, method, seed, n_solves, every `COST_FIELD`, censored status, and total end-to-end wall time; tag aggregated events; make T2 compute from authoritative solve events/records. Do not mix solver-only and total time.
  Parallelization: Wave 3 | Blocked by: 16,18,20 | Blocks: 23-25,35
  References: `driver.py:MATRIX_RESULT_COLUMNS`; `bench/cost.py`; `orchestrator/events.py`; `eval/theses.py:_solve_counts_*`; Metis matrix verifier.
  Acceptance criteria: every row has complete finite/nonnegative costs and `total>=solver`; events attribute method/seed; T2 fixture yields paired counts; missing attribution produces explicit non-verdict.
  QA scenarios: happy - consolidate a tiny matrix and evaluate T2; failure - omit one cost/method/count or make total<solver, expecting schema rejection. Evidence `<attemptDir>/task-21-opop-integrated-research-completion.json`.
  Commit: Y | `fix(experiments): preserve cost and solve attribution`

- [x] 22. Implement functional local, Slurm, and Qz matrix runners
  What to do / Must NOT do: Replace cluster stubs with immutable per-cell payload generation, schema/resource validation, dry-run hashing, submission receipts, dependency-aware resume, result collection, and exact confirmation gates for remote execution. Never auto-submit H100/H200 or accept stale/mismatched payload results.
  Parallelization: Wave 3 | Blocked by: 3,18 | Blocks: 23-25
  References: `experiments/runner.py:211-249`; existing `src/opop/gpu/qz*.py`; lab Slurm patterns; qz confirmation policy in GPU plans.
  Acceptance criteria: local executes/resumes; Slurm/Qz dry-runs produce deterministic commands/payloads; fake schedulers submit/collect; real submission requires validated resources + exact typed confirmation; mismatched receipt rejects.
  QA scenarios: happy - fake local/slurm/qz roundtrip with interrupted resume; failure - stale schema, missing resource, duplicate cell, forged result, and absent confirmation reject. Evidence `<attemptDir>/task-22-opop-integrated-research-completion.json`.
  Commit: Y | `feat(runner): execute reproducible local and cluster matrices`

- [x] 23. Run non-degenerate CO/IP dev-validation improvement rounds
  What to do / Must NOT do: Use accepted harness rounds on dev/validation only to select final methods/search spaces, verify Class A/B deltas in real runs, run the fidelity-correlation gate, and ensure metrics are non-degenerate across preregistered 30/300/1800s budgets. Do not repeatedly tune until a preferred result appears; budget/round limits remain fixed.
  Parallelization: Wave 3 | Blocked by: 19-22 | Blocks: 24-25
  References: old tasks 29/39; `eval/fidelity_correlation.py`; smoke all-zero report; verification certificate classes.
  Acceptance criteria: all required methods/ablations have >=5 seeds and complete costs; at least one Class B and supported Class A path is solver-backed; fidelity decision records rho and enables MF only at rho>=0.5; degeneracy is reported, not patched away.
  QA scenarios: happy - run the frozen calibration matrix and replay samples; failure - missing row, degenerate all-zero family, correlation below gate, or post-hoc method change prevents freeze. Evidence `<attemptDir>/task-23-opop-integrated-research-completion.json`.
  Commit: Y | `exp(coip): calibrate nondegenerate free-split campaign`

- [x] 24. Freeze CO/IP harness, methods, splits, and one-shot entitlement
  What to do / Must NOT do: Create one immutable freeze record binding accepted harness ID, method code/config hashes, matrix factors, registry/lock, thresholds, dependency/toolchain IDs, claim schema, and consume-once held-out entitlement. Stop both improvement loops for CO/IP after freeze.
  Parallelization: Wave 3 | Blocked by: 23 | Blocks: 25,35
  References: GPU `sdpa_freeze.py` pattern; `eval/theses.py` constants; registry lock; accepted-state ledger.
  Acceptance criteria: one-field drift changes ID/rejects; second entitlement consumption fails; no final identifier/results can enter loop context; freeze proof reloads byte-identically.
  QA scenarios: happy - freeze and validate without reading held-out instances; failure - modify method, threshold, registry, or attempt second consume and assert hard refusal. Evidence `<attemptDir>/task-24-opop-integrated-research-completion.json`.
  Commit: Y | `exp(coip): freeze one-shot final evaluation contract`

- [x] 25. Execute the one-shot CO/IP test/ood campaign and T1-T4 analysis
  What to do / Must NOT do: Consume the entitlement once, run all frozen cells on test/ood, retain censored/failure cells, run leakage audit, generate `thesis_report.json`, comparisons, LOFO/scale analysis, and strict replay. Never rerun because a thesis fails.
  Parallelization: Wave 3 final | Blocked by: 24 | Blocks: 35,37
  References: old task 40; `eval/theses.py`; `experiments/compare.py`; frozen task 24 contract.
  Acceptance criteria: complete expected cell count or explicit terminal failure records; audit=pass; T1-T4 each contain claim/metric/baseline/significance/effect/verdict; one-shot ledger consumed; second invocation fails before data access.
  QA scenarios: happy - execute final campaign and regenerate reports from retained artifacts; failure - second invocation, missing cell, leakage, threshold drift, and negative thesis each produce the specified honest outcome. Evidence `<attemptDir>/task-25-opop-integrated-research-completion.json`.
  Commit: Y | `exp(coip): record frozen t1-t4 final verdicts`

- [x] 26. Reconcile and track the isolated `opop.gpu` product boundary
  What to do / Must NOT do: Compare current untracked GPU bytes to external plan/evidence, clean generated debris, import authoritative files into tracked history, define package extras/test markers/CLI namespace, and enforce no CO/IP-type imports or root re-export until compatibility passes. Do not lose untracked data or claim historical attempts as current code evidence.
  Parallelization: Wave 4 | Blocked by: 1-4,18 | Blocks: 27-34
  References: external GPU plan todos/evidence; `src/opop/gpu`, `tests/gpu`, `scripts/gpu`, import-boundary tests; source manifests.
  Acceptance criteria: reconciliation accounts for every GPU path; tracked tree reproduces focused tests; root CO/IP API hashes remain compatible; import-boundary tests pass in fresh interpreters.
  QA scenarios: happy - checkout tracked GPU package into clean worktree and run protocol tests; failure - inject CO/IP import, omit an untracked file, or alter evidence-bound source and assert reconciliation rejection. Evidence `<attemptDir>/task-26-opop-integrated-research-completion.json`.
  Commit: Y | `feat(gpu): integrate isolated optimizer domain`

- [x] 27. Define neutral GPU execution artifacts, evidence tiers, outcomes, and resource gates
  What to do / Must NOT do: Absorb pending T0/T0.2/T0.3 work from the superseded production plan: canonical execution/package contracts, T0-T8 tiers, exhaustive candidate/environment/integrity outcomes, and RG-0..RG-5 probes for local execution, KernelBench, LACES, MagiAttention, vault, and H100/H200. Promotion remains impossible below required tier.
  Parallelization: Wave 4 | Blocked by: 26 | Blocks: 28-33
  References: `production-kernel-packages-honest-evidence.md` T0.1/T0.2/T0.3; existing GPU contracts/domain/resource code.
  Acceptance criteria: exhaustive codecs/mappings; every absent resource returns one typed terminal state before work; synthetic/fixture receipts are structurally performance-ineligible; enum-total test fails on new unmapped outcomes.
  QA scenarios: happy - roundtrip complete artifact and probe set; failure - unknown outcome/tier, stale resource, nonfinite metric, or synthetic promotion attempt rejects. Evidence `<attemptDir>/task-27-opop-integrated-research-completion.json`.
  Commit: Y | `feat(gpu-contracts): define honest execution evidence`

- [ ] 28. Prove the WSL2 worker and one real SM89 SDPA vertical slice
  What to do / Must NOT do: Verify reviewed WSL lock, implement/complete bounded worker transport and fail-closed sandbox route, then generate/compile/load/run/differentially verify/time one forward SDPA candidate on SM89. Native Windows remains unavailable/emit-only for performance. Do not promote without sanitizer and identity bindings.
  Parallelization: Wave 4 | Blocked by: 3,9,26-27 | Blocks: 29-33
  References: superseded production T1.0-T1.4; GPU runtime/sandbox threat model; backend Triton emitter; verification admission.
  Acceptance criteria: WSL capability receipt binds GPU UUID/SM/toolchain/worker; process cleanup survives crash/timeout; real candidate passes differential checks and produces T3-T5 exploratory artifacts; unavailable host emits no performance receipt.
  QA scenarios: happy - real SM89 vertical slice plus strict replay; failure - wrong digest, unsandboxed route, timeout, wrong output, sanitizer absence, and VRAM cap reject before timing/promotion. Evidence `<attemptDir>/task-28-opop-integrated-research-completion.json`.
  Commit: Y | `feat(gpu-runtime): prove isolated sm89 execution`

- [ ] 29. Wire production staged evaluation and paired timing statistics
  What to do / Must NOT do: Integrate generate/render/compile/load/run/verify/time stages with full lineage; enforce identical-arm timing contracts, 10 warmups, 25 AB + 25 BA pairs, retained raw samples, environment gates, deterministic 10,000-replicate bootstrap, index-499 LCB, and frozen confirmatory candidate separation. No outlier removal.
  Parallelization: Wave 4 | Blocked by: 27-28 | Blocks: 30-33
  References: GPU `bench/{measure,stats,score,registered_evaluator}.py`; superseded production T2.1/T2.2; original GPU statistical policy.
  Acceptance criteria: exact schedule/formulas/seed/LCB tests; every failure stage maps exhaustively; exploratory records cannot enter confirmatory reports; replay recomputes from raw pairs.
  QA scenarios: happy - synthetic ratio fixture plus real exploratory SM89 corpus; failure - mismatched arms, missing pair, thermal invalidation, fallback, and post-hoc filtering each invalidate. Evidence `<attemptDir>/task-29-opop-integrated-research-completion.json`.
  Commit: Y | `feat(gpu-bench): evaluate candidates with frozen statistics`

- [ ] 30. Build bounded kernel packages, install/dispatch, and KernelBench integration
  What to do / Must NOT do: Complete production package artifact, digest-verified install-by-ID, explicit architecture/shape dispatch, reference fallback for non-benchmark use only, and a thin pinned KernelBench Level-1 adapter preserving external results verbatim. Benchmark mode forbids fallback/substitution.
  Parallelization: Wave 4 | Blocked by: 28-29 | Blocks: 31-33
  References: superseded production T3/T4; GPU runtime dispatch/portfolio; KernelBench gate; artifact store.
  Acceptance criteria: package imports outside source tree; exhaustive dispatch coverage; tamper/architecture mismatch rejects; missing KernelBench is typed gate-closed; one live L1 receipt or explicit blocker exists.
  QA scenarios: happy - install and dispatch verified SM89 package; failure - stale binary, unsupported benchmark tuple, silent fallback, missing checkout, and tampered package reject. Evidence `<attemptDir>/task-30-opop-integrated-research-completion.json`.
  Commit: Y | `feat(gpu-package): install dispatch and kernelbench`

- [ ] 31. Complete bounded SDPA backward/autograd and package-backed LACES gates
  What to do / Must NOT do: Add backward/saved-tensor/workspace/alias contracts; run forward/backward differential corpus; route package-backed generated recurrence through all LACES output/state/gradient/optimizer/inference/release gates with sealed checkpoint provenance. Do not use unsafe pickle/remote code or silent FLA/PyTorch fallback.
  Parallelization: Wave 4 | Blocked by: 29-30 | Blocks: 32-33
  References: superseded production T5/T6; original GPU todos 16/19; LACES integration contracts/tests; checkpoint evidence blocker.
  Acceptance criteria: forward/backward/state/update gates pass on supported fixtures; missing LACES/checkpoint is typed blocker; requested/observed backend hashes match; performance eligibility remains false without required audit/tier.
  QA scenarios: happy - reduced package-backed LACES run; failure - gradient/state perturbation, alias violation, unsafe checkpoint, fallback, and blend override reject before timing. Evidence `<attemptDir>/task-31-opop-integrated-research-completion.json`.
  Commit: Y | `feat(gpu-laces): qualify package-backed training inference`

- [ ] 32. Run GPU tuning rounds and freeze an architecture-scoped portfolio
  What to do / Must NOT do: Use the accepted harness and GPU-specific search loop on tuning-only cases; count every failure; run matched-budget ablations; select the smallest verified dispatch portfolio per architecture; independently reproduce winners; freeze code/config/environment/suite/statistics and close promotion. Do not inspect final tuples/results.
  Parallelization: Wave 4 | Blocked by: 27-31 | Blocks: 33,36
  References: original GPU todos 17/18/21/22; recursive harness plan; GPU search budget/journal/replay; accepted harness state.
  Acceptance criteria: all methods/seeds/tuning cells complete or terminally recorded; budgets exact; failed candidates score zero where specified; two receipts qualify winner; freeze proof denies later promotion and final data access.
  QA scenarios: happy - tune/freeze/replay SM89 portfolio; failure - budget escape, held-out request, forged verification, cache corruption, and post-freeze promotion reject. Evidence `<attemptDir>/task-32-opop-integrated-research-completion.json`.
  Commit: Y | `exp(gpu): freeze verified tuning portfolio`

- [ ] 33. Execute authorized GPU final branches and record blockers honestly
  What to do / Must NOT do: Run the consume-once sealed SM89 final protocol only when evaluator/vault capability is valid; prepare deterministic H100/H200 Qz payloads; submit only with exact authorization; compute parity/novelty per frozen formulas; otherwise emit approved terminal blocker states. Never aggregate architectures or rerun failed scientific outcomes.
  Parallelization: Wave 4 final | Blocked by: 32 | Blocks: 36-37
  References: original GPU todos 23-27; superseded production T7; Qz clients/payload/reporting; GPU final vault protocol.
  Acceptance criteria: each architecture has exactly one of valid T8 verdict or allowed blocker; raw pairs/thermals/clocks retained for executed branches; second entitlement fails; no claim exceeds receipt tier.
  QA scenarios: happy - authorized fixture path and, when available, real SM89/Hopper branch; failure - absent vault, unapproved Qz, stale payload, environmental invalidation, candidate zero, and repeat attempt produce honest states. Evidence `<attemptDir>/task-33-opop-integrated-research-completion.json`.
  Commit: Y | `exp(gpu): record sealed architecture verdicts`

- [x] 34. Publish one OPOP API/CLI with isolated domain namespaces
  What to do / Must NOT do: Expose `opop coip ...` and `opop gpu ...` command namespaces, capability/status commands, clean extras, public docs/examples, and stable import surfaces while preserving lazy CO/IP API compatibility. Do not re-export mutable GPU internals or create shared domain state.
  Parallelization: Wave 5 | Blocked by: 13,16-18,26 | Blocks: 35-37
  References: `src/opop/{__init__,cli}.py`; API docs; GPU import-boundary tests; package metadata.
  Acceptance criteria: clean CPU and GPU-extra installs; old CO/IP imports work; GPU imports load only requested domain; CLI exit codes/capability states correct; examples run/stop honestly.
  QA scenarios: happy - fresh venv import/CLI/examples; failure - missing extra, unsupported platform, internal mutable export, and cross-domain import are rejected/typed. Evidence `<attemptDir>/task-34-opop-integrated-research-completion.json`.
  Commit: Y | `feat(api): publish isolated coip and gpu domains`

- [x] 35. Regenerate the CO/IP paper, report, and leaderboard from frozen results
  What to do / Must NOT do: Generate every table/figure/verdict/limitation from task-25 artifacts, build the static leaderboard, trace every number, and update README test/result status. State failed theses plainly. Do not retain placeholder directives/orphan numbers/dev headlines.
  Parallelization: Wave 5 | Blocked by: 17,24-25,34 | Blocks: 37 | Can parallelize with: 36
  References: `scripts/{make_paper,make_report,check_numbers,claims_audit}.py`; docs placeholders; leaderboard builder/submission validator.
  Acceptance criteria: reproducible rebuild is byte-stable where deterministic; number trace has zero orphans; claims audit passes only with task-25 report; leaderboard includes CIs/methodology/limitations and excludes dev headlines.
  QA scenarios: happy - rebuild/audit from final artifacts; failure - remove thesis report, insert stale +45.1%, dev caption, or unsupported SOTA claim and assert failure. Evidence `<attemptDir>/task-35-opop-integrated-research-completion.json`.
  Commit: Y | `docs(coip): publish artifact-backed final results`

- [ ] 36. Generate a tier-aware GPU report and claim ledger
  What to do / Must NOT do: Generate architecture-separated software/protocol/exploratory/confirmatory sections from tasks 27-33, list every external blocker and zero/failure, trace claims to receipt tiers, and prohibit speed/parity/novelty wording without qualifying artifacts.
  Parallelization: Wave 5 | Blocked by: 32-34 | Blocks: 37 | Can parallelize with: 35
  References: original GPU task-27 report/claim ledger; production evidence tiers; GPU qz reporting and claims audit.
  Acceptance criteria: every claim maps to artifact+tier+architecture; blocker-only runs produce no performance prose; cross-architecture aggregation audit is zero; synthetic values under performance headings fail.
  QA scenarios: happy - generate a mixed T2/T5/T8 fixture report; failure - label synthetic score as speedup, omit zero case, or claim unrun Hopper parity and assert audit failure. Evidence `<attemptDir>/task-36-opop-integrated-research-completion.json`.
  Commit: Y | `docs(gpu): publish tier-bound evidence ledger`

- [x] 37. Seal the integrated evidence ledger, replay all accepted states, and prepare final handoff
  What to do / Must NOT do: Reconcile every todo to source/tests/evidence/commit, replay the full harness accepted-state chain without agents, replay representative CO/IP and GPU runs, verify original source snapshots and historical evidence, inventory allowed blockers, and emit a final machine-readable completion report. Do not mark blocked science as pass.
  Parallelization: Wave 5 final | Blocked by: 11,17,25,33-36 | Blocks: F1-F4
  References: all task receipts; accepted-state ledger; old F-wave formats; source manifests; claims ledgers.
  Acceptance criteria: 37/37 todo receipts present or explicitly terminal per allowed external state; all accepted-state/repro hashes match; no unclassified dirty files; claims audits clean; final report separates software completion, scientific verdicts, and blockers.
  QA scenarios: happy - rebuild final report from ledgers; failure - delete/alter one receipt, accepted-state row, source byte, final cell, or claim binding and assert incomplete verdict. Evidence `<attemptDir>/task-37-opop-integrated-research-completion.json`.
  Commit: Y | `chore(release): seal integrated evidence and handoff`

## Final verification wave
> Runs in parallel after ALL todos. ALL must APPROVE. Surface results and wait for the user's explicit okay before declaring complete.
- [ ] F1. Plan compliance audit — independently map every Must Have/Must NOT and todo to current source, exact command output, and create-once evidence; historical checkboxes never count. Output `MustHave N/N | MustNot N/N | Todos 37/37-or-terminal | VERDICT`.
- [ ] F2. Code quality review — run locked Ruff, mypy, full CPU/protocol suites, capability-gated GPU suites, security/import-boundary/tamper tests, LOC/exhaustiveness audits, and review every changed file. Output per-repo lint/types/tests/security counts and verdict.
- [ ] F3. Real manual QA — from clean attempt-owned checkouts, replay the two-round harness proof, Phase-1 smoke, CO/IP final artifacts, SM89 branch or typed blocker, package/CLI examples, leaderboard, and every failure-path scenario. Output scenario/artifact/replay/leakage counts and verdict.
- [ ] F4. Scope fidelity — verify immutable judges never changed, accepted rounds conditioned correctly, no held-out feedback, CO/IP/GPU types remain isolated, claims match evidence tiers/verdicts, old plans were preserved, and no unrelated dirty-tree mutation occurred. Output contamination/claims/theses/architecture verdict.

## Commit strategy
- Task 1-2 preservation receipts are not product commits. After the accepted baseline exists, use one atomic conventional commit per todo or one inseparable code+test pair; never squash away round/evidence lineage before final audit.
- Every commit is created from an accepted attempt-owned workspace only after task-focused tests, Ruff, mypy, immutable-judge check, and source-manifest comparison pass.
- Commit messages use the `Commit:` line above. Experimental data commits include compact manifests/reports/figures, never raw benchmark blobs, secrets, vault records, unsafe checkpoints, or giant solver/GPU logs.
- Failed candidate workspaces are not merged, but their content IDs, deltas, observations, logs, and rollback receipts remain in the append-only evidence store.
- Before each merge, reject unrelated paths, generated bytecode, debug probes/log debris, secret/config files, or evidence lacking provenance.

## Success criteria
- A clean Linux/WSL2 setup from committed locks runs the sealed BEAM and harness qualification manifests with zero unexpected collection errors, crashes, failures, or skips; Windows diagnostics produce typed degradation without killing the suite.
- The harness completes at least two accepted-state-conditioned rounds, promotes only strict reproduced improvement, rolls back a planted regression byte-exactly, and strict-replays the full journal/pointer chain.
- Tests, validators, fixtures, tolerances, budgets, held-out manifests, replay, promotion rules, and claim gates remain byte-identical throughout all improvement rounds.
- The CO/IP matrix executes every frozen method/ablation/seed/time-limit cell or records an allowed terminal failure, includes complete end-to-end costs/solve counts/censoring, passes leakage audit, consumes held-out once, and produces honest T1-T4 verdicts.
- `opop.gpu` is tracked, isolated, clean-installable, replayable, and capability-gated. Each target architecture has either a valid tiered verdict or one allowed explicit blocker; no synthetic/protocol-only evidence is presented as performance.
- Paper, technical report, leaderboard, README, and GPU report regenerate from frozen artifacts; number tracing and fail-closed claim audits report zero unsupported claims.
- Every task and final audit has create-once evidence, original dirty-tree snapshots remain verifiably preserved, F1-F4 all approve, and the user gives an explicit final okay.
