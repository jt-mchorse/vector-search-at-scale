# Session History (human-readable)

Chronological log of work sessions. Most recent first below the divider.

---

## 2026-05-19 — Issue #14: snapshot test for HNSW Recommended-defaults row
**Duration:** ~30 min · **Branch:** `session/2026-05-19-1526-issue-14` · **PR:** #15

- Added `tests/test_hnsw_recommended_defaults_snapshot.py` (3 tests, module-scoped grid fixture). Imports `scripts/hnsw_grid.py` via `importlib.util.spec_from_file_location` so the test doesn't depend on the script being on PYTHONPATH, runs the default 36-cell grid (`n_vectors=2000, n_queries=200, dim=64, top_k=10, seed=1`), picks the knee at `recall ≥ 0.95` by min `p95_ms`, and asserts (a) the parameter triple is `(32, 100, 128)`, (b) `mean_recall_at_k` matches `0.998` within `abs=5e-4`, and (c) the README literally contains the row anchor `| 32 | 100 | 128 | 0.998 |` so a README rewrite that drops the row fails loudly.
- `p95_ms` is intentionally **not** locked — the README's `2.02 ms` is the operator's first-measurement reference, and wall-clock latency varies across machines and Python versions, so asserting it would make the test a CI flake. The selection-logic determinism is what gets snapshotted; the docstring documents this exclusion.
- A live grid re-run on this machine produced `p95=1.89ms`, confirming the wall-clock drift is real even on the same logical machine; the parameter triple + recall stayed exactly where the README quotes them, validating the snapshot's design.
- Tamper-verified by editing the README cell `0.998 → 0.999`; the row-anchor assertion fired with the regen hint pointing at `scripts/hnsw_grid.py`. Reverted to green.

**Why this work, this session:** Continuation of the portfolio-wide drift-lock pattern. The HNSW Recommended-defaults row is the most concrete recommendation this repo's README makes; without the lock, a future tweak to `HnswSimBackend` or the grid axes could silently desync the README from the script's actual output. Pairs well with the existing `test_readme_snapshot.py` (other README invariants) and `test_cost_table.py` (cost-table doc).

**Open questions / blockers:** None — PR ready for review.

**Next session:** Three drift-locks now in place across this repo (README invariants, cost table, HNSW recommended defaults). Continue the multi-issue loop into the next portfolio repo (python-async-llm-pipelines is next in §8).

## 2026-05-19 — Issue #11: drop drift framing + snapshot test
**Duration:** ~25 min · **Branch:** `session/2026-05-19-issue-11`

- Rewrote `What this is` third paragraph past-tense: dropped `this PR, issue #1` anchor, cited every closed issue (#1..#5) plainly.
- Demo section: replaced "60-second demo pending until the harness (#2) ships." with today's two-command hermetic demo (`vector-bench run --backend stub` + `scripts/cost_table.py --dry`) plus the captured-asset follow-up filed as #12.
- `tests/test_readme_snapshot.py` (5 tests) locks: all five `(#N)` refs present, no `pending until ... ships` framing, no `this PR, issue #N` framing, Demo section is honest about today's runnable surface, every relative file reference resolves.

**Why this work, this session:** Sister to the portfolio-wide drift-lock pattern; vector-search-at-scale still carried the two stale fragments after the 2026-05-18 cycle.

**Open questions / blockers:** None.

**Next session:** Continues with Phase A; #12 is priority:low demo capture.

## 2026-05-15 — Issue #1: terraform infra for 3 backends × 3 scales
**Duration:** ~75 min · **Branch:** `session/2026-05-15-0913-issue-01`

- Shipped `terraform/modules/{common-network,pgvector,qdrant,weaviate}` plus a `benchmark` env that composes them per scale tier (`1m | 10m | 100m`). One VPC, single AZ, single-node-per-backend EC2 with EBS data volumes and Docker user-data.
- Added a `Makefile` (`fmt`, `fmt-check`, `validate`, `plan`, `up`, `down`, `output`, `clean`) so the operator surface stays small. Updated CI to run `terraform fmt -check -recursive`, `terraform validate` per module/env, and `shellcheck` on scripts.
- Backfilled `README.md` with a real "What this is" + Quickstart, replaced the placeholder `docs/architecture.md` with a layered diagram and component breakdown, and added `docs/infra.md` with per-tier instance sizing and on-demand AWS costs (us-east-1, 2026-05).

**Why this work, this session:** Issue #1 is the foundation every downstream study reuses; without identical infra across backends the comparison isn't apples-to-apples.

**Open questions / blockers:** None blocking #2; the modules `terraform validate` clean but have not been `apply`'d against a live AWS account yet. First real apply is the operator's call (cost-bearing).

**Next session:** Issue #2 (benchmark harness). It consumes `endpoints` outputs from this PR's env unchanged.

## 2026-05-15 — Issue #2: Benchmark harness for the three backends
**Duration:** ~60 min · **Branch:** `session/2026-05-15-1933-issue-2`

- Stood up a Python package alongside the terraform substrate: `pyproject.toml` (base dep just `numpy`; per-backend extras `pgvector`, `qdrant`, `weaviate`), `src/vector_bench/` with `types.py` (Backend Protocol, D-005), `harness.py` (`Workload`, `BenchmarkResult`, `run_benchmark`, `generate_corpus`, `ground_truth_topk`, `recall_at_k`), `backends/` (stub + three real-engine adapters all lazy-imported), and `cli.py` (`vector-bench run`).
- The stub backend (D-006) is the in-process numpy reference; recall@k = 1.0 by construction since it uses the same cosine similarity as the ground-truth computation. Hermetic-CI rationale matches `rag-production-kit`'s `LexicalOverlapReranker`.
- One JSON file per `run_id` under `results/` (D-007): re-running the same id raises `FileExistsError` without `--force`, so operator typos surface loudly rather than silently overwrite. The output schema records the full `Workload` so cross-backend comparison is just JSON diffing.
- 23 hermetic tests across `tests/test_harness.py`, `tests/test_stub_backend.py`, `tests/test_cli.py`: workload validation, deterministic corpus generation, ground-truth top-k, recall math, stub round-trip, end-to-end against the stub, JSON write, idempotency, force overwrite, CLI smoke.
- README quickstart grows a "Benchmark harness" subsection showing both the hermetic stub flow and the real-backend flow gated on the operator's `make up`. CI gains a `python` job (ruff + pytest) alongside the existing terraform jobs.

**Why this work, this session:** Issue #1 brought the infra up; the harness is what turns "three running engines" into "comparable numbers." Locking the Backend Protocol now keeps issues #3/#4/#5 from re-litigating the contract.

**Open questions / blockers:** Real numbers require the operator to (a) `make up SCALE=1m`, then (b) set the per-engine env vars and run `vector-bench run --backend {pgvector,qdrant,weaviate}`. The harness and adapters are shipped; the cost-bearing decision to actually `apply` belongs to the operator.

**Next session:** Issue #3 (HNSW parameter sweep), #4 (latency-under-load study), or #5 (cost per query) — all compose this harness unchanged.

## 2026-05-16 — Issue #2: Mark PR #7 ready + squash-merge
**Duration:** ~10 min · **Branch:** `session/2026-05-15-1933-issue-2` (merged + deleted)

- Verified the three acceptance criteria are functionally satisfied by the shipped harness: same workload across three adapters via the `Backend` Protocol, structured JSON per run via `run_benchmark` writing `results/<run_id>.json`, re-runs idempotent via the `force=True` guard. Local hermetic suite 23/23 green; ruff check clean.
- Marked PR #7 ready and squash-merged into `main` at 2026-05-16T15:16Z (per D-004's scheduled-session merge override). Branch deleted; issue #2 closed.

**Why this work, this session:** PR #7 had been parked as a draft since 2026-05-15 even though all five CI checks were green. The harness blocks issues #3 (HNSW sweep) and #4 (latency-under-load), so getting it on `main` unblocks two more priority:high issues.

**Open questions / blockers:** None. Real numbers still pending the operator's cost-bearing `make up` + `vector-bench run` — that's documented in `docs/benchmarks.md`.

**Next session:** Issue #4 (latency-under-load study) is the highest-leverage next step; #3 (HNSW tuning) also unblocked.

## 2026-05-16 — Issue #4: Latency-under-load study (1, 10, 100 concurrent)
**Duration:** ~45 min · **Branch:** `session/2026-05-16-1527-issue-4`

- Shipped `src/vector_bench/load.py` with `run_under_load(backend, workload, concurrency_levels)`: ingests once, then drives queries through `ThreadPoolExecutor` at each requested concurrency level, capturing per-cell p50/p95/p99/max + throughput + recall. One JSON per cell plus a `matrix.json` index under `results/load/<run_id>/`, preserving D-007 idempotency (refuses to overwrite without `force=True`).
- New `vector-bench load` CLI subcommand uses the same env contract as `vector-bench run`; `--concurrency` is a comma-separated list of ints (defaults to `1,10,100` matching the issue's three levels). `--render-table` appends a markdown latency table to the JSON output.
- `scripts/plot_latency.py` reads one or more `matrix.json` files, prints a unified markdown table, and (if matplotlib is installed) emits one PNG line chart per backend × scale showing p50/p95/p99 vs concurrency on a log-x axis. Matplotlib is lazy-imported so a fresh CI box without the chart dep degrades to "chart skipped" without breaking the table.
- 11 new hermetic tests cover per-cell aggregation under concurrency, idempotency + force overwrite, concurrency input validation (empty list rejected, non-positive rejected), the CLI subcommand (good path + bad concurrency string), table rendering shape, and `write_json=False` skipping filesystem entirely. Full suite is 34/34 pass; ruff clean.
- README "Benchmarks / Results" grows a "Latency under load (#4)" subsection with a real measured stub-10k table (10 000 corpus vectors × 64 dims × 500 queries, recall@10 = 1.0 by construction) and the reproducer command. The shape ("p99 walks up faster than p50 as concurrency grows") is the GIL-bound stub showing thread contention on a numpy matmul — honest interpretation; the live-engine curves will land when the operator runs `make up`.
- D-008 lands: re-scopes the issue's "k6/locust" criterion to ThreadPoolExecutor-over-the-`Backend`-Protocol. k6 is HTTP-only but pgvector talks the PostgreSQL wire protocol; driving load through the same Protocol the rest of the package uses keeps the apples-to-apples comparison intact across all three backends and removes a translation layer.

**Why this work, this session:** Issue #2 (the benchmark harness) merged earlier this session unblocked #4. The latency-under-load story is the highest-leverage next study because all three downstream issues (#3 HNSW tuning, #5 cost per query) reuse the per-concurrency latency numbers; landing the load module here means those issues compose it directly. The k6 → ThreadPoolExecutor swap is the only deliberate scope adjustment.

**Open questions / blockers:** None blocking. Real-engine load numbers require the operator's cost-bearing `make up SCALE=1m` + per-backend `vector-bench load --backend <b> --run-id <id>`; the harness, script, and JSON schema are all shipped, so the operator's session is the one-line `vector-bench load ...` cycle followed by `scripts/plot_latency.py`. `results/` is gitignored, so the only committed view of any run is the README table (regenerable from a fresh clone via the CLI).

**Next session:** Issue #3 (HNSW parameter tuning study) reuses `run_under_load` directly — sweep `ef_search` per backend at fixed concurrency, plot p95 vs recall. Issue #5 (cost per query) reads the same per-cell JSONs and multiplies through the per-tier instance cost from `docs/infra.md` to produce the dollar curve.

## 2026-05-17 — Issue #3: HNSW parameter tuning study
**Duration:** ~55 min · **Branch:** `session/2026-05-16-2331-issue-3`

- Shipped `HnswSimBackend` (D-009): a pure-numpy *simulation* of HNSW's recall/latency tradeoff with `M`, `ef_construction`, `ef_search` knobs. Explicitly framed in the module docstring as not a real HNSW implementation — what it produces is a qualitatively correct curve (low ef_search → ~10-30% recall, climbs monotonically, plateaus at ~1.0; latency rises near-linearly in ef_search) so the grid script + frontier plot can be exercised in hermetic CI without qdrant / weaviate / pgvector running. Same scripts apply to real backends via `--backend qdrant` when the AWS bring-up is done.
- `scripts/hnsw_grid.py`: grids over the three params, calls `run_benchmark` for each cell, writes one `BenchmarkResult` JSON per cell + an aggregated `grid.json`. Default grid 3 × 3 × 4 = 36 cells. Re-uses the existing harness so the per-cell results have the same schema as every other study in this repo.
- `scripts/plot_hnsw_frontier.py`: loads `grid.json`, computes non-dominated cells on (p95_ms, recall@10), renders PNG + SVG with the full grid as muted-grey dots and the frontier in red. Matplotlib lazy-imported with "degrades to table-only" fallback (same pattern as `plot_latency.py`). Prints a recommended-defaults table — the lowest-p95 cell that clears a recall floor (default 0.95).
- Ran the real grid on 2000 vectors × 64 dims × 200 queries with seed 1: 36 cells, 14 on the Pareto frontier. Recommended defaults at recall ≥ 0.95: M=32, ef_construction=100, ef_search=128 → recall@10 = 0.998, p95 = 2.02 ms. Knee is clearly visible in the frontier plot around (0.5 ms, 88% recall). Committed `docs/hnsw/frontier.png` and `.svg`.
- 19 new tests: 9 in `tests/test_hnsw_sim.py` (construct, ingest, query shape, empty index, make_backend routing, idempotent close, parameter validation, ingest mismatch, monotone-in-ef_search recall) and 10 in `tests/test_hnsw_grid.py` (frontier filtering, single-cell frontier, recommended-defaults knee selection, no-floor return-None, end-to-end tiny grid, parametrized PNG+SVG render, empty-grid rejection). Full suite 53/53. Ruff lint+format clean.
- README "HNSW parameter tuning (#3)" subsection added under Benchmarks/Results with the embedded frontier plot, recommended defaults table, reproduce commands, and explicit honest framing about simulation vs. real engines (D-009 reference).

**Why this work, this session:** Issue #3 was one of two open `priority:med` issues. Picked it over #5 (cost-per-query) because cost numbers need real-engine instance pricing which isn't measurable in CI, while parameter tuning has a believable simulation path that produces real curves. The simulation backend also unblocks future iterations: when real engines are wired, the same grid/plot scripts run against them with `--backend`.

**Open questions / blockers:** Real-engine numbers wait for an operator's `make up SCALE=1m` + per-backend HNSW knob configuration. The grid script accepts a `--backend` arg, so the path is the same.

**Next session:** Loop to a different portfolio repo per the multi-issue session prompt. Remaining in this repo is #5 (cost per query), which is more naturally an operator-triggered run since it depends on real instance pricing.

## 2026-05-17 — Issue #5: Cost per query at each scale
**Duration:** ~40 min · **Branch:** `session/2026-05-17-2325-issue-5`

- Shipped `src/vector_bench/cost.py` — a dep-free, dataclass-based cost model. `InstancePrice` + `EbsGp3Price` + `PriceTable` for prices; `InfraSpec` for sizing; `monthly_cost()` (instance + storage + IOPS-above-3000 + throughput-above-125-MiB/s); `cost_per_query()` (monthly ÷ qps × 730 hours × 3600 s/month). Unknown instance types raise with the known list and a pointer to the operator override. The 730-hours-per-month constant matches AWS Cost Explorer's billing convention; pinning the constant keeps the table reproducible against AWS's own arithmetic.
- Shipped `src/vector_bench/prices.py` — the AWS us-east-1 public list-price snapshot dated 2026-05-17. Three instances (`m6i.large` $0.0960/hr, `r6i.xlarge` $0.2520/hr, `r6i.4xlarge` $1.0080/hr) covering the three Terraform tiers, plus gp3 EBS ($0.08/GB-mo, $0.005/IOPS-mo over 3000, $0.040/MiB·s-mo over 125). Every entry carries region, vcpus, memory_gib; the `PriceTable` carries `snapshot_date` + `source_url`. The README's bump procedure says: update prices, bump `SNAPSHOT_DATE`, refresh `docs/cost_per_query.md` via the script, commit together.
- Shipped `scripts/cost_table.py` — parses the per-tier sizing locals out of `terraform/envs/benchmark/main.tf` (focused regex; tolerates inline comments; refuses incomplete blocks), reads `throughput_qps` from `results/load/<run_id>/c001.json` per tier, runs each (tier, engine) through `cost_per_query()`, and writes `docs/cost_per_query.md` with the table + an assumptions block. The committed `--dry` mode uses `stub-10k`'s 1623.5 qps as a simulated stand-in across all three tiers and the table marks each row `(simulated)` so the doc never claims real-engine $/query at 10M/100M without real-engine data.
- Monthly costs at the committed Terraform sizing + AWS list: $74.08/mo (1m, m6i.large), $219.96/mo (10m, r6i.xlarge), $915.84/mo (100m, r6i.4xlarge). At 1623.5 qps amortized 24/7 that's $0.02 / $0.05 / $0.21 per million queries across the three tiers. Identical across the three engines per tier because they share the same Terraform-defined instance + EBS sizing; the README's writeup leads with that framing and explicitly calls out the 24/7-amortization caveat.
- 32 new tests in `tests/test_cost.py` (cost-math against fixture prices, IOPS + MiB/s surcharge thresholds, full-stack monthly cost, unknown-instance-type error path, `cost_per_query` divisor logic, seconds_per_month override, non-positive validation) and `tests/test_cost_table.py` (parser against the committed `main.tf`, throughput loader, `build_rows` against sample TF + the real TF, `render_markdown` includes every row + assumptions, `main()` round-trips against the committed repo state and reproduces the expected monthly costs). Suite total 83 passing. Ruff clean.
- Recorded D-010: cost model ships with a documented AWS us-east-1 list-price snapshot (dated + URL'd) and every callsite accepts a `PriceTable` override. Alternatives rejected: ship no defaults (table can't be regenerated by CI; operator wires prices every run), build pricing into the model code (snapshot date + source URL lose visibility), online price lookup (CI DNS flakes). Mirrors the llm-cost-optimizer D-003 posture.
- Public surface widened: `vector_bench` top-level now exports `cost_per_query`, `monthly_cost`, `InfraSpec`, `PriceTable`, `InstancePrice`, `EbsGp3Price`, `CostBreakdown`, `CostPerQuery`, `aws_us_east_1_snapshot`, `HOURS_PER_MONTH`, `SECONDS_PER_MONTH`, `UnknownInstanceTypeError`.

**Why this work, this session:** Issue #5 was the last `priority:med` open in this repo. The cost layer ties the other studies (#3 HNSW tuning, #4 latency under load) together into a story a client could cite — "at 10M scale, $0.05/M queries on a 24/7 sustained workload, list prices, here's the model if your contract differs." With it shipped, `vector-search-at-scale` hits its v0.1 bar (modulo the 60-second demo which still waits on real-engine bring-up).

**Open questions / blockers:** None. Real-engine throughput numbers at 10M / 100M require `make up` + the load harness; the script is wired for that — the operator points `--results-dir` at their real `results/load/<run_id>/` and the table regenerates against measured qps. CI keeps using `stub-10k` until the operator commits real numbers.

**Next session:** This repo has no more `priority:med` open. Loop to another portfolio repo.

## 2026-05-18 — Issue #5 (continuation): Unblock PR #10 fixture
**Duration:** ~12 min · **Branch:** `session/2026-05-17-2325-issue-5` · **PR:** [#10](https://github.com/jt-mchorse/vector-search-at-scale/pull/10) (awaiting CI re-run)

- The two failing cost-table tests on PR #10's CI were calling `scripts/cost_table.py` in `--dry` mode, which reads `results/load/stub-10k/c001.json` as the single-client throughput basis. The file existed locally on the author host but `results/` was excluded in `.gitignore`, so CI saw `FileNotFoundError` even though the local pre-flight passed.
- Re-included the stub-10k subdirectory in `.gitignore` (layer-by-layer because git can't re-include past a parent-excluded directory) and committed the four load-harness artifacts that the run emits. The pattern still excludes every other operator run — `git check-ignore results/hnsw-grid/x.json` confirms.
- `pytest -q` is 83/83 (was 79 passing, 2 failing).

**Why this work, this session:** Phase A auto-review left this PR commented with a clear blocker; the small fix gets a working PR over the merge line, same posture as the embedding-model-shootout lint fix earlier this session.

**Open questions / blockers:** None — pending CI re-run.

**Next session:** All in-flight PRs from earlier sessions are now unblocked (either merged, or pushed-fix awaiting CI). Loop to fresh repos: chunking-strategies-lab is next in §8 build sequence with zero open issues.

## 2026-05-19 — Issue #14: Fix PR #15 cross-platform CI flake
**Duration:** ~35 min · **Branch:** `session/2026-05-19-1526-issue-14` · **PR:** [#15](https://github.com/jt-mchorse/vector-search-at-scale/pull/15) (ready, re-running CI)

- PR #15's three snapshot tests were green on the author host (Mac ARM, Python 3.14) but red on Linux x86_64 CI (Python 3.11/3.12). Both pure-numpy, seed=1 — but cross-platform OpenBLAS variance in float32 dot products perturbs simulated `recall@10` by ~0.001–0.002, and the `min(p95_ms)` knee selection adds a microsecond-scale wall-clock criterion on top. Compounded: CI picked `(M=32, ef_construction=200, ef_search=128, recall=0.999)`, local picks `(32, 100, 128, 0.998)`.
- Redesigned the snapshot to lock what's actually stable across platforms: (1) literal README row anchor (no live grid, catches rewrites), (2) recall@10 at the README's exact parameter triple within `abs=5e-3` (was 5e-4, absorbs BLAS noise), (3) README's row sits in the Pareto-front family `{M=32, ef_search=128, recall ≥ 0.99}`. Dropped the `min(p95_ms)` selection entirely — wall-clock is the wrong axis for a snapshot.
- Tamper-verified each test: README cell mutation fires the row-anchor test; `EXPECTED_RECALL_AT_10 = 0.900` fires the recall-at-cell test with the live recall in the message; `RECOMMENDED_FAMILY_MIN_RECALL = 0.9999` fires the family-membership test.

**Why this work, this session:** Phase A's PR review pass left PR #15 commented as the only blocked PR; fixing it both closes issue #14 (which the PR addresses) and unblocks JT from a noisy CI signal. No new core decision — D-009 (HnswSimBackend is pure-numpy simulation) still governs.

**Open questions / blockers:** None — pushed; awaiting CI re-run.

**Next session:** Loop to another repo. vector-search-at-scale has zero `priority:high` and only one remaining `priority:low` (the 60-sec demo capture, #12), which is gated on real-engine bring-up.

## 2026-05-20 — Issue #16: lock vector_bench public surface
**Duration:** ~20 min · **Branch:** `session/2026-05-20-0336-issue-16`

- Added `tests/test_public_surface.py` (4 standalone + 1 dotted-path + 5 submodule anchors = 10 test items). First variant in the May 2026 pattern series to use the absolute-import AST filter (`module.startswith("vector_bench.")`); the prior five repos used relative imports (`level >= 1`). Six axes: semver, all-bound, all-matches-absolute, package-docstring (8 names from lines 5-9 of `__init__.py`), console-script `vector_bench.cli.main`, five submodule anchors.
- No `__version__` companion change — the package already publishes `__version__ = "0.0.1"` at `__init__.py:71`.
- Tamper-verified four axes: bad version, drop `"Workload"` from `__all__`, in-process delete of `cli.main` (proves the console-script entry-point is guarded), alias-rename `run_benchmark as run_benchmark_v2` (fires three axes simultaneously).
- Full suite 101/101 (was 91; +10 new).

**Why this work, this session:** Ninth strike of the portfolio-wide public-surface hygiene pattern. This repo was skipped during the original five-target sweep (DAY session report named it as already-handled via the `test_hnsw_recommended_defaults_snapshot.py` bug fix), but that bug fix was orthogonal — the public surface still wasn't locked. This PR closes that gap.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Continue the night-session loop into the remaining un-locked Python packages or pivot to a different hygiene surface.

## 2026-05-21 — Issue #12: 60-second demo capture script
**Duration:** ~22 min · **Branch:** `session/2026-05-21-1923-issue-12` · **PR:** #18

- Added `scripts/capture_demo.sh` driving the two surfaces from the README's Demo section: `vector-bench run --backend stub` (with `--force` and a per-run tempdir so re-records don't need cleanup) then `python scripts/cost_table.py --dry` followed by `sed -n '1,30p'` of the rendered file so the markdown table is on camera. `CAPTURE_PACE_SECONDS` honored (default 2, 0 for CI). `CAPTURE_DEMO_N` and `CAPTURE_DEMO_QUERIES` let the operator vary takes.
- Added `tests/test_capture_demo_smoke.py` (3 tests) that runs the script with `PACE=0` and asserts: vector-bench's JSON-output load-bearing keys (`mean_recall_at_k`, `query_latency` with p50/p95/p99 sub-keys, `run_id=demo-capture`, `top_k=10`); the cost table markdown header signature matches what `test_cost_table.py` locks separately; every tier × engine row (1m/10m/100m × pgvector/qdrant/weaviate) appears; script exists and is executable.
- Fixed the README Demo block's stale `--k 10` flag to the actual CLI's `--top-k 10` and added the required `--run-id` / `--results-dir`. The capture script forced the question of what the real invocation is and shipping a working capture while the README docs were broken would be silly. Added a paragraph pointing at the new capture script and smoke test. 104/104 tests pass, ruff clean.

**Why this work, this session:** Seventh repo to land the `scripts/capture_demo.sh` pattern this week. Issue #12 was the explicit owner of the README's "pending 60s demo" claim and was sitting at `priority:low` — closing it cleanly closes the last quality-bar gap in this repo's v0.1 story.

**Open questions / blockers:** None. The Terraform `make validate` third surface is deliberately out of scope; the smoke test can't assume Terraform is installed, and the capture script's epilogue points the operator at that command for local pre-record validation.

**Next session:** Continue the multi-issue loop on the remaining stale repos. python-async-llm-pipelines #14 is the next in §8 build order.

## 2026-05-22 — `vector-bench run` refuses concurrency > 1 (#19, D-011)

**Duration:** ~30 min. **Issue:** [#19](https://github.com/jt-mchorse/vector-search-at-scale/issues/19). **PR:** TBD.

The `run` subcommand accepted `--concurrency N` and propagated it through to `Workload`. The harness recorded the value on the output JSON. But `run_benchmark` executed queries serially in a tight loop — `workload.concurrency > 1` was silently ignored. A reader of the resulting JSON would assume the recorded `query_latency` percentiles reflected the recorded concurrency level. They did not. For a repo whose tagline is "the kind of doc you'd cite in an architecture review", a latency stat that lies about its concurrency was the credibility leak to close.

The fix mirrors the shape of `chunking-strategies-lab`'s D-011, closed earlier today: promote a documented-only constraint to runtime enforcement. `run_benchmark` now raises `ValueError` immediately when `workload.concurrency != 1`, with a message that names `run_under_load` (the concurrent entry point, D-008) and references D-011. The gate fires before the filesystem-existence check, so a misconfigured call doesn't leave behind a stale results path that traps a future retry. The CLI's `--concurrency` help text on the `run` subcommand is reworded to say "reserved; values > 1 are refused — use `vector-bench load` for concurrency studies". The README's Benchmark-harness section gets a one-paragraph note explaining the split.

Why prioritized: this was the third post-v0.1 silent-numerical-bug fix today (after embedding-model-shootout #17 word-bigrams and chunking-strategies-lab #19 late-chunking embedder consistency). Closing them in sequence is bracing the portfolio against exactly the failure mode the handoff §10 spends its longest rule on: "do not invent benchmark numbers". A stat that's silently wrong is functionally identical to a fabricated one. Open questions / followups: none. An explicit `allow_misreport=True` opt-out can be wired up later if a curious caller wants it, but YAGNI.

## 2026-05-22 — Issue #21: architecture doc reflects all three shipped layers, not the Terraform-PR-only pre-shipping state

**Duration:** ~25 min. **Issue:** [#21](https://github.com/jt-mchorse/vector-search-at-scale/issues/21). **PR:** [#22](https://github.com/jt-mchorse/vector-search-at-scale/pull/22).

`docs/architecture.md` was committed alongside the Terraform PR (issue #1) and never reframed when the harness (#2), HNSW tuning (#3), latency-under-load (#4), and cost-per-query (#5) shipped. The L3–4 prose still said "This PR (issue #1) ships the bottom one. The harness (issue #2) and the per-axis studies (issues #3, #4, #5) plug into the same VPC and the same set of three backends" — `this PR` framing left over from the first commit, factually wrong for the next four shipped layers. The mermaid `BENCH` node was tagged "future · issue #2" while `src/vector_bench/`, `scripts/{hnsw_grid,plot_latency,cost_table}.py`, and the result JSONs under `docs/{benchmarks,cost_per_query,hnsw}` had been on disk and exercised by CI for months. Three of the section headers (`Layer 1 — Infra (this PR · issue #1)`, `Layer 2 — Benchmark harness (issue #2 · pending)`, `Layer 3 — Per-axis studies (issues #3, #4, #5 · pending)`) each carried a pre-shipping label. Root README was already correct (locked by `tests/test_readme_snapshot.py` + `tests/test_hnsw_recommended_defaults_snapshot.py`); only `docs/architecture.md` lagged.

Rewrote the doc to a steady-state pipeline view. The mermaid diagram gains a two-class legend: `shipped` (green) for nodes that run in code today, `opkey` (yellow) for nodes that are wired end-to-end but require operator-supplied AWS credit (the three EC2 instances). The BENCH node becomes green with the harness annotation `(#2)`. Each layer's header drops its pre-shipping label. Layer 2's `vector-bench run` bullet now documents the D-011 runtime gate (refuses `--concurrency > 1`; use `vector-bench load` instead) inline where a reader of the architecture doc would actually look for it. Added "What's still operator-supplied" naming exactly what genuinely needs operator action (`terraform apply` + AWS credit; the captured 60-second walkthrough binary) and a "Where to look next" footer enumerating each layer's code + test files, parallel to the embedding-model-shootout and chunking-strategies-lab architecture-doc shape.

Lock-against-drift: `tests/test_architecture_doc.py` is the Python sister of the architecture-doc lock that landed earlier in the session in `embedding-model-shootout` PR #20 and of the JS variants in `mcp-server-cookbook`, `nextjs-streaming-ai-patterns`, and `ai-app-integration-tests`. Three invariants: every backtick-quoted `src/vector_bench/...`, `scripts/...`, `terraform/...`, `results/...`, `docs/...`, `tests/...`, or `Makefile` token resolves on disk (placeholder shapes containing `<...>` or `{...}` are skipped, since they document a template rather than a literal path); every issue in `KNOWN_SHIPPED_ISSUES = (1, 2, 3, 4, 5, 14, 16)` is referenced at least once (#11 README pivot, #12 operator artifact, and #19 runtime gate are intentionally excluded — each is documented elsewhere); banned phrases (`this pr`, `· pending`, `· future`, `(unfiled)`, `to-be-filed`) are absent. Three belt-and-braces hard-pin tests lock `BANNED_PHRASES`, `KNOWN_SHIPPED_ISSUES`, and `RESOLVABLE_PREFIXES` to their exact contents. Tamper-verified three ways: each axis fires with the specific drift quoted. Full suite 115/115 (was 108; +7 new). `ruff check . && ruff format --check .` clean.

Thirteenth post-v0.1 drift fix in the portfolio pattern, fourth architecture-doc lock test in this session. The portfolio now has seven repos with an architecture-doc lock test (the four from this session plus three earlier).

**Why this work, this session:** Loop iteration in a day session. Three architecture-doc fixes already landed today across other repos with the same shape (`nextjs` #18, `ai-app` #18, `mcp-cookbook` #22, `emb-shootout` #19). Issue #21 was filed mid-session as `priority:med` then closed in the same session per the session prompt's loop protocol.

**Open questions / blockers:** None — PR opened ready for review.

**Next session:** Loop forward if pace allows; `prompt-regression-suite` or `llm-eval-harness` are candidates if their `docs/architecture.md` (where present) has similar drift. Otherwise wrap session within the cap.

## 2026-05-23 — Architecture-doc active-decision-range axis + 9-decision backfill (#23)

**Duration:** ~22 min. **Issue:** [#23](https://github.com/jt-mchorse/vector-search-at-scale/issues/23). **PR:** [#24](https://github.com/jt-mchorse/vector-search-at-scale/pull/24).

Seventh of twelve repos to ship the active-decision-range upper-bound axis on its architecture-doc lock (sister to `llm-eval-harness` PR #32 and `embedding-model-shootout` PR #22 earlier today, plus four repos this week). Of 11 active D-NNN entries in `MEMORY/core_decisions_ai.md`, **only D-011 was cited** in `docs/architecture.md` before this PR — D-002 through D-010 were all silently missing despite governing every load-bearing posture choice in the substrate. Backfilled inline at the layer each governs: D-002 single-AZ + D-003 Weaviate-OSS + D-004 single-node-pinned-tags (Layer 1), D-005 Backend Protocol + D-006 stub-recall=1 + D-007 one-JSON-per-run + D-008 ThreadPoolExecutor-not-k6 + D-009 hnsw_sim-pure-numpy (Layer 2), D-010 AWS us-east-1 PriceTable (Layer 3). Tamper-verified three axes.

**Why this work, this session:** Third issue in today's multi-issue loop after `llm-eval-harness` PR #32 and `embedding-model-shootout` PR #22. Vector-search-at-scale had the **largest backfill gap** in the portfolio so far for this pattern — 9 uncited active decisions in a doc that should be the canonical layer-by-layer reference.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Apply same pattern to `prompt-regression-suite` and `agent-orchestration-platform` (last two arch-doc tests lacking the D-axis).

## 2026-05-24 — Issue #25: `cost_table.py` --dry/--no-dry + --load-results

**Duration:** ~30 min. **Issue:** [#25](https://github.com/jt-mchorse/vector-search-at-scale/issues/25). **Branch:** `session/2026-05-24-0349-issue-25`.

`scripts/cost_table.py` shipped a `--dry` flag the rest of the script never read, and its docstring promised a `--load-results PATH` per-tier flag that didn't exist on the parser at all. Every tier row in the rendered `docs/cost_per_query.md` was hardcoded `(simulated)` regardless of inputs — the docstring's clear intent (real vs simulated marker per tier) wasn't implemented.

Fixed in two parts. `--dry` now uses `argparse.BooleanOptionalAction` (default True); `--dry` labels non-overridden rows `(simulated)` and `--no-dry` drops the marker. New `--load-results TIER=PATH` (repeatable) per-tier override reads that tier's `c001.json` from the override dir and labels the row `(real)` regardless of `--dry`. Manual tier validation against `SCALE_TIERS` so unknown tier exits 2 with the inventory on stderr; malformed entries (missing `=`, empty path) likewise exit 2.

Five new tests cover the per-row simulated marker under default `--dry`, `--no-dry` dropping the marker from rows, the override happy path (one tier real + others stay simulated), the unknown-tier exit-2 stderr-inventory path, and the malformed-entry exit-2 path. A small `_table_row_lines` test helper filters the rendered markdown to per-tier rows via substring (the explanatory prose paragraph also mentions `(simulated)` as documentation; the helper avoids false positives). The existing snapshot tests pass unchanged — default `--dry` output is byte-identical to the prior committed `docs/cost_per_query.md`.

The docstring's Modes section was rewritten to match the implementation. Same shape as `llm-cost-optimizer` #30 earlier this session (revived an unreachable real-API guard), just with a richer surface — per-tier overrides instead of just a flag flip.

**Why this work, this session:** Seventh issue in the night-session multi-issue loop. First non-pure-parity fix tonight — this closed an actual doc/impl mismatch (docstring lied about `--load-results`), not just added a flag.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue to build-sequence #8 (`python-async-llm-pipelines`).

## 2026-05-25 — Issue #27: operator-supplied dataclasses validate fields in __post_init__
**Duration:** ~20 min · **Branch:** `session/2026-05-24-issue-27`

- Three frozen dataclasses in `src/vector_bench/cost.py` (`InstancePrice`, `EbsGp3Price`, `InfraSpec`) accepted negative rates, negative counts, and empty strings without raising. A negative `usd_per_hour` flowed through `monthly_cost` at line 194 (`instance.usd_per_hour * HOURS_PER_MONTH`) and silently inverted the sign of `total_usd_month` — the published `docs/costs.md` would have shown the vector DB **paying the operator** to run. The `max(0, ...)` clamps at lines 196 and 198 made the harm worse for `provisioned_iops` and `provisioned_throughput_mibps`: a negative input silently rounds to zero, omitting a real cost line.
- Added `__post_init__` on each of the three dataclasses raising `ValueError(f"{field} ...")` with the offending field named and the violated bound shown. Zero accepted on rate fields (free-tier / test fixture is meaningful). Source comments document the D-010 anchor and the `max(0, ...)` clamp interaction.
- Twenty new collected cases in `tests/test_cost.py` under a `#27` block, plus three `_valid_x_kwargs()` test helpers that centralize the fixtures so each negative test only mutates the field under test. Covers: 5 InstancePrice numeric × bad-value, 2 InstancePrice empty-string, 3 EbsGp3Price rate × bad-value, 2 EbsGp3Price baseline × bad-value, 1 EbsGp3Price empty-region, 3 InfraSpec numeric × bad-value, 3 InfraSpec empty-string, plus one inclusive-zero acceptance test across all three dataclasses. Full suite 143/143 (was 123 after #25).

**Why this work, this session:** Direct mirror of three sister fixes shipped today: `llm-cost-optimizer` #34 PR #35 (`ModelPricing.__post_init__`), `rag-production-kit` #36 PR #37 (`ModelPrice.__post_init__`), `embedding-model-shootout` #29 PR #30 (`SweepResult.__post_init__`). All four cost-aware repos in the portfolio now defend their published cost dashboards consistently. D-010 anchors the contract — it already mirrored `llm-cost-optimizer` D-003's "unknown raises" posture; this extends it to "negative raises" on the rate fields.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Sixth Phase B+C target of today's 180-min day session. Build sequence #8 (`python-async-llm-pipelines`) is the natural next pickup if time remains before the 15-min cleanup buffer.

## 2026-05-25 — Issue #29: Workload and recall_at_k isinstance(int) guards
**Duration:** ~25 min · **Branch:** `session/2026-05-24-issue-29`

- Two existing sign-only checks accepted non-int (float, NaN, +Infinity, bool, str). `Workload.__post_init__` looped five integer-typed count fields (`n_vectors`, `dim`, `n_queries`, `top_k`, `concurrency`) with `<= 0` comparison — NaN passes (NaN comparisons always false), fractional silently truncates via `range(int(x))` in the load loop, bool subclasses int and flattens operator intent. `recall_at_k(k)` had the same sign-only shape; non-int k silently miscounts via set/list slicing.
- Tightened both to require `isinstance(x, int)` (bool excluded explicitly since Python's bool subclasses int and a count field's operator intent is never a boolean). Workload keeps the existing per-field "must be positive" message; the new isinstance check fires with "must be an int" before reaching it. `recall_at_k` message tightened from "must be positive" to "must be a positive integer"; one pre-existing test pinning the old message updated in place.
- 26 new parametrized tests in `tests/test_harness.py` under a `#29` block: `field × bad_value` matrix for the five Workload fields (5 × 5 = 25 cases) + boundary acceptance regression; per-bad-value rejection for `recall_at_k`. Test count 173.

**Why this work, this session:** Eleventh Phase B+C target in the 360-min night session. Second PR in vector-search-at-scale tonight; the first was via the Phase A fixup-merge of #28 (cost dataclass `__post_init__` sign-only validation). The two together cover both the benchmark surface and the cost surface.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop. Remaining unvisited-tonight-for-second-iteration: `python-async-llm-pipelines`. After that, all twelve repos will have received at least one Phase B+C iteration tonight (or have a second one).

## 2026-05-26 — Issue #31: HnswSimBackend completes the #29 sweep
**Duration:** ~25 min · **Branch:** `session/2026-05-25-2300-issue-31`

- `HnswSimBackend.__post_init__` at `src/vector_bench/backends/hnsw_sim.py:69-76` was the only remaining sign-only `<= 0` construction site in `src/vector_bench/` after #29's `Workload` + `recall_at_k` sweep. Tightened M / ef_construction / ef_search with `isinstance(value, int) + reject bool` above the existing `<= 0` check, inside the existing field-loop — adds one condition per iteration, no new branches in the file structure.
- Closed five silent failure modes — most importantly the worst-harm-class one: `M=True` silently bound `self.M = True`, and `topk_local = argsort(-sims)[:self.M]` returned 1 neighbor instead of 16. **Recall silently collapsed; benchmark numbers looked fine but were wrong** — exactly the failure mode this repo exists to defend against. Also closed: `M=1.5` / `M=16.0` (silently bound, `[:1.5]` raised `TypeError` deep in ingest), `M=NaN/Inf` (silently bound, opaque numpy errors at query time), `ef_construction=True` (silently set `sample_size=1` per row → recall terrible, no error), `ef_search=True` (silently capped beam search frontier).
- Three new parametrize blocks (one per field) over the existing `_BAD_INT = [1.5, NaN, +Inf, True, "16"]` shape from `tests/test_harness.py`, plus an acceptance pin over `[1, 8, 16, 32, 64]`. Added `# noqa: SIM300` to three acceptance asserts because ruff's Yoda-condition rule treats the `good` parametrize parameter name as a constant (codebase otherwise uses the standard `attr == value` shape). 20 new collected cases; full suite 173 → 193. Ruff clean.

**Why this work, this session:** Fourth Phase B+C target in the 360-min night session, continuing the portfolio-wide validation sweep. Picked via build-sequence #7 among repos with un-swept constructors after `prompt-regression-suite#38` (#2) and `chunking-strategies-lab#32` (#3).

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop. `python-async-llm-pipelines` (build #8) had only one Phase A fixup PR today and may have un-swept sites in its async core / benchmark dataclasses.

## 2026-05-26 — Issue #33: Atomic writes — last repo, completes portfolio 12-of-12 saturation
**Duration:** ~22 min · **Branch:** `session/2026-05-26-1950-issue-33`

Five production sites used `Path.write_text`: load.py's per-cell loop (most blast-radius-y — partial state across cell files breaks the matrix-load reader silently) + the top-level matrix.json, harness.py's per-backend result JSON, scripts/hnsw_grid.py, and scripts/cost_table.py (renders into the README's "Cost analysis" section). New `vector_bench/io_utils.py` matches the portfolio standard; all five sites routed; 6 unit + 2 integration tests added. D-012 codifies the placement. Full suite 193 → 201.

**Why this work, this session:** Sixth and final Phase B issue of today's DAY session. Completes the 2026-05-26 portfolio atomic-write arc at 12 of 12 repos: nextjs-streaming-ai-patterns has no on-disk write paths to harden, so every repo in the portfolio that emits artifacts now does so atomically.

**Open questions / blockers:** none.

**Next session:** Portfolio atomic-write arc is saturated. Future sessions should pivot to a different harm class (input-trust on external API responses, resource leaks on error paths, test-determinism guarantees) or to higher-level work (the operator-supplied 60-second demo capture remaining on three repos: llm-cost-optimizer#18, nextjs-streaming-ai-patterns, ai-app-integration-tests).

## 2026-05-26 — Issue #35: README decision-range upper-bound lock
**Duration:** ~6 min · **Branch:** `session/2026-05-26-2330-issue-35`

- Added `tests/test_readme_decision_range.py`.
- Added `D-002…D-012` citation under `## Architecture`.

**Why this work, this session:** Propagation 6 of 10 of the cross-portfolio drift class.

**Open questions / blockers:** none.
**Next session:** Continue to python-async-llm-pipelines.

## 2026-05-27 — Issue #37: CONTRIBUTING.md cadence-wording propagation
**Duration:** ~3 min · **PR:** #38

- Replaced pre-D-008 `~60-minute session cap` line with D-008 (180/360 min, multi-issue loop) and D-004 (Phase A PR auto-merge) wording, matching the bootstrap template post-portfolio-ops#3.

**Why this work, this session:** Iteration in the autonomous NIGHT session propagation arc for portfolio-ops#3.

**Open questions / blockers:** none.

**Next session:** continue portfolio propagation.

## 2026-06-02 — Issue #39: Observability-parity to_dict() + dump_*_json wrappers
**Duration:** ~30 min · **Branch:** `session/2026-06-02-0313-issue-39`

- Replaced `dataclasses.asdict(self)` with explicit field-by-field `.to_dict()` methods on five dataclasses: `Workload` (6 fields), `LatencyStats` (4 fields), `BenchmarkResult` (11 fields), `LoadCell` (10 fields), `LoadMatrix` (4 fields). Each pinned by a `sorted(d.keys()) == [...]` test so a future internal-only field can't silently leak into the output JSON consumed by `scripts/plot_hnsw_frontier.py`, `scripts/plot_latency.py`, and `scripts/cost_table.py`. Existing `.to_json()` methods kept as thin delegates so `cli.py` and downstream callers don't churn.
- Added package-level `dump_benchmark_json(path, *, result, force=False)` in `harness.py` and `dump_load_matrix_json(out_dir, *, matrix, force=False)` in `load.py`. Both pull the inline `force`-check + `json.dumps` + `atomic_write_text` triples out of `run_benchmark` / `run_under_load`. The runners call the wrappers internally (single source of truth for the file-writing logic) and pre-flight the `force=False` collision before paying workload cost. Honors D-007 idempotency + D-012 atomic_write_text routing without a new decision.
- Dropped the no-longer-needed `_json_default` fallback handler in `load.py` — `to_dict()` returns native JSON types only, so `json.dumps` doesn't need a `default=` arm. One less surface for downstream readers to reason about.
- Extended the public surface: `LoadCell`, `LoadMatrix`, `dump_benchmark_json`, `dump_load_matrix_json`, `run_under_load` added to `vector_bench/__init__.py` top-level imports and `__all__`. `tests/test_public_surface.py` `SUBMODULE_ANCHORS` extended with the `load` submodule anchored by `run_under_load`. Arch-doc lock `KNOWN_SHIPPED_ISSUES` extended to include `#39` (both the module constant and the hard-pin test).
- Test suite grew from 217 → 240 cases (23 new): 4 `Workload.to_dict`, 2 `LatencyStats.to_dict`, 4 `BenchmarkResult.to_dict` (incl. shallow-copy of `extra`), 4 `dump_benchmark_json` (round-trip, refuse-overwrite, force, monkeypatch routing proof), 2 `LoadCell.to_dict`, 2 `LoadMatrix.to_dict`, 5 `dump_load_matrix_json`. Arch-doc lock caught my first draft (the new doc section quoted banned phrase "this PR" — corrected to "with #39 landed"), validating the lock pre-merge.

**Why this work, this session:** Iteration 1 of the night session loop. `vector-search-at-scale` was the last Python repo in the portfolio still serving JSON shapes via bare `dataclasses.asdict`, the same gap closed today across `python-async-llm-pipelines` (#45), `rag-production-kit` (#51), and `llm-cost-optimizer` (#51 + #53). Closing it here saturates the observability-parity arc across all four Python JSON-writing repos.

**Open questions / blockers:** none — ready for review.

**Next session:** Continue the night-session multi-repo loop. Remaining untouched-since-2026-05-27 candidates: `mcp-server-cookbook` (TS), `nextjs-streaming-ai-patterns`, `ai-app-integration-tests`. Each may have observability or validate parity opportunities; TS variant of the dump_*_json pattern is the natural extension.

## 2026-06-17 — Issue #41: Workflow YAML-parseability lock
**Duration:** ~7 min · **Branch:** `session/2026-06-17-1924-issue-41`

Added `tests/test_workflows_yaml_parseable.py` (3 tests for `ci.yml`)
and pulled `pyyaml>=6.0` into `dev` extras.

**Why this work, this session:** Eighth hop of the `portfolio-ops#30`
propagation arc.

**Open questions / blockers:** none — PR #42 open.

**Next session:** continue propagation to the remaining 4 repos.

## 2026-06-18 — Issue #43: timeout-minutes guard + lock test
**Duration:** ~15 min · **Branch:** `session/2026-06-18-0326-issue-43`

- Added `timeout-minutes` to every job in `ci.yml`: 15 for `fmt`,
  `shellcheck`, `python`, `memory-check`; 20 for `validate` (terraform
  init across every module + env on a cold provider cache).
- Added `tests/test_workflows_timeout_minutes.py` — 16 new tests
  (1 smoke + 5 jobs × 3 parametrized invariants).

**Why this work, this session:** sixth hop in the portfolio-wide
timeout-minutes propagation arc started by `llm-eval-harness` #63.

**Open questions / blockers:** none. When the 1M/10M/100M benchmark
suites from handoff §2 land, the policy ceiling should be revisited.

**Next session:** continue propagation. Remaining repos with findings:
python-async-llm-pipelines, agent-orchestration-platform (TS),
mcp-server-cookbook (TS), ai-app-integration-tests (TS), portfolio-ops.

## 2026-06-18 — Issue #45: concurrency guard + lock test
**Duration:** ~8 min · **Branch:** `session/2026-06-18-1530-issue-45`

- Added top-level `concurrency:` to `ci.yml`.
- Copied lock test; docstring origin updated.

**Why this work, this session:** eighth per-repo hop in the
concurrency-lock arc.

**Open questions / blockers:** none. Test count 238 → 245.

**Next session:** continue propagation to remaining 4 repos.

## 2026-06-22 — Issue #47: run_under_load — measure wall-clock throughput
**Duration:** ~30 min · **Branch:** `session/2026-06-22-1924-issue-47`

- Found via a Phase A Explore-subagent sweep over the core package (harness/load/cost/prices/hnsw_sim/stub/io_utils/cli/scripts) — picked because vector-search-at-scale was >36h stale at build-sequence position 7. `run_under_load` computed `throughput_qps` as `n_queries / (sum(latencies)/c)`: dividing the *sum* of overlapping per-query service times by the concurrency bakes in perfect linear scaling, so the QPS column grew with `c` by construction even for a backend that gains nothing — and could report a throughput above the backend's physical serialization ceiling. Same "silent numerical quality bug" class as D-011.
- Fix: the harness already runs the queries concurrently for real, so measure the query phase's wall-clock and use the canonical `throughput_qps = n_queries / wall_clock_s`. Dropped the now-dead `max(c, 1)`. Latency stats, per-cell JSON, and idempotency untouched.
- Demonstration: a lock-serialized 5 ms backend is physically capped at ~200 QPS; pre-fix the formula reported 297 QPS at concurrency 16. Added a property-invariant test asserting reported throughput stays at/below the serialization ceiling. Verified it fails pre-fix, passes post-fix. Full suite green, ruff clean. PR #48 ready.

**Why this work, this session:** the repo had zero open issues; a dogfood sweep surfaced a real benchmark-number correctness bug (physically-impossible reported QPS) — strictly higher value than a synthetic fill.

**Open questions / blockers:** none.

**Next session:** the throughput number is now measured rather than assumed. A possible follow-on (deferred, not filed): separating per-query *service* time from *queue wait* in `_execute_at_concurrency`, which would let latency stats under load distinguish the two — only worth it if a future session needs substantive work here.

## 2026-06-23 — Issue #49: latency chart plotted cells in stored (unsorted) order
**Duration:** ~20 min · **Branch:** `session/2026-06-23-0341-issue-49`

- Fixed a misleading-chart bug in `scripts/plot_latency.py`. It built the p50/p95/p99 line series from `m.cells` in stored order and plotted them on a log x-axis. Cells are persisted in `--concurrency` input order, so a non-ascending list (e.g. `100,10,1`) drew a backtracking zig-zag, even though `render_table` (which sorts) produced a correct table from the same matrix.
- Sorted cells ascending by concurrency in `_load_matrix`, canonicalizing the matrix for the plot path. Added the script's first test (`tests/test_plot_latency.py`) using `importlib` + the real serializer. Red pre-fix, green post-fix. Suite 246 → 247, ruff clean.

**Why this work, this session:** found by the night session's Phase A dogfood wave; a real, uncovered defect on a documented entry point. Lower severity (chart cosmetics — the data and table were always correct), but a clean fix with a unit test.

**Open questions / blockers:** none.

**Next session:** chart styling/axis-label polish left out of scope.

---
## 2026-06-23 — Issue #51: cost_per_query accepted NaN/inf throughput
**Duration:** ~15 min · **Branch:** `session/2026-06-23-0412-issue-51`

- Fixed a non-finite-input gap in `cost_per_query`. The `<=0` guard let NaN and +inf through (both compare False to `<= 0`), so a nan throughput produced `usd_per_query=nan` and an inf throughput a fabricated `$0.00/query`. `run_under_load` emits inf throughput when query time rounds to 0, which round-trips through JSON into this public API and `scripts/cost_table.py`.
- Added a `math.isfinite` check (message keeps the "must be positive" substring). Parametrized nan/inf/-inf rejection test. Red pre-fix, green post-fix. Suite 248 → 249, ruff clean. Completes the finiteness-guard arc (#27/#29/#31).

**Why this work, this session:** found by a different-angle second pass in the night session's Phase A dogfood wave; a real silent-garbage-cost bug reachable through the documented CLI → cost_table pipeline.

**Open questions / blockers:** none.

**Next session:** `seconds_per_month` shares the `<=0` shape but is a fixed constant, never reachably non-finite; left out of scope.

---
## 2026-06-25 — Issue #53: non-finite prices poisoned the cost table at the construction seam
**Duration:** ~30 min · **Branch:** `session/2026-06-25-1519-issue-53`

- `InstancePrice` and `EbsGp3Price` validated their float rate fields with sign-only checks (`value < 0.0`) added in #27. Since `nan < 0.0` and `float("inf") < 0.0` are both False, a non-finite `usd_per_hour` / `memory_gib` / EBS rate slipped past construction, flowed through `monthly_cost()` into `CostBreakdown.total_usd_month`, and out of `cost_per_query()` as a fabricated `nan` / `$0.00` (or `Inf`) row in the published `docs/cost_per_query.md` — with no diagnostic.
- Widened the float-rate guards to `math.isfinite(...) or value < 0.0` (message unified to `"<field> must be a finite number >= 0.0"`), mirroring the downstream `cost_per_query` qps guard (#51) and the sibling `llm-cost-optimizer.pricing` finiteness sweep (#71). Integer fields stay on the sign-only check (ints can't be non-finite). 15 new tests, red-without / green-with, suite 250 → 265, ruff clean. Purely a rejection-widening — no valid price changed, so the cost-table snapshot is untouched.

**Why this work, this session:** vector-search-at-scale was the earliest repo in build sequence among those >36h stale (priority tier all fresh after the llm-cost-optimizer work this run; mcp-server-cookbook's #54/#55 are human-blocked decision-revisit, skipped per D-007). The construction-seam finiteness gap was the un-closed half of the repo's own defensive-validation arc.

**Open questions / blockers:** none.

**Next session:** `InfraSpec` int fields and the EBS baselines are int-typed and can't be non-finite, so no parallel guard is needed there; the finiteness arc on this cost model is now complete across both the construction seams and `cost_per_query`.

## 2026-06-26 — Issue #55: BenchmarkResult finiteness guard + no invalid-JSON Infinity
**Duration:** ~25 min · **Branch:** session/2026-06-26-0331-issue-55

- `run_benchmark` fabricated `ingest_rows_per_sec=float("inf")` on a 0-second ingest, which `dump_benchmark_json` serialized (json.dumps default `allow_nan=True`) as the bare token `Infinity` — invalid JSON that strict parsers reject, and a fabricated number (handoff §10). `BenchmarkResult` was the one result dataclass without a `__post_init__`, unlike `Workload`/`InstancePrice`/`cost_per_query`.
- Replaced the `inf` fabrication with a fail-loud guard at the measurement site (non-positive `ingest_seconds` → clear `ValueError`), and added a `BenchmarkResult.__post_init__` rejecting non-finite/out-of-range floats. 19 tests incl. a strict `json.loads` round-trip proving no `Infinity`/`NaN` token.

**Why this work, this session:** Surfaced by a Phase A dogfood Explore agent, hand-verified; lower reachability than the rag #86 sibling so filed priority:med. Closes a latent output-integrity gap (sibling of rag #80).

**Open questions / blockers:** none. `load.py`'s `LoadCell`/matrix dataclasses may share the missing-guard pattern — deferred follow-up.

**Next session:** harness output is now finiteness-guarded; consider the load.py matrix dataclasses next time in this repo.

## 2026-06-26 — Issue #59: LatencyStats finiteness guard (the nested dataclass #55 missed)
**Duration:** ~20 min · **Branch:** `session/2026-06-26-2053-issue-59`

- `#55` added a finiteness/range guard to `BenchmarkResult` because a non-finite field reaches `dump_benchmark_json`'s `json.dumps` (default `allow_nan=True`) and serializes as the invalid-JSON token `NaN`/`Infinity`. But `BenchmarkResult.query_latency` is a nested `LatencyStats` (`p50/p95/p99/max_ms`) — a public, frozen, directly-constructible dataclass with no `__post_init__`. #55 guarded the parent's direct numerics but not this nested sibling, so a non-finite/negative latency flows straight through to the dump. Reproduced: `LatencyStats(p95_ms=nan, p99_ms=inf, max_ms=-5)` constructs and dumps `{"p95_ms": NaN, "p99_ms": Infinity, ...}`, which a strict parser rejects.
- Added `LatencyStats.__post_init__` rejecting non-finite/negative fields, same message shape as `BenchmarkResult` (#55), `Workload` (#29), the cost dataclasses (#53), and `LoadCell`. The normal `perf_counter`-driven path is unaffected. New `TestLatencyStatsFinitenessGuard` (valid dumps through the strict parser, per-field rejection, zero accepted). Suite → 313 passed, ruff clean.

**Why this work, this session:** fifth issue of a multi-issue DAY run; a night-session lead flagged a `BenchmarkResult` gap that turned out already closed by #55 — but reading #55's own comment surfaced that it missed the nested `LatencyStats`, completing that finiteness-guard arc.

**Open questions / blockers:** none.

**Next session:** a percentile-monotonicity invariant (`p50 <= p95 <= p99 <= max`) on `LatencyStats` is the next candidate if a stronger result-integrity guard is wanted — deliberately out of scope here (separate from JSON validity).

## 2026-06-27 — Issue #61: HNSW-sim recall decreases in M (inverted contract)
**Duration:** ~25 min · **Branch:** `session/2026-06-27-0010-issue-61`

- `HnswSimBackend.query` capped beam-search iterations at `ef // M` — inversely proportional to M. Because a denser graph (higher M) got fewer expansion hops, recall *fell* as M rose (mean recall@10 at ef_search=20: M=4 0.61, M=8 0.47), contradicting the docstring ("Higher M = denser graph = better recall at small ef_search") and the HNSW-paper curve shape the module cites.
- Fixed by bounding iterations on `ef_search` alone (`max(2, ef // 4)`) — still worst-case linear in ef_search but no longer throttled by graph density. Recall is now non-decreasing in M (0.61 → 0.89 → 0.98 → 1.0) and ef_search-monotonicity is preserved. Added an M-monotonicity regression test (the existing one only swept ef_search). Suite 313 → 314, ruff check clean.

**Why this work, this session:** seventh issue of a multi-issue DAY run. embedding-model-shootout dogfood came back clean (healthy repo, no fabricated work), so I fell through to vector-search-at-scale and filed #61 from a reproduced finding.

**Open questions / blockers:** process slip — I coded before filing the issue here, then filed #61 and corrected the guessed `#59` refs in the code/test; for future issues, file first then code. Note: this repo's Python CI is `ruff check src/ tests/` only (no `ruff format --check`; the `fmt` job is `terraform fmt`), so a pre-existing `test_harness.py` format discrepancy is not CI-gated. Two runners-up unfiled: `query()` shares one RNG across ingest + every query (per-query output depends on prior query count), and the docstring's "ef_search ≥ n_vectors → recall 1.0" exactness claim isn't enforced for sparse graphs.

**Next session:** consider the shared-RNG-per-query determinism issue (a query's result shouldn't depend on how many queries ran before it).

## 2026-06-27 — Issue #63: weaviate adapter fabricated a perfect similarity for missing metadata
**Duration:** ~20 min · **Branch:** `session/2026-06-27-0452-issue-63`

- `WeaviateBackend.query` used `distance = obj.metadata.distance if obj.metadata is not None else 0.0`, so a result object with absent distance metadata produced `similarity = 1.0 - 0.0 = 1.0` — the best-possible score, silently ranking a metadata-less result as the top hit. It was the only score-fabrication path among the four backends and violates the repo's no-fabricated-numbers invariant (handoff §10). Low severity (both consumers use only the returned order and discard the score, so recall is unaffected), and the adapter was entirely untested.
- Fixed by raising `BackendError` when `obj.metadata is None or obj.metadata.distance is None` — fail loud instead of inventing a score. Added the first `tests/test_weaviate_backend.py` (fake client injected via `object.__new__`): happy-path distance→similarity + order, and both missing-metadata paths raising. Suite 314 → 317, ruff clean.

**Why this work, this session:** sixteenth issue of a multi-issue NIGHT run; a second-pass dogfood hardening fix aligning the weaviate adapter with the other three backends' fail-loud posture.

**Open questions / blockers:** none.

**Next session:** all four backends now refuse to fabricate a score; a missing/None `orig_id` guard remains out of scope.

## 2026-06-27 — Issue #65: hnsw-sim per-query recall depended on issue order
**Duration:** ~25 min · **Branch:** `session/2026-06-27-1540-issue-65`

- `HnswSimBackend.query` drew beam-search entry points from the shared, stateful `self._rng` (built in `__post_init__`, advanced by `ingest` and every prior query), so a query's entry points — and its recall/latency — depended on how many queries ran before it. That contradicts the module's "pinned so the grid is reproducible" contract and makes the threaded `run_under_load` path racy. On a 300-vec/24-dim workload the same query returned a different top-10 (recall 0.9 vs 1.0) purely based on call order.
- Fixed by deriving a per-query RNG from `(seed, query-vector bytes)` via `SeedSequence`; `ingest` keeps using `self._rng`. Added an order-independence test on a workload that actually manifests the bug, a root-cause guard that `query()` doesn't advance `self._rng`, and a same-seed cross-backend agreement test.

**Why this work, this session:** fourth find of a multi-issue DAY run; the previously-unfiled shared-RNG runner-up flagged in earlier memory, now reproduced and fixed.

**Open questions / blockers:** none. A gotcha worth remembering: the first order-test used `tiny_workload` and passed on the buggy code too (beam converged regardless of entry points) — the negative check caught it; switched to a larger discriminating workload + a state-based root-cause guard.

**Next session:** all backends fail-loud and reproducible; consider whether `run_under_load` warrants its own determinism test now that the per-query RNG removes the shared-state race.

## 2026-06-29 — Issue #67: stale cost-artifact doc refs + README test count
**Duration:** ~13 min · **Branch:** `session/2026-06-29-0347-stale-doc-refs`

- `io_utils.py` and `test_io_utils_atomic_write.py` named `docs/cost.md` and the README's "Cost analysis" section, but `scripts/cost_table.py` writes `docs/cost_per_query.md` and the README heading is "Cost per query (#5)" — there is no `docs/cost.md` and no "Cost analysis" section. The test's scratch `--out` path echoed the wrong name too. Separately, the README claimed "23 hermetic tests" while the suite is 320.
- Corrected the filename/section references in code + test, and replaced the README's hard-coded count with a count-agnostic comment (no count-lock test exists to keep an exact number honest). MEMORY history's historical mention left as-is (append-only).

**Why this work, this session:** sixth issue of the night run. A parallel audit subagent swept this repo, found no logic bug (mature, 320 tests; ANN/recall/percentile/cost code verified correct), and surfaced these stale doc references — same doc-drift class as python-async #68, rag #100, emb-shootout #71.

**Open questions / blockers:** none.

**Next session:** code/test/README cost-artifact references now match the shipped `docs/cost_per_query.md`.

## 2026-06-30 — Issue #69: WeaviateBackend.query returned (None, score) on an object missing orig_id (symmetric to #63)
**Duration:** ~15 min · **Branch:** `session/2026-06-30-1605-issue-69`

- `WeaviateBackend.query` read the result id with `obj.properties.get("orig_id")` and appended `(orig_id, similarity)`. A missing `orig_id` property yields `None`, so the method returned `[(None, score), ...]` — violating its `list[tuple[str, float]]` contract and silently deflating recall (a None id never matches a ground-truth id). This is the symmetric gap to #63, which hardened the *distance* side of this exact loop but left the *id* side reading straight through. Confirmed by reading the code (not blindly trusting the hunter).
- Fixed with an `isinstance(str)` guard before the distance check (so its error message always references a real id), raising `BackendError`. +2 tests (missing-orig_id raises — fails pre-fix; well-formed unchanged). Suite 320 → 322, ruff clean. Filed priority:low — reachability is lower than #63 (needs out-of-band Weaviate data), but the contract and #63's precedent make the symmetric guard belong here.

**Why this work, this session:** seventh issue of a DAY multi-issue run, third non-tier repo (per build sequence). Zero open issues → dogfood-and-file. I reviewed cost.py/prices.py myself (both exhaustively guarded — finiteness/sign guards throughout, nothing to fix); an Explore hunter searched cli/harness/load/backends exhaustively (76 tool-uses) and surfaced only this one candidate — a strong signal the repo is well-hardened (320 tests, cost model verified correct).

**Open questions / blockers:** none — ready for review.

**Next session:** vector-search-at-scale is mature; the weaviate id-axis guard now matches the #63 distance-axis posture.

## 2026-07-02 — Issue #72: stub oracle silently violated its recall==1.0 invariant (~30 min)

**What got done.** The stub backend is documented as the ground-truth oracle that achieves recall@k=1.0 "by construction," but `ground_truth_topk` scored with a batched GEMM (`queries @ corpus.T`) while `StubBackend.query` uses a per-row GEMV (`vectors @ vector`). float32 GEMM and GEMV sum in different orders (~9e-8 apart), so at a top-k-boundary near-tie they order neighbors differently and the oracle silently missed one of its own true neighbors — reporting recall 0.998 and polluting the baseline every real backend is scored against. Fixed by scoring `ground_truth_topk` per-query with the identical GEMV expression the stub uses; verified bit-identical via `np.array_equal`, so recall is now exactly 1.0 by construction (0 mismatches over 25k queries). Tightened the two stub-recall assertions from `pytest.approx(1.0)` to exact `== 1.0` and added a regression test on the triggering workload (fails pre-fix at 0.998, passes post-fix). Full suite green (323 passed), ruff clean.

**Why prioritized.** Third issue of the day run. After the priority tier was exhausted (blocked issues + two clean bug-hunts + zero coverage gaps), I rotated to non-tier repos per D-009 and ran two more dogfood hunts; python-async-llm-pipelines came up clean, vector-search-at-scale surfaced this. Filed priority:high because a non-deterministic oracle corrupts the harness's reference baseline. Reproduced firsthand before filing and fixing per the saturation memory guidance; no decision needed (reversible, invariant stated absolutely).

**Open questions / blockers.** None. Broader float32 tie-robustness for *real* backends is a separate concern, out of scope here.

## 2026-07-03 — Issue #74: symbol-resolution doc-lock (propagates portfolio-ops #55) (~25 min)

**What got done.** Added a fifth invariant to `tests/test_architecture_doc.py`: every `<submodule>.<symbol>` ref and multi-word CamelCase public type named in `docs/architecture.md` must resolve against the `vector_bench` package (`src/` layout), its submodules, the `backends` subpackage, or the Python builtins. Closes the drift class portfolio-ops #55 catalogued. The doc names 5 package types (`BenchmarkResult`, `LatencyStats`, `LoadCell`, `LoadMatrix`, `PriceTable`) plus `ThreadPoolExecutor` — which resolves cleanly because `vector_bench.load` imports it for the concurrency layer, so no external-symbol exemption was needed (unlike llm-cost-optimizer's `StrategyResult`) — and the builtin `KeyboardInterrupt`. Single-word capitalized and no-boundary tokens (`Backend`, `Workload`, `Makefile`) are excluded to avoid prose false positives. Baked in an inverse-safety-net test plus hard-pins for the skip-extension and subpackage sets. Suite +4 tests, ruff clean.

**Why prioritized.** Third worked issue of the DAY run, continuing #55 propagation after chunking-strategies-lab #104 and prompt-regression-suite #103. vector-search-at-scale (build-seq #7) was the next Python gap repo lacking the lock.

**Open questions / blockers.** None — ready for review.

**Next in this session's loop:** python-async-llm-pipelines is the last Python gap repo (build-seq #8); after it the Python side of #55 is fully propagated.

## 2026-07-05 — Issue #76: escape pipe in cost_table throughput-source cell (~15 min)

**What got done.** `render_markdown()` in `scripts/cost_table.py` interpolated the per-tier throughput-source string straight into a GFM table cell. That string carries the operator-supplied `--load-results TIER=PATH` directory, so a `|` in the path corrupted the table — GFM splits cells on unescaped pipes before it parses inline-code spans, so backticks don't protect it, and a piped path added a spurious column (header declared 9 columns, the data row parsed to 10). Fixed by escaping `|` -> `\|` in that one free-form cell (every other cell is a controlled tier/engine/instance value or a formatted number). Added a regression test mirroring chunking-strategies-lab #100: a piped source produces a data row whose unescaped-pipe count equals the header's, and the literal pipe survives (escaped, not dropped). Full suite green, ruff check + format clean. PR #77.

**Why prioritized.** Night-session run in a saturated portfolio (nearly all repos have zero open actionable issues). Ran parallel dogfood bug-hunt agents across the not-yet-saturated repos; the vector-search-at-scale hunt surfaced this, the same recurring GFM pipe-escaping class already closed in five sibling repos. Reproduced firsthand before filing and fixing per the saturation memory guidance. Three other hunt findings were rejected on inspection: the mcp-server-cookbook sqlGuard underscore-boundary is a deliberate design (so `last_vacuum`/`last_analyze` columns stay queryable, and `_pg_sleep` isn't an executable function); the prompt-regression-suite `len(w) > 3` hint filter is an intentional stopword guard; python-async-llm-pipelines came up clean.

**Open questions / blockers.** None — ready for review.

## 2026-07-09 — Issue #79: qdrant (id, score) contract guards (weaviate #70/#64 sibling) (~25 min)

**What got done.** `QdrantBackend.query` mapped results with `[(r.payload["orig_id"], float(r.score)) ...]` and no contract guard. Because `r.payload["orig_id"]` only raises on a truly *absent* key, a present-but-`None` / non-string payload value silently produced a `(None, score)` / `(123, score)` hit — the exact silent contract violation (deflated recall, no diagnostic) that `WeaviateBackend.query` got guards for in #69/#70 (`orig_id`) and #63/#64 (metric). A `None` score raised a bare `float(None)` `TypeError` instead of a `BackendError`. Added the sibling guards (reject non-string `orig_id` and `None` score with a `BackendError` naming the point; `orig_id` first so its message references a real id), left `pgvector` unchanged (provably exempt: `id TEXT PRIMARY KEY` + computed similarity are never NULL), and added a fake-client test file mirroring `test_weaviate_backend.py`. Four guard tests fail pre-fix; full suite green, ruff clean.

**Why prioritized.** Second worked issue of the DAY run. No priority-tier repo had `priority:high` issues; lco (both open issues JT-gated `decision-revisit`) and vsas's own #71/#78 (both JT-gated) fell through, so I hunted a fresh bug in vsas — the stalest actionable repo (~4.5 days) — via the sibling-incomplete-fix / backend-parity lens. The GFM pipe-escape lens (#77) was checked first and found exhausted (`scale_tier` is strictly validated against `SCALE_TIERS`; `qps_source` was the only free-form cell and is already escaped).

**Open questions / blockers.** None — PR #80 ready for review.

**Next session:** backend result-mapping contract parity is now swept across all three real backends (weaviate #69/#70/#63/#64, qdrant #79, pgvector schema-exempt). Don't re-sweep this class.

## 2026-07-10 — Issue #81: harden vector-bench load concurrency-level validation (~20 min, night)

**What got done.** Two related defects in `vector-bench load`, both reachable from the shipped CLI. (1) **Duplicate concurrency levels silently clobbered per-cell JSON.** `run_under_load` validated each level is `> 0` but not that levels are distinct, and the per-cell dump keys each file on `c{concurrency:03d}.json` — so two cells sharing a concurrency both wrote the same filename (last-writer-wins), losing a measured cell while the command exited 0. The on-disk files no longer round-tripped the in-memory `LoadMatrix`, violating the D-007 "one JSON per run cell, no silent clobber" idempotency contract. (2) **Non-positive concurrency raw-tracebacked at exit 1.** `_do_load` caught the `ValueError` from *parsing* `--concurrency` but not the one `run_under_load` raises for `c <= 0`, so `--concurrency 0,1` escaped as a raw traceback at exit 1.

Fix: a distinctness guard in `run_under_load` (raises `ValueError`, parity with the `c > 0` guard) plus wrapping the `run_under_load` call in `_do_load` with `except ValueError -> exit 2`, which covers both the new distinctness error and the pre-existing `c <= 0` case. Four tests (library rejects duplicates + writes nothing; CLI duplicate/non-positive → exit 2 with no traceback and no clobber; valid distinct levels still run). Full suite green (338 passed); ruff clean. Reproduced firsthand before/after.

**Why prioritized.** Static priority:high queue globally exhausted; found via the sibling-incomplete-fix meta-lens (load-matrix idempotency + exit-code contract). Notably, the hunt agent itself flagged this as borderline degenerate-input, but firsthand verification showed it's silent data loss at exit 0 (a D-007 contract violation, not the degenerate-input-crash pattern the memory cautions about) and *also* surfaced the uncaught non-positive exit-1 traceback — a second clear exit-code gap — so it cleared the quality bar. (vsas #71 HNSW exact-recall and #78 knee staleness remain JT-gated; not touched.)

**Open questions / blockers.** None — PR #82 ready for review.

## 2026-07-10 — Issue #83: run-path exit-code contract (sibling of #81) (~15 min, night)

**What got done.** The `run` subcommand (`_do_run`) had no exception handling around `Workload(...)` + `run_benchmark(...)`, so an invalid workload (`--n 0` → ValueError), a D-011 `--concurrency > 1` request (ValueError), or a run-id collision (FileExistsError) escaped as a raw traceback at exit 1 — breaking the 0/1/2 exit-code contract its `load` sibling now honors (#81). The asymmetry was even locked into `test_cli_run_rejects_duplicate_run_id`, which used `pytest.raises(FileExistsError)`.

Wrapped the calls in `_do_run` with `except (ValueError, FileExistsError) -> clean stderr + exit 2`, mirroring `_do_load`. Rewrote the duplicate-run-id test to assert `rc == 2` + no traceback, and added `--n 0` and `--concurrency 2` exit-2 tests. Full suite green; ruff clean. Reproduced firsthand before/after (all three → exit 2 clean; valid run still exit 0).

**Why prioritized.** Found via a *second-order* sibling hunt on this run's own just-shipped PRs — the meta-lesson "the PRs a run ships are the next hunt's freshest surface" applied within the same run. #81 fixed the load-side; this closes the run-side, so both CLI subcommands now honor the exit-code contract. (#81 and #83 both touch `cli.py` but different functions — `_do_load` vs `_do_run` — so a next-Phase-A serial merge/rebase is trivial.)

**Open questions / blockers.** None — PR ready for review.

## 2026-07-12 — Issue #85: plot_latency missing matrix.json exits 2, not a traceback (~15 min, night)

**What got done.** `scripts/plot_latency.py:main` loaded each operator-supplied `matrix.json` via `_load_matrix → json.loads(path.read_text())` with no `is_file()` pre-check, so a missing path (the documented input `results/load/<id>/matrix.json`, README:145 + docs/architecture.md) escaped as a raw `FileNotFoundError` traceback at **exit 1** — where the sibling plot script `scripts/plot_hnsw_frontier.py:155-157` translates the identical missing-input case to a clean stderr `"<path> not found"` + **exit 2** (#83/#84 exit-code contract).

Pre-check every `args.matrices` path with `is_file()`, report each missing one to stderr, and `return 2`. Scope is the missing-file case only — the sibling doesn't guard malformed JSON either, so that variant isn't a sibling divergence (kept the fix honest). 2 tests (single missing path → rc 2 + stderr names it; nargs="+" reports every missing path). Full suite 342, ruff check/format green (no mypy gate in vsas CI). Reproduced firsthand before/after.

**Why prioritized.** Exit-code contract parity — the last uncovered CLI surface after #84/#83/#82 closed the run/load paths. Found via a targeted exit-code/parity hunt (verified firsthand). Backend-parity lens came up empty (the (id,score) contract is genuinely scoped to weaviate+qdrant, both already enforcing it per #79). Not JT-gated #71/#78.

**Open questions / blockers.** None — PR #86 ready.
## 2026-07-12 — Issue #87: cost_table missing tf-main/results input exits 2, not a traceback (~12 min, night)

**What got done.** `cost_table.py:main` translated one operator-input error to a clean exit 2 (`_parse_load_results_overrides`, lines 383-387) but left two sibling file reads bare: `Path(args.tf_main).read_text()` (line 389) and `load_throughput_qps(...)` (lines 398/402). A missing `--tf-main` or `results/load/<run-id>/c001.json` escaped as a raw `FileNotFoundError` traceback at **exit 1** — burying `load_throughput_qps`'s carefully-worded operator message ("expected ... to exist for the cost table. Re-run the load harness ..."). Wrapped the file-dependent section in `except FileNotFoundError → print(stderr) + return 2`, mirroring the existing guard; the descriptive messages now reach the operator with exit 2. 2 tests. Full suite 342, ruff green. Reproduced both cases firsthand (before: traceback/exit 1; after: clean message/exit 2).

**Why prioritized.** A **second-order sibling hunt** on this run's own #85 (`plot_latency`) fix — the same exit-code contract vein (#83/#84/#85) in a different script with a richer gap (two read surfaces vs one). Notably, the earlier vsas hunt agent had *wrongly* asserted `cost_table.py:384-387` "catches and returns 2"; firsthand verification caught that false negative (the catch only wraps `_parse_load_results_overrides`, not the tf_main/results reads) — the memory lesson to verify firsthand paid off. Not JT-gated #71/#78.

**Open questions / blockers.** None — PR #88 ready.

## 2026-07-12 — Issue #89: architecture.md documents wrong load flag (--clients vs --concurrency)
**Duration:** ~13 min · **Branch:** `session/2026-07-12-0949-issue-89`

- `docs/architecture.md` documented `vector-bench load --clients 1,10,100`, but the CLI flag is `--concurrency` (the token `--clients` appears nowhere else; the README uses `--concurrency`). An operator copy-pasting the doc command hit `error: unrecognized arguments: --clients`. Fixed the doc and added a lock test tying the documented load flag to the CLI source so it can't drift again.

**Why this work, this session:** Sixth hit of the run — the served-output/doc-drift lens applied to architecture.md CLI commands; a genuinely broken copy-pasteable command.

**Open questions / blockers:** none — ready for review.

**Next session:** Phase A merge PR for #89.

## 2026-07-13 (Night) — Issue #91: architecture named 'weaviate-oss' but the module dir is 'weaviate'
**Duration:** ~15 min · **Branch:** `session/2026-07-13-0559-issue-91` · **PR:** #92

- `docs/architecture.md` Layer 1 named the Weaviate Terraform module `weaviate-oss`, but the directory is `terraform/modules/weaviate` and `main.tf` declares `module "weaviate"`. The name was bare prose (not a backtick path), so `test_backtick_paths_resolve_on_disk` never checked it — "arch-doc drift beyond the lock lens".
- Corrected to `weaviate` and added a code-tied lock parsing the "backend modules under `terraform/modules/`: …" sentence, asserting every named module resolves to a real `terraform/modules/<name>` directory, with an inverse injected-drift guard. Verified it flags exactly `weaviate-oss` pre-fix. Full suite 347 pass; ruff clean.

**Why this work, this session:** parallel Explore agent flagged it; verified firsthand. vsas's two open issues (#71/#78) are JT-gated decision-revisits — untouched.

**Open questions / blockers:** none — ready for review.

**Next session:** the vsas arch doc's other count/field claims (Workload/LatencyStats/BenchmarkResult/LoadCell/LoadMatrix to_dict field counts, atomic_write_text 5 call sites, 3-layer/3-backend/port claims) were all audited and are accurate — no further vsas doc-drift.

## Session 2026-07-13 (night) — issue #93: `load` exits 2 on run-id collision, not a raw traceback

`vector-bench load` caught only `ValueError` from `run_under_load`, so the `FileExistsError` it raises on a run-id collision (a `matrix.json` already present under `<results-dir>/<run-id>/` without `--force`) escaped as a raw traceback at exit 1. The sibling `vector-bench run` catches `(ValueError, FileExistsError)` and exits 2 for the identical collision — an asymmetric catch tuple between two CLI handlers that call into the same-raising helpers. Sibling-incomplete-fix of the #81/#83 exit-code-contract work; the existing `run` collision test even comments that it mirrors "the `load` sibling #81", though `load` never actually handled it and had no test for it.

The fix adds a separate `except FileExistsError` clause to `_do_load` printing `error: {e}` + exit 2 (matching `_do_run`), kept apart from the `--concurrency invalid:`-prefixed `ValueError` clause whose prefix would misdescribe a collision. Added a lock test mirroring the `run` sibling. A subtlety: the `_load_args` test helper always appends `--force` (which overwrites rather than colliding), so the test filters it out to exercise the collision path — caught by reproducing firsthand before writing the test. Full suite green, ruff clean.

**Why this work, this session:** Fourth hit of the night run, surfaced by the sibling-incomplete-fix dogfood hunt on vector-search-at-scale and verified firsthand.

**Open questions / blockers:** none — PR #94 ready for review.

**Next session:** Phase A merge PR for #93.

## 2026-07-13 (night) — Issue #95: unreadable input file exits 2, not a traceback (3 scripts)
**Duration:** ~25 min · **Branch:** `session/2026-07-13-1126-issue-95` · **PR:** #96

`cost_table.py`, `plot_latency.py`, and `plot_hnsw_frontier.py` translated a *missing* input file to a clean exit 2 (the #83/#84/#85 exit-code contract) but leaked a raw traceback at exit 1 on a *present-but-unreadable* file. A corrupt file passes the `is_file()`/`FileNotFoundError` pre-check, then `read_text(encoding="utf-8")`/`json.loads(...)` raises `UnicodeDecodeError` (a `ValueError` subclass) or `json.JSONDecodeError` — neither a `FileNotFoundError` — so it escaped the guard. Added `UnicodeDecodeError` handling to cost_table's guard (its operator-supplied `--tf-main` is Terraform text, not JSON; the JSON `c001.json` is harness-generated) and `UnicodeDecodeError` + `json.JSONDecodeError` handling to the two plot scripts (whose operator-supplied file *is* the JSON, so both bad-content modes are in scope). This is the direct cross-repo sibling of the same fix in llm-eval-harness #174, prompt-regression-suite #126, embedding-model-shootout #102, and chunking-strategies-lab #124. Five lock tests; full suite green, ruff clean.

**Why this work, this session:** Third hit of the night run, surfaced by a sibling-incomplete-fix hunt on the cross-repo bad-input-file exit-code lens and verified firsthand (all five repro commands) before and after.

**Open questions / blockers:** none — PR #96 ready for review.

**Next session:** Phase A merge PR for #95.

## 2026-07-14 (night) — Issue #97: plot/cost-table scripts leak a raw OSError on an unwritable output path
**Duration:** ~30 min · **Branch:** `session/2026-07-14-0532-issue-97` · **PR:** #98

`cost_table.py`, `plot_latency.py`, and `plot_hnsw_frontier.py` all guard their input-read seam per the #83/#84 exit-code contract (#96 added non-UTF-8 / malformed-JSON → exit 2), but each left its output-write seam unguarded. A bad `--out`/`--out-dir`/`--out-png` (read-only filesystem, permission denied, or a path component that is a file → `NotADirectoryError`) made `atomic_write_text`/`mkdir`/`savefig` raise `OSError`, which escaped as a raw traceback at exit 1 *after* the table already printed. Fixed by wrapping each output-write call in `try/except OSError` → clean stderr + `return 2`, mirroring the input guards and the write-seam sibling in llm-eval-harness #158/#159 and python-async-llm-pipelines #84. Verified firsthand (pre-fix `cost_table --out <file>/sub/cost.md` raised `NotADirectoryError`, exit 1). Three new lock tests (one per script, matplotlib-guarded for the plot pair) plus the existing cost_table atomic-helper routing test updated from "OSError propagates" to the exit-2 contract; the harness/library routing tests were left unchanged (a library fn has no CLI exit-code contract). Full suite (358) green, ruff clean.

**Why this work, this session:** Fourth hit of the night run — a firsthand cross-repo write-seam sweep after pyasync #84, grepping the output writers across ems/vsas/chunking. ems already guards its seam (cli.py); vsas's three scripts — the exact ones #96 hardened on input — leaked on output.

**Open questions / blockers:** none — PR #98 ready for review.

**Next session:** Phase A merge PR for #97.

## 2026-07-14 (night) — Issue #99: hnsw_grid.py was the 4th operator-facing writer #98 left unguarded
**Duration:** ~15 min · **Branch:** `session/2026-07-14-0727-issue-99` · **PR:** #100

`docs/architecture.md` groups four operator-facing writers as routing through `atomic_write_text` (`load.py`, `harness.py`, `hnsw_grid.py`, `cost_table.py`). #98 added an `OSError → clean exit 2` write-seam guard to the three *script* writers (`cost_table.py`, `plot_latency.py`, `plot_hnsw_frontier.py`) but left `hnsw_grid.py` out — so its `run_grid` writes (`out_dir.mkdir`, per-cell result JSON, `grid.json`) leaked a raw `NotADirectoryError` traceback at exit 1 on an unwritable `--out-dir`, reachable from the documented README reproduce command. Verified firsthand: the same unwritable-target scenario yields exit 1 + raw traceback on `hnsw_grid` vs a clean exit 2 message on `cost_table`/`plot_latency`.

Fixed by wrapping the `run_grid` call in `main()` with `try/except OSError` → stderr + `return 2`, mirroring `cost_table.py`'s guard (`run_grid`'s computation is pure; only the output writes raise `OSError`). One lock test; full suite (359) green, ruff clean.

**Why this work, this session:** Fourth hit of the night run. This one sat right at the churn line — like `chunking-strategies-lab`'s `run_matrix.py` (which I *dismissed* as churn this same run), `hnsw_grid.py` documents no exit-code contract of its own. I shipped it because it has a stronger consistency anchor that `run_matrix` lacks: all three of its direct sibling scripts got the guard in the single #98 commit, `architecture.md` explicitly groups it as a *peer* operator-facing writer, and it's reachable from the documented README reproduce command. Filed priority:low as an honest write-seam parity completion. The vsas operator-facing-writer family is now fully closed.

**Open questions / blockers:** none — PR #100 ready for review.

**Next session:** Phase A merge PR for #99.

## 2026-07-14 (night) — Issue #101: vector-bench run/load leaked a raw OSError on an unwritable --results-dir
**Duration:** ~15 min · **Branch:** `session/2026-07-14-0746-issue-101` · **PR:** #102

`vector-bench run` (`_do_run`) caught `(ValueError, FileExistsError)` and `load` (`_do_load`) caught `ValueError` + `FileExistsError`, translating those to a clean exit 2 per the 0/1/2 contract. But both write output through `atomic_write_text`, and a general `OSError` (unwritable `--results-dir`: `NotADirectoryError`/`PermissionError`/`ENOSPC`/`EROFS`) was not caught — it escaped as a raw traceback at exit 1. The two script writers (#98) and hnsw_grid (#99) were guarded, but the CLI's own `run`/`load` writer subcommands kept only the `FileExistsError` subset. Verified firsthand.

Fixed by widening `_do_run` to `(ValueError, OSError)` and `_do_load`'s `FileExistsError` clause to `OSError` — `FileExistsError` (collision) stays caught (subclass), write-seam `OSError`s now land as a clean exit 2. Two lock tests; full suite (360) green, ruff clean.

**Why this work, this session:** Ninth hit of the night run, surfaced by a **second-order sibling hunt on this run's own #99/#100 hnsw_grid fix** — a per-script write-seam sweep missed the CLI subcommand that wraps the same `run_benchmark` write. (2nd vsas PR this run; MEMORY append conflict with #100 resolved by rebase at merge.)

**Open questions / blockers:** none — PR #102 ready for review.

**Next session:** Phase A merge PR for #101 (rebase after #100).

## 2026-07-14 (night) — Issue #103: atomic_write_text overflows NAME_MAX on a long --run-id basename
**Duration:** ~15 min · **Branch:** `session/2026-07-14-0914-issue-103` · **PR:** #104

`atomic_write_text` built its temp file name as `.<target.name>.<random>.tmp` with no cap on the basename, so a destination basename near `NAME_MAX` (255 bytes) overflowed the limit and raised `OSError` ENAMETOOLONG — even though a plain `write_text` of that same path succeeds. Reachable from a long operator `--run-id` (`vector-bench run` writes `results/<run_id>.json`; `load` writes under `results/load/<run_id>/`). Verified firsthand: a 250-char basename that `write_text` accepts failed via `atomic_write_text`.

This is the identical bug already fixed in `rag#128`, `mcp#96`, and the 2026-07-14 cross-repo sweep (`leh#175`, `prs#127`, `pyasync#86`, `ems#103`, `chunking#128`, `lco#154`). vsas was the **last** Python repo carrying the pre-fix helper — it received the write-seam exit-2 fixes (#99/#101) this run but not the NAME_MAX cap. Fixed by porting the sibling `_cap_base_for_temp` 200-byte cap (trimming on a char boundary since NAME_MAX is a byte limit). Two regression tests; full suite (363) green, ruff clean.

**Why this work, this session:** Surfaced by a second-order sibling hunt on this run's own Phase A merges — the NAME_MAX sweep landed in 6 repos this run but skipped vsas, which got a different write-seam fix the same run. The cross-repo `atomic_write_text` NAME_MAX vein is now fully closed across all 9 Python repos.

**Open questions / blockers:** none — PR #104 ready for review.

**Next session:** Phase A merge PR for #103.

## 2026-07-14 (night, issue #105) — load subcommand raw-tracebacks on invalid workload (sibling of #83)

`_do_load` built its `Workload(...)` outside the try/except that wraps `run_under_load`, so a `Workload.__post_init__` `ValueError` (`--top-k` > `--n`, `--n 0`) escaped as a raw traceback at exit 1 — while the sibling `run` subcommand (`_do_run`) wraps the identical construction and lands the same ValueError as a clean exit 2. The #83 exit-code guard on `run` was never propagated to `load`.

Fix: wrap `load`'s `Workload(...)` in a `try/except ValueError` → `error: {e}` / exit 2, mirroring `_do_run`, kept separate from the `run_under_load` `--concurrency invalid:` clause so a dimension error isn't mislabeled. Verified firsthand: pre-fix `load --n 5 --top-k 20` tracebacked at exit 1 while `run` exited 2; post-fix both exit 2, happy path unchanged. Added a parametrized regression test mirroring the `run` test.

The lens: when an exit-code guard lands on one subcommand, check the sibling subcommands for the same construction placed outside the try — `_do_run` wrapped `Workload`, `_do_load` didn't. Found by the agent hunt (avoiding the two gated areas #71/#78), verified firsthand. Full suite green, ruff clean. Shipped as PR #106.

## 2026-07-17 — Issue #107: plot_latency deserialization exit-2 gap

`scripts/plot_latency.py` translated a matrix file's decode failures
(non-UTF-8, invalid JSON) into a clean exit 2, but the next layer —
`_load_matrix`'s int/float coercion, `LatencyStats(**...)` construction (whose
`__post_init__` runs `math.isfinite` per field), and required-key indexing —
raised TypeError/ValueError/KeyError that the loop didn't catch, so a valid-JSON
but malformed matrix (e.g. `p50_ms: "fast"`) leaked a raw traceback at exit 1. I
reproduced it firsthand, then broadened the except clause to translate those to a
clean "not a valid load matrix" exit 2, matching the load subcommand. Shipped as
PR #108.

## 2026-07-20 (night) — issue #109: boolean numeric fabricated a benchmark value

The `plot_latency.py` `matrix.json` loader — hardened by the just-merged #108 for
structural/decode errors — still silently coerced a boolean numeric into a
fabricated benchmark value. `float(True)` is `1.0`, so a JSON `true` at
`mean_recall_at_k`/`throughput_qps`/`ingest_seconds` became a fake perfect number
before `LoadCell`'s finiteness guards ran, and a boolean nested latency field
reached `LatencyStats(**...)` raw where `math.isfinite(True)` is `True`. Rejected
bool before coercion in `_load_matrix` (→ the #108 exit-2 handler) and added the
bool exclusion to `LatencyStats.__post_init__`. Five tests. Found via a
second-order sibling hunt on #108 combined with the ems bool-before-coercion vein.
PR #110.

_Addendum (same PR #110):_ the same boolean-coercion class was found in a second
external-JSON loader in this repo — `cost_table.py`'s `load_throughput_qps` did
`float(payload["throughput_qps"])`, fabricating `1.0` qps from a JSON `true`.
Folded into #109/#110 (guard before coercion → exit-2) rather than a separate
near-duplicate same-repo PR. Both matrix.json and c001.json loaders now reject
boolean numerics.

## 2026-07-21 — plot_hnsw_frontier numeric cell guard (#111, PR #112)

`scripts/plot_hnsw_frontier.py` is the *other* plotter alongside `plot_latency.py`,
which was hardened in #109/#110 to reject boolean/non-finite numerics in
`matrix.json`. But `plot_hnsw_frontier` reads `grid.json` cells as plain dicts and
uses their numeric fields (`mean_recall_at_k`, `p50_ms`, `p95_ms`) directly — in
the Pareto-frontier computation, the recommended-defaults knee, the scatter plot,
and the published markdown table — with no value guard. Verified firsthand against
the committed `results/hnsw-grid/grid.json`: a JSON `true` at a cell field became a
fabricated `recall=1.000 p95=1.00ms` row and was even selected as the recommended
knee (exit 0, silent — a §10 no-fabricated-benchmarks violation); a non-numeric
string raised a raw `TypeError` in `_dominates` (exit 1, breaking the file's own
exit-2 contract); a NaN token rendered `nan`. Added `_require_finite_number` +
`_validate_cells` at the load boundary in `main()`, routing the error to exit 2 and
also turning the pre-existing missing-field `KeyError` into the same clean exit.
Nine tests. Found via the sibling-incomplete-fix lens on this run's just-merged #110.

## 2026-08-03 — Issue #113: three tests that no install could ever run

Three tests guard on `pytest.importorskip("matplotlib")`, and matplotlib was
declared nowhere in `pyproject.toml` — not in `dependencies`, not in any extra.
So there was no documented install of this repo under which they could run.
They skipped in CI, they skipped for anyone following the README, and the
`python` job reported green through all of it. This is strictly worse than the
sibling case in llm-cost-optimizer#170, where the extra existed and CI simply
did not install it.

What was going unprotected is not marginal. `scripts/plot_latency.py` and
`scripts/plot_hnsw_frontier.py` are both documented with quickstart commands,
and the README calls the committed frontier plot "real". Two of the three tests
exist specifically to cover the write seam — their own comments say so — which
is the same seam class as #107, a bug that was real in that very file.

The part worth carrying forward is the discrimination. The identical skip
pattern is *deliberate* in two sibling repos: chunking-strategies-lab's D-009
puts matplotlib behind a `[notebook]` extra and explicitly rejects "matplotlib
in base install breaks dep-free default", and embedding-model-shootout has the
equivalent decision. Filing a CI-install fix against those would have walked
straight into a non-superseded decision. vector-search-at-scale has no such
decision and did not offer the extra at all, and its base dependencies already
carry numpy, so the dep-free-base rationale does not transfer either. Check
`core_decisions_ai.md` before treating a skipping test as a bug; the two
siblings went to JT as decision-revisits instead.

The lock is derived from the suite rather than hardcoding matplotlib, so the
next `importorskip` cannot repeat this quietly. It asserts two things in order
of sharpness: the guarded module must be provided by some declared extra (a
guard naming an undeclared module is a dead test, not a conditional one), and
CI must install an extra that provides it. There is an `_EXPECTED_DORMANT`
escape hatch so "this test is meant to stay dormant" has to be stated rather
than happen by accident. Both assertions were verified by reverting each change
in turn and reading the diagnostic.

Fresh 3.11 and 3.12 venvs: three skips to zero, full suite green. Shipped as
PR #114.

## 2026-08-05 — the cost-table guards were raising into nothing (#115)

`scripts/cost_table.py` reads two kinds of operator input: the Terraform file
that defines per-tier sizing, and one `c001.json` per tier carrying the measured
`throughput_qps`. `main()` wraps both in a `try` — and that `try` caught
`FileNotFoundError`, `UnicodeDecodeError` and `json.JSONDecodeError`. Nothing
else.

What makes that a bug rather than a gap is what the code inside the block does.
It deliberately raises the exceptions there is no arm for. `load_throughput_qps`
guards against a JSON `true` (because `bool` subclasses `int`, so `float(True)`
would amortize the whole table over a fabricated 1.0 qps), and the comment
introducing that guard says:

> `float()` already raises ValueError on a non-numeric string (caught by
> `main`'s exit-2 handler), but a bool coerces cleanly, so guard it explicitly

There was no such handler. The guard had been raising into nothing since it
landed, and so had `float()`'s own `ValueError`, `parse_terraform_tiers`'
tier-block errors, `float(None)`'s `TypeError`, the `KeyError` from an absent
field, and `cost_per_query`'s positive-and-finite refusal. Nine input shapes,
all verified firsthand, all exiting 1 with a raw traceback:

| input | escaped as |
| --- | --- |
| `{"throughput_qps": true}` | `ValueError: … not a bool` — the guard's own message |
| `{"throughput_qps": "abc"}` | `ValueError: could not convert string to float` |
| `{"throughput_qps": null}` | `TypeError: float() argument must be…` |
| `{"qps": 5}` | `KeyError: 'throughput_qps'` |
| `{"throughput_qps": 0}` | `ValueError: … positive and finite` |
| `{"throughput_qps": Infinity}` | same |
| `[1,2]` | `TypeError: list indices must be…` |
| `--tf-main` with no tier blocks | `ValueError: … missing tier blocks` |
| `--tf-main` with an incomplete tier | `ValueError: … missing one or more required fields` |

The repo has three scripts that load operator JSON and publish a benchmark
artifact, and they should agree on what a malformed input means. Two do:
`plot_latency.py` catches `(TypeError, ValueError, KeyError)` outright, and
`plot_hnsw_frontier.py` funnels every value-level problem through
`_validate_cells` into a `ValueError` it then catches. `cost_table.py` had the
write-seam `OSError` guard from #96 and the two decode arms, and nothing on the
value axis — the sole gap. It even had an `except ValueError → return 2` a few
lines earlier for `_parse_load_results_overrides`, so the contract was
established in the very same function; the load block just never got the arm.

Two details made the fix less mechanical than it looks. `UnicodeDecodeError`
and `json.JSONDecodeError` are both `ValueError` subclasses, so the new broad
arm has to sit *below* them or it swallows their specific messages. And
`cost_per_query`'s check doesn't fire in the load block at all — it fires from
`build_rows`, which runs after it — so the zero/NaN/Infinity cases needed their
own arm at that call site. The general lesson: when adding a catch arm, trace
where each guard actually *raises*, not where the value is read.

Messages now name which input failed, since `main` reads several paths and an
undifferentiated "invalid input" leaves the operator guessing.

Thirteen tests cover all nine shapes plus the happy path. Each asserts exit 2
**and** that stderr carries no `Traceback` — the exit code alone can't
distinguish "handled cleanly" from "handled, then dumped a stack anyway" — and
the unusable-qps cases additionally assert no file was published. The parity
lock is derived rather than restated: it walks both scripts' `ExceptHandler`
nodes with `ast` and asserts both carry the three types, so a future divergence
in either file fails here instead of relying on someone remembering.

Full suite 398 passed; ruff clean under 0.15.13 and 0.16.1.
## 2026-08-05 — the grid generator's guards had no catcher, and an empty axis published a zero-cell benchmark (#117)

`scripts/hnsw_grid.py::main` wrapped `run_grid(...)` in a `try` that caught
`OSError` only. But `run_grid` builds a `Workload` — which validates
`n_vectors`, `dim`, `n_queries` and `top_k` — and calls `make_backend`, and both
report a bad value by raising `ValueError`. So every degenerate grid dimension
escaped as a raw traceback at exit 1: `--n-vectors 0`, `--n-vectors -5`,
`--dim 0`, `--n-queries 0`, `--top-k 0`, `--top-k -3`, `--M 0`, `--ef-search 0`,
and `--backend bogus`.

This repo had already fixed that shape twice and left a comment describing it.
`cli._do_load`:

> `Workload.__post_init__` validates the dimensions (`--n 0`, `--top-k` > `--n`,
> etc.). This construction sat OUTSIDE the `run_under_load` try below, so a bad
> `--n`/`--top-k`/`--queries` leaked a raw traceback at exit 1 — while the
> sibling `run` subcommand (`_do_run`) wraps the identical `Workload(...)` and
> lands the same ValueError as a clean exit 2 (#83).

`hnsw_grid.py` is the fourth entry point that constructs a `Workload` plus a
backend, and the only one that never got that arm.

The tenth shape is worse than the nine tracebacks. `_parse_int_list` drops empty
segments, so `--M ''` parses to `[]` rather than raising. `itertools.product`
over an empty axis yields nothing, so the script wrote a **zero-cell
`grid.json`** and exited 0 — printing `wrote …/grid.json`, exactly as a
successful run does. A degenerate artifact published as a benchmark, and the
failure only surfaced later, in a different script, as `plot_hnsw_frontier`'s
`grid has no cells; nothing to plot`. `_do_load` already treats the analogous
case as an operator error (`--concurrency must contain at least one value`); the
three axis flags here had no such check. They do now, with the same wording,
running before any work.

Twenty-two tests. The empty-axis ones assert **no `grid.json` was written**
rather than only the exit code, because the regression being locked is precisely
that a file appeared — an exit-code assertion alone would have missed it. The
parity lock is AST-derived: it walks `cli.py` for any `Workload(...)` call not
inside a `ValueError`-catching `try`, and asserts `hnsw_grid`'s `main` carries
both arms, so a fifth entry point fails here rather than depending on someone
remembering.

Validation-only. No artifact is regenerated, and the recommended-defaults knee
(JT-gated, #78) and the exact-recall question (#71) are untouched.

Two process notes. This came from the same AST scan of every `main`/`cli`
function's exception arms that produced the `llm-cost-optimizer` fix earlier in
the run — one scan, two repos, two shipped fixes; worth re-running whenever a new
CLI lands. And three rounds of probing were wasted on a shell quirk: zsh does not
word-split unquoted parameter expansions, so a `$BASE` variable holding flags
arrived as a single argument and argparse answered `unrecognized arguments`,
which I briefly misread as a finding. Drive CLI probes from Python by calling
`main(argv)` directly.

Full suite 406 passed; ruff clean under 0.15.13 and 0.16.1.

**Merge note:** #116 and #118 are both open on this repo. They touch different
scripts, so there is no source conflict, but both append to these MEMORY files —
merge #116 first, then rebase #118.

## Session 2026-08-06 — the floor had no floor (#119)

`plot_hnsw_frontier.py` is careful. It guards its file input, its JSON,
every consumed numeric field of every grid cell, and both output paths —
each with a clean exit 2 and a comment explaining the harm it prevents.

It did not guard the one number all those cell values are *compared
against*. `--recall-floor` was a bare `type=float`.

```
$ python scripts/plot_hnsw_frontier.py results/hnsw-grid/grid.json --recall-floor -1
Recommended defaults (knee at recall ≥ -1.00): M=8 ef_construction=50 ef_search=16
  →  recall=0.102  p95=0.08ms
exit=0
```

A published **"Recommended default" with 10.2% recall**: a configuration
that finds the right neighbour one time in ten. A negative floor admits
every cell, so `min(p95)` picks the fastest and therefore the worst.
`-0.95` mistyped for `0.95` gets you there in silence.

The other end is different but no better:

```
--recall-floor nan  →  No grid cell achieves recall ≥ nan; expand the grid (higher ef_search)...
--recall-floor 5    →  No grid cell achieves recall ≥ 5.00; expand the grid (higher ef_search)...
```

Also exit 0. "Expand the grid" is advice the operator can act on — by
spending real benchmark compute — and no grid at any size can satisfy
either floor. Every comparison against `NaN` is False, and recall is a
proportion, so nothing clears 5.0.

The asymmetry in one sentence: on the same run, a `NaN` **in the grid
JSON** exits 2 because it "would render as `nan` in the published
table"; a `NaN` **on the command line** silently changed the published
recommendation and exited 0.

### Deriving the domain

`mean_recall_at_k` is a proportion, and the repo already says so twice:
`BenchmarkResult.__post_init__` enforces "a finite number in [0, 1]",
and `_coerce_number` re-checks finiteness on the read path. The guard
applies that same domain to the flag, and a lock test inspects both
sources so they can't drift apart.

It's checked first in `main`, before the file read, the cell validation
and the chart render — the flag costs nothing to check, so the operator
isn't made to wait to be told it's wrong.

Both endpoints stay accepted: `0.0` is an explicit "no floor", `1.0` a
legitimate "exact recall only" request. The default `0.95` path is
byte-identical, pinned by a test that diffs the default invocation
against the explicit one — #78 (the knee *value*) is a separate,
maintainer-gated question and this must not touch it.

### Why the portfolio sweep missed it

"`type=float` is not validation" was swept portfolio-wide once and
recorded llm-cost-optimizer as the sole gap. That sweep enumerated
library and validator entry points. `scripts/` was never visited.

That's the same miss shape as chunking-strategies-lab#149, filed the
same night: a contract hardened on `chunking_lab/validate.py` while the
flagship script never got it. **When a sweep reports "one gap", check
which entry points it enumerated.** Two of tonight's findings came from
re-running a sweep that had been declared exhausted, over the
directories it never looked at.

The rest of this repo's scripts were probed too — `cost_table.py` and
`hnsw_grid.py` were hardened this week, `plot_latency.py` came back
clean — so this was the last one.

### Two testing notes

`--recall-floor -inf` as a separate argument is rejected by *argparse
itself* ("expected one argument"), because a leading `-` reads as an
option prefix; it never reaches the guard. The tests use
`--recall-floor=-inf` so they actually exercise it.

And the negative-floor harm test first *measures*, through the untouched
library function, that a `-1` floor really does select a lower-recall
cell than `0.95` does — so the assertion that follows means something. My
first draft of it contained an `assert ... or True`, which is exactly the
kind of guard-that-doesn't-guard this PR is about. Caught and rewritten.

435 green, ruff clean. Anti-vacuous check: reverting only the guard block
fails 10 of the 13 new tests; the three that stay green are the in-domain
and default-path locks, true either way by design.

## 2026-08-07 — the chart writer threw away half the comparison and said it hadn't (#121)

`plot_latency.py` named each chart after the backend and the vector count.
It never used `run_id` — the field the whole results tree is keyed by, and
the only thing distinguishing two runs of the same backend at the same
scale. Pass it a baseline and a re-tune and both charts resolve to one path:
the second overwrites the first, stderr prints two "# wrote" lines for the
same file, and the process exits 0.

The tell was inside the script itself. The markdown table it prints rendered
both series correctly, six data columns, everything preserved. One half of
the same command kept the comparison the other half silently dropped. That
kind of internal asymmetry is usually worth chasing.

What turned this from a naming preference into a clear defect was reading the
repo's own decisions. D-007 says results are one JSON file per run_id and
that overwriting is refused without an explicit force flag, and its recorded
rationale is, word for word, a "clear failure mode when operator typos run_id
collision". `plot_latency` renders the very files that decision governs, and
it produced exactly the failure mode the decision exists to prevent. So the
fix isn't a new decision — it brings a downstream renderer into line with an
old one.

The bug hid the same way llm-cost-optimizer#176 did: the docstring's usage
example compares two *different* backends, which is the one input shape where
the names can't collide. The documented invocation was the one that masked
it. The docstring also claimed charts were keyed by backend and scale — which
described the code, but the code didn't honour that contract either. Under a
genuine backend-and-scale contract the two runs would be merged into a single
chart, the way the table merges them. Drawing two figures and discarding one
isn't a contract at all. A docstring describing current behaviour doesn't by
itself make that behaviour deliberate.

Charts are now keyed by run_id, and two inputs that would still collide are
rejected with exit 2 before anything is drawn and before the table prints —
so a rejected run leaves neither a half-written chart set nor a table that
reads as success. Re-running the same command still overwrites its own
output, which matters: D-007's force check is about the results JSON, and
breaking idempotent regeneration of derived plots would have been a worse bug
than the one being fixed.

The anti-vacuous check earned its keep, against my own work. One of the new
tests compared the reported paths to the files on disk as *sets* — and a set
quietly collapses the duplicate "# wrote" line that was the entire symptom,
so it passed on the unfixed tree. Comparing sorted lists instead took it from
passing to failing pre-fix. When the bug class is double-reporting, set
equality is structurally blind to it.

## 2026-08-12 — resolving a judgement call by precedent, not preference (#123)

`render_table` labelled its columns by backend alone, so two runs of one
backend produced six identically-named columns. No data was lost — both series
were there, in input order. What was lost was provenance, and the docstring
says the table is "designed to drop into a README", where input order stops
being visible.

The issue was unusually good: it laid out two defensible readings and declined
to pick. Either the contract is right and comparing two runs of one backend is
out of scope, or the contract is too narrow and the header should disambiguate.

What settled it wasn't preference. The repo had already answered "which run is
this?" twice, the same way — D-007 keys the results tree one JSON file per
`run_id`, and #121 keyed chart filenames by `run_id` for this exact
baseline-vs-re-tune case. Following that identity is different from inventing
one. (Rejecting duplicate backends, the other option, would also have
contradicted `plot_latency`'s `nargs="+"`, which explicitly takes arbitrary
matrices.) When an issue offers two readings, the useful question is where the
codebase already decided the same thing.

The conditional fallback is the entire safety argument: a backend appearing
once keeps its short label, so every existing call renders byte-identically.
The test that turns that from an observation into a guarantee re-renders the
committed README table and compares against the markdown actually in the file —
so a future widening of the condition fails loudly instead of quietly rewriting
published output.

One test shape worth reusing. When the bug is *ambiguity* rather than data
loss, write a test that pins the data is still all there. An implementation
that "resolved" this by dropping a duplicate column would have satisfied every
label assertion while making the table strictly worse.

## 2026-08-13 — Free-form column labels could break the rendered table (#125)

**Duration:** ~30 min · **Issue:** #125 · **PR:** #126

`render_table` builds its separator row from the *length of the header list*, while the header row itself is a rendered string. That asymmetry is the whole bug: a `|` inside a column label adds a rendered column the separator doesn't have, and the two rows desync. GitHub then draws a mangled grid rather than a table — the failure mode that survives review, because a reader sees a broken layout instead of a number they'd question. Measured on main: a pipe in `run_id` gives a 10-column header against a 7-column separator.

Both label shapes were exposed, and #124 — merged an hour earlier in this same run — is what doubled the free-form surface by adding `run_id` into the label. The hazard predated it, but that's where the second source came from.

The useful pattern here repeated something from earlier today: the correct idiom was already in the repo. `scripts/cost_table.py` escapes its one free-form cell exactly this way; `render_table` is just the site it never reached. That's the second time in this run that finding an unescaped or hand-rolled site and then grepping the same repo for the same job done properly turned up the fix sitting a file away.

Scope stayed deliberately small. Every data cell is a formatted number, so the header was the only exposed row, and backticks and newlines aren't handled because no cell here is a code span and neither field has a multi-line loader — stated in the code as unreachable rather than defended against.

With this, the recurring GFM free-form-cell class is closed everywhere I could find it: I swept the remaining markdown row builders across all repos and the rest already escape.

## 2026-08-19 — a finiteness sweep that stopped at the type annotation (#127)

This one came from a lens I'd learned an hour earlier in
embedding-model-shootout#121: a `max`/`min` clamp can launder a bad value past
its own guard. I grepped all twelve repos for `max(<var>, <const>)` outside
tests, and `vector_bench.cost`'s `iops_over = max(0, provisioned - included)`
was the top hit.

What made it fileable rather than speculative was a comment.
`InstancePrice.__post_init__` says, explaining why `#53`'s finiteness widening
skipped one field: *"vcpus is an int (`< 1` guard) and cannot be non-finite, so
it is left as-is."* That is a claim about the annotation, not about the
runtime — and it is the premise that left all six int-annotated fields in the
module on a bare sign check while every float field got widened.

The int side turns out to be worse than the float side, for a specific reason.
`max(0, nan)` is `0` in Python: `nan > 0` is `False`, so the clamp keeps its
seed. Where a non-finite *rate* surfaced as a visible `nan` in the published
table, a non-finite *IOPS count* is laundered into a plausible `$0.00` line
item — which is precisely the outcome `InfraSpec.__post_init__`'s own docstring
says it exists to prevent ("silently turn a negative provisioned_iops into a
zero cost line — omitting a real line item without raising"), reached through
`nan` rather than through a negative. And `cost_per_query`, sixty lines below in
the same file, already spells out the identical reasoning for its own argument.

Measured against correct line items of iops `$15.00`, throughput `$5.00`,
storage `$8.00`:

```
provisioned_iops = nan       iops_usd = 0.0        silent zero
provisioned_iops = inf       iops_usd = inf
provisioned_iops = -inf      ValueError            caught
provisioned_iops = True      iops_usd = 0.0        max(0, 1 - 3000)
provisioned_iops = 6000.5    iops_usd = 15.0025
data_volume_gb = True        storage_usd = 0.08    fabricated 1 GB
included_iops = nan          iops_usd = 0.0        the other operand
included_iops = inf          iops_usd = 0.0        max(0, -inf)
included_iops = True         iops_usd = 29.995     ~2x, and plausible
```

`-inf` was caught and `nan` was not, inside the same guard. And
`included_iops = True` is the sharpest row: a doubled IOPS bill that reads as an
entirely ordinary number, which nothing downstream can flag.

That's the third time today the same lens paid — a guard protecting an
expression covering only one of its operands. llm-eval-harness#204 validated
`threshold_kappa` and not `result.cohens_kappa` across the same `>=`;
rag-production-kit#178 validated `--port` and not `--host` in the same bind
tuple; here it's `provisioned` and not `included` in the same subtraction.

The fix is one shared `_require_whole_number` rather than six inline copies,
because a duplicated rule diverges on the half that matters — which is
literally how the float half of this sweep got ahead of the int half. `vcpus`
is included even though the cost math never consumes it: its exempting comment
carried the wrong premise, and leaving the field would have left the wrong
reasoning in the file. `max(0, ...)` is untouched; the clamp is correct for its
stated purpose, and the fix is to reject the value before it gets there.

One deliberate behaviour change. `-inf` now reports "must be finite" rather
than "must be >= 0". It was already rejected and the new diagnosis is more
specific; nothing existing depends on the old string. My own test caught this,
having asserted the old message — I resolved it by recording the new behaviour
in a named test rather than by reordering the checks to preserve a message
nobody reads.

---

## 2026-08-21 — the other half of the multiplication (#129)

`cost_per_query` works out how many queries a month's worth of infrastructure
would serve — `throughput_qps * seconds_per_month` — and divides the monthly bill
by that. One of those two factors was carefully guarded. The other wasn't.

The guarded one carries a comment explaining itself: a sign-only check "would let
nan qps yield `usd_per_query=nan` and inf qps a fabricated `$0.00/query`",
because `nan <= 0` and `inf <= 0` are both false. That reasoning is exactly
right. It is also, word for word, a description of what the *next line* did,
where `seconds_per_month` got the sign-only check the comment had just warned
about. Same product, same two harms, opposite treatment.

Beyond the two non-finite cases there were two more. `True` is an `int` in
Python, so it amortized the entire monthly bill over **one second** and reported
`$1.92/query` — a number that looks perfectly ordinary and that nothing
downstream could flag. And a string escaped as a raw `TypeError` from the bare
`<=`, sidestepping the `ValueError` contract every other validated field in the
module honours.

The fix routes the parameter through `_require_whole_number`, the validator this
module already applies to its integer fields — which is satisfying, because the
right rule was sitting fifteen lines up the same file the whole time.

Except it wasn't the whole fix, and that's the part worth writing down. I had
already claimed in the issue that the helper would close all four cases. When I
re-ran the measured table afterwards, `1e308` was still there, still reporting
`$0.00/query`. It's finite, it's a whole number, it's greater than one — it
passes every input check, and the division simply underflows. There is no
input-domain rule that catches it without inventing an arbitrary ceiling on how
long an amortization window is allowed to be.

So the second half guards the outcome instead of the input: a strictly positive
monthly bill cannot amortize to exactly zero dollars per query. That's the
fabricated number, whatever produced it. It's conditioned on the bill actually
being positive, so a genuinely free configuration still reports a truthful
`$0.00` — and as a bonus it now protects the throughput side symmetrically too.

The lesson I'd keep: re-run the measured table *after* applying the fix, not
just before. I'd have shipped a PR whose description didn't match its code
otherwise.

One thing I deliberately left alone. The helper accepts an integral float like
`328500.0` and rejects a fractional one — that's the module-wide rule, and
`SECONDS_PER_MONTH / 8`, the obvious way to write "an eighth of a month", lands
as exactly that. My first test asserted it should be rejected, which was me
inventing a stricter rule for one parameter than its siblings have. The test now
pins the boundary where it is.

I also changed an existing test's asserted message, since a zero now reports
"must be >= 1" instead of "must be positive". The behaviour is identical; I
updated the wording with a note rather than loosening the assertion into
something that would pass either way.

Also examined and found clean: embedding-model-shootout. `SweepResult`
round-trips exactly through `to_dict`/`from_dict` across eleven adversarial
shapes, and the markdown aggregator escapes backslashes as well as pipes, so
column counts hold even for names built to break a GFM table. That escaping
class is genuinely closed there.

## 2026-08-25 — three of five backends let a surplus id vanish (#131)

**What got done.** `StubBackend` and `HnswSimBackend` both open `ingest` with a
length check raising `ValueError("ingest mismatch: N vectors but M ids")`. The
three real-engine adapters — `pgvector`, `qdrant`, `weaviate` — did not. All five
now call one `check_ingest_shape` in `types.py`, so a sixth adapter gets it by
construction.

**The surplus row is the finding.** `4 ids for 3 vectors` returned *normally* on
all three real engines, having indexed three rows. The harness then scores recall
over the four ids it believes it ingested — and the fourth is retrievable by no
query, because it was never stored. Recall is silently deflated and the published
benchmark number is wrong. The deficit rows raise a raw `IndexError`: the wrong
type, but at least loud.

**The repo handed me the framing.** `#63/#64` hardened `WeaviateBackend.query`;
`#69/#70` hardened it again; `#79` carried both to `QdrantBackend.query`. Three
issues, all on `query`. Nobody had enumerated `ingest`. And the harm is named in
this repo's own test docstring — "a contract violation that deflates recall with
no diagnostic" — about the other method.

**The exception type was decided by a docstring, not a preference.**
`BackendError` says it is "Distinct from `ValueError` (which is for caller
mistakes)". A length mismatch is a caller mistake caught before any engine is
touched, so `ValueError` it is — which also leaves the two backends that already
worked byte-for-byte unchanged, message included.

**A documented exemption has a scope.** `pgvector` is the one adapter with no test
file, and `test_qdrant_backend.py` explains it was skipped *on purpose* for the
`query` contract, because its `id TEXT PRIMARY KEY` schema makes that
unviolatable. That reasoning is sound and specific to `query`; it does not extend
to `ingest`, where pgvector behaves exactly like the other two. This is the first
test to exercise `PgVectorBackend.ingest` at all.

**On this repo's two prior empty hunts.** 2026-08-20 recorded two thorough empty
hunts here, and both were *numerical* — cosine ties at the top-k boundary, and
percentile agreement with numpy. A contract/Protocol lens is a different axis, and
it paid. Two empty hunts mean those two axes are exhausted, not the repo.

**Open questions.** None. Other `ingest` divergences — dimension consistency
across calls, duplicate ids within a batch — are real questions but each needs its
own measurement.

**Tests.** 30 new, five backends × the four measured cases, driven through
`object.__new__` + fake clients so no SDK and no live engine is needed. The fakes
record which ids reached the engine, so the control asserts rows were really
stored rather than merely that nothing raised. Neutering the single length
comparison turns 24 of 30 red while all five control rows stay green. Suite
513 → 543 green, ruff clean.

## 2026-08-26 — the Protocol's smallest method was the one nobody had read (#133)

**What got done.** `Backend.close()` documented itself as "Release any held
resources. Idempotent." The idempotence half was true on all five adapters and is
now pinned by a test. What it never said is what the object *is* afterwards —
and `check_open`, beside `check_ingest_shape` in `types.py`, now makes all five
answer the same way.

**The lens was counting issues per Protocol method, and it is now three for
three.** `ingest` got `#131` last run; `query` has `#63/#64`, `#69/#70`, `#79`;
`close` had zero. A Protocol is exhausted when every method has been enumerated,
not when the interesting ones have. And `close` looked like the boring one —
two to four lines per adapter, no arguments, no return value — which is exactly
why it survived.

**The docstring claim was true, and that is worth recording.** I pinned it with a
test instead of filing it. A prose assertion is a test case; sometimes the test
passes, and you ship the test anyway.

**The finding was in what the docstring did not say.** It described what `close`
*releases* and never what is legal to call next. The answer was five different
things: two adapters returned an empty result list, one raised a raw
`AttributeError` on `None`, two handed a closed SDK client to the next call.

**The silent row is the one that publishes a number.** The harness scores `hits`
against ground truth, so an empty list is not an error — it is `recall = 0.0`,
written to `results/<run_id>/*.json` and rendered into the comparison table. That
is the fifth time this repo has hit "a contract violation that deflates recall
with no diagnostic".

**And a transferable observation: `close()` erased the evidence that it ran.**
`self._vectors = None; self._ids = []` is precisely the fresh-instance state, so
a closed backend was indistinguishable from an empty one and no downstream check
could ever have told them apart. When a teardown resets to the initial state, it
has erased its own footprint.

**An implementation note worth reusing.** The flag is a *class* attribute, not an
instance field. This repo's adapter tests build backends with `object.__new__` to
avoid a live engine, and a field set in `__init__` would not exist on them — and
a class attribute also stays out of the dataclass field list, so it is not a
constructor argument.

**The third pre-existing test tonight that blocked me, and the clearest-cut.**
`test_close_is_idempotent_and_clears_index` proved "clears index" by querying
after close and expecting `[]` — the defect itself. A test name with "and" in it
is two claims, and one of them may be asserted *through* the other. The split
weakens nothing: both claims are still checked, and "clears index" now asserts
the state directly. I checked `test_hnsw_sim.py` first; it needed no change, so
this was one test rather than a pattern.

**An honesty limit, stated.** I cannot measure what the qdrant or weaviate SDK
raises on a closed client without a live engine, so I claimed only the provable
part — `close()` does not null `self._client`, so the next call reaches a closed
one. Same discipline as `#119` and `aop#124`.

**Tests.** 45 new. Neutering `check_open` turns 22 red across three files with no
control affected. Suite 543 → 588 green, ruff clean; the one pre-existing mypy
finding (`cost.py:265`) is unchanged, verified by stashing.

## 2026-08-28 - issue #135: a frozen table whose prices could change

Both open issues here are decision revisits waiting on JT, so this was a hunt.
Counting commits per file pointed at the pricing snapshot module - eighty lines, one
commit, the least-touched thing in the repo. Its function docstring promises that
callers can mutate their copy without side effects, so I ran that claim. It holds.
But running it put the neighbouring types in front of me, and one of them does not.

The price table is a frozen dataclass holding a dictionary, and it stored the
caller's dictionary rather than a copy. Freezing stops the field being rebound and
does nothing about the object behind it, so a caller who keeps their dictionary can
add instance types and rewrite prices after the table is built.

What makes that more than a memory-safety nit is what the table is *for*. It carries
a snapshot date and a source URL precisely so a published cost is attributable, and
the module states the rule for changing a price: bump the date, update the source,
regenerate the committed cost document. An aliased dictionary routes around all
three. The table still truthfully reports its snapshot date while holding prices
that are not the snapshot's. Its own class docstring says "passed in, never
mutated".

The benchmark result type had the same shape, and the interesting detail there is
that the outbound half of the guard already existed - its serializer copies on the
way out, with a comment saying it does so "so callers can't mutate the frozen
dataclass through the dict". That is one of two directions, and the inbound one was
open.

The lens that found all of this came from another repo. The async-pipelines package
fixed exactly this class twice and its docstring surveys *its own* frozen dataclasses
and finds two - true within that package. I had actually run that same walk against
that package earlier tonight and confirmed its survey held, then moved on. The move I
missed for an hour was running the same walk somewhere else. A probe that comes back
clean is a reusable probe, not a closed question.

I decided copy depth per field from that field's own type guarantee rather than
copying a sibling's choice: shallow where the values are frozen scalars, deep where
the field is free-form. And I asserted the property the shallow choice depends on, so
if that type ever grows a mutable field the reasoning fails loudly instead of the
copy quietly becoming the wrong one. The depth decision has its own revert arm.

## 2026-09-02 — #137: one seam was already green, and green for the wrong reason

`io_utils._cap_base_for_temp` shortens a destination's basename before it goes
into the temp filename `.<base>.<random>.tmp`. Its comment says "Budget is in
BYTES (NAME_MAX is a byte limit)", and that is true. The code under it counted
`base.encode("utf-8")` with the strict error handler, which is a *different*
set of bytes from the ones NAME_MAX limits.

The two counts agree for every name that is valid UTF-8 and disagree for the
rest by raising: POSIX path bytes and `sys.argv` decode through
`surrogateescape`, so a byte that isn't valid UTF-8 arrives as a lone surrogate
in U+DC80–U+DCFF, and strict encoding refuses it.

**Two operator-controlled basenames reach the cap here, and they failed
differently.**

`scripts/cost_table.py --out` catches `OSError` alone. `UnicodeEncodeError` is
a `ValueError`, so an unencodable `--out` reproduced verbatim the failure that
guard's own comment describes — "a raw traceback at exit 1" — after the whole
cost model had already run. Measured: rc 1 with a traceback.

`vector-bench run --run-id` is the interesting one. `run_benchmark` builds
`Path(results_dir) / f"{run_id}.json"`, so `--run-id` *is* the basename. And it
already returned exit 2 before the fix. It was right by accident: `_do_run`
catches `(ValueError, OSError)` because #101 widened it for the run-id-collision
case, and `UnicodeEncodeError` happens to be a `ValueError`. What the operator
actually got was `error: 'utf-8' codec can't encode character '\udcff' in
position 3` — a message naming neither the path, nor the write, nor the
`--run-id` they typed.

That changes how the test has to be written. **An exit-code assertion on that
seam passes against the unfixed code and proves nothing.** The separating
observable is the message: before, a bare codec complaint; after, an `OSError`
carrying the full path. So the test asserts the path appears in stderr and that
`codec can't encode` does not. When a seam is already green, find the observable
that isn't.

The widening comment also states the assumption that quietly stopped holding:
"The computation is pure, so `OSError` here only ever comes from the output
write". True of `OSError` — and the failure actually hit is not one. A claim
scoped to a class says nothing about what else the same call can raise.

Worth recording alongside that: `_do_load` takes a `--run-id` too, and it is
*not* exposed. There the id names only a directory (`results/load/<run_id>/`)
and the basenames under it are the derived `matrix.json` and `c<NNN>.json`, so
`_cap_base_for_temp` never sees an operator byte. One flag name, two different
exposures in the same CLI — worth checking which one you have before calling a
seam reachable.

The fix is one line: measure with `os.fsencode`, the filesystem encoding plus
its own error handler. Measured after: `cost_table` gives `could not write …:
[Errno 92] Illegal byte sequence` at exit 2, and `run` gives `error: [Errno 92]
Illegal byte sequence: <path>` at exit 2.

Reverting the single measurement line turns 10 of the 16 new assertions red —
including the `run --run-id` message assertion, the row most at risk of being
vacuous — and leaves the 6 encodable-name controls green.

**Why this work, this session:** found by grepping the portfolio for
`_MAX_TEMP_BASE_BYTES` after hitting the same defect in `llm-eval-harness#226`.
Both of this repo's own open issues are JT-gated decision-revisits, so this
class was the actionable work here.

**Open questions / blockers:** none. Note for future sessions: this repo's
`.venv` has no `mypy` installed, so `ruff check` and `ruff format --check` are
the local gates.

**Next session:** the remaining copies of the helper live in
`python-async-llm-pipelines` and `mcp-server-cookbook`'s `filesystem-sandbox-py`.

## 2026-09-09 — Issue #139: the bool arm landed on every reader and none of the writers
**Duration:** ~55 min · **Branch:** `session/2026-09-09-0722-issue-139`

`bool` subclasses `int`, so `math.isfinite(True)` is `True` and `True < 0` is
`False`. Three reader-side guards in this repo were hardened against exactly
that, each carrying a docstring that explains the harm — `plot_hnsw_frontier`
says a JSON `true` at `mean_recall_at_k` "silently coerces to 1.0 and
fabricates a perfect benchmark row (and can hijack the recommended-defaults
knee)". Nobody asked who *writes* that field.

Fourteen numeric fields across six write-side dataclasses accepted a boolean;
twelve rejected one. Every rejecting field belonged to a sweep that had a
reason to think about booleans — #29's int fields, #127's int fields, #108's
reader. The float half of each class sat two lines away and was skipped.
`LatencyStats.__post_init__` even calls itself "Sibling of the BenchmarkResult
guard (#55)", and `BenchmarkResult` is the one without the arm.

What ended the severity argument was a round trip through the repo's own two
halves rather than a judgement about it: build a `LoadCell` with three
booleans, dump it, and run `scripts/plot_latency.py` on the file it produced.
Exit 2, "ingest_seconds must be a number, not a bool". The reader wraps every
numeric in `_reject_bool_numeric`; the writer wrapped none.

The rule is now one shared **predicate** rather than a raiser, and that shape
is what made it adoptable: six test files pin 22 of the existing messages
verbatim, so a shared raiser would have churned all 22. The definition owns the
rule, each site keeps its wording — and under the bool-arm revert all 22 stay
green while 42 other tests go red, which is the evidence the split was right.

Two fields belonged to no enumeration, which is precisely why they survived.
`LoadCell.concurrency` reads as "already validated by `Workload`" and is not —
different field, different object. `Workload.seed` sits outside #29's list
because #29's rule is "a positive count" and a seed of 0 is legal.

One existing lock had to be replaced rather than kept. `test_the_cli_domain_
matches_the_dataclass_contract` opens "Derive, don't restate" and then restates:
four `inspect.getsource` greps for literal source text. It pinned the guard's
spelling, not its domain, so it went red on a pure refactor — and it could
never have caught the hole that motivated the refactor, because the literal
`math.isfinite(x)` it demanded is the very expression that accepts `True`. It
now runs both sides over one probe table and asserts the accepted domains are
equal.

**Why this work, this session:** both of this repo's open issues (#71, #78) are
maintainer-gated decision-revisits and it had gone six days untouched, so the
hunt was the work. The Backend protocol's three methods each have an issue
history; the entry point with none was the numeric-guard family, and the
reader/writer asymmetry fell out of reading the reader guards' own docstrings.

**Open questions / blockers:** none. Deferred: unifying `cost.py`'s
`_require_whole_number` with the new predicate — genuinely different rules
(whole-number vs finite-float), and merging them would churn
`test_cost_int_field_domain.py`'s message pins for no defect closed.

**Next session:** the reader/writer asymmetry question is portable. Every repo
in the portfolio that hardened a JSON reader should be asked what writes that
field.

---

## 2026-09-10 — the document's headline column read $0.000000 on every row (#141)

**Focus:** `scripts/cost_table.py`'s rendering of `$/query`, and the committed
`docs/cost_per_query.md`.

**How it was found.** This repo's code axes — numeric domains, frozen-dataclass
ingress, bool-subclass guards — have been swept hard, twice to an empty result.
So the angle this time was the published artifact: run the shipped generator and
diff it against what is committed. The diff came back **byte-identical**, which
is the check I actually set out to run, and it passed. The bug was in the values
that scrolled past on the way: `$/query` reads `$0.000000` on all nine rows of a
document titled "Cost per query". A reproducible artifact is not a correct one,
and a regeneration diff can never say so.

Both render sites used `f"${x:.6f}"`, and the committed snapshot's own tiers are
1.7e-8, 5.2e-8 and 2.1e-7 dollars per query. Six decimals cannot hold any of
them.

**The sharpest part is that the repo already names this string as a defect.**
`test_cost_per_query_operand_symmetry.py`'s module docstring says the #129 guard
exists because a sign-only check "would let nan qps yield `usd_per_query=nan`
and inf qps a fabricated `$0.00/query`". So #129 hardened the *computation*
against producing a fake zero, while the *presentation* produced one for every
real value. Every existing assertion in the repo is on the computed float; the
harm #129 names is a string.

And the README had already solved this once. Its own headline table is in
**`$/M queries`** and never prints `$/query` — the honest unit was chosen in one
place, and the artifact the README links to kept a column it could not render.
When two renderings of one quantity disagree about unit, the one a human
maintained is the hint.

**The lock is the deliverable, and it is stated over the value.** #139 in this
same repo learned that the expensive way: it grepped `inspect.getsource` for the
literal `"math.isfinite(...)"`, which pinned the guard's *spelling* rather than
its *domain*, and could never have caught the hole that motivated the fix —
because the literal it required was precisely the expression that accepted
`True`. So the new test asserts, over the *rendered text* of the markdown, the
stdout path, and the committed file, that a strictly positive cost never renders
as zeros. Exactly zero is allowed to, and is the one input for which a string of
zeros is honest.

The wrong-fix arm earned its keep by catching two failure modes rather than one.
A fixed `.12f` still reads zero at 1e-15 and at a denormal, *and* renders
`$123.456` as sixteen-plus characters. Hence a significant-figures rule with a
width cap that falls back to scientific notation — a denormal otherwise renders
about 330 characters of zeros, which is a worse table than the one being fixed.

**Checked rather than reworded:** the "differences come from throughput"
sentence in both the doc and the README. It is an explanatory claim about *why*
three engines agree when they share one stub qps, not a claim that differences
are visible, so it stays. Prose that is already true does not need editing.

**Why this was prioritized.** Both open issues here are JT-gated
decision-revisits, and the priority tier had already been worked this run.

**Open questions / blockers:** none. Deliberately unchanged: the `$/M queries`
column's `.2f`. It is lossy at the margin but it does carry the tier
differences, and widening it is a separate judgement about the published
headline figure and the README table that quotes it.

## 2026-09-21 — Issue #144: a throughput belongs to the engine that measured it
**Duration:** 10 min (measured) · **Branch:** `session/2026-09-21-0818-issue-144`

**How it was found.** vsas' three open issues are all JT-gated, so this was
hunted. I ran the documented regeneration command for `docs/cost_per_query.md`
and read the numbers rather than just checking it reproduced: nine rows, every
one showing `1623.5` qps from the same file — under the doc's own sentence
saying "the cost-per-query differences between engines therefore come from
throughput differences". A comparison `qps` has no dimension to express.

**The second half was worse than the first.** `c001.json` records which backend
produced it, and `cost_table.py` never read the field. With `--load-results`, a
real pgvector run at 842 qps publishes as qdrant's and weaviate's throughput
*and per-query cost*, labelled `(real)`, for two engines that never ran. That is
handoff §10's first rule, and it is the documented workflow — the flag's own
help text describes exactly this.

**The two existing tests that broke are how I found the defect one level out.**
`test_main_no_dry_drops_simulated_marker_from_rows` asserted that `--no-dry`
*removes* the `(simulated)` marker from the same stub-backed file. So a flag the
operator chooses decided whether a number looked real. Provenance is a property
of the measurement, not of the invocation. Both tests are updated with the
reason written into them rather than deleted. Third run in a row where an
existing test had pinned the defect as the spec.

**Scoped to the label, not the model.** Shared throughput per tier is an honest
approximation *once it is labelled as one*; per-engine input is a feature with
real design questions about the results layout, touching D-006. Filed as #145.
The invariant arm — the borrowed rows still carry the number they were given —
is what stops a later change quietly dropping them instead, which would be a
different and louder decision.

**Pinning the prose and the data together.** One generator writes both, so the
test asserts the corrected sentence *and* that the rendered rows really are
identical within a tier. If the rows ever differ, the sentence has to change
with them. A doc assertion alone rots; a data assertion alone misses the claim.

**The fix is invisible on the shipped artifact by construction.** The committed
`stub-10k` run records `backend: "stub"`, which maps to `(simulated)` — exactly
the marker every row already carried. `docs/cost_per_query.md` regenerates with
one line changed: the corrected sentence.

**Anti-vacuity.** 3 arms red at the pre-change sha with the two helpers grafted
in, 10 green — the seven marker unit cases, the backend reader, and two
invariants. Three neighbours built and run, each caught.

**Suite:** 906 → 919 green, 1 skipped. ruff clean. (vsas has no mypy and no
`ruff format --check`; CI lints `src/` and `tests/` only, so `scripts/` is not
covered there.)

## 2026-09-22 — Issue #145: two of the three open questions were already answered in the repo
**Duration:** see the issue's plan/close comment timestamps · **Branch:** `session/2026-09-22-0738-issue-145`

`scripts/cost_table.py` now consumes throughput per `(tier, engine)`.
`--load-results TIER=PATH` is repeatable for the same tier, and which engine a
run directory belongs to is read out of that file's own `backend` field. A tier
with genuinely different per-engine measurements now renders genuinely
different `$/query` cells, which is the comparison the document exists for and
could not previously produce at all.

The issue opened with three design questions and a note that this touches
D-006. Two of the three turned out to be already answered in the repo. *Does the
harness emit per-engine runs?* `LoadMatrix` is documented as "all cells for one
`(backend, workload)` pair", and a `run_id` directory holds exactly that — a run
is already per-engine, so D-007's one-file-per-run-id contract is untouched and
the operator simply points at several directories. *Where should the engine
binding live?* #144 had already decided that: "the marker comes from the data,
not from a CLI flag — provenance is a property of the measurement." A
`TIER:ENGINE=PATH` syntax would make the operator restate what the file already
records, which is #144's defect one level out. The prior decision was not
background; it was the design constraint.

The third question — what a partially-measured tier renders as — was the real
one, and the answer is conditional on whether there is a choice to make. With
one file supplied for a tier (every invocation that existed before this change),
the other two engines borrow it and are labelled `(measured on X, not Y)`:
borrowing from a single source is unambiguous. With two or more, an engine named
by none of them falls back to the default run rather than borrowing, because
picking which of several measurements to attribute to it is arbitrary — and
silently borrowing pgvector's number for weaviate because pgvector was typed
first is the same class of error as publishing one run as all three. The arm
that proves this is not itself arbitrary is the order-independence one: a rule
that depended on argument order would be arbitrary attribution wearing a
deterministic hat.

Both halves are load-bearing, measured rather than assumed: the
borrow-the-first-supplied neighbour goes four arms red, and the never-borrow
neighbour goes eight red including four of #144's own tests.

A latent bug was sitting in the parser the whole time.
`_parse_load_results_overrides` returned a `dict[str, Path]` and assigned into
it, so a repeated tier silently kept the last one — and a repeated tier is
exactly the syntax this feature needed. The flag is `action="append"`, which
promises accumulation; the dict quietly refused it.

Two things I got wrong and the tooling caught. My inverse-ratio identity used a
`rel=1e-3` tolerance and failed on correct output, because the rendered cell
carries three significant figures and a ratio of two such values up to ~0.3% of
rounding — so I derived the bound, wrote the derivation into the comment, and
added the same identity at `rel=1e-12` against the unrounded model so the
looseness is demonstrably presentational. And I called the class `LoadSweep` in
the architecture doc, the decision record, a test docstring and a source
comment; it is `LoadMatrix`. The quoted docstring was right and the name was
invented. The doc-symbol lock caught all five occurrences at once.

Suite 920 → 934. `docs/cost_per_query.md` regenerates with exactly one line
changed — the AC5 prose sentence — and the single-file invocation produces a
byte-identical artifact to the pristine script, diffed directly.

**Open questions:** none. Whether the load harness should grow a sweep that runs
all three engines in one invocation is a harness question, not a cost-table
one, and nothing here blocks it.

## 2026-09-23 — Issue #148: `$/M queries` was still `.2f`
**Duration:** ~10 min (measured) · **Branch:** session/2026-09-23-0800-issue-148

- #141 fixed the `$/query` column and stated its rule over the value — keep enough decimals that a strictly positive number never renders as all zeros. The cell immediately to its right carries the same quantity times a million and was still a fixed `.2f`.
- Measured: `$/M queries` collapses to `$0.00` above 5,638 qps on the committed 1m tier, while `$/query` on the same row reads `$0.00000000470`. The committed 1623.5 qps comes from the stub every row annotates `(simulated)`, so the shipped number sits 3.5× below a cliff a real engine clears routinely.
- Both columns now render through `format_usd_per_query`, and `throughput_qps` gets the same rule from the other direction. `docs/cost_per_query.md` regenerates byte-identically.

**Why this work, this session:** the freshest surface here was the cost-table renderer, and #141's own docstring argued its rule in terms that did not mention dollars.

**Open questions / blockers:** none. `total_usd_month` and the EBS components deliberately stay at `.2f` — they are monthly bills and cents are their unit.

**Next session:** the process note worth carrying is that the first draft of the tests exercised the *formatter*, which was already correct; a call-site revert left them all green. The render-site arms are the ones that matter.

---

### 2026-09-25 — #150: two widths in one sentence, and a threshold that lied about the table above it

The HNSW frontier plotter picks a knee at full precision and then explains the
pick. It rendered the recall floor at two decimals and the recall beside it at
three. That is not the collision this class usually takes — it is an inversion.
At a floor of `0.9451` and a knee recall of `0.9455`, which genuinely qualifies,
the tool printed "knee at recall ≥ 0.95 ... recall=0.946". A collision looks
wrong and makes you check; a mismatch looks fine and states the reverse.

The worse half was the other branch. With a floor of `0.955` it printed "No grid
cell achieves recall ≥ 0.95" directly underneath a table containing a cell at
`0.952` — a claim that is simply false about what is on the screen, with advice
("expand the grid") that is wrong for the actual situation.

Those two branches needed different fixes, and that turned out to be the
interesting part. The knee sentence prints a pair, so the portfolio's usual rule
applies: both sides at the same precision. The other prints a threshold *alone*
as a claim about a table, where no fixed width is safe, because the number is
the claim. It renders exactly instead. I built the obvious "just use a wider
fixed width" alternative and it is still wrong at a four-decimal floor, so that
is a measured dead end rather than an opinion.

One existing test pinned the old string, on the stated grounds that the
committed artifacts depended on it. They don't — the artifacts are grid JSON,
and the README depends on the knee row, which this doesn't touch. The lock's
docstring was a claim like any other, and worth checking before changing it.
While relaxing its literal I added the assertion that carries its real purpose:
the selected cell is unchanged.

## 2026-09-29 — #152: two branches of one `if`, two rules, one flag value (~7 min)

The sharpest shape of the run. `scripts/plot_hnsw_frontier.py` prints
`args.recall_floor` in both arms of one `if`, and D-014 gave them different
helpers. The `else` arm uses `render_exact` under a comment that argues, at
length, that "an absolute claim needs an exact number, and no fixed width
provides one". The `if` arm makes the same absolute claim — "knee at recall ≥ X" —
at three places. `--recall-floor 0.9512` printed `0.951` in one branch and
`0.9512` in the other.

The harm is actionable. The printed floor is a flag value an operator copies
back, and `--recall-floor 0.951` admits cells `0.9512` excluded, so the tool then
recommends a **different knee** — which is this script's whole output. The `else`
branch's existing arm already spells out that argument: "an operator who reads
0.95 and retunes for 0.95 is chasing a floor the tool never used." Nobody had run
it on the neighbouring branch.

It is not D-014's inversion, which is why nothing caught it: the pair still
renders at one precision and in the right order. The ordering is fine and the
floor is a number nobody set.

**Two lessons worth keeping.** First, the existing population arm asserted that
every floor render "goes through a helper" — and the defective call *did*.
`render_comparison` provides a readable ordering and says nothing about a round
trip. Ask of any "routed through a helper" arm which property the helper actually
provides. Second, the locally tempting fix was wrong and only measurement said
so: this repo already has `render_exact`, which the two sibling repos that met
this class first did not, so composing it with a `.3f` recall is the obvious move
— and it restores D-014's inversion (6 red).

Third, smaller: my corpus could not reject a wider fixed width until I widened
it. A `.6f` neighbour was 1 red, and that arm was the byte-identity control, not
a floor-exactness arm — every floor in the table happened to survive six places.
Adding `0.9512345678` took `.6f` and `.8f` to 3 red.

This is the third repo today to get this class and the third signature: leh
shipped `exact_other` alone plus a standalone `render_configured`; prs needed both
flags because one site compares two configured numbers; vsas takes both flags
composed with a pre-existing `render_exact`. leh's one-flag scoping claim was
falsified by prs within the same run, which is the argument for a symmetric
signature here — don't promote a true statement about your current callers into a
contract. Recorded as D-015.

## 2026-09-30 — Issue #154: BenchmarkResult.to_dict copies extra deep
**Duration:** ~4 min · **Branch:** session/2026-09-30-0746-issue-154

- `to_dict` returned `dict(self.extra)`, which is one level deep. Editing a nested value in its output rewrote the frozen record and every later `to_json()`. #135 had made the ingress copy deep because `extra` is free-form, and quoted this egress copy as the half that already worked; both egress arms used flat dicts. It is now `copy.deepcopy`, with nested arms through `to_dict`, `to_json` and `dump_benchmark_json`, plus an AST arm over every `to_dict` in the package.

**Why this work, this session:** found by reading the scope #135 wrote down.

**Open questions / blockers:** none. `mypy src` reports one pre-existing error in `cost.py`; CI doesn't run mypy.

**Next session:** vsas's open issues are all JT-gated decision-revisits (#71, #78, #143).

## 2026-09-30 — Issue #156: --dry says it does nothing, because it does nothing (D-016)
**Duration:** ~2 min · **Branch:** session/2026-09-30-0839-issue-156

- Since #144, `cost_table.py --dry/--no-dry` has had no effect, but its help, the module docstring and architecture.md still described it as controlling the marker. It's now documented as a no-op, `--no-dry` says so on stderr, and a lock requires every argparse flag under `scripts/` and `src/` to be read.

**Why this work, this session:** found by a portfolio-wide sweep for flags that are parsed and never read; this was the only one.

**Open questions / blockers:** #155 is also open in this repo (MEMORY conflict only).

**Next session:** vsas's remaining open issues are decision-revisits.

## 2026-09-30T09:48:28Z — #158: added .env.example

The portfolio handoff asks every repo for a `.env.example`; this one had none. The
README named the three backend connection variables only as `...` placeholders.
The new file gives an example value for each. Weaviate's must be a bare host name,
because the code uses it as both the HTTP and the gRPC host and takes the ports
separately. A test derives the names from the source so the file can't drift.
Part of portfolio-ops#80.

## 2026-10-01 — Issue #160: hnsw_grid speaks each backend's own knob names
**Duration:** ~4 min · **Branch:** session/2026-10-01-0830-issue-160

- `hnsw_grid.py --backend qdrant` (or pgvector / weaviate) could never run: `run_grid` passed the simulator's argument names (`M=`, `ef_search=`, `seed=`) to every adapter, and each one raised `TypeError` at exit 1 before connecting to anything. A knob table now maps each backend's own names, `stub` is refused with exit 2, and tests bind the kwargs against every adapter's real signature, including one test through `run_grid` itself. 17 new tests; four revert probes all red.

**Why this work, this session:** found by this run's hunt. The README and D-009 both promise this path.

**Open questions / blockers:** none.

**Next session:** the hunt's two other vsas findings (`load` concurrency above `n_queries`, and `cost_table` silently dropping files).

## 2026-10-01 — Issue #162: load refuses a concurrency level above the query count
**Duration:** ~3 min · **Branch:** session/2026-10-01-0850-issue-162

- `vector-bench load --queries 20 --concurrency 1,20,1000` published a "concurrency 1000" row, but at most 20 queries can ever be in flight. That level is now refused before ingest (exit 2). The boundary `c == n_queries` stays legal, and a test checks that it really runs that many at once.
- One existing CLI test had run levels 1,10 over 5 queries, i.e. the defect itself; it now uses 10 queries. 5 new tests; two revert probes are red.

**Why this work, this session:** found by this run's hunt.

**Open questions / blockers:** none. Merge #161 first, then this one; both append to MEMORY.

**Next session:** decide whether cost_table's silently dropped unnamed tier files fall under D-013.

## 2026-10-01 — Issue #164: atomic_write_text honours the umask and keeps the target's mode
**Duration:** ~4 min · **Branch:** session/2026-10-01-0848-issue-164

- `atomic_write_text` created its temp file through `NamedTemporaryFile`, which is always 0600. `os.replace` carried that mode onto the target, so with umask 022 a new artifact came out 0600 and an overwrite of a 0644 file left it 0600. The temp file is now created with `O_EXCL` and mode 0o666, so the kernel applies the umask. When the target already exists, its mode is copied onto the temp file before the rename. The name cap, surrogate handling, fsync and cleanup are unchanged. A new test module checks umask 022, 077 and 002, overwrites of 0644, 0600, 0640 and 0664, and `dump_benchmark_json` as a real caller. Suite went from 1006 to 1017. Restoring the old helper turned 6 tests red.

**Why this work, this session:** portfolio-ops#81 measured the same defect in every atomic-write helper in the portfolio.

**Open questions / blockers:** none.

**Next session:** vsas's remaining open issues are JT-gated decision-revisits.

## 2026-10-02 — the test session fails if any test rewrites a committed file (portfolio-ops#79)

Ported from python-async-llm-pipelines#115, where a test overwrote a committed
artifact on every CI run. The overwrite only happened on Linux, so nobody
noticed. `tests/_committed_files_guard.py` records a hash of every git-tracked
file when the session starts and fails the session if any changed or
disappeared. It covers every tracked file, not only `docs/`, because committed
outputs live in different places in each repo and no current test writes any of
them. A self-test runs a real inner pytest session in a throwaway git repo
using the same guard file. A test that writes a tracked file fails that
session, a test that deletes one fails it, and a test that writes only under
`tmp_path` passes. Checked here by running a throwaway test that appended to
`README.md`: the session failed and named the file.

## 2026-10-02 — recall_at_k refuses a bare string of ids (#167)

Found by a portfolio-wide sweep for public parameters typed as a collection of
strings that don't refuse a bare one. `recall_at_k("abc", "cba", 3)` reported a
perfect 1.0 for two different ids, and `recall_at_k(["c1"], "c1", 5)` reported
0.0 for a correct prediction, because a string is compared character by
character. `ground_truth_topk` has the same shape for `corpus_ids`. Both
exported functions now raise with the working spelling. The harness always
passes lists, and a test pins the stub backend's recall at exactly 1.0 through
`run_benchmark`. 12 new tests.

## 2026-10-02 — the HNSW grid refuses a repeated axis value (#169)

`hnsw_grid.py --M 8,8` ran two cells with the same name. The second run's
result file overwrote the first, while `grid.json` still listed both, and the
frontier plot then kept whichever happened to be faster. `vector-bench load`
already refuses the same collision. The grid script now does too, with exit 2,
before anything is written. 5 new tests.

## 2026-10-02 — the demo's "real qps" hint does what it says (#171)

The demo script ends by suggesting a `cost_table.py` command for real
throughput. That command read the default stub run, so its output matched the
simulated table. With no `--out`, it also overwrote the committed
`docs/cost_per_query.md`. It now passes `--load-results` and writes to
`/tmp`. A test checks every `cost_table.py` command the demo prints.

## 2026-10-05 — the cost table credits the file it actually read (#174)

The cost table names the results file each row's throughput came from. With
`--results-dir` pointing somewhere else, it still printed the committed
`results/load/...` path. So a test copy reporting 50 queries per second was
credited to the committed file, which says 1,623. The source column and the
method note now name the directory actually read, and the default run's output
is unchanged byte for byte. One of my checks couldn't tell a resolved path
comparison from a textual one until I gave it a path spelled with `..`.

## 2026-10-05 — the cost table's error hints work when followed (#176)

When a results file was missing, the cost table suggested a command that
quietly does nothing. A run without the single-client level wouldn't produce
the file anyway. It now names the real `vector-bench load` command and says
the run must include concurrency 1. When the Terraform file named an instance
type with no price, it blamed the throughput file and gave advice only library
users can follow. It now names the Terraform file and where the script's
prices come from. One test follows the first hint literally with the stub
backend and reruns the cost table.

## 2026-10-06 — both demo stages run this checkout's code (#178)

The demo script's first stage ran the `vector-bench` command found on the
shell's PATH. That command belongs to whichever install created it: on this
machine it was a different checkout of the repo on an older Python, so a fresh
clone's demo recorded code the clone did not contain. Both stages now run this
checkout's package with the same interpreter, and the script prints that
interpreter's repo-relative path rather than an absolute home directory.

## 2026-10-06 — the cost doc names the throughput it divides by (#180)

The cost-per-query document said it divides by the single-client "p50"
throughput. The number it uses is the measured rate, queries divided by
wall-clock time, which is a little lower than a rate computed from the median
latency (1623.5 against 1634.2 queries per second in the committed run). The
document now describes the measured rate, which is also why it is the more
conservative choice.

## 2026-10-06 — a forced rerun can no longer leave stale load results (#182)

Re-running the load benchmark with `--force` rewrote the run's files but left
any per-concurrency results the new run did not produce. A rerun without
concurrency 1 kept the old run's `c001.json`, and the cost table then used that
stale file as this run's throughput. The rerun now removes the old cells, and
the cost table refuses a `c001.json` that the run's own index file does not
list.

## 2026-10-06 — each pgvector grid cell builds its own index (#184)

The pgvector backend created its table and HNSW index only "if not exists". In
an HNSW parameter grid each cell makes a new backend, but Postgres kept the
first cell's index, so every later cell measured the first cell's settings
while being labelled with its own. A different vector size also failed against
the old column. The backend now drops and recreates its own table and index
for each run. I could not run pgvector itself here; the Postgres behaviour
behind the bug was confirmed separately, and the PR says so.

## 2026-10-06 — a failed load-test query stops the rest of the level (#186)

The load harness queues every query of a concurrency level up front. When one
failed, Python's thread pool still ran every remaining queued query against
the backend before reporting the error: all 200 queries and 5.5 seconds on a
slow stub, which could be minutes of load on a real database. The queued
queries are now cancelled on the first failure, and only the ones already
running finish.

## 2026-10-07 — the pgvector grid checks pgvector's limits first (#188)

pgvector won't build an HNSW index whose ef_construction is less than twice M,
and the README's example grid contains one such pair, so a pgvector run died
partway through with half its files written. The pgvector adapter now knows
pgvector's limits, and the grid script checks every cell before running any,
exiting with a clear message instead. The README says which value to use.
## 2026-10-07 — the pgvector load test gives each worker its own connection (#191)

The latency-under-load study ran all its worker threads through a single
database connection, so raising "concurrency" only made threads wait their
turn. Each thread now gets its own connection, and each connection applies the
backend's search setting (it's per-connection in Postgres, so a naive fix
would have quietly reverted workers to the default). Also filed #190 for JT:
pgvector returns at most ef_search rows, which caps recall when k is larger.
## 2026-10-07 — the Qdrant backend works with today's qdrant-client (#193)

The Qdrant adapter called a client method (`search`) that qdrant-client 1.19,
the version that installs today, removed, so every Qdrant benchmark crashed on
its first query. It now uses `query_points`, which exists from the oldest
version the project supports (1.10) to the newest. Checked against the real
library at both versions.
## 2026-10-07 — a missing backend setting is a clean error (#195)

Running the benchmark against Qdrant or Weaviate without the library installed
or the URL set crashed with a Python traceback. It now prints one error line
and exits with the "operator error" code, like the CLI's other input mistakes.
## 2026-10-08 — the HNSW grid script reports a missing backend setting cleanly (#197)

Yesterday's fix (#195) made `vector-bench run` and `load` print one error line
when a backend's library or URL is missing. The HNSW grid script builds
backends the same way and was missed. It still crashed with a traceback and
left an empty output folder behind. It now prints the same one-line error,
exits with the operator-error code, and creates nothing. A backend that fails
partway through a grid is still treated as a real failure.
## 2026-10-08 — a run id has to be a plain name (#199)

The run id becomes a file or folder name under the results folder, and nothing
checked it. `..` wrote the load study's files into the folder *above* the
results folder, an empty id wrote a hidden `.json`, and an id with a slash
produced a run the latency-chart script then couldn't draw. `run` and `load`
now refuse those ids with a one-line error before doing any work. Ordinary ids,
including ones with dots or spaces, are unaffected.
## 2026-10-08 — saving to a symlink updates the file it points at (#201)

The helper that saves benchmark artifacts safely (write a temporary file, then
swap it into place) swapped it onto the symlink itself when the save location
was a symlink. The link turned into an ordinary file, and the file it pointed
at was never updated. A plain save writes through the link, and now this
helper does too. Ordinary paths behave exactly as before.

## 2026-10-08 — Qdrant ingest is split into requests the server accepts (#203)

The Qdrant adapter sent the whole corpus to the server in a single request.
Qdrant rejects request bodies over 32 MiB by default, which at 768 dimensions
means anything above roughly 2,000 vectors, so every Qdrant command in the
README failed during ingest. Ingest now sends batches sized from the vector
dimension, about 5 MiB each. Checked against a real Qdrant 1.14.0: 8,000 and
20,000 vectors failed before the change and pass after it, with recall 1.0.

## 2026-10-08 — Qdrant results now measure the HNSW index (#205)

By default Qdrant doesn't build an HNSW index for small collection segments,
and for larger ones it builds the index in the background after the data is
written. The benchmark started timing queries straight away. That meant
corpora below about 50,000 vectors were searched by brute force (recall 1.0 at
any search setting), and larger ones were measured while the index was still
half built. The adapter now tells Qdrant to index every segment and waits until
the index is complete before ingest returns, the same state pgvector and
Weaviate are already in when their ingest finishes. Checked against a real
Qdrant 1.14.0. This change and #204 edit adjacent lines, so merge #204 first and
rebase this one.

## 2026-10-09 — The benchmark checks it can save its results before it runs (#207)

Before running, `run` and `load` already checked that they would not overwrite
an earlier result. Their own comments say why: so you don't pay for the whole
benchmark only to find the destination blocked. They did not check that the
results folder could be written at all. A results path pointing at a file let
the full ingest and query run, against a real cloud database if that was the
backend, and then failed. They now check writability up front too, the same way
the real write would.

## 2026-10-09 — A tiny Qdrant corpus is refused instead of waiting an hour (#209)

Earlier in this run I merged a change that makes the Qdrant backend wait until
its search index is fully built. Measuring with a real Qdrant showed that
Qdrant never builds the index when the vectors total less than 1 KB, so a tiny
test run (3 vectors of 64 numbers, for example) would wait the full hour and
then fail with a traceback. The backend now refuses a corpus that small
straight away, explaining that it could only measure a brute-force scan. The
benchmark commands now report any backend failure during a run as a clean
error rather than a crash.

## 2026-10-09 — The pgvector load test fits the database's connection limit (#212)

The Postgres backend gives each worker thread its own database connection,
for real parallelism. Those connections were only closed at the very end, so
each concurrency level kept the previous level's connections open. At the
default levels (1, 10, 100), a standard Postgres ran out of connections during
the last level, after everything else had run. Each level now starts on fresh
connections. A level larger than the database can actually serve for this role
is refused up front, with the numbers.

## 2026-10-12 — Qdrant ingest stops using a deprecated client call (#211)

Each Qdrant run cleared its collection with `recreate_collection`, which the
current qdrant-client marks for removal. The same thing happened to `search`
before, and nobody found out until runs broke, because every test used a fake
client that had whatever method the code called. Ingest now checks whether the
collection exists, deletes it if so, and creates it. A new test runs ingest
and query through the real client's in-process mode, with deprecation warnings
turned into errors, and CI now installs the Qdrant extra so that test runs. The
fix was confirmed against a real Qdrant 1.14 server.

## 2026-10-12 — Weaviate ingest uses current arguments and stops on failed objects (#215)

The Weaviate adapter created its collection with two arguments the current
client marks as deprecated. That is the same risk that already broke Qdrant's
search once. Separately, when some objects in a batch failed to load, the
client only logged a message and carried on, so a benchmark could run on an
incomplete index and publish the result. Ingest now uses the current
arguments and raises an error if any object failed. Both were checked against
a real Weaviate 1.34 server, the version the deployment pins.

## 2026-10-12 — The plotting and cost scripts reject bad files cleanly (#217)

`plot_hnsw_frontier.py` crashed with a raw Python error on a grid file of the
wrong shape, such as an empty object or a list, while its sibling scripts
reject the same files with a clear message. On the Python version CI uses,
all three scripts also crashed on extremely nested JSON. The cost table
crashed when its `matrix.json` wasn't an object. All of these now exit with
code 2 and a message naming the file.

## 2026-10-13 — Qdrant queries actually use the HNSW index (#219)

An earlier fix (#205) made Qdrant build its search index at any size and wait
for it before timing queries. Measured against a real Qdrant, the index was
built but not used: Qdrant's query planner does a brute-force scan of any
collection smaller than 10,000 KB of vectors, which is about 40,000 vectors at
64 dimensions. So the documented 64-dimension tuning grid still reported a
perfect recall of 1.0 whatever the search setting. Qdrant's own counters showed
every search taking the brute-force path. The backend now sets that threshold
to Qdrant's minimum (10 KB). On the same grid, recall now rises with the search
setting (0.62, 0.76, 0.97), the way an HNSW index should behave. Corpora under
10 KB are tracked separately in #220.

## 2026-10-13 — Qdrant's tuning settings are checked before a grid runs (#222)

An earlier fix (#188) made the tuning grid check pgvector's index settings up
front, so a bad combination fails before anything runs. Qdrant never got that
check. A grid with a Qdrant setting the server refuses died partway through,
with some results written and no summary. A search setting of 0 failed only
after the whole data load, on the current Qdrant. A graph setting of 0 was
accepted, but it turns the index off, so that grid cell quietly measured a
brute-force scan. Both the Qdrant backend and the grid now refuse those values
before connecting to anything, with the same clean error pgvector gives.
Weaviate's limits haven't been measured yet, so it isn't covered.

## 2026-10-13 — Weaviate's tuning settings are checked before it runs (#224)

pgvector and Qdrant got up-front checks on their index settings. Weaviate's
adapter still passed its settings straight to the server. On the pinned
Weaviate 1.34, a search setting of 0 or below isn't an error: Weaviate treats
it as "pick automatically" and searches with a setting of at least 100. So a
tuning-grid row labelled "0" published the much higher recall of that bigger
search. Graph settings below 4 (or a connection count of 2048 or more) were
refused by the server only after the grid had already written earlier
results, which ended in a raw error. The Weaviate backend now rejects all of
these before it connects. Weaviate doesn't quietly fall back to a brute-force
scan on small collections, so the problem Qdrant had there doesn't apply.

## 2026-10-14 — The default grid backend is checked before any cell runs (#227)

The tuning grid checks pgvector's and Qdrant's settings up front. The default
simulated backend wasn't in that list. It did refuse a setting of 0, but only
when it reached that cell, so a grid like `--M 8,0` first ran and saved the
M=8 result, then stopped with no summary file. Run into a folder that already
held a grid, it overwrote one of the old grid's results with a different
workload, which left the folder's summary and results out of step. The grid
now checks the simulated backend's settings for every cell before it runs
anything, so a bad value leaves the output folder exactly as it was.

## 2026-10-14 — Weaviate's settings are also checked across the whole grid (#228)

Yesterday's Weaviate fix added the settings check, but it left the up-front
grid check for later, until the Qdrant change it depended on had merged. Both
have now merged, and the grid still checked Weaviate one cell at a time, so a
bad value in a later cell left the earlier results on disk. The grid now checks
Weaviate's settings for every cell before it starts, the same as for the other
backends. A test now fails if a backend the grid can sweep doesn't have this
up-front check.

## 2026-10-14 — Old high-concurrency cells are cleaned up, and a bad seed is named (#230, #231)

Two small fixes from the same session. First: when you rerun a load study
with `--force`, the previous run's per-concurrency result files are supposed
to be removed. The cleanup only matched three-digit names (`c001.json` to
`c999.json`). A run at concurrency 1000 writes `c1000.json`, so that file
stayed behind next to a summary that no longer listed it. The cleanup now
matches any name the writer can produce, and still leaves other files alone.

Second: a negative `--seed` was only rejected deep inside a run, by numpy,
with a message that named no setting. `vector-bench load` showed it as
"--concurrency invalid", which pointed the operator at the wrong flag. The
workload now checks the seed with numpy when it is created. All three entry
points (`run`, `load`, `hnsw_grid.py`) report "seed must be a valid numpy
seed" before doing any work.

## 2026-10-14 — The HNSW frontier plotter checks every field it uses (#226)

`plot_hnsw_frontier.py` validated a grid file before drawing it, but only some
of the fields. A grid with no vector count or dimension in its workload, or a
row with no `run_id` or no `M` / `ef_construction` / `ef_search`, crashed with
a raw error. In the knob case this happened after the chart image had already
been written. A row with `M: true` was printed in the table as "True". The
validator now checks every field the plotter reads, so a bad file is refused
cleanly at exit 2 with nothing written. The workload's size fields are only
required when the default chart title is drawn, because `--title` doesn't
use them.

## 2026-10-14 — Qdrant refuses corpora too small to measure a real index search (#220)

The Qdrant backend already refused a corpus under 1 KiB of vectors, because
Qdrant never builds an index for one, so the benchmark would only time a
brute-force scan. Yesterday's work found a second limit: below 10 KiB, Qdrant
builds the index but its query planner still scans every vector. A corpus
between 1 and 10 KiB therefore passed the check and published brute-force
numbers as if they were HNSW numbers. The floor is now 10 KiB, the larger of
the two limits, and the error message explains both. Several Qdrant tests
used corpora of 1.5 to 2 KiB and were moved above the new floor. No
published number changes, because no committed result comes from Qdrant.

## 2026-10-14 — missing-backend hints no longer point at tensorchord's package (#234)

The pgvector, Qdrant and Weaviate backends' "missing extra" errors told the
operator to run `pip install 'vector-bench[...]'`. This repo isn't on PyPI, and
`vector-bench` there is tensorchord's unrelated benchmark package. The hints, and
the backends package docstring, now say `pip install -e '.[extra]'` from the
checkout, as the README does. A new test fails if any tracked file tells the
reader to install this project's name from an index.

## 2026-10-15 — Postgres now starts on the pgvector benchmark instance (#237)

The pgvector instance formats its data disk and mounts the top of that disk
into the container as Postgres's data directory. A freshly formatted ext4
disk always has a `lost+found` folder at the top, and Postgres refuses to set
up a database in a folder that isn't empty. So the container failed on every
start and the instance never accepted connections. The data directory is now
a subfolder (`pgdata`) on the same disk, which is what Postgres's own error
message suggests. A new test reads the startup script and fails if the data
directory is ever set back to the top of the disk or moved off it.

## 2026-10-15 — pgvector refuses an index type it cannot build (#239)

The pgvector backend's `index_method` option took any string, but only
`"hnsw"` ever created an index. `"ivfflat"` (which two tests treated as
supported), `"HNSW"`, or a typo was accepted. The backend loaded the data into
a table with no index, so every query was a full exact scan. That run reported
perfect recall at brute-force speed and labelled it pgvector, which is the
kind of measurement the Qdrant backend already refuses. Any value other than
`"hnsw"` is now rejected when the backend is constructed. The command line and
the grid script never set this option, so no published number changes. Real
ivfflat support would be new feature work.

## 2026-10-15 — plot_latency refuses a matrix its own writer would not produce (#241)

`scripts/plot_latency.py` converted each cell's numbers with `int()` and
`float()` before the cell's own checks ran, so those checks only ever saw the
converted value. A concurrency of `"1"` or `10.9` in a hand-edited or
externally produced `matrix.json` loaded as `1` or `10`. When two cells ended
up at the same level, the latency table showed only the first, so a measured
row disappeared while the script still exited 0. The reader now hands the raw
values to the cell checks and refuses a matrix that lists a level twice,
matching what `vector-bench load` already refuses when writing. The committed
`stub-10k` table renders exactly as before.

This session also re-checked the metrics. The percentile helper matches
numpy's linear method. `cost_table.py --dry` regenerates the committed cost
doc byte for byte. The README latency table matches `matrix.json`. The two
mismatches found (the stale knee, and recall under 1.0 at
`ef_search >= n_vectors`) are already tracked as #78 and #71.

## 2026-10-16 — The cost table refuses a throughput written as text (#243)

The cost table reads the measured queries-per-second from a load-test result
file. If that number had been written as text, for example `" 1_623.5"`, it was
quietly converted and used for every row of the published table. Yesterday's
#241 stopped the latency plot from doing the same thing with the same field.
The cost table now refuses it with a clear error and exit code 2.

## 2026-10-19 — The HNSW grid refuses a too-small Qdrant corpus up front (#245)

Qdrant searches by brute-force scan when a collection holds less than 10 KiB
of vectors, so the Qdrant backend refuses such a corpus. The grid script only
hit that refusal inside the first cell, after creating the output directory,
so it crashed with a traceback and left an empty directory behind. The size
depends only on `--n-vectors` and `--dim`, so the grid now checks it before
connecting, next to the HNSW bounds check #222 added, and exits 2 with one
`error:` line. A failure in the middle of a run is still reported as it was.

## 2026-10-19 — The frontier plot refuses a grid that repeats a run id (#247)

`scripts/plot_hnsw_frontier.py` decides which points to draw in red, as
frontier points, by checking each cell's `run_id` against the frontier's run
ids. When a dominated cell had the same `run_id` as a frontier cell, it was
drawn red too, even though the table printed below the chart correctly left it
out. The grid writer never produces repeated run ids (#169), so the plot now
refuses such a grid with exit 2 and draws nothing, the same way #241 made the
latency plot refuse a repeated concurrency level.

## 2026-10-19: The cost table no longer silently drops a load-results file (#249)

When two or more load-test result directories were given for the same tier,
any file whose `backend` named no engine (the stub run, a missing field, or a
typo) was read and then quietly left out. The table was still published at
exit 0, and that measurement appeared nowhere in it. D-013 already refuses two
files that claim the same engine, because one of them would otherwise be thrown
away without notice. This applies the same rule here: the script now exits 2
and names the file. Supplying a single engine-less file still works as the
tier's fallback, exactly as before.

## 2026-10-20: The HNSW grid reports a mid-run backend failure cleanly and clears old cells on rerun (#252)

There were two gaps in `scripts/hnsw_grid.py`. First, when a backend failed
while a grid cell was running (Qdrant reporting its index was not built in
time, for example), the script crashed with a traceback at exit 1.
`vector-bench run` and `load` print one `error:` line and exit 2 for the same
failure (#209), and the grid now does the same. Second, rerunning the grid
into a directory that already held results left the old run's cell files in
place, beside a `grid.json` that no longer listed them. The script now removes
cell files it did not write in this run, before it writes `grid.json`, the
same way `load --force` clears old `c<NNN>.json` files (#182, #230). Only files
named exactly like a grid cell are removed.

## 2026-10-20: Load tests no longer time pgvector's connection setup (#251)

Since #212, every concurrency level starts pgvector on fresh connections. Each
worker opened its connection and set `hnsw.ef_search` during its first query,
so that setup was counted in the query latency and in the throughput. Each
worker now does this once before the timed queries start. A barrier makes sure
every worker gets its own warm-up. The surprise was at concurrency 100. The
slow connects had also slowed how fast new threads started, so the old c=100
level only ever had about 50 queries in flight. With the fix it really runs
100, and its latency goes up rather than down. Backends without the hook
have the same shortfall. Fixing that would change what the committed stub
numbers mean, so it is filed as #254 for JT to decide. No committed artifacts
were regenerated.

## 2026-10-21: A failed HNSW grid rerun keeps the previous grid intact (#258)

`scripts/hnsw_grid.py` wrote each cell's file as soon as that cell finished,
and wrote `grid.json` last. When a rerun into an existing directory failed
partway through, the old `grid.json` stayed beside cells that already held the
new run's numbers. The frontier plot reads only `grid.json`, so it drew the old
grid while the cell files said something else. The grid now holds every cell's
result in memory and writes the cells and `grid.json` only after the last cell
succeeds, which is the order `load` already used. A failed run writes nothing,
so the previous grid stays exactly as it was. The check that refuses an
unwritable output directory before any work runs (#207) moved into the grid
script, because the per-cell runner no longer writes the file itself.

## 2026-10-21: The HNSW frontier plot refuses out-of-range grid cells (#257)

`scripts/plot_hnsw_frontier.py` checked that each grid cell's recall and
latencies were finite numbers, but not that they were in range. A hand-edited
`grid.json` with a recall of 9.7 was printed in the table and published as the
recommended default, with exit 0. Negative recall, negative latencies and a
knob of 0 got through the same way. The comment that claimed a read-path
check named `_coerce_number`, a function that never existed. Each cell is now
checked with the same rule the writer uses (`is_valid_number`, as
`BenchmarkResult` and `LatencyStats` call it), and the knobs must be at least
1. A bad cell exits 2. One test runs the same values through the reader and
the writer, so their ranges cannot drift apart again. Another test checks that
the function the comment names really exists.

## 2026-10-21: An unreachable database server is a one-line error, not a traceback (#256)

If `QDRANT_URL`, `WEAVIATE_HOST` or `PGVECTOR_DSN` was set but the server could
not be reached (wrong host or port, a DSN typo, the server down), `vector-bench
run`, `load` and the HNSW grid script crashed with the client library's own
traceback at exit 1. The grid also left an empty output directory behind. Each
adapter now turns those connection errors into the repo's `BackendError`. The
message names the target with any password replaced by `***`, so the commands
print one `error:` line and exit 2, the same as for an unset URL. Qdrant's
client does not connect when it is created, and pgvector used to connect only
at the first insert, so both now contact the server in their constructor. That
is what keeps the grid from creating its output directory first. Two mid-run
cases are still unwrapped: a pgvector statement failing on an open connection,
and a Weaviate query losing gRPC.

## 2026-10-22: Every load level starts all of its workers (#254)

A load level runs its queries on a thread pool of size `c`, but the pool only
starts a new thread when no worker is idle. When queries are fast it kept
reusing the first few threads. #251 fixed this for pgvector, whose per-thread
warm-up holds every worker at a barrier until all `c` have started. Backends
with no warm-up hook (stub, hnsw-sim, qdrant, weaviate) were still short: the
stub's c=100 level ran on about 50 threads with 30 to 37 queries in flight,
and the cell still said 100. The barrier now runs for every backend, with
nothing to do when there is no hook, so the stub's c=100 reaches 100 in flight.
The tests count the workers alive when the first timed query starts. That count
is fixed by the barrier, unlike peak in-flight, which very short queries cannot
hold at `c` even on a correct pool. The committed `stub-10k` c=100 cell and the
README row that quotes it were measured the old way. Whether to regenerate or
label them is JT's call, so #254 stays open. The c=1 cell, the one the cost
table reads, is unaffected.

## 2026-10-22: A database server lost mid-run is a one-line error, not a traceback (#264)

#256 handled a server that cannot be reached at startup. A server lost
partway through a run still crashed `vector-bench run`, `load` and the HNSW
grid with the client library's traceback at exit 1. For pgvector the error
was `AdminShutdown`, from a terminated backend or a shutdown. For Weaviate it
was a `WeaviateQueryError`, raised after about a minute of gRPC retries. The
pgvector adapter now wraps psycopg's `OperationalError` from every statement
it runs in the same password-redacted `BackendError`. A bad statement keeps its
own error type. Weaviate raises the same `WeaviateQueryError` for a query the
server rejects, so that adapter wraps it only when the client's "gave up
retrying" error is in its exception chain. Both cases were reproduced against
a real Postgres and a real Weaviate binary before and after the fix. Each one
now prints a single `error:` line and exits 2. The empty run directory left
behind is not fixed here: the pre-flight write check from #207 creates it, for
any mid-run failure.

## 2026-10-22: The HNSW frontier plot checks each cell against its backend's limits (#266)

#257 made `scripts/plot_hnsw_frontier.py` refuse a knob below 1, the only
limit all four backends share. Each backend's own limits were not checked on
read. A real pgvector grid with one cell hand-edited to `M=5000,
ef_search=99999` got that cell published as the recommended default at exit
0, although pgvector allows M up to 100 and ef_search up to 1000. The grid
writer refuses such a cell before anything runs. The plot script now reads
the grid's `backend` and runs the writer's own check table
(`hnsw_grid._HNSW_BOUNDS`) over every cell. The table is imported, not
copied, so the two cannot drift apart. A cell outside the limits exits 2 with
the cell and the limit it broke. A backend name the grid writer would never
record is refused too. A grid with no `backend` key is checked against the
floor of 1 only, as before.

## 2026-10-23: Each pgvector load worker runs one untimed search before the timer starts (#265)

#251's warm-up opened each worker's connection and set `hnsw.ef_search`. Each
worker still gets a new Postgres server process at every level, and that
process's first real search pays a one-off cold start. On a local PG 17
(2000 × 64) the first query took 1.44 ms against about 0.3 ms afterwards, so
every worker's first timed query was slow. `prepare_thread` now runs one
search with the same statement the timed queries use, after the SET. The
issue suggested a cheaper pair of statements: a zero-row table read and a
vector cast. Measured, they only brought the first query to 0.55-0.80 ms.
Only a real index search warms the HNSW scan. Over 300 queries the c=50 p95
fell from 10-12 ms to 8-9 ms and throughput rose by about a quarter. c=1 did
not change. The warm-up is skipped before anything has been ingested. The
issue thought the committed pgvector load results needed regenerating, but
none are committed: `results/load/` holds only the stub run.

## 2026-10-23: The HNSW frontier plot rechecks the grid's workload and Qdrant's corpus floor (#271)

#266 made the plot script recheck each cell's knobs against the grid writer's
own limits. It did not recheck the grid's other limit, Qdrant's 10 KiB corpus
floor (#245), and it did not look at the workload at all. A real grid
hand-edited to say `backend: qdrant` with 30 vectors was charted and
tabulated at exit 0, although the grid writer refuses those flags. The same
happened with a negative vector count, a zero dimension or query count, and
`top_k` larger than the corpus. The plot script now rebuilds the grid's
`Workload`, which runs the writer's own checks, and applies the imported
corpus-floor table. A bad grid exits 2 naming the field, before any chart is
drawn. A grid whose workload has only `top_k` (allowed under `--title` since
#226) is not rebuilt, because that would mean inventing the missing counts.

## 2026-10-23: `vector-bench run` and the HNSW grid warm the backend before timing (#270)

#269's warm-up search ran only under `load`. `run_benchmark` is what
`vector-bench run` and every `hnsw_grid.py` cell use, and it timed its first
query right after ingest. Each grid cell builds a new backend and connection,
so each one paid pgvector's cold first search. On a local PG 17 (2000 × 64)
the first query was the run's slowest in 5 of 5 runs. It took about 1.4-2 ms
against a typical 0.3-0.4 ms, so `max_ms` read 3-4x high, and at 50 queries
p99 did too. `run_benchmark` now calls the backend's `prepare_thread` hook once,
after the ingest timer stops and before the first timed query. Afterwards the
first query was never the max, and p99 fell to about 0.5 ms at both sizes. A
backend without the hook runs as before. No committed result was measured on
pgvector, so nothing needed regenerating.

## 2026-10-26: The pgvector image is pinned to a version (#274)

D-004 says every engine's Docker tag is pinned so a rerun gets the engine that
was benchmarked, and it listed `pgvector/pgvector:pg16` as one of the pins. It
is not a pin. `pg16` follows the newest pgvector release. On Docker Hub today
it has the same digest as `0.8.7-pg16`, pushed on 1 October, and 0.8.4, 0.8.5
and 0.8.6 are listed with digests of their own. The module now defaults to
`0.8.7-pg16`, and `docs/infra.md` says so. D-004 keeps its original text with
a dated correction note added below it. A new test refuses any engine module
whose `image_tag` default has no version number. It also checks that the
pgvector tag stays on a Postgres major below 18, because the data-directory
check depends on that. The floating tag doesn't record which pgvector earlier
runs used, but no committed result was measured on pgvector.

## 2026-10-26: The latency plot refuses a run id or backend the writer can't produce (#275)

`plot_latency.py` names each chart `{run_id}_{backend}_n{n}.png` using the
values in the input `matrix.json`, and it never checked them. A hand-edited
`run_id` of `../escaped` put the chart in the parent of `--out-dir` without
an error. A numeric `run_id` charted normally. A numeric or null `backend`
crashed with a traceback. The writer refuses all of these: since #199 a run
id must be a single path component, and the backend is always a name string.
The reader now applies the same rule to both fields, on the matrix and on
every cell, and exits 2 naming the field before anything is printed or
written. The committed stub matrix and every backend name the writer uses
still load.

## 2026-10-26 — A NUL byte in a run name is refused (#278)

The run-name rule that both writers use, and that `plot_latency` now applies to
the files it reads, accepted a NUL character. A hand-edited matrix with one in
its run name or backend printed its table and then crashed with a traceback
when it tried to write the chart. The rule now refuses a NUL too, so the
script exits 2 and names the bad field before printing anything. Four new
tests; all four fail without the fix.

## 2026-10-27 — The infra cost table now matches the cost model (#280)

The per-tier cost table in `docs/infra.md` and the README's "the 100m tier costs
~$4.47/hr" were written by hand in the first PR and never checked against the
repo's own cost model. Running the model on the tiers that Terraform deploys
gives a 100m storage cost of $0.74/hr, not $1.45, and a total of $3.76/hr, not
$4.47. An 8-hour window at 100m costs about $30, not $36. The smaller tiers were
over-stated the same way. The table and the README now carry the model's
numbers. A new test recomputes every cell from the Terraform tiers and the
price snapshot, so a price or sizing change that leaves the doc behind fails
CI. The cost model itself is unchanged: whether to add the root volume and the
public IP charge is #282, which is JT's call.

## 2026-10-27 — Run names can't contain control characters or line breaks (#281)

The run-name rule refused a NUL character after #278, but a newline or
carriage return still got through. `vector-bench load` accepted a run name
with a newline in it, created a results folder with the newline in its name,
and exited normally. `plot_latency` then printed a latency table whose header
was split across several lines. The rule now refuses every control character
and both Unicode line and paragraph separators. That set comes from the Unicode
character tables, not from a hand-written list. The same rule covers `run`,
`load`, and the run name and backend that `plot_latency` reads. Ordinary
names, including accented letters, CJK, spaces and pipes, still work. There are
22 new tests, and 16 of them fail without the fix. The other six are the
ordinary-name checks.

## 2026-10-28 — Database passwords no longer leak into error messages (#285)

When the benchmark cannot reach Postgres, it prints the connection string
with the password hidden. The hiding missed three cases: a password containing
`&`, a password with an escaped space, and the separate `sslpassword` setting.
In each case part or all of the secret was printed. The two connection-string
styles are now handled separately, and the error text the database driver
echoes back is scrubbed of the password in every spelling it can take. PR #286.

## 2026-10-28 — A line break in a results folder name no longer breaks the cost table (#288)

The cost table names the folder each throughput number came from. A folder
whose name contained a line break split that table row in two in the
published page. Such characters are now shown as visible escapes (`\\n`),
the way an unreadable byte already was. The committed page is unchanged.

## 2026-10-28 — Latency tables tell two sizes of one run apart (#287)

Running the same benchmark name at two dataset sizes produced a latency table
whose columns had identical names, so a reader could not tell which column
was which size. When the name repeats, the column now also says the size
(`n=200`, `n=400`). Every existing table is unchanged.

## 2026-10-29 — The infra doc's sizing claims now follow its own formula (#292)

`docs/infra.md` said the 1m and 10m tiers "fit comfortably in RAM" and that
the disks leave "2–3× headroom". By the doc's own formula, the 10m index is
21.5–35.8 GiB on a 32 GiB machine. That fits at the low end of the range and
spills at the high end. The disks leave 4–23× room, not 2–3×. The raw-size
column was also in decimal GB under a GiB label. The section now has a table
of index size, RAM, a fits / borderline / no verdict and disk ratio for each
tier. A test recomputes every cell from the Terraform tiers. The README's
real-backend example now uses the 384 dimensions the tiers are sized for,
with a note on what 768 costs. Nothing was resized; that's #282's question.
PR #293.

## 2026-10-29 — The cost table says when a run was not taken at the tier's size (#291)

When you gave the cost table a real load-test result for a scale tier, it
never checked how many vectors that run used. So a 1,000-vector laptop run
could be published as the 100-million-vector tier's real cost per query. The
table now reads the run's vector count and compares it to the tier's. When
they differ, the row says so, for example
`(real, measured at n=1,000, not 100m)`, rather than just `(real)`. Simulated
rows and the committed page are unchanged. Comparing the vector dimension is
left for later, because the docs do not yet agree on which dimension the
tiers are sized for (#292). PR #294.

## 2026-10-29 — The cost table also checks the vector dimension (#295)

The cost table started checking a real load-test result's vector count in
#291. It still didn't check the vector dimension. So a run at the right
count but at 768 dimensions was published as the tier's real cost per
query, even though the tiers are sized for 384 and a 768-dimension index is
about twice as large. The table now reads the run's dimension too. When it
isn't 384, the row says so, for example
`(real, measured at dim=768, not 384)`. A dimension that isn't a whole
number is refused. The number 384 is now defined once, in the cost table
script, and the infra-doc test checks the doc against it. The committed page
is unchanged. PR #296.

## 2026-10-29 — The documented load commands now run at 384 dimensions (#297)

Since #295 the cost table flags a load-test result that wasn't measured at
the 384 dimensions the tiers are sized for. But the two places that tell you
how to produce that result both left out `--dim`: the hint the cost table
prints when the file is missing, and the README's latency-under-load
command. `vector-bench load` defaults to 64 dimensions, so following either
one gave a run the table would always flag. Both now pass `--dim 384`, and
the hint takes the number from the same constant the check uses. A new test
covers every documented `load` command in the README, docs and scripts. It
also runs the hint and the README command end to end and checks that the
cost table calls the result real. The CLI's default is unchanged; that's a
separate decision. PR #298.

## 2026-10-30 — A read-only result or output file is no longer silently overwritten (#299)

Every write goes through a helper that writes a temporary file and renames
it over the target, so an interrupted write can't leave a half-written
file. But a rename only needs permission on the directory. So a file made
read-only with `chmod 444` was rewritten anyway: `cost_table.py --out`
replaced a read-only page and reported success, and `run --force` would do
the same to a read-only result. A plain file write refuses in that case,
and the scripts already documented a read-only path as an error with exit 2.
The helper now checks that an existing target is writable before it starts.
The pre-flight check that `run`, `load` and the HNSW grid do before running
any work now asks the same question. `load` now checks every cell file, not
only `matrix.json`, and the grid script checks `grid.json` too, so a
read-only file is refused before the workload runs, not halfway through
writing its results. New files and writable files behave as before. PR #301.

## 2026-10-30 — The capture demo's next step now produces the file the cost table reads (#300)

The capture demo ends by telling you how to get real numbers: run the
benchmark against pgvector, then run the cost table on the result. The
first command was `vector-bench run`. That writes a single result file and
never the load-test cell the cost table reads, so following the demo exactly
ended in a "file not found" error. It now prints `vector-bench load` at the
1m tier's size and 384 dimensions, which writes the file into the folder the
next command reads from. The README said the same wrong thing about which
command feeds cost per query, and now names `load`. A new test checks that
every cost-table command the demo prints comes after a `load` command that
writes the file it reads. The second part of #300, making the missing-file
hint print the tier's exact vector count, is still open. PR #302.

## 2026-11-30 — The missing-file hint now names the tier's vector count (#300, part 2)

When the cost table can't find a load result, it prints the `vector-bench
load` command that produces one. That command said `--n <N>`, even when the
operator had passed `--load-results 100m=PATH` and the tier was known. Only a
run at the tier's own vector count gets a plain `(real)` row, so the hint
left that to chance. It now prints the tier's count when the missing folder
came from a `TIER=PATH` override. The default results folder is shared by
all three tiers, so that hint keeps `<N>` and says what the count is for
each tier. Followed by hand with the stub at 1,000,000 vectors and 384
dimensions, the 1m hint produced a row marked `(real)`. Nine new tests; the
older test that follows the hint now uses the default-path hint, where
`<N>` is still a placeholder. This closes #300. PR #303.

## 2026-12-01 — Writing to `/dev/null` or a named pipe now works (#304)

Every result and output file goes through a helper that writes a temporary
file next to the target and renames it into place. That is right for an
ordinary file and wrong for anything else that already exists at the path.
`cost_table.py --out /dev/null`, the usual way to say "run it and throw the
file away", failed with an error about a temporary file in `/dev` that
nobody had asked for. A named pipe given as the output was replaced by an
ordinary file, so a program reading the pipe would have waited forever. A
plain file write handles both: it opens the device or pipe and writes into
it. The helper now does the same for any existing target that is not a
regular file or a directory, and skips the temporary file and the rename.
The check that `run`, `load` and the HNSW grid do before starting any work
gives the same answer for these targets. It looks at the target's own write
permission and does not open it, because opening a pipe with nobody reading
would block. Ordinary files, read-only files, directories and missing files
behave as before. Twenty new tests; the pipe tests use a reader thread with
a timeout so they can't hang the suite. The same issue is filed in the
sibling repos that carry this helper, with the same intended behaviour.
PR #305.

## 2026-12-03 — An input file that cannot be read is now a one-line error (#306)

`cost_table.py`, `plot_latency.py` and `plot_hnsw_frontier.py` each say in a
comment that a bad input file is the operator's mistake and exits 2. That
held for a missing file and for a file with bad contents. It did not hold
for a file that is there and cannot be read: a file with no read permission,
a directory where the file should be, a file inside a folder the operator
cannot enter, or a symlink that points at itself. The nine combinations of
script and unreadable input run by hand all ended in a Python traceback at
exit 1. Each script now catches that class of error
where it reads its input, prints `could not read <path>` with the system's
reason, and exits 2. In `cost_table.py` the message names the file that
actually failed, which can be the `matrix.json` next to a readable
`c001.json`. The hint printed for a missing `c001.json` is unchanged.

One version difference turned up. For a file inside a folder that cannot be
entered, Python 3.11 and 3.12 raise an error when asked whether the file
exists, and Python 3.14 answers "no". On 3.14 the operator therefore gets
the existing missing-file message for that case. Both are a clean exit 2,
and the tests accept either for that case only.

Twenty-one new tests; with the three scripts put back to their old state,
seventeen fail and four pass, and those four are controls for behaviour that
was already correct. The permission tests skip when run as root, because
root can read a file whatever its permissions. The suite went from 1776 to
1797 passing on Python 3.11. This was started on 2026-12-02 and finished on
2026-12-03. PR #308.

## 2026-12-04 — Issue #307: a socket destination passed the pre-flight and failed the write

`check_writable` is the check that `run`, `load` and `hnsw_grid` make on a
result path before the workload starts, so that a bad path is refused before
any time is spent. For a path that is a bound unix socket it said yes, and
`atomic_write_text` then failed, because a socket cannot be opened like a
file. The workload ran in full and the result was lost at the write. Both
functions now refuse a socket, or a symlink to one, with the same error and a
message that says the destination is a unix socket. Nothing is opened or
created. The two docstrings that said a socket is "written straight through"
were corrected.

The plan posted on the issue also took in a second case found while listing
every kind of destination: a path that stands for an open descriptor, such as
`/dev/stdout` or `/dev/fd/3`. On macOS, `cost_table.py --out /dev/stdout >
table.md` exited 2 with an error naming a temp file inside `/dev/fd`, and
left `table.md` empty, while the same command piped into another program
worked. Such a path is now recognised before it is resolved, and the text is
written to that descriptor. Nothing is truncated, so with `>> log` the
earlier lines of the log stay. This is the same approach as
chunking-strategies-lab#335. It is on purpose not what rag-production-kit#445
does, which opens the alias as given.

Sixty-eight new tests; sixty-six run on macOS and two need `/proc/self/fd`,
which only Linux has. With the four call sites taken back out and the new
helper functions left in place, twenty fail, forty-six pass and two skip; the
forty-six are the tests of the alias predicate itself, the kinds of
destination the old code already handled, and one control. The suite went
from 1797 to 1863 passing on Python 3.11 and 3.12. No Linux machine was
available: the Linux behaviour is covered by the PR's CI run only, and the
docstring's statement that Linux answers `ENXIO` for opening a socket was not
measured. The work was started on 2026-12-03 by a session that was
interrupted and finished on 2026-12-04. PR #309.

## 2026-12-08 — Issue #310: a bad cost-table input is now reported with its own path

`scripts/cost_table.py` exits 2 when one of its input files is bad, but the
message did not always say which file. A file that was not valid JSON or not
valid UTF-8 was reported as `input file is not valid ...` with no path, even
though one invocation reads `main.tf` and a `matrix.json` and a `c001.json`
per run directory. A `matrix.json` that parsed but had the wrong shape was
reported as `<dir>/c001.json is not a valid cost-table input`, naming the
file beside it, which was fine.

`main` already kept a variable naming the file it was reading, but it was set
to `c001.json` before `load_throughput_qps` ran, and that function reads
`matrix.json` first. `load_throughput_qps` now takes an optional `reading`
callback and calls it with each file just before reading it. `main` passes a
callback that updates the variable, and the two decode messages now print it.

Measured on `origin/main` 1b9e5e9 with a copy of the committed `stub-10k` run
and one file changed: all five cases in the issue's table reproduced, and
after the change each message starts with the path of the file that was
changed. The exit code is 2 before and after.

Sixteen new tests. With `scripts/cost_table.py` put back to `origin/main`,
thirteen fail and three pass; the three are controls for cases the old code
already reported correctly. One existing test replaced `load_throughput_qps`
with a two-argument stub and needed the new parameter added. The suite went
from 1863 to 1879 passing on Python 3.11. The text after the path for a
wrong-shape `matrix.json` is still the raw Python error (`'int' object is not
iterable`); rewording it was deferred in the session plan. The work was
started on 2026-12-07 by a session that was interrupted and finished on
2026-12-08. PR #312.

## 2026-12-09 — Issue #311: a matrix with no cells is refused instead of charted

`scripts/plot_latency.py` accepted a `matrix.json` whose `cells` was `[]`,
`""` or `{}`. `_load_matrix` looped over `cells` without checking it, and all
three loop zero times, so each loaded as a matrix with no cells. The script
then exited 0, printed a table with a header and no rows, and wrote a chart
with axes and no lines under the run's real chart name, where it would
replace a good chart. `"cells": 5` was refused, because an integer cannot be
looped over at all.

`_load_matrix` now requires `cells` to be a non-empty list and raises
`ValueError` otherwise. The exit-2 arm that was already in `main` reports it
with the file's path. The wording is the sentence `plot_hnsw_frontier.py`
prints for the same problem in a grid: `it needs a non-empty `cells` list;
got <type>`. The benchmark itself cannot write such a file, so this only
affects a truncated or hand-edited input.

Measured on `origin/main` aabb3d1 with the committed `stub-10k` matrix and
`cells` replaced: the three values above gave exit 0 and one PNG each. A
non-empty dict, a non-empty string, `5` and `null` were already exit 2, with
the raw Python error after the path. After the change all seven exit 2 with
the new sentence, print nothing on stdout and do not create `--out-dir`.

Twelve new tests. With `scripts/plot_latency.py` put back to `origin/main`,
nine fail and three pass; the three are controls (the committed matrix and a
one-cell matrix still render, and a missing `cells` key keeps its message).
Five of the nine were already exit 2 and fail only on the message text. The
suite went from 1879 to 1891 passing on Python 3.11; Python 3.12 was not run
locally. The worktree was created on 2026-12-08 by a session that posted the
plan and was interrupted before changing anything. PR #313.

## 2026-12-22 — Issue #315: the README quickstart ended with two failed tests

The README tells a reader to run `pip install -e '.[dev]'` and then `pytest`.
In a venv built that way the suite ended `2 failed, 1844 passed, 48 skipped`.
`test_unique_run_ids_paint_only_the_frontier_red` imported `matplotlib.axes`
directly, and `test_a_grid_the_writer_produced_still_renders` asserted that a
PNG exists, which `plot_hnsw_frontier.py` only writes when matplotlib is
installed. CI installs `[dev,plot,qdrant]`, so it never ran the suite without
matplotlib.

Both tests now call `pytest.importorskip("matplotlib")` first, as the other
plot tests do. Nothing under `src/` or `scripts/` changed.

`tests/test_importorskip_modules_are_installable.py` gained a second lock. It
reads every file under `tests/` and fails when an import of a module the
quickstart venv lacks is not preceded by an `importorskip` for it. The guard
may be earlier in the same function, in an enclosing function, at module
level, or in a same-file helper called first, which is how four tests in
`test_backend_unreachable_server.py` skip. The set of modules is derived from
`pyproject.toml` and from the README install line that precedes `pytest`.
Because the lock reads source, it also fails in CI's venv.

The lock sees import statements only. The second of the two failures had no
import to read, so putting that one back leaves the lock green. Only a suite
run without the extras catches it. CI has no such run; the pull request
describes one and leaves the choice to the maintainer.

Measured on `origin/main` 8a8bc6d in fresh venvs on Python 3.11.14 and
3.12.12. The `[dev]` venv went from 2 failed, 1844 passed, 48 skipped to 1865
passed, 50 skipped on both. The `[dev,plot,qdrant]` venv went from 1891 to
1912 passed with 3 skipped on both, and the two fixed tests run there. With
the two test files put back to `origin/main` and the lock kept, the `[dev]`
venv shows 3 failed (the original two and the lock) and the CI-shaped venv
shows 1 failed (the lock). On the current tree the lock examines seven
optional imports in four files and reports none. Linux and Python 3.14 were
not run locally. PR #318.

## 2026-12-22 — Issue #316: `make up` now honours the tier set in `terraform.tfvars`

The README quickstart tells the operator to copy `terraform.tfvars.example`
to `terraform.tfvars` and set `scale_tier` there. The Makefile had
`SCALE ?= 1m` and passed `-var "scale_tier=$(SCALE)"` from `plan`, `up` and
`down`. A `-var` flag outranks `terraform.tfvars`, so the value in the file
was never used. An operator who wrote `scale_tier = "100m"` and ran a bare
`make up` got the 1m tier applied with `-auto-approve`.

`SCALE` no longer has a default. The three targets pass the flag only when
`SCALE` is non-empty, and otherwise leave the tier to `terraform.tfvars`.
`scale_tier` has no default in `variables.tf`, so with neither set Terraform
asks for it. The Makefile header and `make help`, the README step and the
comment in `terraform.tfvars.example` now say the same thing: `SCALE=<tier>`
wins for that command, otherwise the file's value is used. The issue offered
a second remedy, documenting `SCALE` as the only source. It was not taken
because a `scale_tier` left in someone's `terraform.tfvars` would still be
overridden without a message.

Measured on `origin/main` 8a8bc6d: `make -n plan`, `make -n up` and
`make -n down` each printed `-var "scale_tier=1m"`. In a scratch copy of the
env with `scale_tier = "100m"` in `terraform.tfvars`, `terraform console`
gave instance type `m6i.large` with that flag and `r6i.4xlarge` without it.
After the change the bare targets print no `-var`, and `make -n up SCALE=1m`
prints the same command as before.

Twenty-six new tests, twenty of which read `make -n` output and skip when
`make` is not installed. With the Makefile, README and example file put back
to `origin/main`, twelve fail and fourteen pass; the fourteen are controls
(`SCALE` given on the command line or in the environment prints the same
command before and after, the variable has no Terraform default, and the
example file sets `scale_tier`). The suite went from 1891 to 1917 passing on
Python 3.11 and 3.12. No `terraform plan`, `apply` or `destroy` was run, so
the prompt for a missing tier and the behaviour of `destroy` with a tier
other than the one applied were not observed. `make -n` was run with GNU
Make 3.81 on macOS only. PR #319.

## 2026-12-23 — Issue #320: with stderr closed, diagnostics no longer land on stdout

When a process is started with descriptor 2 closed (`2>&-`), Python sets
`sys.stderr` to `None`. `print(..., file=None)` then writes to stdout, and
`sys.stderr.write(...)` raises `AttributeError`. Measured on `origin/main`
3d86e53 with Python 3.11.14 on macOS: `vector-bench load` left
`# matrix.json -> ...` after its JSON at exit 0, so the redirected file no
longer parsed; `plot_latency.py` appended its status line to the markdown
table with and without matplotlib; `cost_table.py --no-dry --out /dev/stdout`
put its note in the markdown; and `plot_hnsw_frontier.py` without matplotlib
exited 1 with an empty stdout. Beyond the issue's table, six error paths
written with `sys.stderr.write` exited 1 instead of 2 (for example
`hnsw_grid.py --M ''`), and argparse usage text went to stdout for every
entry point.

The fix is one helper in `vector_bench/io_utils.py`,
`standing_in_for_a_missing_stderr`, applied as a decorator to `main` in
`vector_bench/cli.py` (which is both the `vector-bench` console script and
`python -m vector_bench.cli`) and in each of the four scripts. No individual
`print` or `write` call was edited. While `main` runs, a missing `sys.stderr`
is a stream that discards, and a closed descriptor 2 is opened on the null
device. Both are put back when `main` returns, so a program that calls
`main([...])` in process keeps its own setting. The second part matters
because the operating system hands out the lowest free descriptor number:
before the fix the atomic writer's temp file, or the input file, was opened
on descriptor 2 in all six commands that were recorded, and after it only
the null device is.

Sixty-five new tests in `tests/test_closed_stderr.py`. Most start real child
processes with descriptor 2 closed and compare stdout, the files written and
the exit code with the same command run with stderr on `/dev/null`. The rows
that need matplotlib absent hide it inside the child, so they run the same
way with and without the `plot` extra; two rows that need it present skip
without it. One test fails if a new runnable file under `src/` or `scripts/`
has a `main` without the decorator. With the six source files put back to
`origin/main`, 51 fail and 14 pass with `.[dev,plot,qdrant]` on Python 3.11
and 3.12, and 50 fail, 13 pass and 2 skip with `.[dev]`; the passing ones are
controls (commands that write nothing to stderr, checks of the test helpers,
and tests that an existing stderr still receives the lines). The suite went
from 1938 to 2003 passing with `.[dev,plot,qdrant]`, and is 1954 passed with
52 skipped with `.[dev]`. Linux was not run locally, and the real backends
were not run with descriptor 2 closed. A traceback from an uncaught exception
is printed after `main` has returned, so it is still dropped, at exit 1 as
before. PR #321.

## 2026-12-24 — Issue #323: `--out-png` and `--out-svg` now decide the format

`scripts/plot_hnsw_frontier.py` saved its chart with `savefig(path)` and no
format, so matplotlib read the format from the path's suffix and added `.png`
when the path had none. Measured on `origin/main` dc20d8b with Python 3.11.14
and matplotlib 3.11.2 on macOS: `--out-png X/frontier --out-svg X/vector`
exited 0 and printed `wrote X/frontier` and `wrote X/vector`, while the
directory held `frontier.png` and `vector.png`, both PNG, so no SVG was made
and neither reported path existed. `--out-png X/a.svg --out-svg X/b.png` wrote
an SVG and a PNG, the reverse of the flags. `--out-png X/chart.dat` was a
`ValueError` traceback at exit 1 with nothing on stdout, because `main` only
catches `OSError` around the render.

`render` now passes `format="png"` for `--out-png` and `format="svg"` for
`--out-svg`. With the format given, matplotlib writes at exactly the path it
is handed. After the change the same three commands exit 0, print the
frontier table, and leave a PNG and an SVG under the names given. The README's
own names, `frontier.png` and `frontier.svg`, produce files of the same size
as before.

Eleven new tests in `tests/test_plot_hnsw_frontier_output_format.py`. Nine run
`main` over a table of names (no suffix, swapped suffixes, an unknown suffix,
a dotted name, each flag alone, and the conventional names) and check the
exit code, the table on stdout, that the directory holds exactly the named
files, that each file's leading bytes match its flag, and that every `wrote`
line names a file that exists. With the script put back to `origin/main`,
9 fail and 2 pass; the two that pass are controls (the conventional names,
and an unwritable path still exiting 2). All 11 skip without matplotlib. The
suite is 2014 passed with 3 skipped with `.[dev,plot,qdrant]` on Python 3.11
and 3.12, and 1954 passed with 63 skipped with `.[dev]`.

`scripts/plot_latency.py` was checked and left alone: it builds its own
`.png` names under `--out-dir`. Giving both flags the same path still lets
the second write replace the first, and that was not changed. Linux, Python
3.14 and matplotlib 3.8, the declared floor, were not run. PR #325.

## 2026-12-24 — Issue #322: a load level above the thread limit now ends with an error

`vector-bench load` never returned when a concurrency level asked for more
threads than the operating system would start. Each level holds its workers
at a `threading.Barrier(concurrency)` and submits one warm-up task per
worker. When a submit raised part-way ("can't start new thread"), the
exception left the `with ThreadPoolExecutor` block, and that block's exit
joined workers still waiting at the barrier for workers that were never
started. Nothing aborted the barrier on that path.

The real limit was not exhausted to reproduce this, because it is shared with
everything else running on the machine. Instead `threading.Thread.start` was
replaced, in a child process under a 20 second kill timeout, by one that
raises the same `RuntimeError` after a set number of starts. On `origin/main`
dc20d8b with Python 3.11.14 on macOS, `vector-bench load --backend stub --n
100 --queries 64 --concurrency 16` with eight starts allowed was still
running at 20 seconds and was killed with nothing on stdout or stderr. With
1000 starts allowed it exited 0.

The warm-up submit loop in `_execute_at_concurrency` now handles a submit
that raises. It drops the executor's queue, aborts the barrier so the workers
already started leave, and lets the pool join them. The queue is dropped
first because the executor queues a task before it tries to start a thread
for it, so the task whose thread was refused is in the queue, and a worker
released by the abort would otherwise run `prepare_thread` for it. A refused
thread start is raised as `WorkerStartError`, a `RuntimeError` subclass that
names the level and how many workers were started, and `vector-bench load`
prints it as one `error:` line at exit 2. Any other exception from the submit
propagates unchanged after the same clean-up. After the fix the command above
exits 2 in 0.12 seconds with an empty stdout, and the 1000-start run still
exits 0.

Sixteen new tests in `tests/test_load_thread_start_refused.py` use the same
faked refusal, limited to executor worker threads. Every call runs on a
watchdog thread; if it is still running after 10 seconds the test aborts the
barrier itself and fails, so a regression fails the suite rather than hanging
it. With `load.py` and `cli.py` put back to `origin/main`, 11 fail and 5 pass;
the 5 are controls (levels within the limit, the CLI within the limit, and a
real stub level with no fake). With only `cli.py` put back, the 3 CLI tests
fail. With the queue drop removed and the abort kept, 1 fails:
`prepare_thread` ran 9 times for 8 started workers. The suite went from 2003
to 2019 passing with `.[dev,plot,qdrant]` on Python 3.11 and 3.12. The real
operating-system limit, Linux and the real backends were not run. The failure
is still found when the level starts, so after the ingest and any lower
levels. PR #327.

## 2026-12-24 — Issue #324: `make destroy` now destroys, instead of exiting 0 having done nothing

`destroy` was listed on the Makefile's `.PHONY` line but had no rule. GNU make
treats a phony target with no rule as having nothing to do, so `make destroy`
printed "Nothing to be done" and exited 0 without calling Terraform, while
any other mistyped target (`make teardown`) failed with exit 2. `destroy` is
Terraform's own word for a teardown, and the README tells the operator to
always tear down because of the hourly cost, so `make destroy && ...` in a
script was the one spelling that carried on with the instances still running.

This session resumed a run that was cut off on 2026-12-23 after it had posted
its plan and drafted the Makefile and documentation edits, with no tests. The
draft was kept after review, and the tests, measurements and gates were done
again from the start.

`destroy` now has `down` as its prerequisite and no recipe of its own, so it
runs the same `terraform destroy -auto-approve` with the same `SCALE`
handling as `down`, and `make help` lists it. The name had been on `.PHONY`
since the first commit, which is why it was made to work instead of being
removed; removing it would also have met the issue, and the pull request says
so. Two documentation drifts named in the issue were corrected in the same
change: `docs/architecture.md` said `scripts/plot_latency.py` consumes the
per-level `c<NNN>.json` cells when it reads `matrix.json`, and the
architecture document and the three backend adapter docstrings named
`user_data.sh` when the file in each module is `user_data.sh.tftpl`. A third,
the "pass force=True to overwrite" wording where the command-line flag is
`--force`, was left alone because it is raised in files the fix for #322 was
editing at the same time.

Measured on macOS with GNU Make 3.81 and a stand-in `terraform` on `PATH`
that only records its arguments: before, `make destroy` and
`make destroy SCALE=10m` exited 0 and called Terraform zero times; after,
each calls it once, with the same arguments `make down` passes. No real
Terraform plan, apply or destroy was run.

Twenty-one new tests in `tests/test_makefile_destroy_alias.py`. They read
what `make -n` prints, require a rule for every name on `.PHONY` (both by
reading the file and by asking make), run `plot_latency.py` on the path the
architecture document names, and check that the Terraform paths named in the
document and the backend docstrings exist. With the five changed files put
back to `origin/main`, 15 fail and 6 pass on Python 3.11 and 3.12; the six
are controls. With only the Makefile put back, 10 fail. Without `make` on
`PATH`, 9 pass and 12 skip. The suite is 2024 passed with 3 skipped with
`.[dev,plot,qdrant]` on both interpreters. GNU make 4 and Linux were not run
locally, and a `.[dev]`-only install was not run. PR #326.

## 2026-12-24 — Issue #328: the overwrite refusal names the flag a command-line user can type

`vector-bench run` and `vector-bench load` refuse to replace an existing
result, and the refusal said "pass force=True to overwrite". That is the
Python keyword argument. On the command line the option is `--force`, so the
message named something the person reading it could not type. The text is
the `FileExistsError` raised in `harness.py` and `load.py`; `cli.py` prints
it unchanged after `error:` and exits 2.

On `origin/main` at d0c6270, with the stub backend and a temporary results
directory, the second `run` with the same `--run-id` exited 2 with `error:
results file already exists at D/run/r1.json; pass force=True to overwrite`,
and the second `load --concurrency 1,2` exited 2 with the same ending after
`matrix already exists at D/load/r1/matrix.json`.

The refusal now ends `pass force=True (--force on the command line) to
overwrite`. One message serves both readers: a library caller still sees the
keyword argument, and a command-line user sees the flag. The wording lives
in one constant in `harness.py`, which `load.py` imports, and all four raise
sites use it: the two pre-flight checks the CLI reaches, and the checks in
`dump_benchmark_json` and `dump_load_matrix_json` that only library callers
reach. The exit code, the exception type and the `already exists at <path>`
part are unchanged, and `cli.py` was not touched. After the change both
second runs end with the new wording and a third run with `--force` exits 0.

I also ran both subcommands with each kind of bad input and read the stderr
line. No other message names a keyword argument where a flag exists. Three
messages name a dataclass field whose flag is spelled differently
(`n_vectors` for `--n`, `n_queries` for `--queries`, `top_k` for `--top-k`).
They come from `Workload` validation, which library callers also read, and
were left alone and reported.

Fourteen new tests in `tests/test_overwrite_refusal_names_the_flag.py`. The
command-line ones run each subcommand twice in a child process, then add
every `--option` the refusal names to the same command and require exit 0.
With `harness.py` and `load.py` put back to `origin/main`, 8 fail and 6
pass; the six are controls (the refusal itself is unchanged, and a library
caller is still told `force=True`). No existing test quoted the old wording,
so none was edited. The suite is 2065 passed with 3 skipped with
`.[dev,plot,qdrant]` on Python 3.11 and 3.12. Linux and Python 3.14 were not
run locally. PR #329.
