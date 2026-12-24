# Architecture

The benchmark substrate has three layers that reuse each other top-to-
bottom: infrastructure brings up the engines, the harness drives them
through a uniform workload, and the per-axis studies project the
resulting JSON into HNSW / latency / cost narratives. All three layers
ship; the only thing still operator-supplied is the AWS-side
`terraform apply` (real-backend runs cost real money), which the
stub-mode harness substitutes for in CI so the analysis pipelines have
deterministic JSON to exercise on every PR.

```mermaid
flowchart LR
  classDef shipped fill:#dcffe4,stroke:#22863a,color:#000
  classDef opkey   fill:#fff5b4,stroke:#c69400,color:#000

  subgraph Operator
    OP[operator workstation]:::shipped
  end

  subgraph AWS["AWS · single region · single AZ"]
    subgraph VPC["VPC 10.42.0.0/16"]
      subgraph SUB["public subnet 10.42.1.0/24"]
        PG[pgvector EC2<br/>:5432]:::opkey
        QD[qdrant EC2<br/>:6333 :6334]:::opkey
        WV[weaviate EC2<br/>:8080 :50051]:::opkey
        BENCH[(benchmark client<br/>vector_bench harness<br/>(#2))]:::shipped
      end
      IGW((IGW)):::shipped
    end
  end

  OP -- terraform apply --> AWS
  OP -. ssh .-> PG
  OP -. ssh .-> QD
  OP -. ssh .-> WV
  BENCH --> PG
  BENCH --> QD
  BENCH --> WV
  IGW --- SUB
```

Green nodes ship in code and run in CI (the harness runs against an
in-process stub backend on every PR). Yellow nodes are *wired*
end-to-end — Terraform brings them up in one `make up`, the harness
hits them on the documented ports — but the actual EC2 launch is
operator-supplied (per-tier hourly cost in [`docs/infra.md`](./infra.md)).

## Layer 1 — Infra (#1)

- One VPC, one public subnet, one IGW. Single AZ on purpose (D-002): any
  cross-AZ millisecond would muddy the latency comparison between engines.
- Three backend modules under `terraform/modules/`: pgvector, qdrant, and
  weaviate (D-003 — Weaviate self-hosted, not cloud, for parity with
  the other two single-node setups). Each module is *self-contained*:
  EC2 + EBS data volume + service-specific security group + `user_data.sh.tftpl`
  that brings the service up via Docker on first boot with pinned image
  tags (D-004 — single-node per backend, no replication, pinned tags so
  the benchmark numbers map to a known engine version).
- The benchmark `env` (`terraform/envs/benchmark/`) composes the modules
  at one of three scale tiers (`1m`, `10m`, `100m`); the tier drives
  instance type and EBS sizing per [`docs/infra.md`](./infra.md).
- Service ports are restricted to the VPC CIDR. Optional SSH ingress is
  default-empty so `make up` doesn't accidentally expose the engines.
- Operator workflow lives in the `Makefile`: `make up SCALE=1m` /
  `make down SCALE=1m`.

## Layer 2 — Benchmark harness (#2)

Single-script harness driven by the `vector-bench` console script
(`src/vector_bench/`). Ingests N vectors at a configured `dim`, runs
queries with a configured concurrency, and emits one structured JSON
file per run id under `results/` (D-007 — `run` refuses to overwrite
without `--force` so concurrent runs can't silently clobber prior
output). Same workload runs against all three backends so the only
thing differing between runs is the engine.

- **`vector-bench run`** — single-client ingest + query workload.
  Records ground-truth recall against an exact-search oracle. Refuses
  `--concurrency > 1` (use `vector-bench load` instead) per D-011 so
  it can't silently report serial latency tagged as concurrent.
- **`vector-bench load`** — multi-client concurrency sweep
  (`--concurrency 1,10,100`). Drives concurrency via a
  `ThreadPoolExecutor` over the same `Backend` Protocol (D-008 — keeps
  the load runner in-process so wall-clock numbers compose with the
  harness's recall numbers, instead of adding k6/locust as a second
  measurement surface). Emits one JSON per concurrency level.
- **Backends.** Real backends under `src/vector_bench/backends/`
  expose a uniform `Backend` Protocol (`ingest` + `query`) with
  lazy SDK imports per optional extra (D-005 — base install is
  dep-free; `pip install -e '.[pgvector]'` only at the moment a
  real engine is needed). Stub backend ships in the base install
  (D-006 — exercises every code path hermetically with recall=1 by
  construction so the in-CI suite has deterministic JSON to assert
  against on every PR).
- **HNSW simulation backend** (D-009) — `src/vector_bench/backends/hnsw_sim.py`
  is a pure-numpy approximation of the recall/latency tradeoff,
  not a real HNSW implementation. Used by the HNSW grid study so
  the recommended-defaults row in the README is reproducible
  without any of the three real engines.
- Output JSON shape is stable and locked by
  `tests/test_harness.py` + `tests/test_load.py`; downstream studies
  bind to that shape, not to the backend's wire format.

## Layer 3 — Per-axis studies

Each study reuses Layers 1 + 2 unmodified. Output is one reproducible
markdown per study; the README's "Benchmarks / Results" section
embeds the same numbers and is locked to the scripts by
`tests/test_readme_snapshot.py` + `tests/test_hnsw_recommended_defaults_snapshot.py`.

- **HNSW parameter tuning (#3).** `scripts/hnsw_grid.py` sweeps
  `M`, `ef_construction`, `ef_search` for each backend; the knee
  finder picks the recommended-defaults row published in the README's
  "HNSW parameter tuning" table. `scripts/plot_hnsw_frontier.py`
  renders [`docs/hnsw/frontier.{png,svg}`](./hnsw/). The recommended-
  defaults row in the README is snapshot-tested against the live
  grid + knee logic (#14).
- **Latency under load (#4).** `scripts/plot_latency.py` consumes
  `results/load/<run_id>/matrix.json` (the summary `vector-bench load`
  writes beside its per-level `c<NNN>.json` cells) and writes the
  latency curves the README's "Latency under load" section quotes.
  Until real-backend runs exist, the stub-mode curves drive the in-CI
  snapshot.
- **Cost per query (#5).** `scripts/cost_table.py` joins
  `src/vector_bench/prices.py` with the load harness's throughput
  numbers and emits [`docs/cost_per_query.md`](./cost_per_query.md).
  `prices.py` ships a documented AWS `us-east-1` on-demand list-price
  snapshot (D-010 — pinned to a known date so the doc is
  reproducible) with caller-override via a `PriceTable` for Reserved /
  Spot / EDP rates an operator may have negotiated. Sizing is read
  live from `terraform/envs/benchmark/main.tf` so the cost doc and
  the infra layer can't drift.

  The `$/query` cell is rendered by `format_usd_per_query`, in
  **significant figures rather than a fixed width** (#141). Both render
  sites used `f"${x:.6f}"`, and six decimals cannot hold this quantity
  — the committed snapshot's own tiers are 1.7e-8, 5.2e-8 and 2.1e-7
  dollars per query, so every row of a document titled "Cost per query"
  read `$0.000000`. This repo already treats that string as the name of
  a defect: the #129 guard exists because a sign-only check "would let
  nan qps yield `usd_per_query=nan` and inf qps a fabricated
  `$0.00/query`". #129 hardened the *computation* against a fake zero
  while the *presentation* produced one for every real value. A wider
  fixed precision is the plausible wrong fix and is falsifiable by a
  value this repo's own suite contemplates — `< 1e-10` — so the rule is
  stated over the value: a strictly positive cost never renders as
  zeros, and `tests/test_cost_table_per_query_rendering.py` asserts it
  over the *rendered text* of both the markdown and the stdout path,
  plus the committed artifact itself.

- **Provenance is a property of the measurement, not of the invocation
  (#144).** The cost table reads one `c001.json` per *tier* and applies
  its `throughput_qps` to all three engines — so within a tier the rows
  are identical by construction. The file records which backend produced
  it, and that field was not read: the `(real)` marker was set by whether
  `--load-results` had been passed. A real pgvector measurement passed
  for the 1m tier therefore published as qdrant's and weaviate's
  throughput *and per-query cost*, labelled `(real)`, for two engines
  that never ran. The same defect sat one level out, in the flag: the
  identical stub-backed file was marked `(simulated)` under `--dry` and
  carried **no** marker under `--no-dry`.

  The marker now comes from the `backend` field — `(real)` only for the
  engine that produced it, `(measured on <other>, not <this>)` for a
  borrowed number, `(simulated)` for a non-engine backend like the
  committed `stub` run, `(provenance unrecorded)` when the file does not
  say. The two markers that name an engine also carry the run's scale
  when it is not the tier's (#291): the file's `workload.n_vectors` is
  compared to the tier's count (1,000,000 / 10,000,000 / 100,000,000),
  so a 1,000-vector laptop run passed as `100m=` reads
  `(real, measured at n=1,000, not 100m)` rather than `(real)`, and a
  file with no count reads `scale unrecorded`. The file's `workload.dim`
  is compared the same way to the 384 the tiers are sized for (#295), so
  a 768-dim run at the right count reads
  `(real, measured at dim=768, not 384)`. `(simulated)` rows are
  unchanged; they already claim no engine's measurement of the tier.
  `--dry` / `--no-dry` now has **no effect** at all — nothing reads
  it — and is kept only so the documented `--dry` commands still work;
  `--no-dry` says so on stderr (#156, D-016). This paragraph used to claim
  `--dry` "still selects *which* inputs are used", which was false.

  The rendered prose moved with it. It said the cost-per-query
  differences between engines "come from throughput differences" — a
  comparison `qps` has no dimension to express, so those differences are
  identically zero. The shared-throughput model itself is unchanged and
  is an honest approximation *when it is labelled as one*; per-engine
  input is a feature, tracked in #145.

## Cross-cutting: atomic file writes (#33)

`src/vector_bench/io_utils.py` exposes `atomic_write_text`, the
package-level helper that every operator-facing writer
(`src/vector_bench/load.py`, `src/vector_bench/harness.py`,
`scripts/hnsw_grid.py`, `scripts/cost_table.py`) routes through when
persisting JSON or NDJSON output. It writes to a `<dest>.tmp` sibling
in the same directory, `fsync`s, then `os.replace`s into place —
operators reading the committed result JSON never see a half-written
benchmark from a `KeyboardInterrupt` mid-load.

**Why these decisions.**

- **D-012.** Helper lives at the package level rather than
  file-private to each script, matching the cross-repo standard set
  by `rag-production-kit`, `llm-eval-harness`,
  `embedding-model-shootout`, `python-async-llm-pipelines`, and
  `chunking-strategies-lab`. Centralizes the `os.replace` surface to
  one monkey-patch target for the atomic-write test suite covering
  five distinct call sites.
- **D-013 (#145).** `scripts/cost_table.py` consumes throughput **per
  (tier, engine)**, not per tier. `--load-results TIER=PATH` is
  repeatable for the same tier; each run directory is one engine's
  measurement, and *which* engine is read out of that file's own
  `backend` field rather than restated in a `TIER:ENGINE=PATH` flag —
  #144 decided that provenance is a property of the measurement and
  not of a CLI flag, and a flag declaring which engine a number
  belongs to is that same defect one level out. This touches neither
  D-006 nor D-007, which the issue expected it to: `LoadMatrix` is
  documented as "all cells for one `(backend, workload)` pair" and a
  `run_id` directory holds exactly that, so **a run is already
  per-engine** and the operator simply points at several directories.
  The resolution rule: use the supplied file that names this engine;
  failing that, the tier's *single unambiguous* fallback — the one
  supplied file, when exactly one was supplied; failing that, the
  `--run-id` default. "Exactly one" is load-bearing. One file per tier
  is every pre-#145 invocation and behaves identically (borrow,
  labelled `(measured on X, not Y)`), because borrowing from a single
  source has nothing to choose between. Supply two or more and an
  engine named by none falls back to the default run rather than
  borrowing, since picking which of several measurements to attribute
  to it is an arbitrary attribution — the defect #144 exists to
  prevent. Two files claiming the same engine is a clean exit 2.

- **D-014 (#150).** `scripts/plot_hnsw_frontier.py` reports the recall
  floor through **two different helpers**, and the split is the decision.
  `recommended_defaults` selects at full float precision
  (`mean_recall_at_k >= recall_floor`), while both reporting sentences
  rendered the floor at `.2f` beside a `.3f` recall. Two widths in one
  sentence is not a collision risk but an **inversion** risk: at floor
  `0.9451` with a qualifying knee recall of `0.9455`, the tool printed
  "knee at recall ≥ 0.95 ... recall=0.946" — stating the reverse of the
  selection it had just made.

  The knee branch prints a *pair*, so `render_comparison` applies: both
  sides at the same precision, widened only while they render alike.
  The "no grid cell" branch prints the floor **alone**, directly under
  the Pareto table, claiming nothing in that table reaches it. That is
  an absolute claim, and no fixed width can make it safe — at floor
  `0.955` the `.2f` form printed "No grid cell achieves recall ≥ 0.95"
  above a table containing a cell at `0.952`, with a suggested remedy
  ("expand the grid") that is wrong advice for the real situation. It
  uses `render_exact`, which round-trips. The wider-fixed-width
  neighbour was built and run and is *still* wrong at a four-decimal
  floor, so this is a measured dead end rather than a rejected opinion.

  The two branches are mutually exclusive, so the default floor
  rendering `0.950` in one and `0.95` in the other is never visible in a
  single run. The knee sentence's published text does move — `≥ 0.95`
  becomes `≥ 0.950` — while the **selected cell is unchanged**, which is
  the half #78 cares about. `p95_ms` keeps its own `.2f`: it shares the
  sentence but nothing compares it against anything, so no rounding can
  invert an ordering, and an arm pins that it was not swept up.

- **D-015 (#152).** D-014 gave the two branches different helpers and
  left them answering a different question. `render_exact` makes the
  "no grid cell" claim exact; the knee branch makes the **same absolute
  claim about a floor** — "knee at recall ≥ X" — at three places, so
  `--recall-floor 0.9512` printed `0.951` in one branch and `0.9512` in
  the other, for one flag value.

  The printed floor is a flag value an operator copies back.
  `--recall-floor 0.951` admits cells `0.9512` excluded, so the tool then
  recommends a **different knee** — which is this script's whole output.
  The "no grid cell" branch's own arm already made that argument ("an
  operator who reads 0.95 and retunes for 0.95 is chasing a floor the
  tool never used"); nobody had run it on the neighbouring branch.

  This is **not** D-014's inversion, which is why no existing arm saw it.
  The pair still renders at one precision and in the right order; the
  ordering is fine and the floor is a number nobody set.

  `render_comparison` gains `exact_value` / `exact_other`, marking an
  operand as configured: the pair widens until the ordering is visible
  **and** every marked operand reads back as itself, still at one width.
  That is `render_exact`'s property held *inside* the pairwise widening
  rather than beside it — and the difference was measured, not argued.
  Composing the two (exact floor, `.3f` recall) is the move this repo's
  existing helpers invite, and it restores D-014's inversion: at floor
  `0.9512` against recall `0.95124` it prints "knee at recall ≥ 0.9512 …
  recall=0.951". A lone claim takes `render_exact`; a claim with a
  second number beside it takes the marked pair.

  Both flags exist though only `other` is configured at today's one call
  site. `llm-eval-harness`' D-029 shipped `exact_other` alone because
  "`value` is the measured side at all six call sites" — true of that
  repo, promoted to a contract, and falsified the same day by
  `prompt-regression-suite`#181. A symmetric signature makes no claim a
  later caller can disprove.

  The population arm was one notch short and the notch was the bug: it
  asserted every floor render "goes through a helper", and the defective
  call *did*. It now derives the configured names from the script's own
  `type=float` arguments and requires the round trip. The shipped
  `--recall-floor 0.95` output is byte-identical on both branches.

## Cross-cutting: observability-parity dump surface (#39)

`BenchmarkResult`, `LoadCell`, `LoadMatrix`, `Workload`, and
`LatencyStats` all expose `.to_dict()` with an explicit field-by-field
contract (no `dataclasses.asdict` reliance), so a future internal-only
field on any of them can't silently ship into the output JSON consumed
by [`scripts/plot_hnsw_frontier.py`](./hnsw/), `scripts/plot_latency.py`,
and `scripts/cost_table.py`. The existing `.to_json()` methods survive
as thin delegates to `to_dict()` so cli.py / downstream callers don't
churn.

Package-level wrappers `dump_benchmark_json(path, *, result, force=False)`
in `src/vector_bench/harness.py` and `dump_load_matrix_json(out_dir, *,
matrix, force=False)` in `src/vector_bench/load.py` pull the inline
`force`-check + `json.dumps` + `atomic_write_text` triples out of
`run_benchmark` and `run_under_load`. Callers building a
`BenchmarkResult` or `LoadMatrix` outside the runner (cross-run
aggregation, ad-hoc analysis, custom drivers) can materialize one
through the same D-007 idempotency contract; the runners themselves
call the wrappers internally so the file-writing logic lives in
exactly one place per shape.

Sister to the same observability-parity surface shipped in
`python-async-llm-pipelines` (`dump_benchmark_json`),
`rag-production-kit` (`TelemetryStore.dump_aggregate_json`), and
`llm-cost-optimizer` (`PromptCacheWrapper.dump_aggregate_json` +
`SemanticCache.dump_stats_json`). With #39 landed, all four Python
JSON-writing repos in the portfolio share the explicit-contract +
package-level-dump shape.

## What's still operator-supplied

- **Real-backend benchmark runs.** `terraform apply` + AWS credit
  lives with the operator; the harness has the code to drive them but
  the wall-clock cost is real. The in-CI baseline is the stub backend,
  which exercises every code path deterministically. `docs/benchmarks.md`
  carries the honest "real numbers pending" framing.
- **Captured 60-second walkthrough** (#12) — a deterministic recording
  via `scripts/capture_demo.sh` is shipped; the GIF/video binary is
  the operator's recording step.

## Where to look next

- **Infra** — `terraform/envs/benchmark/`, `terraform/modules/`,
  [`docs/infra.md`](./infra.md).
- **Harness** — `src/vector_bench/`, `tests/test_harness.py`,
  `tests/test_load.py`.
- **HNSW study** — `scripts/hnsw_grid.py`,
  `scripts/plot_hnsw_frontier.py`, [`docs/hnsw/`](./hnsw/),
  `tests/test_hnsw_grid.py`, `tests/test_hnsw_recommended_defaults_snapshot.py`.
- **Latency study** — `scripts/plot_latency.py`, `tests/test_load.py`.
- **Cost study** — `scripts/cost_table.py`, `src/vector_bench/prices.py`,
  [`docs/cost_per_query.md`](./cost_per_query.md), `tests/test_cost_table.py`.
- **Public surface** — `tests/test_public_surface.py` (#16) locks the
  `vector_bench` package's top-level exports and console script
  registration.
- **Design decisions** — `MEMORY/core_decisions_human.md` for prose,
  `MEMORY/core_decisions_ai.md` for the structured log.
