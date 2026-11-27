# Full frozen-agenda run on the cluster

Runs the frozen-agenda evaluator (`evaluation/run_agentic_scoring.py`, r4.x) on every candidate of
Groups A and B (optionally the steering arms on Group C). It uses one `vllm serve` per GPU and many
runner processes per server, so their Planner and Verifier calls are batched.

## What changed relative to run17

| Piece | Before (run17) | Now |
|---|---|---|
| Model | Qwen3.8-27B loaded in each runner process (transformers), one request at a time (~9 s per call) | `--model-backend server`: an OpenAI-compatible `vllm serve` of the same checkpoint (`models/vlms/qwen36_server.py`). Sampling is resolved with the same presets (`instruct` when thinking is off), so a bare request does not fall back to vLLM's temperature 1.0 |
| Parallelism | one process per dataset, cells in sequence | `--shard I/N` plus a task file. Workers claim tasks with an atomic `mkdir`, so any number of jobs and nodes can share the work |
| Agenda writes | built lazily by whichever cell came first (one writer per root, by convention) | `--agenda-only` stage first, then scoring with `--require-frozen`, which never writes an agenda |
| A/B display order | one RNG stream per process | `--rng-per-segment`: seeded by (seed, stem), so a report does not depend on which shard scored it |
| Accounting | `budget_used` = the process's running total (which is why the pilot report's "1,090 Verifier calls" double-counts; the real count is 618) | also `budget_candidate` (this candidate only) and `wall_s` per candidate, an `agendas` table, and `runtime.model_stats` (calls, latency, tokens) |
| Calibration lookup | listed and stat-ed the whole role directory for every segment | one sorted listing per process (same result; test included) |
| Generated videos | needed `<cache id>.mp4` symlink farms | also finds `<video name>.mp4` (the cache id without its 8-hex hash) |

The evaluator code, prompts, rules and calibration are unchanged. Calibration uses the Cosmos3
24 fps anchors, as the r4.1 pilot did: `~/tmp/agentic5/cal/<ds>/ceiling` links into
`VideoWorldOODCache/anchors/ceiling/<ds>`. One agenda per segment is shared by all cells.

## Running on held jobs (Group A first, then Group B)

`node_driver.sh` turns any running job (interactive or batch, any GPU count) into part of the run.
Start it once with `COORD=1` on the job with the most walltime, and plainly on every other job:

    cd ~/CODE/agentic_snapshot9/VideoWorldModelsOOD
    END='2026-11-24 06:51' COORD=1 bash scripts/agentic_full/node_driver.sh   # one job only
    END='2026-11-23 10:02' bash scripts/agentic_full/node_driver.sh           # every other job

`scheduler.py` does the rest, using the phases `agenda_A → score_A → agenda_B → score_B`:
- the coordinator writes the phase task files and the instance_appearance chunk list, builds the PP
  floors and runs `validate_on.sh` (the run17 gate);
- staging workers compute instance_appearance;
- runner workers take tasks as the gates in `$RUN/gates/` open;
- a job that hits its walltime leaves claims that go quiet, and other jobs take them over after
  10 minutes.

Scoring waits for `VALIDATE_OK`; agendas do not. Progress is in `$RUN/stage/status.txt`.

### Starting and resuming

`bash ~/tmp/agfull_launch.sh` on login-node (a copy of `launch_tmux.sh`; `DRY=1` only prints) does the
typing. It handles any set of jobs:
- it finds every running job of yours whose tmux pane (title = the node, foreground command `qsub`)
  sits at a prompt, and reads the job's expiry from qstat;
- jobs with at least 90 min left get `node_driver.sh`, and the one with the most time coordinates
  unless a coordinator is already alive;
- jobs with 10–90 min left get `stage_ia.sh` (instance_appearance staging only).

Nothing has to finish within one allocation. Each kind of work is kept as soon as it is done, all under
`$RUN` (on /home, not purged):

| Work | Kept per | Where |
|---|---|---|
| instance_appearance | video directory (atomic write; finished ones are skipped) | next to each cache's detector outputs |
| frozen agendas | segment (a retried agenda task loads the finished ones) | `$RUN/agendas/<ds>/agentic/<version>/` |
| scores | task (about 6 segments of one cell) | `$RUN/shards/score/<tid>.json` |
| progress | task | `done/`, `claims/`, `retries/`, `gates/` |

A later run is the same command on the new jobs. Plan files are kept and VALIDATE_OK persists, so the
run does not re-plan or re-validate. Finished tasks are skipped. Claims left by expired jobs are taken
over at the coordinator's first tick, and a worker that is stopped gives its task back at once. A
failed task is retried after 5 min, up to 3 attempts, and only then counts as finished. A score shard
that skipped segments for a missing agenda waits until the agenda phase is done. It is then scored
again if any of those agendas exists, and otherwise accepted with the gaps recorded (done marker
`agendas-missing:N`; reason `no_frozen_agenda` in the shard). The coordinator re-checks done shards at
every start, so an agenda built in a later run gets its segments scored.

### Adding cells to a run (done 2026-11-23 for `cosmos_all-*`)

Groups A and B finished at 15:34 on 2026-11-23. The six `cosmos_all-<arm>` cells (Cosmos3 variant
`all` = TeDiO+BachVid) were added for OOPS only,
because CaptainCook4D has no tool caches for that variant. To add cells:

1. Add the rows to `make_tasks.cells()`, and the matching lines to `inputs/cells.tsv` so the audit sees
   them. Add a cell only once its tool caches are complete.
2. Install the scripts into the snapshot, then `mv $RUN/gates/PLANNED $RUN/gates/.PLANNED.<tag>`. Every
   worker then waits for the coordinator's new plan instead of starting on the old task lists.
3. Launch as above. The plan appends the new score tasks, which reuse the agendas of the same gen_fps.
   It also appends instance_appearance chunks for cache roots the chunk list doesn't cover yet. It
   clears `DONE` / `EXHAUSTED` / `OPEN` of the phases that grew, and `IA_gen_<g>` while new chunks are
   pending. The coordinator sets them again.

For the OOPS cells this added 456 score_A tasks, 936 score_B tasks and 12 IA chunks (60 videos).

The evaluator stays frozen for the whole run (decided 2026-11-23). `gen_fps` is part of the version,
so there is one version per frame rate: `ev_091fe7d06da4202e` (16 fps, Wan),
`ev_14852b2fc25b42da` (24 fps, Cosmos3 and PixVerse) and `ev_e9df30a0cf283ab4` (30 fps, Wan 2.7). It has one
known crash: a Verifier reply whose side is text, not an object, raises AttributeError in
`parse_observation` and fails the task. This hit about 1.3% of agendas in run 1. The fix and its test
are in `patches/` and are not applied, because `parser.py` is part of the evaluator version.

## Run order (one batch job per stage)

All paths are in `config.sh`. The code snapshot is `~/CODE/agentic_snapshot9/VideoWorldModelsOOD`.
Do not edit a snapshot while a job runs from it.

1. **Tasks** (login node; only reads directory listings):
   `python scripts/agentic_full/make_tasks.py --run $RUN --groups $RUN/inputs/segment_groups.json`
2. **Validation gate**: `qsub scripts/agentic_full/validate_r17.pbs` (1 GPU, under 3 h).
   - It runs the 12 r4.1 candidates through the new path and compares them with run17.
   - Proceed only if eligibility matches, the OOPS 8714 picture holds, and the timings show the speed-up.
3. **CPU staging**: `qsub scripts/agentic_full/stage_cpu.pbs` (32 cores, no GPU). It does four things:
   - links the calibration views;
   - computes `instance_appearance` for every cache dir of the run (only the 5 pilot segments have it today);
   - builds the five cache-edited PP floors;
   - writes descriptions, then audits every input.

   Read `$RUN/stage/audit.txt`. A cell with candidates but no videos fails the audit.
4. **Phase A**: `qsub -v STAGE=agenda scripts/agentic_full/run_stage.pbs`. Repeat the submission until
   `merge_all.sh` shows every agenda task done.
5. **Phase B**: `qsub -v STAGE=score scripts/agentic_full/run_stage.pbs`. Submit several jobs (2–8 GPUs
   each) to go faster.
6. **Merge**: `bash scripts/agentic_full/merge_all.sh` writes `$RUN/cells/<cell>__<ds>.json`.
7. **Retries**: after a job times out, run `reset_failed.sh <stage> --stale` (only when no job of that
   stage is running). For failed tasks, read `$RUN/logs/<stage>/<tid>.log`, then run
   `reset_failed.sh <stage> --failed`.

`install_fast_attention.sh` (download on a login node behind the proxy, install inside a compute job)
adds the linear-attention kernels for the transformers path only. The server path doesn't need them.

## Size (projected, not measured; validate first)

- About 1,200 eligible agendas (at least 1 s of recorded future).
- About 16,100 Group A+B candidates in 16 cells × 2 datasets.
- At run17 speed this is ~2,400 A100-hours. With batching the projection is ~350–650.
- The validation job prints the measured per-candidate time, which replaces this guess.
