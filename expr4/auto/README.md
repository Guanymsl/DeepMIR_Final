# expr4_auto: automatic pairing audit and result collector (lab side)

Built for user directive 2026-12-22, item 8 (R0 / R1 / R2 at different update counts must never be compared as a formal
pair; the check must be automatic, not a later manual catch). It also collects the XM scoring and the Wave 29 gate
readouts. It keeps running when the laptop is off or no Claude session is open. It is **read-only on results**.

## Parts

| file | role |
| --- | --- |
| `pairing_guard.py` | importable guard: `record_update`, `pair_label`, `require_formal_pair` (raises `UnmatchedUpdateError`), `label_for_report`. A pair across unequal or unknown updates is labelled "descriptive, unmatched" / "descriptive, update unknown", never formal. |
| `pairing_audit.py` | full audit of the paired families (Phase 3 u50, P3E R0-R3, SFT_R0/R1/R2, V1_R0/R1, CARD_TEST_P3E*) and of every stats / MATRIX item: `PAIRING_AUDIT.json` + `.md`. |
| `runner.py` | the 10-minute loop (tasks a-c below), state, index, heartbeat, Slurm submission of the XM job. |
| `expr4_auto.sh` | `start / ensure / stop / restart / tick / status` (setsid + nohup, nice 19). |
| `install_cron.sh`, `uninstall.sh` | optional crontab lines (`@reboot` + a 30-min `ensure`); dry run unless `--yes`. |
| `make_bundle.sh`, `deploy_unpack.sh` | build a code bundle from git with `MANIFEST.sha256`; install it on the lab with verification. |
| `config.env.example` | settings (node, job size, poll period, end date). |
| `tests/` | unit tests on synthetic trees: `python3 -m unittest discover -s tests` (Linux; PyYAML). |

## Audit rules (pairing_audit.py)

* Update of a record: from its own meta: `round`, `spec` (`ext:...:rNNN`, `p3e:...:ema_uNNN`, `sftp3:...`), checkpoint
  path, run dir; the record-name suffix `_uNNN` only together with meta. Sources that disagree, or no meta: `UNKNOWN`.
  Base / init records are references (`BASE_REF`), never arm pairs.
* Family pairs (same family, seed, EMA / raw pick; arms R0-R3): `MATCHED`, `UNMATCHED_UPDATE` (hard; with hints such as
  "arm final u100 < gate final u200" after a training partner FAIL), `UNKNOWN`, `PARTNER_MISSING`, `PENDING`.
* Stats items (`p3_test_stats`, `p3e_test_stats`, `xgen_report`): every comparison. A formal one (it carries a `gq`
  label, or it is a declared `pairs` entry) across unequal updates is `UNMATCHED_UPDATE`; a non-formal one is
  `UNMATCHED_DESCRIPTIVE` (a warning). Also: groups / replication mixing updates, family members side by side at
  different updates (`FAMILY_UNMATCHED`), declared pairs not compared, name collisions, stale stats. MATRIX: cells,
  cross-generator, card effect (any number of cards; no card or node names are assumed), replication.
* Definitions: each item's own `ext/<ID>/resolved_config.yaml` (`ext` section, as run), else the code copy's
  `expr4/ext/experiments/<ID>.yaml`; neither: `UNKNOWN`.
* Verdict: worst of `UNMATCHED_UPDATE` > `UNKNOWN` > `WARN` > `PENDING` > `PASS`. Missing information is never PASS.
  Metric values are never copied into the outputs.

## Runner tasks (every `E4AUTO_POLL_S` = 600 s)

* **(a) pairing audit**: when a watched item (`*STATS*`, `MATRIX_*`, `*_TEST_R0..R3*`, `CARD_TEST_*`, `*_TEST_BASE`)
  changes state or its index / stats files change. Child process. Out: `out/pairing/PAIRING_AUDIT.{json,md}`,
  `history/`, and `out/ALERT_PAIRING.txt` while the verdict is `UNMATCHED_UPDATE` or `UNKNOWN`.
* **(b) XM scoring**: **off by default** (`E4AUTO_XM_SCORING=1` in `config.env` turns it on). Off, the runner is a
  pairing-audit / W29-readout tool that makes no Slurm call at all (no sbatch, squeue or scancel): one controller, no
  second submission system. (If it is switched off while a job of its own is still recorded, that job is only watched
  until it ends.) When on: when an `ext/P2_XM_ddpo_*` item is PASS and the set of PASS / terminal-failed XM items changed
  (other state changes, e.g. WAITING -> RUNNING or a newly listed unfinished item, do not count). Runs
  `expr4/math_analysis/xm_score.py --root <EXPR4_ROOT> --out ... [--formal-check]` from the code copy as one CPU-only
  Slurm job (`e4auto-xm`). Skips, with the reason in `INDEX.json`, when: the scorer is absent, lacks `--root / --out`,
  or differs from the pinned sha256 (`XM_SCORER_SHA256`, xm_score.py at 784f2e9; there is no override);
  `notes/math_analysis_20261222/XM_EPS_PREREG.md` in the code copy differs from the pinned sha256 (as pushed in 2fab3da);
  the guard or the job python is missing; `E4AUTO_NODE` is unset. Thresholds live in the scorer and are never touched
  here. The scorer's own verdict / final / n_seeds are copied into the task reason, `INDEX.json` and `out/xm/LATEST.txt`;
  out: `out/xm/<stamp>_<hash>/`. A provisional verdict (`final: false`) is shown as such.
* **(c) W29 gates**: when `ext/W29_GATE_*` ends: readout of `w29_gate.json` to `out/w29/<ITEM>.json` and
  `W29_READOUT.md`: primary endpoint, NONINF, flags with direction per amendment 1 section A3 (two-sided flags: the
  violated side, hack-direction = louder / more compressed / fade removed; HF / rolloff and diversity flags are one-sided
  and always hack-direction; diversity forced when unavailable), H_disp, readings "gate FAIL by anti-hack flags (partial
  reversal of the hack)" and "spectral improvement by displacement". The gate item's own pass / fail is authoritative.

`out/INDEX.json` holds each task's status, reason, last run, verdict and recent events; `logs/runner.log` (rotated at
5 MB); `state/heartbeat.json` (age > 30 min = the loop is not running).

## Resource and safety rules

* Login node: one small python process (nice 19), JSON / YAML reading only; the audit runs in a short child process.
  Everything it writes (out, state, logs, lock, temporary files) is under `<SHARED>/expr4_auto`, never on the login
  node's own disk.
* XM job: CPU only (`CUDA_VISIBLE_DEVICES=""`, no gres), `--cpus-per-task <= 2`, thread caps, honest `--mem`
  (`E4AUTO_JOB_MEM_MB`, 4096), 60 min, `--nice=10000`, `nice 19 ionice -c3`, under `cpu_analysis/guard.py` (tree RSS
  <= 90 % of the request; stops when node MemAvailable < 25 % of MemTotal, also checked before start). Node:
  `E4AUTO_NODE`, the large-RAM node, not a small-RAM GPU-lane node. Protection comes from FIFO order (all priority
  weights are 0), the headroom rule and backfill, not from `--nice`.
* Submission (headroom policy, default): no own `e4auto-*` job exists, the node is IDLE / MIXED without drain / down
  flags, it has the CPUs and memory now (free memory = RealMemory - MemSpecLimit - AllocMem), and afterwards each own
  pending job that could land on the node, and a lane-sized GPU job (`E4AUTO_KEEP_CPUS` / `E4AUTO_KEEP_MEM_MB`), can
  still start: need <= free now - our job, plus, only for a job that needs a GPU while every GPU of the node is busy
  (`scontrol -d` GresUsed), what the smallest running GPU job releases (that job cannot start earlier anyway). Pinned
  pending jobs are read from the requested node list (`%n`, hostlist ranges expanded; `squeue -w` does not list them).
  `E4AUTO_PENDING_POLICY=strict` instead refuses while any own pending job could land on the node (this starves the
  XM job while the controller keeps a queued job per lane).
* Pending: a job still PENDING after about 2.5 x bf_interval (`scontrol show config`; 75 s by default, override
  `E4AUTO_PENDING_WAIT_S`) is cancelled. Its pending reason is read first: Priority / Resources / None are transient;
  any other reason (InvalidAccount, QOS*, AssocGrp*, ReqNodeNotAvail, ...) cannot clear by waiting and BLOCKS the task
  at once.
* Yield: while our job is in the queue the XM task is checked every 60 s; the job is cancelled (scancel always carries
  `--name=e4auto-xm --user=$USER`) when an own non-`e4auto` pending job that could land on the node fits in free + ours
  but not in free alone (a GPU job only while a GPU is free), or when the node's GPU is free and an own pinned GPU job
  has waited more than 60 s with reason Resources / Priority / None. (Narrower than "any pinned GPU job": a job pending
  for a reason such as InvalidAccount is not waiting for our resources, and yielding to it would only burn
  submissions.)
* Bounded: at most 6 submissions per input hash (every sbatch counts, whatever its outcome) and 3 failed runs (no
  receipt, or any rc other than 0 / 98, including the RSS guard's 97); then BLOCKED until the inputs change or the
  operator touches `<SHARED>/expr4_auto/RETRY_XM` (clears the counters of the current inputs once, and only after the
  file was removed; a RETRY_XM that cannot be removed, e.g. a directory, BLOCKS instead). Transient outcomes
  (guard rc 98 = node memory low at start, still pending, yielded, sbatch failure) back off for poll x 2^min(n, 4).
  Leftovers are pruned: newest 3 `out/xm/*.tmp` dirs, newest 20 job scripts and 20 slurm logs.
* Fail safe while our job is queued: a pending job (or squeue line) that does not parse, a node Gres that does not
  parse, or 2 failed Slurm checks in a row cancel our job (transient). Before running, the job re-checks the scorer
  against the pin (rc 96 = not run). Under HOLD a recorded job is still watched (yield / collect); when the loop ends
  (DONE, `E4AUTO_UNTIL`, `stop`, give-up) it cancels its own job, since nobody would watch it.
* Loop: the poll is at least 60 s. A tick that raises (e.g. ESTALE / EIO on the share) is logged with heartbeat phase
  `error` and the loop goes on; 12 failed ticks in a row end it (phase `failed`). The pairing audit is deferred while the login node's
  MemAvailable < 25 % of MemTotal, and its child runs with a 2 GiB address-space limit.
* Never touches the experiment controller, its files or crontab lines, or any job but its own. It holds no list of
  controller lanes or nodes, so a lane added later (for example a fourth GPU node) needs no change here.
* One instance: lock file under `<SHARED>/expr4_auto/run` (flock, or an O_EXCL pid file where flock is unavailable),
  plus a heartbeat check against another host. Code integrity: `code/MANIFEST.sha256` is verified every tick; a
  mismatch, a malformed manifest line, or a `*.py` / `*.sh` under `code/` that the manifest does not list stops the
  tasks (`CODE_MISMATCH`). The sha256 of `config.env` is kept in `INDEX.json` and every change is logged (it takes
  effect at the next restart).
* `touch <SHARED>/expr4_auto/HOLD` pauses the tasks (heartbeat continues); `touch .../DONE` ends the loop for good;
  the loop also ends at `E4AUTO_UNTIL`. With the optional cron lines installed, `expr4_auto.sh stop` is undone within
  30 min by `ensure`: use HOLD or DONE instead. A configuration error (e.g. overlapping trees) makes `start` / `ensure`
  fail with a message (rc 4), never a silent "already running".

## Deploy (operator; the exact command lines are in the build report)

1. `bash expr4/auto/make_bundle.sh /path/expr4_auto_bundle.tar.gz 784f2e9` (a fixed commit, not a moving branch;
   the build refuses a scorer or pre-registration that differs from the pins in runner.py)
2. copy the bundle to `<SHARED>/expr4_auto/incoming/` (through ssh, not the login node's home or /tmp).
3. on the login node: `E4AUTO_BASE=<SHARED>/expr4_auto bash -s -- <bundle> < expr4/auto/deploy_unpack.sh`
4. write `<SHARED>/expr4_auto/config.env` from `config.env.example` (as is = pairing audit + W29 readout only; for XM
   scoring set `E4AUTO_XM_SCORING=1` and `E4AUTO_NODE`).
5. `bash <SHARED>/expr4_auto/code/expr4/auto/expr4_auto.sh start`, then `... status` after a minute.
6. optional, persistent: `bash .../install_cron.sh` (dry run), then `--yes` if the operator decides to.

**Sync the XM scorer** (or any code change): rebuild the bundle (a changed scorer also needs a reviewed change of
`XM_SCORER_SHA256`), repeat steps 2-3, then
`expr4_auto.sh restart`. The manifest is regenerated by `make_bundle.sh`; never edit files in `code/` in place (the
next tick reports `CODE_MISMATCH`).

**Remove**: `bash .../uninstall.sh --yes` (crontab lines, DONE, stop, and scancel of the own in-flight `e4auto-xm`
job); outputs are kept.
