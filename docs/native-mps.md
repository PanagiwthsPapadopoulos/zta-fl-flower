# Native Flower training on Apple Silicon

Install all dependencies from the repository root in a native ARM64 Python 3.11 environment:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` installs the project dependencies from `pyproject.toml` and the
host tools; no separate Captum, TorchMetrics or Flower install is needed. These
are dependency ranges, not a full version lock. Preserve resolved versions when
matching another machine's experiment environment.

Run from the repository with that environment:

```bash
.venv/bin/python scripts/simulation/run_native_mps.py --smoke-test
```

The smoke test copies configuration, selects one Fog and two Edges, and runs two
rounds with PGD training. It retains real TPM attestation, SHAP filtering, CPU
INT8 inference, global evaluation and checkpoint saving. It is an integration
check, not evidence of model accuracy or security effectiveness at scale.

To use the current experiment configuration instead:

```bash
.venv/bin/python scripts/simulation/run_native_mps.py
```

Requirements: native macOS with working PyTorch MPS, the project's Python
dependencies (including Flower 1.30.0 and Ray), running Docker, and the existing
`panagiotispapadopoulos/zta-edge-node:latest` image. No macOS TPM tools are needed.
The selected configuration must enable the cloud, fog and edge GPU tiers.

The launcher creates a unique directory under `runtime/native-mps/`. Configuration,
derived dataset artifacts, TPM state, logs, Flower state and results stay there;
raw data is referenced by symlink. The source configuration and original dataset
artifacts are not overwritten. The supplied `--config-dir` selects another config
directory; relative dataset paths are resolved against the repository root.

Flower's SuperLink, simulation server and Ray clients run natively. Only software
TPMs and their attestation/verification commands run in Docker. The bridge calls
the existing TPM implementations through `docker exec`, with JSON over stdin and
stdout. TPM ports are not published, and insecure attestation bypass is disabled.
Container names and the SuperLink endpoint are unique to the run. Normal exit,
errors and Ctrl+C stop that run's processes and containers; state and logs remain.

The model definition, layers, weights and calculations are unchanged. Opt-in
hooks place the existing adaptive-pooling operation on CPU and return its output
to MPS, retaining autograd. This avoids the installed MPS backend's restriction
on pooling from length 1 to length 4. Hooks are installed at model creation in
every Flower worker and survive the CPU inference copies. Automatic MPS fallback
is disabled so other unsupported operations fail visibly.

One Ray client worker is used by default. `--workers 2` permits two concurrent
clients, sharing the Mac's memory and GPU. Up to one worker per CPU core is supported;
CPU reservations adjust so Ray never advertises more cores than the host has.
Ray GPU reservations remain zero;
PyTorch selects MPS inside each worker. The existing Docker/NVIDIA and Apptainer
launchers do not set the native flags and retain their original behavior.

The printed run directory contains `flower.log`, `superlink.log`, `tpm.log`,
`prepare.log`, and `native_status.json`. Per-node logs are under `logs/` and
metrics/checkpoints under `results/<run-name>/`. `COMPLETED` means Flower returned
and the final configured round was saved; inspect regional metrics for rejected
or failed clients, particularly in adversarial experiments.

Regression tests:

```bash
.venv/bin/python scripts/tests/run_tests.py --pattern test_native_mps.py
.venv/bin/python scripts/tests/run_tests.py
```

The MPS-specific test skips when MPS is unavailable. The live `--smoke-test` runs
the actual Flower CLI and TPM containers rather than mocks.

TPM transport failures include bounded, redacted container stderr. Cleanup attempts
process shutdown, TPM log collection and container removal independently.
`native_status.json` records `cleanup_errors`; a completed training run with cleanup
errors exits nonzero so an unattended queue cannot silently continue.

## Sequential MPS batches

Use the same experiment-folder format as the Docker/Apptainer queue. Each entry
starts from a frozen copy of the repository's three YAML configs, then applies
that experiment's overrides. Source files and archived experiment configs stay
unchanged. Run from the repository root:

```bash
# Inspect all resolved configurations without starting training or Docker.
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --queue experiments_archived/paper_80 --workers 2 --dry-run

# Run the queue sequentially with native MPS and TPM-only Docker.
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --queue experiments_archived/paper_80 --workers 2
```

One worker is the default. More workers share unified memory and the same GPU;
maximum concurrency can increase swap and make training slower. Choose the
worker count for the host; it does not change the model, batch size, epochs,
seeds, aggregation or security policies. This command runs every configuration
in the selected queue, including entries previously run outside this batch.
Use a separate queue folder containing only the desired configurations to
exclude earlier experiments or divide independent experiments among machines.

Each experiment starts a fresh native launcher, Flower/Ray processes and TPM
containers. This deliberately avoids retaining worker/GPU state between runs.
Different topologies are supported because each experiment provisions its own
TPMs. Raw data is symlinked. Native batches now share verified, immutable derived
artifact sets through `artifact-cache/` beneath the storage root. Each run has
its own config, TPM state, logs and results, and a symlink to its artifact set.

The printed batch archive for a new batch is `<storage-root>/results/native_batch_archives/<session>/`. Its
`batch.json` stores the frozen configurations, settings, statuses, completed
rounds and paths to the native runs. `attempts/<attempt>/` contains the config
snapshot, status and `launcher.log`. Full native logs and results remain under
`runtime/native-mps/<attempt>/`.

`SUCCESS` requires a zero launcher exit, confirmed cleanup, completed lifecycle,
the requested final saved round and a nonempty checkpoint. Persisted missing
responses or client training crashes give `DEGRADED`; security exclusions alone
do not. The queue stops on any non-success result except the opt-in `STUCK`
cutoff below. It does not change or retry training automatically.

### Consecutive rollback cutoff

`--stuck-rounds 20` stops an attempt after 20 consecutive completed rounds
with explicit global rollback messages. An accepted round breaks the streak;
low accuracy, SHAP rejection, and authentication incidents alone do not trigger it.
The runner uses its normal launcher shutdown and requires confirmed cleanup
before marking the attempt `STUCK` and starting the next configuration.
Cleanup failure stops the queue. Configured training remains 100 rounds;
learning, aggregation, rollback thresholds and dataset inputs are unchanged.

The default is `0` (disabled). New batches save the setting; resumes retain
the saved value. `STUCK` attempts are not silently retried; `--retry-failed`
explicitly includes them. A batch containing `STUCK` results finishes with a
nonzero exit code even after processing the remaining queue.

The local `experiments_queue/rerun_mac_b_12` folder links exactly the twelve
approved rerun configurations (all thirteen frozen cases except Edge-clean
seed 123, assigned to Mac A). It does not copy or relocate datasets.

```bash
mkdir -p /Volumes/SSD/ZTA/Reruns/Mac-B-native
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --queue experiments_queue/rerun_mac_b_12 --workers 4 \
  --stuck-rounds 20 --storage-root /Volumes/SSD/ZTA/Reruns/Mac-B-native
```

Run from the local project with the SSD mounted. Add `--dry-run` to inspect
the twelve resolved configurations without starting training. Raw data stays
at the dataset paths configured in the local project; generated artifacts,
checkpoints, logs and batch archives go under the selected storage root.

```bash
# Resume pending entries, preserving successes and recorded settings.
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --resume results/native_batch_archives/<session>

# Explicitly retry unsuccessful entries from round one, retaining attempt history.
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --resume results/native_batch_archives/<session> --retry-failed
```

Resume uses the saved settings/configuration and the current source code and
Python environment. Keep the same revision and dependencies for reproducibility;
CLI worker/timeout/image/smoke settings apply when creating a new batch.
A session lock prevents two supervisors from executing the same archive.
Ctrl+C or `--run-timeout` (default 172800 seconds, including preparation) requests
native cleanup. `--shutdown-timeout` defaults to 180 seconds. If cleanup cannot
be confirmed, the queue refuses to proceed or retry: inspect the native status,
processes and generated Compose file before recovery. Hard-killed supervisors
are not automatically recovered when their launcher's cleanup is unknown.

For an explicit integration smoke test, select a small queue and add
`--smoke-test`. Each entry then uses the existing two-round, two-client smoke
profile; the archive records this setting. Do not use smoke results as full
experiment results. `--run-dir` on the single-run launcher is used internally to
assign unique output paths and refuses an existing directory.

## Empty TPM image / early startup failure

Use an image name directly with `--tpm-image`, or omit the option to use the
default image. Passing `--tpm-image "$TPM_IMAGE"` from a new shell where that
variable is unset passes an empty string. Both native launchers reject empty
image arguments before creating a run.

Older batches may report unconfirmed cleanup when `docker image inspect ''`
failed before the run directory was created. Inspect `launcher.log` to establish
the cause; missing status alone does not establish that resources were never
started. If the first experiment failed at that image check, no TPMs or training
were started: retain the failed archive and start a new batch with the correct
image. Resuming uses the frozen image setting, so it would reuse the empty value.


## External storage and disk reserves

`--storage-root` selects an **existing** directory (the repository root by
default). The directory and, for `/Volumes/...`, its mounted volume must exist;
the runner refuses to silently create a missing external mount. Use a filesystem
that supports symlinks, file locks and atomic directory renames (APFS is suitable
on macOS). Docker must be able to bind-mount the selected location.

```bash
mkdir -p "/Volumes/TrainingSSD/zta-fl"
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --queue experiments_queue --workers 4 \
  --storage-root "/Volumes/TrainingSSD/zta-fl"
```

Check the volume is mounted before the `mkdir` command. The runner stores new
native run directories under `<storage-root>/runtime/native-mps/` and the shared
cache under `<storage-root>/artifact-cache/`. New batch archives also go beneath
that root. **Resuming an existing archive keeps that archive and its lock in place**;
`--storage-root` redirects future runs and the cache, not historical run paths.
No existing data is moved, copied, or deleted. The chosen root and thresholds are
saved in `batch.json`; later resumes can omit them. Changing the root starts a
separate cache. Workers, image, timeouts, and experiment configs remain frozen.

Default reserves are `--min-free-gib 10` for the destination and
`--min-local-free-gib 2` for `/tmp` and the existing batch archive filesystem.
Checks run before attempts and periodically during preparation/training. The
builder also checks estimated tensor write sizes **in addition** to the reserve
before writing base tensors and partitions. Low space stops the queue through
normal cleanup; a stopped attempt must be explicitly retried from round one.
A preflight refusal leaves pending entries pending. Reserves must be finite and
positive. They reduce exhaustion risk but cannot reserve space against other
programs, sudden drive removal, or unbounded concurrent writes.

Ray temporary files stay under local `/tmp`; raw CSVs remain at their configured
source paths; Docker VM/image storage is managed separately. External storage
does not eliminate the need for local free space. Old run artifacts are retained.
The cache starts fresh; it does not import or delete legacy per-run artifact sets.

### Cache correctness and retention

Cache keys include raw-data content, loader/schema/pipeline provenance, seed,
split fractions, leakage/SMOTE settings, client topology, dataset fraction,
partition parameters, builder source hash and numerical library versions.
Security attack settings that do not alter dataset preparation do not force a
new copy. All required tensors and their manifest hashes are checked on reuse.
Different seeds, preprocessing, topology or library versions never silently
share a set. Train/validation/test and non-IID partition semantics are unchanged.

Each key has an exclusive file lock. A miss builds in a private staging directory,
validates the complete inventory, then atomically publishes it. Only then is the
run linked to the cache. Published files are read-only, and the builder never
rewrites a published set. Corrupt entries fail closed instead of replacing files
that older runs may still use. Normal preparation interruption removes its
staging directory; a hard kill can leave `.building-*` directories, which are
never reused. Remove those only after confirming no builders are active.

Do not delete or move cache entries while retaining run symlinks to them. Archive
the cache alongside the runs (or materialize the links in an export). No automatic
cache eviction is performed. Single-run users can opt in with `--artifact-cache /path/to/cache`; they also receive the same disk reserve flags.

### Recovering the disk-full batch from 26 November

On the **original training Mac**, from the original checkout after pulling these
changes, keep Docker running, stop any other native Flower/Ray runs, and free at
least 2 GiB locally. The destination needs room for new unique artifact sets plus
the 10 GiB reserve. Run:

```bash
.venv/bin/python scripts/ops/batch_runs_mps.py \
  --resume results/native_batch_archives/20261126_114545_8654288b \
  --retry-failed --recover-cleanup \
  --storage-root "/Volumes/TrainingSSD/zta-fl"
```

Replace the example disk path with the existing destination. This preserves the
11 successful entries, retries FGSM epsilon .05 / seed 123 from round one, then
continues the 28 pending entries, retaining the saved four workers. The completed
but collapsed gradient seed 123 remains SUCCESS and is not rerun automatically.

`--recover-cleanup` addresses the failed attempt's missing `native_status.json`.
It refuses recovery while native Flower/Ray processes are visible, checks the
original generated Compose project, runs `docker compose down` only for that
project, and verifies that no project containers remain. It then records new
cleanup evidence (never marks training successful). It does not trust old PIDs,
kill unrelated processes, or bypass failed cleanup. It cannot run with `--dry-run`.
If recovery cannot establish those facts, it stops with an explanation.

The downloaded archive on another Mac contains absolute paths to the original
machine; `--storage-root` is not a migration/rewriting tool for those paths.

### Transient Docker connection failures

The native TPM transport retries recognized local Docker connection-establishment
failures up to three times, waiting 0.5, 1 and 2 seconds. Each retry preserves the
original request and normal attestation verification. Timeouts, partial output,
container-side errors and invalid attestation responses are not retried. Exhausted
retries fail closed through the existing error handling. Retry warnings are logged.

Each experiment packages the current project when it starts. A transport update
therefore applies to subsequent experiments without restarting a running batch;
an already running experiment retains its packaged transport code. The model,
training configuration and aggregation rules are unchanged. Earlier runs affected
by transport failures retain their original results and should be flagged for
review: a failed quote can trigger trust penalties and quarantine even when the
batch reports successful completion.

### Native Ray service ports

The native launcher reads the macOS normal/high ephemeral-port boundaries and
selects Ray cached service ports below both ranges. This prevents a startup race
in Ray 2.51 where a port selected for the runtime-environment agent can be taken
by the port-0 object manager before the agent binds. A private per-run Python
startup hook installs this native-only workaround; Docker/NVIDIA and Apptainer
launchers are unaffected. No model, seed, training or aggregation settings change.
The workaround uses Ray's private Node port-selection API and should be retested
when upgrading Ray. Startup fails if the OS has no suitable service-port range.

To resume a stopped batch stored outside the repository, select its archive
folder (the folder containing `batch.json`) and pass that path to `--resume`.
Use `--retry-failed` to restart unsuccessful experiments from round one, and
`--recover-cleanup` to verify stopped native processes and remove leftover TPMs
from the affected attempt. Completed experiments and failed-attempt evidence are
preserved. Recovery refuses to proceed while native Flower/Ray processes remain.


## Phase-one execution fixes (2026-12-04)

The first pass executes every configuration once. Low accuracy, constant rollback,
SHAP rejection and quarantine alone do not request a retry or early stop. Retry an
attempt when an implementation/runtime fault interrupted or compromised its execution;
keep the original attempt and document the reason. A later phase investigates learning
and architectural behaviour with separately documented implementation changes.
A 15-round rollback cutoff is deliberately absent: observed runs began improving at
rounds 17, 42 and 58.

The native launcher now records a minimum TPM freshness allowance of **900 seconds
(15 minutes)** in each new attempt's security YAML, including when a resumed batch
contains a frozen 180-second configuration. A configured larger window is retained.
The archived paper queue and default security YAML also use 900 seconds for future
runs. This is an explicit runtime accommodation, not the paper's 60-second policy.
It is not a guarantee against arbitrary slowdowns; watch the reported expiry reasons.
Existing attempts and their metrics/configuration snapshots are never rewritten.

Native macOS TPM calls resolve the Docker executable and use CPython's posix_spawn
path, avoiding a fork of the multithreaded gRPC process. Connection retries remain
limited to known failures before command execution; invalid quotes still fail closed.
Rejected verification now logs the bounded, redacted verifier explanation.

Shutdown ignores repeat SIGINT/SIGTERM while cleanup runs. It finds run-owned
processes by the native PROJECT_ROOT environment and Ray's private log directory,
including children in separate sessions, and terminates them before removing TPMs.
If their shutdown cannot be verified, it keeps TPM containers and records cleanup
failure. It never uses a blanket ray stop or kills processes belonging to another run.
The triggering signal name is recorded for future interruption diagnostics.

These fixes do not alter model layers, training updates, rollback, SHAP, client roles,
or attack parameters. Global saved accuracy/F1 are clean-test metrics; matching the
paper's evasion results still requires a separate global adversarial evaluation.
