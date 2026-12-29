# Control-Plane GPU Broker (`gpu_broker/`)

Pure Python 3.13 standard-library implementation of the Control-Plane GPU Broker (Slices 1–5), hosted on always-on `control-plane` with zero third-party dependencies and zero new network listeners.

## Modules

- `models.py` — Domain dataclasses and enums (`HostSnapshot`, `GpuProcess`, `ObservedWorker`, `ObservedHoldMarker`, `JobObservation`, `PlacementRequest`, `ReservationRecord`, `PlacementDecision`, `Actor`, `ActorRole`, etc.).
- `lifecycle.py` — Protected-run and ordinary-lease lifecycle rules (checkpoint protection, fresh job-level exit grace, startup memory accounting).
- `scheduler.py` — Capability-matched, peer-symmetric placement engine (`spark-2`/`spark-1`, `win-4080` native Windows `<=16 GiB`, `mac-m4max` zero-SSH gated).
- `contracts.py` — Shadow Cauldron availability contract (`gpu-broker.availability.v1`, `silent_queue: false`).
- `store.py` — Crash-safe WAL SQLite reservation ledger (`BrokerStore`, `BEGIN IMMEDIATE`, strict role authorization, append-only `reservation_events`).
- `telemetry.py` & `live_probes.py` — Read-only telemetry parsers, adapters, live SSH probes (`spark-2`, `spark-1`, `win-4080`), and strictly zero-SSH `mac-m4max` guard.
- `backfill.py` — Host-scoped In Frame backfill coordination distinguishing protected services (`prose-detector.service`), non-backfill GPU processes, and yieldable backfill; verifies GPU + `gpu.lock` clearance from fresh live telemetry.
- `preemption.py` — Control-Plane-hosted Spark-2 In Frame GPU preemption controller (`PreemptionStore`, `DyadPreemptionController`, `DyadSshHoldMarkerBackend`, CLI, and independent background keeper).
- `identity.py` — Immutable server-side profile allowlist (`SERVER_PROFILES`); remote stdio profiles never grant `ActorRole.OWNER`.
- `service.py`, `mcp.py`, `mcp_stdio.py` — Server-side broker service, scoped MCP JSON-RPC 2.0 server, and authenticated stdio transport over existing SSH.

## Running the Offline Test Suite

```bash
python3 -m unittest discover -s gpu_broker/tests -v
```

## Slice 4: Live Read-Only Telemetry & Authenticated MCP Stdio

- **Least-privilege READ_ONLY wrapper (unchanged scope):**
  `ssh -T control-plane <spark-tools>/gpu_broker/bin/mcp-stdio-readonly`
  - Locked profile `codex-win-4080-ro` -> `Actor(principal="codex-win-4080", role=ActorRole.READ_ONLY)`.
  - Rejects all client CLI arguments (`exit 2`); cannot create/modify leases or preemption holds.
  - Exposes read-only tools only: `gpu_fleet_status`, `gpu_advise_placement`, `gpu_list_reservations`, `gpu_backfill_coordination`, `gpu_preempt_status`.
- **Scoped In Frame coordinator wrapper (`LEASE_HOLDER`, non-owner):**
  `ssh -T control-plane <spark-tools>/gpu_broker/bin/mcp-stdio-inframe`
- **Private SQLite ledger:** `gpu_broker/state/broker.sqlite3` (`0700` dir, `0600` DB/WAL/SHM files, WAL mode).

## Slice 5: Control-Plane-Hosted Spark-2 In Frame Preemption Controller

Preemption control lives on always-on `control-plane` (never depends on Windows `win-4080`). Hold state is persisted in `gpu_broker/state/broker.sqlite3` (`preemption_holds`, `preemption_events`, `preemption_keeper_state`) and synced to Spark-2 markers under `~/inframe-worker/.control-plane-holds/<hold_id>.hold`.

### Independent Systemd User Keeper Service
- **Unit:** `control-plane-spark-2-preempt-keeper.service` (`~/.config/systemd/user/control-plane-spark-2-preempt-keeper.service`)
- **ExecStart:** `<spark-tools>/gpu_broker/bin/preempt-keeper`
- **Behavior:** Enabled for boot persistence (`Linger=yes`, `WantedBy=default.target`, `Restart=always`). Refreshes active Spark-2 hold markers every `20s` (well inside Spark-2's `120s` local-clock freshness window), expires bounded TTLs, retries failed marker removals, records local SQLite heartbeats every `15s`, and makes **zero SSH calls when idle**.
- **Inspect:**
  ```bash
  systemctl --user status control-plane-spark-2-preempt-keeper.service
  journalctl --user -u control-plane-spark-2-preempt-keeper.service -n 50 --no-pager
  ```

### Operator CLI (`gpu_broker/bin/spark-2-preempt`)
Directly callable on `control-plane` or via existing SSH (`ssh control-plane <spark-tools>/gpu_broker/bin/spark-2-preempt ...`):

```bash
CLI=<spark-tools>/gpu_broker/bin/spark-2-preempt

# Read-only status (active holds, Spark-2 marker ages, verified GPU release, keeper heartbeat)
"$CLI" status
"$CLI" status --hold-id <id>

# Begin a bounded-TTL hold (30..14400s, default 900s) and wait for verified GPU + gpu.lock clearance
"$CLI" --caller <name> begin --ttl 600 --reason "interactive CUDA run" --wait --wait-timeout 60

# Extend an active hold owned by --caller
"$CLI" --caller <name> renew --hold-id <id> --ttl 900

# Release an active hold (or all holds owned by --caller)
"$CLI" --caller <name> end --hold-id <id> --reason "done"
"$CLI" --caller <name> end --all

# Local Control-Plane operator recovery / cleanup
"$CLI" reconcile [--force-sync]
"$CLI" end --force-all --reason "operator cleanup"
```

- Exit codes: `0` success, `1` error / wait timeout / sync failure, `2` invalid CLI args, `3` hold blocked (`PROTECTED_RUN_ACTIVE`, `UNRELATED_GPU_WORK_ACTIVE`, or `TELEMETRY_UNAVAILABLE`).
- Use `--allow-unrelated-gpu` on `begin` only when explicitly requesting a co-resident backfill hold alongside an existing non-backfill GPU process.

### Scoped Non-Owner MCP Stdio Wrapper (`gpu_broker/bin/mcp-stdio-preempt`)
- **Invocation:**
  `ssh -T control-plane <spark-tools>/gpu_broker/bin/mcp-stdio-preempt`
- **Identity:** Server-side locked profile `spark-2-preempt-caller` -> `Actor(principal="spark-2-preempt-caller", role=ActorRole.LEASE_HOLDER)`.
- **Security:** Rejects any client CLI arguments (`exit 2`), rejects caller-supplied `role`/`principal`/`host_id != "spark-2"` fields, exposes `gpu_preempt_status`, `gpu_preempt_begin`, `gpu_preempt_renew`, `gpu_preempt_end` (plus ordinary lease/read tools), and **never** exposes `ActorRole.OWNER` tools (`gpu_acquire_protected_run`, `gpu_owner_override_release`, `gpu_reconcile_fleet`, `gpu_list_events`).

### Remaining Limitations
1. **Per-key SSH cryptographic pinning (`ForceCommand`):** Entrypoints enforce least privilege at command launch, but `~/.ssh/authorized_keys` on `control-plane` is intentionally unmodified pending owner approval for dedicated per-caller forced-command keys.
2. **Scope boundary:** Preemption controller targets `spark-2` In Frame backfill only (`spark-1` In Frame workers, Telltale `prose-detector.service`, and other hosts are untouched).
3. **`mac-m4max` readiness:** Strictly zero-SSH; remains unschedulable until an owner-approved non-SSH readiness source is configured.
4. **Transient Spark-2 SSH outages during active holds:** If `control-plane -> spark-2` SSH is down for >120s, Spark-2's local-clock marker window expires fail-safe so backfill does not stay wedged indefinitely; once SSH recovers, the keeper automatically reconciles pending removals or active holds.
