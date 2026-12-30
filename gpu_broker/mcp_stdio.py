"""Authenticated MCP JSON-RPC 2.0 stdio transport for the Ambrose GPU Broker.

Designed for on-demand invocation over existing authenticated SSH to `ambrose`
with zero extra network listeners, zero open ports, and zero third-party deps.

Security invariants:
- Caller identity (`Actor`) is bound strictly server-side via
  `gpu_broker.identity.resolve_server_profile(...)`.
- Zero `--role` or `--principal` elevation flags exist.
- Remote stdio profiles NEVER grant `ActorRole.OWNER`.
- Private SQLite ledger state is stored with mode `0700` dir / `0600` file
  inside the broker workspace (`gpu_broker/state/broker.sqlite3` by default).
- Supports standard MCP newline-delimited JSON-RPC AND auto-detects optional
  `Content-Length:` header framing, replying in the matching framing.
- Diagnostics/errors go strictly to `stderr`; `stdout` carries pure JSON-RPC.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path
from typing import BinaryIO, Sequence

from .identity import DEFAULT_READONLY_PROFILE, IdentityError, resolve_server_profile
from .live_probes import DEFAULT_HOST_ORDER, build_live_fleet_collector
from .mcp import BrokerMcpServer
from .model_router import FleetModelLocator
from .models import Actor
from .preemption import DYAD_HOST_ID, PreemptionStore, build_live_dyad_preemption_controller
from .service import BrokerService
from .store import BrokerStore

DEFAULT_STATE_DIR = Path(__file__).resolve().parent / "state"
DEFAULT_DB_PATH = DEFAULT_STATE_DIR / "broker.sqlite3"


def ensure_private_db_path(db_path: Path) -> Path:
    """Ensure parent directory exists with private `0700` permissions."""
    resolved = db_path.expanduser().resolve()
    parent = resolved.parent
    parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(parent, stat.S_IRWXU)
    except OSError:
        pass
    return resolved


def harden_db_file_permissions(db_path: Path) -> None:
    """Restrict SQLite DB and WAL/SHM sidecar files to owner-only `0600`."""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            try:
                os.chmod(candidate, stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass


def _read_framed_message(
    stdin_bin: BinaryIO,
) -> tuple[str | None, str]:
    """Read one JSON-RPC message from `stdin_bin`.

    Returns `(payload_text, framing_mode)` where `framing_mode` is `"ndjson"` or
    `"content-length"`. Returns `(None, "ndjson")` on EOF.
    """
    while True:
        raw_line = stdin_bin.readline()
        if not raw_line:
            return None, "ndjson"
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Auto-detect Content-Length framing (LSP-style MCP clients)
        if stripped.lower().startswith(b"content-length:"):
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                return "{invalid-content-length", "content-length"
            # Consume remaining headers until blank line
            while True:
                hdr = stdin_bin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin_bin.read(length)
            return body.decode("utf-8", errors="replace"), "content-length"

        return raw_line.decode("utf-8", errors="replace").strip(), "ndjson"


def _write_framed_message(
    stdout_bin: BinaryIO,
    payload_text: str,
    framing_mode: str,
) -> None:
    encoded = payload_text.encode("utf-8")
    if framing_mode == "content-length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stdout_bin.write(header)
        stdout_bin.write(encoded)
    else:
        stdout_bin.write(encoded + b"\n")
    stdout_bin.flush()


def serve_stdio(
    mcp_server: BrokerMcpServer,
    *,
    actor: Actor,
    stdin_bin: BinaryIO | None = None,
    stdout_bin: BinaryIO | None = None,
) -> int:
    """Run the synchronous MCP stdio JSON-RPC loop under a fixed server-side `Actor`."""
    in_stream = stdin_bin or sys.stdin.buffer
    out_stream = stdout_bin or sys.stdout.buffer

    while True:
        raw_msg, framing = _read_framed_message(in_stream)
        if raw_msg is None:
            return 0
        response_text = mcp_server.handle_jsonrpc_raw(raw_msg, actor=actor)
        if response_text is not None:
            _write_framed_message(out_stream, response_text, framing)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-broker-mcp-stdio",
        description=(
            "Ambrose GPU Broker MCP stdio server (server-side identity mapped, "
            "no client role elevation, zero network listeners)."
        ),
    )
    parser.add_argument(
        "--locked-profile",
        default=os.environ.get("GPU_BROKER_PROFILE", DEFAULT_READONLY_PROFILE),
        help=(
            "Server-side profile ID from gpu_broker.identity.SERVER_PROFILES "
            "(defaults to least-privilege ssh-readonly; owner role unavailable)."
        ),
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("GPU_BROKER_DB", str(DEFAULT_DB_PATH)),
        help="Private SQLite ledger path inside the broker workspace.",
    )
    parser.add_argument(
        "--hosts",
        default=",".join(DEFAULT_HOST_ORDER),
        help="Comma-separated fleet host IDs to probe (default: dyad,monad,ducasse,machen).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        actor = resolve_server_profile(args.locked_profile)
    except IdentityError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr, flush=True)
        return 2

    host_ids = [h.strip() for h in args.hosts.split(",") if h.strip()]
    db_path = ensure_private_db_path(Path(args.db_path))

    store = BrokerStore(str(db_path))
    preemption_store: PreemptionStore | None = None
    harden_db_file_permissions(db_path)
    try:
        collector = build_live_fleet_collector(host_ids=host_ids)
        service = BrokerService(store, collector)
        preemption_controller = None
        if DYAD_HOST_ID in {h.lower() for h in host_ids}:
            preemption_controller, _, preemption_store = build_live_dyad_preemption_controller(
                db_path=db_path,
                broker_store=store,
            )
        server = BrokerMcpServer(service, preemption_controller=preemption_controller, model_locator=FleetModelLocator(db_path=db_path))
        return serve_stdio(server, actor=actor)
    finally:
        if preemption_store is not None:
            preemption_store.close()
        store.close()
        harden_db_file_permissions(db_path)


if __name__ == "__main__":
    raise SystemExit(main())
