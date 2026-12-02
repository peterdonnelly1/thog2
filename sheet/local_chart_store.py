# vvv THOG
"""Compact concurrent local storage for live THOG chart data."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
import uuid
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple


CHART_DESTINATIONS = ("wandb", "local", "none")
LOCAL_CHART_DATABASE_NAME = "charts.sqlite3"
LOCAL_CHART_SCHEMA_VERSION = 7  # THOG PREMAT snapshots are keyed by optimiser update and microstep.
LOCAL_CHART_ACTIVE_STATES = frozenset(("preparing", "recording", "monitoring", "running"))
LOCAL_CHART_TERMINAL_STATES = frozenset(("finished", "stopped"))


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_chart_destination(value: Any, *, label: str) -> str:
    destination = str(value).strip().lower()
    if destination not in CHART_DESTINATIONS:
        allowed = ", ".join(CHART_DESTINATIONS)
        raise ValueError(f"{label} must be one of {allowed}; got {value!r}")
    return destination


def local_chart_root() -> Path:
    configured = os.environ.get("THOG2_INSTRUMENTATION_LOCAL_ROOT", "logs").strip()
    if not configured:
        raise ValueError("THOG2_INSTRUMENTATION_LOCAL_ROOT must not be empty")
    return Path(configured)


def _safe_path_component(value: Any, *, label: str) -> str:
    normalized = Path(str(value)).name.strip()
    if normalized in {"", ".", ".."}:
        raise ValueError(f"invalid local chart {label}: {value!r}")
    return normalized


def local_chart_database_path(
    run_name: str,
    *,
    run_id: Optional[str] = None,
    root: Optional[Path] = None,
) -> Path:
    normalized_name = _safe_path_component(run_name, label="run name")
    resolved_root = local_chart_root() if root is None else Path(root)
    if run_id is not None:
        normalized_id = _safe_path_component(run_id, label="run ID")
        return resolved_root / normalized_name / normalized_id / LOCAL_CHART_DATABASE_NAME
    return resolved_root / normalized_name / LOCAL_CHART_DATABASE_NAME


def _encode_payload(value: Mapping[str, Any]) -> bytes:
    raw = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return zlib.compress(raw, level=6)


def _decode_payload(value: bytes) -> Dict[str, Any]:
    decoded = json.loads(zlib.decompress(value).decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("local chart payload must decode to an object")
    return decoded


def _decode_heatmap_rows(rows: Iterable[Any]) -> Tuple[Dict[str, Any], ...]:
    decoded_payloads = []
    maximum_layers = 1
    for row in rows:
        payload = _decode_payload(row["payload"])
        candidates = tuple(int(value) for value in payload["candidate_layers"])
        deltas = tuple(float(value) for value in payload["delta_losses"])
        observed_layers = (
            int(row["active_layers"]),
            int(row["selected_layers"]),
            *candidates,
        )
        if any(layer < 1 for layer in observed_layers):
            raise ValueError("local heatmap layer indices must be positive")
        maximum_layers = max(maximum_layers, *observed_layers)
        decoded_payloads.append((row, payload, candidates, deltas))

    decoded = []
    for row, payload, candidates, deltas in decoded_payloads:
        values = [math.nan] * maximum_layers
        for candidate, delta in zip(candidates, deltas, strict=True):
            values[candidate - 1] = delta
        current_loss = payload.get("current_loss")
        decoded.append(
            {
                "probe_id": str(row["probe_id"]),
                "optimizer_update": int(row["optimizer_update"]),
                "active_layers": int(row["active_layers"]),
                "selected_layers": int(row["selected_layers"]),
                "brake_active": bool(payload.get("brake_active", False)),
                "decision_committed": bool(
                    payload.get(
                        "decision_committed",
                        int(row["selected_layers"]) != int(row["active_layers"]),
                    )
                ),
                "chaos_bump": payload.get("chaos_bump"),
                "current_loss": (
                    None if current_loss is None else float(current_loss)
                ),
                "values": values,
            }
        )
    return tuple(decoded)


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return str(value)


def _premat_snapshot_complete(snapshot: Mapping[str, Any]) -> bool:
    if snapshot.get("pass_complete") is True:
        return True
    events = snapshot.get("events")
    return bool(
        isinstance(events, list)
        and events
        and isinstance(events[-1], Mapping)
        and events[-1].get("event") == "pass_end"
    )


def _store_premat_snapshot_if_mutable(
    connection: sqlite3.Connection,
    optimizer_update: int,
    payload: Mapping[str, Any],
) -> bool:
    """Freeze each completed (optimizer update, microstep) independently."""
    connection.execute("BEGIN IMMEDIATE")
    # vvv THOG migrate old single-update keys atomically under the writer lock
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(premat_snapshots)")}
    if "micro_step" not in columns:
        connection.execute("ALTER TABLE premat_snapshots RENAME TO premat_snapshots_legacy")
        connection.execute("CREATE TABLE premat_snapshots (optimizer_update INTEGER NOT NULL, micro_step INTEGER NOT NULL, payload BLOB NOT NULL, PRIMARY KEY (optimizer_update, micro_step))")
        connection.execute("INSERT INTO premat_snapshots SELECT optimizer_update, 0, payload FROM premat_snapshots_legacy")
        connection.execute("DROP TABLE premat_snapshots_legacy")
    micro_step = int(payload.get("micro_step", 0))
    if micro_step < 0:
        raise ValueError("PREMAT micro_step must be non-negative")
    existing_row = connection.execute(
        "SELECT payload FROM premat_snapshots WHERE optimizer_update = ? AND micro_step = ?",
        (int(optimizer_update), micro_step),
    ).fetchone()
    # ^^^ THOG
    if existing_row is not None:
        existing = _decode_payload(existing_row["payload"])
        if _premat_snapshot_complete(existing):
            return False
    connection.execute(
        "INSERT OR REPLACE INTO premat_snapshots(optimizer_update, micro_step, payload) VALUES (?, ?, ?)",
        (int(optimizer_update), micro_step, _encode_payload(payload)),
    )
    return True


# vvv THOG runtime resource metadata accepts only finite nonnegative scalar values
def _safe_runtime_metric(value: Any) -> Optional[float]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0:
        return None
    return numeric
# ^^^ THOG


def _configured_target_update(config: Mapping[str, Any]) -> Optional[int]:
    candidates = (
        config.get("max_iters"),
        config.get("max_updates"),
        config.get("lifecycle", {}).get("target_updates")
        if isinstance(config.get("lifecycle"), Mapping)
        else None,
    )
    for value in candidates:
        try:
            target = int(value)
        except (TypeError, ValueError):
            continue
        if target >= 0:
            return target
    return None


def _open_database(path: Path, *, readonly: bool) -> sqlite3.Connection:
    if readonly:
        connection = sqlite3.connect(
            f"file:{path.resolve()}?mode=ro",
            timeout=30.0,
            uri=True,
        )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=30.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.row_factory = sqlite3.Row
    return connection


class LocalChartStore:
    def __init__(
        self,
        path: Path,
        *,
        run_name: str,
        run_id: Optional[str] = None,
        wandb_run_id: Optional[str] = None,
        wandb_url: Optional[str] = None,
        config: Mapping[str, Any],
    ) -> None:
        self.path = Path(path)
        self.connection = _open_database(self.path, readonly=False)
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS heatmap_records (
                optimizer_update INTEGER PRIMARY KEY,
                probe_id TEXT NOT NULL,
                active_layers INTEGER NOT NULL,
                selected_layers INTEGER NOT NULL,
                payload BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS depth_weight_snapshots (
                optimizer_update INTEGER PRIMARY KEY,
                payload BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS premat_snapshots (
                optimizer_update INTEGER NOT NULL,
                micro_step INTEGER NOT NULL DEFAULT 0,
                payload BLOB NOT NULL,
                PRIMARY KEY (optimizer_update, micro_step)
            );
            CREATE TABLE IF NOT EXISTS processing_throughput (
                optimizer_update INTEGER PRIMARY KEY,
                tokens_per_second REAL NOT NULL,
                wall_time REAL,
                process_time_seconds REAL
            );
            CREATE TABLE IF NOT EXISTS training_losses (
                optimizer_update INTEGER PRIMARY KEY,
                loss REAL NOT NULL,
                wall_time REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS training_losses_loss_idx ON training_losses(loss);
            """
        )
        # vvv THOG Processing throughput time coordinates v1
        throughput_columns = {
            str(row["name"])
            for row in self.connection.execute("PRAGMA table_info(processing_throughput)").fetchall()
        }
        if "wall_time" not in throughput_columns:
            self.connection.execute("ALTER TABLE processing_throughput ADD COLUMN wall_time REAL")
        if "process_time_seconds" not in throughput_columns:
            self.connection.execute(
                "ALTER TABLE processing_throughput ADD COLUMN process_time_seconds REAL"
            )
        self._processing_started_monotonic = time.monotonic()
        # ^^^ THOG
        now = _utc_timestamp()
        metadata = {
            "schema_version": str(LOCAL_CHART_SCHEMA_VERSION),
            "run_name": str(run_name),
            "artifact_name": str(run_name),
            "local_run_id": str(run_id or run_name),
            "wandb_run_id": str(wandb_run_id or ""),
            "wandb_url": str(wandb_url or ""),
            "run_state": "preparing",
            "current_update": "0",
            "heartbeat_at": now,
            "data_updated_at": now,
            "updated_at": now,
            "config_json": json.dumps(
                _json_compatible(config),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        }
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            tuple(metadata.items()),
        )
        self.connection.execute(
            "INSERT OR IGNORE INTO metadata(key, value) VALUES (?, ?)",
            ("created_at", _utc_timestamp()),
        )
        self.connection.commit()
        self._last_heartbeat_monotonic = 0.0
        self._latest_observed_update = 0
        self._last_heartbeat_state = "preparing"
        self._target_update = _configured_target_update(config)
        self._has_heatmap_records = bool(
            self.connection.execute("SELECT EXISTS(SELECT 1 FROM heatmap_records)").fetchone()[0]
        )
        self._has_depth_records = bool(
            self.connection.execute("SELECT EXISTS(SELECT 1 FROM depth_weight_snapshots)").fetchone()[0]
        )
        self._has_premat_records = bool(
            self.connection.execute("SELECT EXISTS(SELECT 1 FROM premat_snapshots)").fetchone()[0]
        )
        # vvv THOG Processing throughput is ordinary retained chart evidence, not a new measurement path
        self._has_processing_throughput_records = bool(
            self.connection.execute("SELECT EXISTS(SELECT 1 FROM processing_throughput)").fetchone()[0]
        )
        self._has_recorded_data = (
            self._has_heatmap_records
            or self._has_depth_records
            or self._has_premat_records
            or self._has_processing_throughput_records
        )
        # ^^^ THOG

    def _touch(self) -> None:
        now = _utc_timestamp()
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (
                ("run_state", "recording"),
                ("heartbeat_at", now),  # THOG loss/throughput recording proves activity without optional capture hooks
                ("data_updated_at", now),
                ("updated_at", now),
            ),
        )
        self._last_heartbeat_state = "recording"
        self._has_recorded_data = True

    def configure_weight_capture(
        self,
        *,
        start_step: Optional[int],
        end_step: Optional[int],
        cadence: int,
        history_length: int,
    ) -> None:
        values = {
            "weight_capture_expected": "true",
            "weight_capture_start_step": "" if start_step is None else str(int(start_step)),
            "weight_capture_end_step": "" if end_step is None else str(int(end_step)),
            "weight_capture_cadence": str(int(cadence)),
            "weight_capture_history_length": str(int(history_length)),
        }
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            tuple(values.items()),
        )
        self.connection.commit()

    def heartbeat(
        self,
        optimizer_update: int,
        *,
        run_state: str,
        force: bool = False,
    ) -> None:
        state = str(run_state)
        if state not in LOCAL_CHART_ACTIVE_STATES:
            raise ValueError(f"invalid active local chart state: {state!r}")
        update = max(0, int(optimizer_update))
        self._latest_observed_update = max(self._latest_observed_update, update)
        monotonic_now = time.monotonic()
        phase_changed = state != self._last_heartbeat_state
        if (
            not force
            and not phase_changed
            and monotonic_now - self._last_heartbeat_monotonic < 1.0
        ):
            return
        now = _utc_timestamp()
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (
                ("run_state", state),
                ("current_update", str(update)),
                ("heartbeat_at", now),
            ),
        )
        self.connection.commit()
        self._last_heartbeat_monotonic = monotonic_now
        self._last_heartbeat_state = state

    # vvv THOG persist process-owned CUDA allocation peaks for the Runs table without rescanning every W&B file
    def update_runtime_metrics(
        self,
        metrics: Mapping[str, Any],
        *,
        gpu_index: Optional[int] = None,
    ) -> None:
        allocated = _safe_runtime_metric(metrics.get("gpu/memory_allocated_gb"))
        reserved = _safe_runtime_metric(metrics.get("gpu/memory_reserved_gb"))
        sampled_peak = _safe_runtime_metric(metrics.get("gpu/max_memory_allocated_gb"))
        existing = self.metadata_value("gpu_peak_memory_allocated_gb")
        candidates = tuple(
            value for value in (allocated, sampled_peak, existing) if value is not None
        )
        values = []
        device_peak = _safe_runtime_metric(metrics.get("gpu/peak_device_used_gib"))
        if device_peak is not None:
            device_peak = max(device_peak, self.metadata_value("gpu_peak_device_used_gib") or 0)
            values.append(("gpu_peak_device_used_gib", f"{device_peak:.12g}"))
        if allocated is not None:
            values.append(("gpu_memory_allocated_gb", f"{allocated:.12g}"))
        if reserved is not None:
            values.append(("gpu_memory_reserved_gb", f"{reserved:.12g}"))
        if candidates:
            values.append(("gpu_peak_memory_allocated_gb", f"{max(candidates):.12g}"))
        if gpu_index is not None:
            values.append(("gpu_index", str(int(gpu_index))))
        if not values:
            return
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            values,
        )
        self.connection.commit()

    def metadata_value(self, key: str) -> Optional[float]:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key = ?",
            (str(key),),
        ).fetchone()
        if row is None:
            return None
        return _safe_runtime_metric(row["value"])
    # ^^^ THOG

    def append_heatmap_records(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        maximum_step: Optional[int] = None,
    ) -> int:
        rows = []
        for record in records:
            optimizer_update = int(record["optimizer_update"])
            if maximum_step is not None and optimizer_update > int(maximum_step):
                continue
            point_by_candidate: Dict[int, float] = {}
            for side in ("shrink", "growth"):
                for _distance, delta, candidate, _offset in record.get(side, ()):
                    point_by_candidate[int(candidate)] = float(delta)
            payload = {
                "candidate_layers": sorted(point_by_candidate),
                "delta_losses": [
                    point_by_candidate[candidate]
                    for candidate in sorted(point_by_candidate)
                ],
                "current_loss": (
                    float(record["current_loss"])
                    if record.get("current_loss") is not None
                    and math.isfinite(float(record["current_loss"]))
                    else None
                ),
                "brake_active": bool(record.get("brake_active", False)),
                "decision_committed": bool(record.get("decision_committed", False)),
                "chaos_bump": record.get("chaos_bump"),
            }
            rows.append(
                (
                    optimizer_update,
                    str(record["probe_id"]),
                    int(record["active_layers"]),
                    int(record.get("selected_layers", record["active_layers"])),
                    _encode_payload(payload),
                )
            )
        if not rows:
            return 0
        self._latest_observed_update = max(
            self._latest_observed_update,
            *(row[0] for row in rows),
        )
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO heatmap_records(
                optimizer_update,
                probe_id,
                active_layers,
                selected_layers,
                payload
            ) VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._touch()
        self._has_heatmap_records = True
        self.connection.commit()
        return len(rows)

    # vvv THOG width observations share the existing bounded per-run chart database
    def append_width_snapshot(self, snapshot: Mapping[str, Any], *, history_length: int) -> None:
        if history_length < 1:
            raise ValueError("width history_length must be positive")
        self.connection.execute("CREATE TABLE IF NOT EXISTS width_snapshots (optimizer_update INTEGER PRIMARY KEY, payload BLOB NOT NULL)")
        self.connection.execute("INSERT OR REPLACE INTO width_snapshots VALUES (?, ?)",
                                (int(snapshot["optimizer_update"]), _encode_payload(_json_compatible(snapshot))))
        self.connection.execute("DELETE FROM width_snapshots WHERE optimizer_update NOT IN (SELECT optimizer_update FROM width_snapshots ORDER BY optimizer_update DESC LIMIT ?)", (int(history_length),))
        self._touch()
        self.connection.commit()
    # ^^^ THOG

    def append_depth_weight_snapshot(
        self,
        snapshot: Mapping[str, Any],
        *,
        history_length: int,
    ) -> None:
        optimizer_update = int(snapshot["optimizer_update"])
        self._latest_observed_update = max(
            self._latest_observed_update,
            optimizer_update,
        )
        self.connection.execute(
            """
            INSERT OR REPLACE INTO depth_weight_snapshots(optimizer_update, payload)
            VALUES (?, ?)
            """,
            (optimizer_update, _encode_payload(_json_compatible(snapshot))),
        )
        self.connection.execute(
            """
            DELETE FROM depth_weight_snapshots
            WHERE optimizer_update NOT IN (
                SELECT optimizer_update
                FROM depth_weight_snapshots
                ORDER BY optimizer_update DESC
                LIMIT ?
            )
            """,
            (max(1, int(history_length)),),
        )
        self._touch()
        self._has_depth_records = True
        self.connection.commit()

    # vvv THOG retain light versioned premat history; graphical state is latest-only in Instra v1
    def append_premat_snapshot(
        self,
        optimizer_update: int,
        snapshot: Mapping[str, Any],
        *,
        history_length: int = 128,
    ) -> None:
        update = int(optimizer_update)
        payload = dict(_json_compatible(snapshot))
        payload["optimizer_update"] = update
        stored = _store_premat_snapshot_if_mutable(
            self.connection, update, payload
        )
        if not stored:
            self.connection.commit()
            return
        self.connection.execute(
            """
            DELETE FROM premat_snapshots
            WHERE (optimizer_update, micro_step) NOT IN (
                SELECT optimizer_update, micro_step FROM premat_snapshots
                ORDER BY optimizer_update DESC, micro_step DESC LIMIT ?
            )
            """,
            (max(1, int(history_length)),),
        )
        self._latest_observed_update = max(self._latest_observed_update, update)
        self._touch()
        self._has_premat_records = True
        self.connection.commit()

    # vvv THOG retain the console-equivalent net-throughput scoreboard for Processing runs
    def append_processing_throughput(
        self,
        optimizer_update: int,
        tokens_per_second: float,
    ) -> None:
        value = _safe_runtime_metric(tokens_per_second)
        if value is None:
            return
        update = int(optimizer_update)
        wall_time = time.time()
        process_time_seconds = max(0.0, time.monotonic() - self._processing_started_monotonic)
        self.connection.execute(
            """
            INSERT OR REPLACE INTO processing_throughput(
                optimizer_update, tokens_per_second, wall_time, process_time_seconds
            ) VALUES (?, ?, ?, ?)
            """,
            (update, value, wall_time, process_time_seconds),
        )
        self._latest_observed_update = max(self._latest_observed_update, update)
        self._touch()
        self._has_processing_throughput_records = True
        self.connection.commit()

    def append_training_loss(self, optimizer_update: int, loss: float, *, commit: bool = True) -> None:
        value = _safe_runtime_metric(loss)
        if value is None:
            return
        update = int(optimizer_update)
        self.connection.execute(
            "INSERT OR REPLACE INTO training_losses(optimizer_update, loss, wall_time) VALUES (?, ?, ?)",
            (update, value, time.time()),
        )
        self._latest_observed_update = max(self._latest_observed_update, update)
        self._touch()
        if commit:
            self.connection.commit()
    # ^^^ THOG

    def update_premat_aggregate(
        self,
        optimizer_update: int,
        snapshot: Mapping[str, Any],
    ) -> None:
        aggregate = snapshot.get("aggregate")
        memory = snapshot.get("memory")
        if not isinstance(aggregate, Mapping):
            return
        update = int(optimizer_update)
        self._latest_observed_update = max(self._latest_observed_update, update)
        values = (
            ("premat_schema_version", str(snapshot.get("schema_version", snapshot.get("version", "")))),
            ("premat_last_update", str(update)),
            ("premat_attention_mode", str(snapshot.get("attention_mode", ""))),
            ("premat_target_layer", str(snapshot.get("target_offset", 1))),
            ("premat_weight_matrix_target_order", str(snapshot.get("matrix_order", "r_to_l"))),
            ("premat_headroom_mode", str(snapshot.get("headroom_mode", ""))),
            ("premat_cuda_stream_priority", str(snapshot.get("cuda_stream_priority", "normal"))),
            ("premat_diagnostic_layer_delay_ms", str(snapshot.get("diagnostic_layer_delay_ms", 0.0))),
            (
                "premat_aggregate_json",
                json.dumps(_json_compatible(aggregate), ensure_ascii=False, separators=(",", ":"), sort_keys=True),
            ),
            (
                "premat_memory_json",
                json.dumps(_json_compatible(memory), ensure_ascii=False, separators=(",", ":"), sort_keys=True),
            ),
        )
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            values,
        )
        self._touch()
        self.connection.commit()
    # ^^^ THOG

    def close(self, *, final_state: str = "finished") -> None:
        if self.connection is None:
            return
        state = str(final_state)
        if state not in LOCAL_CHART_TERMINAL_STATES:
            raise ValueError(f"invalid terminal local chart state: {state!r}")
        if self._target_update is not None:
            state = (
                "finished"
                if self._latest_observed_update >= self._target_update
                else "stopped"
            )
        now = _utc_timestamp()
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (
                ("run_state", state),
                ("current_update", str(self._latest_observed_update)),
                ("heartbeat_at", now),
                ("updated_at", now),
            ),
        )
        self.connection.commit()
        self.connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
        self.connection.close()
        self.connection = None


# vvv THOG a dedicated telemetry thread uses its own SQLite connection so live
# Premat publication cannot stall the CUDA scheduling thread.
class LocalPrematLiveWriter:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.connection: Optional[sqlite3.Connection] = None

    def append(
        self,
        optimizer_update: int,
        snapshot: Mapping[str, Any],
        *,
        history_length: int = 128,
    ) -> None:
        if self.connection is None:
            self.connection = _open_database(self.path, readonly=False)
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS premat_snapshots (
                    optimizer_update INTEGER NOT NULL,
                    micro_step INTEGER NOT NULL DEFAULT 0,
                    payload BLOB NOT NULL,
                    PRIMARY KEY (optimizer_update, micro_step)
                )
                """
            )
            self.connection.commit()
        update = int(optimizer_update)
        payload = dict(_json_compatible(snapshot))
        payload["optimizer_update"] = update
        now = _utc_timestamp()
        stored = _store_premat_snapshot_if_mutable(
            self.connection, update, payload
        )
        if not stored:
            self.connection.commit()
            return
        self.connection.execute(
            """
            DELETE FROM premat_snapshots
            WHERE (optimizer_update, micro_step) NOT IN (
                SELECT optimizer_update, micro_step FROM premat_snapshots
                ORDER BY optimizer_update DESC, micro_step DESC LIMIT ?
            )
            """,
            (max(1, int(history_length)),),
        )
        self.connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (
                ("run_state", "recording"),
                ("data_updated_at", now),
                ("updated_at", now),
            ),
        )
        self.connection.commit()

    def close(self) -> None:
        if self.connection is None:
            return
        self.connection.close()
        self.connection = None
# ^^^ THOG


class LocalChartReader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _connection(self) -> sqlite3.Connection:
        # vvv THOG a busy acquired copy must not occupy chart HTTP workers for the writer's 30-second deadline
        # return _open_database(self.path, readonly=True)
        connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=500")
        return connection
        # ^^^ THOG

    def metadata(self) -> Dict[str, str]:
        connection = self._connection()
        try:
            rows = connection.execute(
                "SELECT key, value FROM metadata ORDER BY key"
            ).fetchall()
        finally:
            connection.close()
        return {str(row["key"]): str(row["value"]) for row in rows}

    # vvv THOG absent width tables are valid legacy run data
    def width_snapshots(self) -> Tuple[Dict[str, Any], ...]:
        connection = self._connection()
        try:
            present = connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='width_snapshots'").fetchone()
            rows = connection.execute("SELECT payload FROM width_snapshots ORDER BY optimizer_update").fetchall() if present else ()
        finally:
            connection.close()
        return tuple(_decode_payload(row["payload"]) for row in rows)
    # ^^^ THOG

    def latest_recorded_loss(self) -> Optional[float]:
        """Read the latest training loss, including runs without layer probes."""
        connection = self._connection()
        try:
            row = connection.execute(
                "SELECT loss FROM training_losses ORDER BY optimizer_update DESC LIMIT 1"
            ).fetchone() if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_losses'"
            ).fetchone() else None
            if row is not None:
                return float(row["loss"])
            row = connection.execute(
                "SELECT payload FROM heatmap_records ORDER BY optimizer_update DESC LIMIT 1"
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        value = _decode_payload(row["payload"]).get("current_loss")
        if value is None:
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    def best_recorded_loss(self) -> Optional[float]:
        """Lowest finite optimizer loss recorded for this run."""
        connection = self._connection()
        try:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_losses'"
            ).fetchone():
                return None
            row = connection.execute("SELECT MIN(loss) AS best_loss FROM training_losses").fetchone()
            return float(row["best_loss"]) if row and row["best_loss"] is not None else None
        finally:
            connection.close()

    def training_losses(self, limit: int = 3200, *, after: int = -1) -> list[tuple[int, float, float]]:
        connection = self._connection()
        try:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_losses'"
            ).fetchone():
                return []
            rows = connection.execute(
                "SELECT optimizer_update, loss, wall_time FROM training_losses "
                "WHERE optimizer_update > ? ORDER BY optimizer_update DESC LIMIT ?", (after, limit),
            ).fetchall()
            return [(int(row["optimizer_update"]), float(row["loss"]), float(row["wall_time"]))
                    for row in reversed(rows)]
        finally:
            connection.close()

    @staticmethod
    def _record_summary(connection, table):
        # Separate aggregates let SQLite use endpoint index lookups and its fast
        # count operation instead of scanning every record alongside its payload.
        if table not in {"heatmap_records", "depth_weight_snapshots", "premat_snapshots", "width_snapshots"}:
            raise ValueError("unsupported chart record table")
        return connection.execute(f"SELECT (SELECT COUNT(*) FROM {table}) AS count, "
                                  f"(SELECT MIN(optimizer_update) FROM {table}) AS minimum_update, "
                                  f"(SELECT MAX(optimizer_update) FROM {table}) AS maximum_update").fetchone()

    def status(self) -> Dict[str, Any]:
        connection = self._connection()
        try:
            heatmap = self._record_summary(connection, "heatmap_records")
            depth = self._record_summary(connection, "depth_weight_snapshots")
            try:
                premat = self._record_summary(connection, "premat_snapshots")
            except sqlite3.OperationalError:
                premat = {"count": 0, "minimum_update": None, "maximum_update": None}
            # vvv THOG loss-only WIDTH runs still report their completed optimizer updates
            try:
                loss_step = connection.execute("SELECT MAX(optimizer_update) AS maximum_update FROM training_losses").fetchone()
                loss_maximum_update = loss_step["maximum_update"]
            except sqlite3.OperationalError:
                loss_maximum_update = None
            # ^^^ THOG
            # vvv THOG expose the already-recorded full run configuration to local dashboard consumers without duplicating storage
            config_row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'config_json'"
            ).fetchone()
            configuration = (
                json.loads(str(config_row["value"]))
                if config_row is not None
                else {}
            )
            # ^^^ THOG
            # vvv THOG surface cheap process-specific GPU resource summaries directly in the Runs catalogue
            resource_rows = connection.execute(
                "SELECT key, value FROM metadata WHERE key IN (?, ?, ?)",
                ("gpu_index", "gpu_peak_memory_allocated_gb", "gpu_peak_device_used_gib"),
            ).fetchall()
            resource_metadata = {
                str(row["key"]): str(row["value"])
                for row in resource_rows
            }
            # ^^^ THOG
        finally:
            connection.close()
        return {
            # vvv THOG normal loss recording supplies progress independently of optional geometry captures
            "training_loss_maximum_update": None if loss_maximum_update is None else int(loss_maximum_update),
            # ^^^ THOG
            "heatmap_count": int(heatmap["count"]),
            "heatmap_minimum_update": (
                None if heatmap["minimum_update"] is None else int(heatmap["minimum_update"])
            ),
            "heatmap_maximum_update": (
                None if heatmap["maximum_update"] is None else int(heatmap["maximum_update"])
            ),
            "depth_snapshot_count": int(depth["count"]),
            "depth_minimum_update": (
                None if depth["minimum_update"] is None else int(depth["minimum_update"])
            ),
            "depth_maximum_update": (
                None if depth["maximum_update"] is None else int(depth["maximum_update"])
            ),
            "premat_snapshot_count": int(premat["count"]),
            "premat_minimum_update": (
                None if premat["minimum_update"] is None else int(premat["minimum_update"])
            ),
            "premat_maximum_update": (
                None if premat["maximum_update"] is None else int(premat["maximum_update"])
            ),
            # vvv THOG consumed by the W&B-like local artifact Overview tab
            "configuration": configuration,
            # ^^^ THOG
            # vvv THOG top-level fields avoid per-row W&B scans for GPU and peak-memory columns
            "gpu_index": (
                int(float(resource_metadata["gpu_index"]))
                if _safe_runtime_metric(resource_metadata.get("gpu_index")) is not None
                else configuration.get("gpu_index")
            ),
            "gpu_peak_device_used_gib": _safe_runtime_metric(resource_metadata.get("gpu_peak_device_used_gib")),
            "gpu_peak_memory_allocated_gb": _safe_runtime_metric(
                resource_metadata.get("gpu_peak_memory_allocated_gb")
            ),
            # ^^^ THOG
        }

    def heatmap_history(self) -> Tuple[Dict[str, Any], ...]:
        connection = self._connection()
        try:
            rows = connection.execute(
                """
                SELECT optimizer_update, probe_id, active_layers, selected_layers, payload
                FROM heatmap_records
                ORDER BY optimizer_update
                """
            ).fetchall()
        finally:
            connection.close()
        return _decode_heatmap_rows(rows)

    def maximum_heatmap_layer(self) -> int:
        history = self.heatmap_history()
        return max((len(record["values"]) for record in history), default=1)

    def heatmap_history_window(
        self,
        *,
        probe_count: int,
        window_mode: str,
    ) -> Tuple[Dict[str, Any], ...]:
        count = max(1, min(512, int(probe_count)))
        mode = str(window_mode).strip().lower()
        if mode not in {"from_zero", "rolling"}:
            raise ValueError("heatmap window_mode must be from_zero or rolling")
        order = "ASC" if mode == "from_zero" else "DESC"
        connection = self._connection()
        try:
            rows = connection.execute(
                f"""
                SELECT optimizer_update, probe_id, active_layers, selected_layers, payload
                FROM heatmap_records
                ORDER BY optimizer_update {order}
                LIMIT ?
                """,
                (count,),
            ).fetchall()
        finally:
            connection.close()
        if mode == "rolling":
            rows = tuple(reversed(rows))
        return _decode_heatmap_rows(rows)

    def depth_weight_snapshots(self) -> Tuple[Dict[str, Any], ...]:
        connection = self._connection()
        try:
            rows = connection.execute(
                """
                SELECT payload
                FROM depth_weight_snapshots
                ORDER BY optimizer_update
                """
            ).fetchall()
        finally:
            connection.close()
        return tuple(_decode_payload(row["payload"]) for row in rows)

    def premat_snapshots(self, *, after_update: Optional[int] = None, after_micro_step: int = -1) -> Tuple[Dict[str, Any], ...]:
        connection = self._connection()
        try:
            try:
                # vvv THOG incremental polling reads only new microsteps; legacy histories imply microstep zero
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(premat_snapshots)")}
                micro_column = "micro_step" if "micro_step" in columns else "0"
                where = "" if after_update is None else f" WHERE (optimizer_update, {micro_column}) > (?, ?)"
                arguments = () if after_update is None else (int(after_update), int(after_micro_step))
                rows = connection.execute(
                    f"SELECT payload FROM premat_snapshots{where} ORDER BY optimizer_update, {micro_column if micro_column != '0' else 'optimizer_update'}",
                    arguments,
                ).fetchall()
                # ^^^ THOG
            except sqlite3.OperationalError:
                rows = ()
        finally:
            connection.close()
        return tuple({"micro_step": 0, **_decode_payload(row["payload"])} for row in rows)  # THOG legacy captures represent the first microstep

    # vvv THOG old databases remain readable; time axes appear only where genuine timing was retained
    def processing_throughput(self) -> Tuple[Dict[str, Any], ...]:
        connection = self._connection()
        created_epoch = None
        try:
            try:
                columns = {
                    str(row["name"])
                    for row in connection.execute("PRAGMA table_info(processing_throughput)").fetchall()
                }
                selected = ["optimizer_update", "tokens_per_second"]
                if "wall_time" in columns:
                    selected.append("wall_time")
                if "process_time_seconds" in columns:
                    selected.append("process_time_seconds")
                rows = connection.execute(
                    "SELECT " + ", ".join(selected)
                    + " FROM processing_throughput ORDER BY optimizer_update"
                ).fetchall()
                created_row = connection.execute(
                    "SELECT value FROM metadata WHERE key = 'created_at'"
                ).fetchone()
                if created_row is not None:
                    try:
                        created_epoch = datetime.fromisoformat(
                            str(created_row["value"]).replace("Z", "+00:00")
                        ).timestamp()
                    except (TypeError, ValueError):
                        created_epoch = None
            except sqlite3.OperationalError:
                rows = ()
                columns = set()
        finally:
            connection.close()

        result = []
        for row in rows:
            wall_time = (
                None
                if "wall_time" not in columns or row["wall_time"] is None
                else float(row["wall_time"])
            )
            process_time_seconds = (
                None
                if "process_time_seconds" not in columns or row["process_time_seconds"] is None
                else float(row["process_time_seconds"])
            )
            relative_wall_seconds = (
                None
                if wall_time is None or created_epoch is None
                else max(0.0, wall_time - created_epoch)
            )
            result.append({
                "optimizer_update": int(row["optimizer_update"]),
                "tokens_per_second": float(row["tokens_per_second"]),
                "wall_time": wall_time,
                "relative_wall_seconds": relative_wall_seconds,
                "process_time_seconds": process_time_seconds,
            })
        return tuple(result)
    # ^^^ THOG

    def latest_premat_snapshot(self) -> Optional[Dict[str, Any]]:
        connection = self._connection()
        try:
            try:
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(premat_snapshots)")}
                order = "optimizer_update DESC, micro_step DESC" if "micro_step" in columns else "optimizer_update DESC"
                row = connection.execute(f"SELECT payload FROM premat_snapshots ORDER BY {order} LIMIT 1").fetchone()
            except sqlite3.OperationalError:
                row = None
        finally:
            connection.close()
        return None if row is None else {"micro_step": 0, **_decode_payload(row["payload"])}


def ensure_local_chart_store(telemetry: Any) -> LocalChartStore:
    existing = getattr(telemetry, "_thog_local_chart_store", None)
    if existing is not None:
        return existing
    from . import instra_integration
    if instra_integration.enabled():
        return instra_integration.chart_store_for(telemetry, LocalChartStore)
    run = getattr(telemetry, "run", None)
    wandb_run_id = str(getattr(run, "id", "") or "").strip()
    local_run_id = wandb_run_id or str(
        getattr(telemetry, "_thog_local_chart_run_id", "") or ""
    ).strip()
    if not local_run_id:
        local_run_id = f"local-{uuid.uuid4().hex[:8]}"
        setattr(telemetry, "_thog_local_chart_run_id", local_run_id)
    path = local_chart_database_path(
        str(telemetry.name),
        run_id=local_run_id,
    )
    store = LocalChartStore(
        path,
        run_name=str(telemetry.name),
        run_id=local_run_id,
        wandb_run_id=wandb_run_id or None,
        wandb_url=str(getattr(run, "url", "") or "") or None,
        config=getattr(telemetry, "config", {}),
    )
    # Record the SDK's actual directory: custom roots and a dashboard launched
    # elsewhere must not make existing system metrics undiscoverable.
    run_directory = str(getattr(run, "dir", "") or "").strip()
    if run_directory:
        store.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            ("wandb_run_directory", str(Path(run_directory).resolve())),
        )
        store.connection.commit()
    setattr(telemetry, "_thog_local_chart_store", store)
    if not bool(getattr(telemetry, "_thog_local_chart_store_announced", False)):
        print(
            f"THOG2 local chart data: {path.resolve()}",
            flush=True,
        )
        print(
            "THOG2 local chart viewer: "
            f"python -m run_thog2_dashboard --run {local_run_id}",
            flush=True,
        )
        setattr(telemetry, "_thog_local_chart_store_announced", True)
    return store


def close_local_chart_store(
    telemetry: Any,
    *,
    final_state: str = "finished",
) -> None:
    store = getattr(telemetry, "_thog_local_chart_store", None)
    if store is None:
        from . import instra_integration
        if instra_integration.enabled():
            instra_integration.finish(telemetry, final_state)
        return
    try:
        store.close(final_state=final_state)
    finally:
        setattr(telemetry, "_thog_local_chart_store", None)
        from . import instra_integration
        if instra_integration.enabled():
            instra_integration.finish(telemetry, final_state)


__all__ = [
    "CHART_DESTINATIONS",
    "LOCAL_CHART_ACTIVE_STATES",
    "LOCAL_CHART_DATABASE_NAME",
    "LOCAL_CHART_TERMINAL_STATES",
    "LocalChartReader",
    "LocalPrematLiveWriter",
    "LocalChartStore",
    "close_local_chart_store",
    "ensure_local_chart_store",
    "local_chart_database_path",
    "normalize_chart_destination",
]
# ^^^ THOG
