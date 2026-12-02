# vvv THOG
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import queue
import threading
from typing import Any, Dict, Mapping, Optional

import torch
import constants as _constants
from .instra_integration import recording_guard

from .depth_curve_diagnostics import (
    DEFAULT_DEPTH_CURVE_SAMPLE_ELEMENTS,
    curve_depth_summaries,
    depth_curve_figure,
    normalize_depth_curve_plot_mode,
    normalize_depth_curve_renderer,
    write_depth_curve_local_viewer,
)
# vvv THOG local chart WAL state closes and checkpoints with the established telemetry lifecycle
from .local_chart_store import LocalPrematLiveWriter, close_local_chart_store, ensure_local_chart_store                                                   # <<< THOG premat Instra persists independently of scalar backend
# ^^^ THOG
from .premat_processing import register_processing_handoff                                             # <<< THOG parent nsys wrapper receives the concrete INSTRA run directory
from .stage6_source import (
    evaluation_metric_payload,
    init_resilient_telemetry,
    training_metric_payload,
    progress_tokens_per_second,
)


# vvv THOG simultaneous TensorBoard and W&B remains first-class while local reserves a chart-only sink independent of scalar telemetry
INSTRUMENTATION_BACKENDS = ("tensorboard", "wandb", "both", "local", "none")
# ^^^ THOG
_BYTES_PER_GIB = float(1024 ** 3)
# vvv THOG normal W&B retains loss plus process-owned CUDA allocator data; native device totals are not run memory
_NORMAL_WANDB_SCALARS = frozenset((
    "train/loss",
    "val/val_loss",
    "gpu/memory_allocated_gb",
    "gpu/memory_reserved_gb",
    "gpu/max_memory_allocated_gb",
    "gpu/peak_device_used_gib",
))
# ^^^ THOG



_PREMAT_RECAP_EVENT_NAMES = frozenset((
    "materialising",
    "available",
    "critical_path_wait",
    "materialising_on_critical_path",
    "available_on_critical_path",
    "consuming",
    "consumed",
    "pass_end_release",
    "pass_end",
))
_PREMAT_RECAP_EVENT_FIELDS = frozenset((
    "sequence",
    "event",
    "layer_index",
    "family",
    "current_layer_index",
    "owner",
    "decision",
    "outcome",
    "reason",
    "admission_reason",
    "new_state",
    "state",
    "critical_path_miss",
    "elapsed_ms",
    "materialisation_ms",
    "main_stream_materialisation_ms",
    "wait_ms",
    "wait_marker_elapsed_ms",
    "gpu_dependency_delta_ms",
    "premat_lead_ms_at_main_stream_dependency",
    "gpu_wait_required",
    "gpu_wait_classification_pending",
    "final_outcome",
    "predicted_retained_bytes",
    "target_offset",
    "target_order",
    "target_order_position",
))


def _premat_snapshot_for_storage(
    snapshot: Mapping[str, Any],
    *,
    retain_detailed_history: bool,
) -> Dict[str, Any]:
    payload = dict(snapshot)
    payload["detailed_history_retained"] = bool(retain_detailed_history)
    payload["history_detail_level"] = (
        "detailed" if retain_detailed_history else "recap_only"
    )
    if snapshot.get("materialisation_device") == "cpu_and_gpu":
        payload["events"] = [dict(event) for event in snapshot.get("events", ()) if isinstance(event, Mapping) and event.get("phase", "original_forward") == "original_forward"]
        # Tensor-free CPU precursor/copy/replay records remain independently inspectable.
        return payload
    if retain_detailed_history:
        return payload
    payload.pop("candidates", None)
    compact_events = []
    for event in snapshot.get("events", ()):
        if not isinstance(event, Mapping):
            continue
        event_name = str(event.get("event", ""))
        if event_name not in _PREMAT_RECAP_EVENT_NAMES:
            continue
        compact_events.append({
            key: event[key]
            for key in _PREMAT_RECAP_EVENT_FIELDS
            if key in event
        })
    payload["events"] = compact_events
    payload["event_count"] = len(compact_events)
    return payload

# vvv THOG latest-only asynchronous live feed: a bounded queue prevents Instra
# disk latency from changing scheduler timing or accumulating host memory.
class _PrematLiveSink:
    _STOP = object()

    def __init__(
        self,
        database_path: Path,
        *,
        retain_detailed_history: bool = False,
        recording_owner=None,
    ) -> None:
        self._recording_owner = recording_owner
        self._database_path = Path(database_path)
        self._retain_detailed_history = bool(retain_detailed_history)
        self._queue: queue.Queue[object] = queue.Queue(maxsize=128)  # <<< THOG retain a bounded microstep window rather than dropping siblings from one update
        self._closed = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._run,
            name="thog2-premat-instra",
            daemon=True,
        )
        self._thread.start()

    def publish(self, optimizer_update: int, snapshot: Mapping[str, Any]) -> None:
        if self._error is not None and self._recording_owner is not None:
            from . import instra_integration
            if instra_integration.failure_policy() == 'raise':
                raise RuntimeError('Premat live telemetry writer failed') from self._error
            producer = vars(self._recording_owner).get('_instra_producer')
            if producer is not None:
                producer.report_diagnostic_failure(self._error)
        if self._closed or self._error is not None:
            return
        stored_snapshot = _premat_snapshot_for_storage(
            snapshot,
            retain_detailed_history=self._retain_detailed_history,
        )
        item = (int(optimizer_update), stored_snapshot)
        try:
            self._queue.put_nowait(item)
            return
        except queue.Full:
            if self._recording_owner is not None:
                from . import instra_integration
                error = RuntimeError('Premat recording queue full; diagnostic snapshot dropped')
                producer = vars(self._recording_owner).get('_instra_producer')
                if producer is not None:
                    producer.report_diagnostic_failure(error)
                if instra_integration.failure_policy() == 'raise':
                    raise error
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._error is not None:
            self._thread.join(timeout=10.0)
            raise RuntimeError("Premat live telemetry writer failed") from self._error
        try:
            self._queue.put(self._STOP, timeout=10.0)
        except queue.Full as error:
            raise RuntimeError("Premat live telemetry writer did not drain") from error
        self._thread.join(timeout=10.0)
        if self._thread.is_alive():
            raise RuntimeError("Premat live telemetry writer did not stop")
        if self._error is not None:
            raise RuntimeError("Premat live telemetry writer failed") from self._error

    def _run(self) -> None:
        writer = None
        try:
            writer = LocalPrematLiveWriter(self._database_path)
            while True:
                item = self._queue.get()
                if item is self._STOP:
                    return
                optimizer_update, snapshot = item
                writer.append(optimizer_update, snapshot)
        except BaseException as error:  # pragma: no cover - filesystem failures are environment-specific
            self._error = error
        finally:
            if writer is not None:
                try:
                    writer.close()
                except BaseException as error:
                    if self._error is None:
                        self._error = error
            if self._error is not None and self._recording_owner is not None:
                import warnings
                warnings.warn('Instra PREMAT recording degraded: ' + str(self._error), RuntimeWarning)
                producer = vars(self._recording_owner).get('_instra_producer')
                if producer is not None:
                    producer.report_diagnostic_failure(self._error)
# ^^^ THOG


# vvv THOG normal W&B runs expose the useful loss and process-memory series; W&B still owns native system sampling
def _debug_wandb_enabled() -> bool:
    return int(getattr(_constants, "DEBUG", 0)) > 9


def verbose_wandb_console_enabled() -> bool:
    return int(getattr(_constants, "DEBUG", 0)) > 99


def _wandb_scalar_metrics(metrics: Mapping[str, Any]) -> Dict[str, float | int]:
    scalars = _scalar_metrics(metrics)
    if _debug_wandb_enabled():
        return scalars
    return {
        name: value
        for name, value in scalars.items()
        if name in _NORMAL_WANDB_SCALARS
    }
# ^^^ THOG


def _safe_exp(value: float) -> float:
    if value > 80.0:
        return math.inf
    return math.exp(value)


def _safe_scalar(value: Any) -> Optional[float | int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def _scalar_metrics(metrics: Mapping[str, Any]) -> Dict[str, float | int]:
    scalars: Dict[str, float | int] = {}
    for name, value in metrics.items():
        scalar = _safe_scalar(value)
        if scalar is not None:
            scalars[name] = scalar
    return scalars


def _selected_backend() -> str:
    selected = os.environ.get("THOG2_INSTRUMENTATION", "tensorboard").strip().lower()
    if selected in INSTRUMENTATION_BACKENDS:
        return selected
    raise ValueError(
        "THOG2_INSTRUMENTATION must be tensorboard, wandb, both, local, or none; "
        f"got {selected!r}"
    )


def _tensorboard_root(name: str) -> Path:
    root = Path(os.environ.get("THOG2_CURVE_ROOT", "curves"))
    return root / name


# vvv THOG expose the physical GPU selected by CUDA_VISIBLE_DEVICES while PyTorch continues to use its logical index
def selected_gpu_index() -> Optional[int]:
    visible = str(os.environ.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if visible:
        first = visible.split(",", 1)[0].strip()
        try:
            return int(first)
        except ValueError:
            pass
    configured = str(os.environ.get("THOG2_DREEDLE_GPU", "")).strip()
    if configured:
        try:
            return int(configured)
        except ValueError:
            pass
    if torch.cuda.is_available():
        try:
            return int(torch.cuda.current_device())
        except RuntimeError:
            return None
    return None
# ^^^ THOG


# vvv THOG record environment-backed instrumentation controls for fresh DENSE/THOG and lifecycle runs alike
def instrumentation_environment_configuration() -> Dict[str, str]:
    exact = {
        "THOG2_DEPTH_CURVE_PLOTS",
        "THOG2_DEPTH_CURVE_SAMPLE_ELEMENTS",
        "THOG2_DEPTH_CURVE_RENDERER",
        "THOG2_DEPTH_CURVE_LOCAL_HTML",
        "THOG2_DEPTH_CURVE_LOCAL_ROOT",
    }
    return {
        name: str(value)
        for name, value in os.environ.items()
        if name in exact or name.startswith("THOG2_INSTRUMENTATION_")
    }
# ^^^ THOG


# vvv THOG
def _selected_depth_curve_plot_mode() -> str:
    return normalize_depth_curve_plot_mode(os.environ.get("THOG2_DEPTH_CURVE_PLOTS", "none"))


def _selected_depth_curve_renderer() -> str:
    return normalize_depth_curve_renderer(os.environ.get("THOG2_DEPTH_CURVE_RENDERER", "plotly"))


def _depth_curve_local_html_enabled() -> bool:
    value = os.environ.get("THOG2_DEPTH_CURVE_LOCAL_HTML", "false").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        "THOG2_DEPTH_CURVE_LOCAL_HTML must be true or false; "
        f"got {value!r}"
    )


def _depth_curve_local_root(run_name: str) -> Path:
    configured = os.environ.get("THOG2_DEPTH_CURVE_LOCAL_ROOT")
    if configured is not None and configured.strip():
        return Path(configured)
    return Path("logs") / run_name / "depth_curves"


def _depth_curve_sample_elements() -> int:
    value = os.environ.get(
        "THOG2_DEPTH_CURVE_SAMPLE_ELEMENTS",
        str(DEFAULT_DEPTH_CURVE_SAMPLE_ELEMENTS),
    )
    try:
        count = int(value)
    except ValueError as error:
        raise ValueError(
            "THOG2_DEPTH_CURVE_SAMPLE_ELEMENTS must be a positive integer; "
            f"got {value!r}"
        ) from error
    if count <= 0:
        raise ValueError(
            "THOG2_DEPTH_CURVE_SAMPLE_ELEMENTS must be a positive integer; "
            f"got {value!r}"
        )
    return count
# ^^^ THOG


def _training_metrics(payload: Mapping[str, Any]) -> Dict[str, Any]:
    metric = training_metric_payload(payload)
    update = int(metric["optimizer_update"])
    training_loss = float(metric["training_loss"])
    result = {
        "optimizer/update": update,
        "tokens/seen": int(metric["tokens_seen"]),
        "time/train_seconds": float(metric["clean_training_seconds"]),
        "train/loss": training_loss,
        "optim/lr": float(metric["learning_rate"]),
        "optim/grad_norm": float(metric["gradient_norm"]),
    }
    # vvv THOG aggregate premat evidence remains scalar-visible even when detailed Instra capture is disabled
    premat = payload.get("premat")
    aggregate = premat.get("aggregate") if isinstance(premat, Mapping) else None
    if isinstance(aggregate, Mapping):
        for name, value in aggregate.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                result[f"premat/{name}"] = value
    # ^^^ THOG
    return result


# vvv THOG validation-pass metrics use one explicit namespace: sampled train split versus held-out validation split
def _evaluation_metrics(payload: Mapping[str, Any]) -> Dict[str, Any]:
    metric = evaluation_metric_payload(payload)
    validation_loss = float(metric["validation_loss"])
    training_evaluation_loss = float(metric["training_evaluation_loss"])
    return {
        "optimizer/update": int(metric["optimizer_update"]),
        "tokens/seen": int(metric["tokens_seen"]),
        "val/train_loss": training_evaluation_loss,
        "val/val_loss": validation_loss,
        "val/train_perplexity": _safe_exp(training_evaluation_loss),
        "val/val_perplexity": _safe_exp(validation_loss),
    }
# ^^^ THOG


def _event_metrics(event: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
    if event == "optimizer_progress":
        return _training_metrics(payload)
    if event == "evaluation_completed":
        return _evaluation_metrics(payload)
    return {}


def _final_metrics(result: Mapping[str, Any]) -> Dict[str, Any]:
    update = int(result["budget"]["completed_updates"])
    metrics: Dict[str, Any] = {
        "optimizer/update": update,
        "tokens/seen": int(result["budget"]["consumed_tokens"]),
        "time/train_seconds": float(result["timing"]["training_seconds"]),
        "perf/tokens_per_training_second": float(
            result["timing"]["tokens_per_training_second"]
        ),
        "model/persistent_parameters": int(
            result["parameter_report"]["persistent_parameters"]
        ),
        "model/dense_equivalent_parameters": int(
            result["parameter_report"]["dense_equivalent_total_parameters"]
        ),
        "resource/checkpoint_bytes": int(result["checkpoint"]["bytes"]),
    }

    samples = result.get("memory", {}).get("samples", [])
    if samples:
        metrics["gpu/peak_allocated_gb"] = (
            max(int(row["peak_allocated_bytes"]) for row in samples) / _BYTES_PER_GIB
        )
        metrics["gpu/peak_reserved_gb"] = (
            max(int(row["peak_reserved_bytes"]) for row in samples) / _BYTES_PER_GIB
        )

    evaluations = result.get("evaluations", [])
    if evaluations:
        final_validation_loss = float(evaluations[-1]["val"])
        best_validation_loss = min(float(row["val"]) for row in evaluations)
        metrics["val/final_loss"] = final_validation_loss
        metrics["val/best_loss"] = best_validation_loss

    diagnostics = result.get("sheet_diagnostics")
    if diagnostics is not None:
        for family, row in diagnostics["coefficient_utilization"].items():
            metrics[f"sheet/{family}/coefficient_rms"] = float(row["coefficient_rms"])
            # vvv THOG omit unsupported optional order-axis diagnostics instead of coercing None after a completed run
            # metrics[f"sheet/{family}/high_depth_order_energy_fraction"] = float(
            #     row["high_depth_order_energy_fraction"]
            # )
            # metrics[f"sheet/{family}/high_row_order_energy_fraction"] = float(
            #     row["high_row_order_energy_fraction"]
            # )
            # row["high_depth_order_energy_fraction"]
            # row["high_row_order_energy_fraction"]
            high_depth_fraction = row.get("high_depth_order_energy_fraction")
            if high_depth_fraction is not None:
                metrics[f"sheet/{family}/high_depth_order_energy_fraction"] = float(
                    high_depth_fraction
                )
            high_row_fraction = row.get("high_row_order_energy_fraction")
            if high_row_fraction is not None:
                metrics[f"sheet/{family}/high_row_order_energy_fraction"] = float(
                    high_row_fraction
                )
            # ^^^ THOG
        metrics["sheet/compact_state_violation_count"] = len(
            diagnostics["compact_state_violations"]
        )
    # vvv THOG final run metrics retain the same cumulative premat counters and timing evidence as progress rows
    premat = result.get("premat")
    aggregate = premat.get("aggregate") if isinstance(premat, Mapping) else None
    if isinstance(aggregate, Mapping):
        for name, value in aggregate.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"premat/{name}"] = value
    # ^^^ THOG
    return metrics


class _CudaSampler:
    def __init__(self, device: str, interval: int = 10) -> None:
        self.device = device
        self.interval = interval
        self.device_peak_gib = 0.0
        self.last_step: Optional[int] = None

    def _device_index(self) -> Optional[int]:
        if not torch.cuda.is_available():
            return None
        try:
            device = torch.device(self.device)
        except (TypeError, RuntimeError):
            return torch.cuda.current_device()
        if device.type != "cuda":
            return None
        if device.index is not None:
            return int(device.index)
        return torch.cuda.current_device()

    def sample(self, step: int, *, force: bool = False) -> Dict[str, Any]:
        if not force and step > 1 and step % self.interval != 0:
            return {}
        if self.last_step == step and not force:
            return {}
        self.last_step = step
        device_index = self._device_index()
        if device_index is None:
            return {}
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
            self.device_peak_gib = max(self.device_peak_gib, (total_bytes-free_bytes) / _BYTES_PER_GIB)
            return {
                "gpu/peak_device_used_gib": self.device_peak_gib,
                "gpu/memory_allocated_gb": (
                    torch.cuda.memory_allocated(device_index) / _BYTES_PER_GIB
                ),
                "gpu/memory_reserved_gb": (
                    torch.cuda.memory_reserved(device_index) / _BYTES_PER_GIB
                ),
                "gpu/max_memory_allocated_gb": (
                    torch.cuda.max_memory_allocated(device_index) / _BYTES_PER_GIB
                ),
            }
        except RuntimeError:
            return {}


class WandbTelemetry:
    """Rank-zero telemetry owner with TensorBoard default and W&B fallback option."""

    def __init__(
        self,
        *,
        enabled: bool,
        project: str,
        entity: Optional[str],
        mode: str,
        root: Path,
        name: str,
        group: str,
        job_type: str,
        config: Mapping[str, Any],
    ) -> None:
        self.enabled = bool(enabled)
        self.project = project
        self.entity = entity
        self.mode = mode
        self.root = Path(root)
        self.name = name
        self.group = group
        self.job_type = job_type
        self.config = dict(config)
        # vvv THOG retain the actual wrapper mode for standalone NSYS/NCU Runs status
        if self.config.get("premat_processing_logging") == "enabled":
            self.config["premat_processing_profiler"] = os.environ.get("THOG2_PREMAT_PROCESSING_PROFILER", "nsys")
        # ^^^ THOG
        # vvv THOG record GPU affinity in every DENSE and THOG W&B/local configuration
        self.config.setdefault("gpu_index", selected_gpu_index())
        self.config.setdefault("cuda_visible_devices", str(os.environ.get("CUDA_VISIBLE_DEVICES", "")))
        self.config.setdefault("instrumentation_configuration", instrumentation_environment_configuration())                                                     # <<< THOG make every effective environment-backed instrumentation setting resumable
        # vvv THOG preserve Runner identity in W&B and ordinary local charts while manual runs stay metadata-free
        runner_identity = os.environ.get("THOG2_RUNNER_METADATA")
        if runner_identity:
            try:
                self.config["runner"] = {key: value for key, value in json.loads(runner_identity).items()
                                         if key in {"grid_id", "grid_tag", "recipe_id", "run_id", "pairing_id", "attempt_id", "profiler",
                                                    "thog_host_id", "execution_profile", "gpu_uuid"}}
            except (ValueError, TypeError, AttributeError):
                pass
        # ^^^ THOG
        # ^^^ THOG
        self.backend = _selected_backend()
        self.module: Optional[Any] = None
        self.run: Optional[Any] = None
        self.writer: Optional[Any] = None
        self.sampler = _CudaSampler(str(self.config.get("device", "cuda")))

    # vvv THOG start both telemetry sinks when requested while preserving existing single-sink behaviour
    @recording_guard
    def start(self) -> None:
        from . import instra_integration
        if instra_integration.enabled():
            ensure_local_chart_store(self)
        if not self.enabled or self.backend in {"local", "none"}:
            return
        if self.backend == "both":
            self._start_tensorboard()
            if self.run is None:
                self._start_wandb()
            return
        if self.backend == "wandb":
            self._start_wandb()
            return
        self._start_tensorboard()
    # ^^^ THOG

    def _start_wandb(self) -> None:
        if self.run is not None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        os.environ["WANDB_DIR"] = str(self.root)
        os.environ["WANDB_MODE"] = self.mode
        # vvv THOG normal runs retain W&B telemetry but suppress its verbose terminal epilogue; DEBUG>99 restores it for diagnosis
        if not verbose_wandb_console_enabled():
            os.environ["WANDB_SILENT"] = "true"
            os.environ["WANDB_CONSOLE"] = "off"
        # ^^^ THOG
        module = importlib.import_module("wandb")
        run = init_resilient_telemetry(
            module,
            project=self.project,
            entity=self.entity,
            name=self.name,
            group=self.group,
            job_type=self.job_type,
            config={**self.config, "instrumentation": self.backend},
        )
        define_metric = run.define_metric if hasattr(run, "define_metric") else module.define_metric
        # vvv THOG define the historical metric surface only for forensic DEBUG runs; normal W&B uses its native step with loss and allocator scalars
        if _debug_wandb_enabled():
            define_metric("optimizer/update")
            for metric in (
                "tokens/*",
                "time/*",
                "train/*",
                "val/*",
                "optim/*",
                "perf/*",
                "model/*",
                "resource/*",
                "gpu/*",
                "sheet/*",
            ):
                define_metric(metric, step_metric="optimizer/update")
            define_metric("fine/update")
            define_metric("fine/*", step_metric="fine/update")
        else:
            define_metric("train/loss")
            define_metric("val/val_loss")
        # ^^^ THOG
        self.module = module
        self.run = run

    def _start_tensorboard(self) -> None:
        if self.writer is not None:
            return
        root = _tensorboard_root(self.name)
        root.mkdir(parents=True, exist_ok=True)
        module = importlib.import_module("torch.utils.tensorboard")
        summary_writer = getattr(module, "SummaryWriter", None)
        if summary_writer is None:
            self.backend = "wandb"
            self._start_wandb()
            return
        self.writer = summary_writer(log_dir=str(root))
        self.writer.add_text("run/artifact_name", self.name, 0)
        self.writer.add_text("run/group", self.group, 0)
        self.writer.add_text("run/job_type", self.job_type, 0)
        self.writer.add_text(
            "run/config_json",
            json.dumps({**self.config, "instrumentation": self.backend}, indent=2, sort_keys=True),
            0,
        )

    @recording_guard
    def log_event(self, event: str, payload: Mapping[str, Any]) -> None:
        # vvv THOG Processing duplicates the console tok/s scoreboard without adding another measurement
        # Training throughput is a small, generally useful run metric rather
        # than Processing-only evidence.  Retain the console-equivalent value
        # for every run so the Training chart does not depend on any PREMAT or
        # profiler capture flag.
        if event == "optimizer_progress":
            tokens_per_second = progress_tokens_per_second(payload)
            local_store = (ensure_local_chart_store(self)
                           if payload.get("training_loss") is not None or tokens_per_second is not None else None)
            if payload.get("training_loss") is not None:
                local_store.append_training_loss(
                    int(payload.get("completed_updates", 0)),
                    payload["training_loss"],
                    commit=tokens_per_second is None,
                )
            if tokens_per_second is not None:
                local_store.append_processing_throughput(
                    int(payload.get("completed_updates", 0)),
                    tokens_per_second,
                )
        # ^^^ THOG
        # vvv THOG persist bounded premat snapshots before scalar-backend early returns
        premat_snapshot = payload.get("premat")
        if event == "optimizer_progress" and isinstance(premat_snapshot, Mapping):
            optimizer_update = int(payload.get("completed_updates", 0))
            local_store = ensure_local_chart_store(self)
            local_store.update_premat_aggregate(optimizer_update, premat_snapshot)
            if str(self.config.get("premat_instra", "disabled")) == "enabled" and "_thog_premat_live_sink" not in vars(self):
                local_store.append_premat_snapshot(
                    optimizer_update,
                    premat_snapshot,
                )
        # ^^^ THOG
        from . import instra_integration
        if (not self.enabled or self.backend == "none") and not instra_integration.enabled():
            return
        metrics = _event_metrics(event, payload)
        if not metrics:
            return
        step = int(metrics["optimizer/update"])
        # vvv THOG sample allocator-owned memory for every run; unlike native GPU totals this excludes display and unrelated processes
        memory_metrics = self.sampler.sample(step)
        metrics.update(memory_metrics)
        local_store = getattr(self, "_thog_local_chart_store", None)
        if local_store is not None and memory_metrics:
            local_store.update_runtime_metrics(
                memory_metrics,
                gpu_index=selected_gpu_index(),
            )
        # ^^^ THOG
        # vvv THOG retain the duplicate fine namespace only for forensic DEBUG runs
        if _debug_wandb_enabled() and bool(self.config.get("plastic__enabled", False)):
            metrics["fine/update"] = step
            for name, value in tuple(metrics.items()):
                if name in {"optimizer/update", "fine/update"}:
                    continue
                metrics[f"fine/{name.replace('/', '_')}"] = value
        # ^^^ THOG
        self._log_scalars(metrics, step)

    def log_plastic_coarse_fine(self, provenance: Mapping[str, Any]) -> None:
        if not self.enabled or self.backend == "none":
            return
        for trial in provenance.get("trials", ()):
            trial_index = int(trial["trial_index"])
            axis = f"coarse/trial_{trial_index}/step"
            loss_name = f"coarse/trial_{trial_index}/training_loss"
            if self.run is not None and _debug_wandb_enabled():
                define_metric = (
                    self.run.define_metric
                    if hasattr(self.run, "define_metric")
                    else self.module.define_metric
                )
                define_metric(axis)
                define_metric(f"coarse/trial_{trial_index}/*", step_metric=axis)
            for local_step, loss in enumerate(trial.get("training_losses", ()), start=1):
                metrics = {
                    axis: local_step,
                    "coarse/trial_index": trial_index,
                    f"coarse/trial_{trial_index}/layers": int(trial["layers"]),
                    loss_name: float(loss),
                }
                scalars = _scalar_metrics(metrics)
                if self.run is not None and _debug_wandb_enabled():
                    self.run.log(scalars)
                if self.writer is not None:
                    self.writer.add_scalar(loss_name, float(loss), local_step)
            summary_step = max(1, int(trial.get("training_steps", 1)))
            summary = {
                axis: summary_step,
                f"coarse/trial_{trial_index}/mean_validation_loss": trial.get("mean_validation_loss"),
                f"coarse/trial_{trial_index}/validation_loss_std": trial.get("validation_loss_std"),
                f"coarse/trial_{trial_index}/seconds_per_step": trial.get("seconds_per_step"),
                f"coarse/trial_{trial_index}/tokens_per_second": trial.get("tokens_per_second"),
                f"coarse/trial_{trial_index}/score": trial.get("score"),
            }
            scalars = _scalar_metrics(summary)
            if self.run is not None and _debug_wandb_enabled():
                self.run.log(scalars)
            if self.writer is not None:
                for name, value in scalars.items():
                    if name != axis:
                        self.writer.add_scalar(name, value, summary_step)
        selected_layers = provenance.get("selected_layers")
        if selected_layers is not None:
            self._log_scalars(
                {"coarse/selected_layers": int(selected_layers)},
                0,
            )

    def _log_scalars(self, metrics: Mapping[str, Any], step: int) -> None:
        scalars = _scalar_metrics(metrics)
        from . import instra_integration
        if instra_integration.enabled():
            instra_integration.record_scalars(self, scalars, step)
        if self.run is not None:
            wandb_scalars = _wandb_scalar_metrics(scalars)
            if wandb_scalars:
                try:
                    self.run.log(wandb_scalars, step=step)
                except TypeError:
                    self.run.log(wandb_scalars)
        if self.writer is not None:
            for name, value in scalars.items():
                self.writer.add_scalar(name, value, step)

    # vvv THOG
    def log_depth_curve_figures(self, model: Any, step: int, *, final: bool) -> None:
        if not self.enabled:
            return
        mode = _selected_depth_curve_plot_mode()
        if mode == "none" or (mode == "final" and not final):
            return
        try:
            summaries = curve_depth_summaries(model, _depth_curve_sample_elements())
            if not summaries:
                return
            renderer = _selected_depth_curve_renderer()
            if _depth_curve_local_html_enabled() and renderer in ("plotly", "both"):
                index_path = write_depth_curve_local_viewer(
                    summaries,
                    _depth_curve_local_root(self.name),
                    step,
                    self.name,
                )
                print(f"THOG2 depth curve local viewer: {index_path}", flush=True)
            if renderer not in ("matplotlib", "both") or self.backend == "none":
                return
            import matplotlib.pyplot as plt

            for summary in summaries:
                figure = depth_curve_figure(summary)
                try:
                    if self.run is not None and self.module is not None and _debug_wandb_enabled():
                        self.run.log({summary.tag: self.module.Image(figure)}, step=step)
                    if self.writer is not None:
                        self.writer.add_figure(summary.tag, figure, step)
                finally:
                    plt.close(figure)
            if self.writer is not None:
                self.writer.flush()
        except Exception as error:
            print(
                "THOG2 WARNING: depth curve figure logging failed; "
                f"continuing without curve plots: {error}",
                flush=True,
            )
    # ^^^ THOG

    def add_initial_summary(self, parameter_report: Mapping[str, Any]) -> None:
        if self.backend == "none":
            return
        if self.run is not None:
            self.run.summary.update({
                "artifact_name": self.name,
                "artifact_prefix": self.config.get("artifact_prefix"),
                "model_type": self.config.get("model_type"),
                "comparison_group": self.group,
                "persistent_parameters": parameter_report["persistent_parameters"],
                "dense_equivalent_parameters": parameter_report[
                    "dense_equivalent_total_parameters"
                ],
            })
        if self.writer is not None:
            self.writer.add_text(
                "run/parameter_report_json",
                json.dumps(dict(parameter_report), indent=2, sort_keys=True),
                0,
            )
            self._log_scalars({
                "model/persistent_parameters": int(parameter_report["persistent_parameters"]),
                "model/dense_equivalent_parameters": int(
                    parameter_report["dense_equivalent_total_parameters"]
                ),
            }, 0)

    def add_final_result(self, result: Mapping[str, Any]) -> None:
        metrics = _final_metrics(result)
        step = int(metrics["optimizer/update"])
        # vvv THOG make the final allocator peak durable in W&B and the local Runs catalogue
        final_memory_metrics = self.sampler.sample(step, force=True)
        metrics.update(final_memory_metrics)
        local_store = getattr(self, "_thog_local_chart_store", None)
        if local_store is not None and final_memory_metrics:
            local_store.update_runtime_metrics(
                final_memory_metrics,
                gpu_index=selected_gpu_index(),
            )
        # ^^^ THOG
        self._log_scalars(metrics, step)
        if self.run is not None:
            evaluations = result.get("evaluations", [])
            final_validation_loss = evaluations[-1]["val"] if evaluations else None
            best_validation_loss = (
                min(row["val"] for row in evaluations) if evaluations else None
            )
            self.run.summary.update({
                "completed_updates": step,
                "consumed_tokens": result["budget"]["consumed_tokens"],
                "final_validation_loss": final_validation_loss,
                "best_validation_loss": best_validation_loss,
                "training_seconds": result["timing"]["training_seconds"],
                "tokens_per_training_second": result["timing"][
                    "tokens_per_training_second"
                ],
                "checkpoint_bytes": result["checkpoint"]["bytes"],
            })
        if self.writer is not None:
            self.writer.flush()

    # vvv THOG allow the runner to tell W&B that an intentional Ctrl-C finished cleanly
    def finish(
        self,
        *,
        exit_code: Optional[int] = None,
        final_state: str = "finished",
    ) -> None:
        storage_failure = None
        live_sink = getattr(self, "_thog_premat_live_sink", None)
        if live_sink is not None:
            try:
                live_sink.close()
            except Exception as error:
                storage_failure = error
                print(
                    "THOG2 WARNING: Premat live telemetry could not be closed cleanly; "
                    f"continuing telemetry shutdown: {error}",
                    flush=True,
                )
            self._thog_premat_live_sink = None
        try:
            close_local_chart_store(self, final_state=final_state)
        except Exception as error:
            storage_failure = error
            print(
                "THOG2 WARNING: local chart store could not be closed cleanly; "
                f"continuing telemetry shutdown: {error}",
                flush=True,
            )
        if self.run is not None:
            if exit_code is None:
                self.run.finish()
            else:
                try:
                    self.run.finish(exit_code=exit_code)
                except TypeError:
                    self.run.finish()
            self.run = None
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None
        from . import instra_integration
        if storage_failure is not None and instra_integration.enabled() and instra_integration.failure_policy() == 'raise':
            raise storage_failure
    # ^^^ THOG


def attach_telemetry(trainer: Any, telemetry: WandbTelemetry) -> None:
    _attach_recording(telemetry, trainer)


@recording_guard
def _attach_recording(telemetry: WandbTelemetry, trainer: Any) -> None:
    # vvv THOG width metrics use this run's existing local/W&B destinations
    if vars(trainer.config).get("width_enabled", False):
        trainer._width_telemetry = telemetry
    # ^^^ THOG
    """Attach event logging without moving telemetry into clean train/eval timers."""

    original_progress = trainer._print_progress

    def progress(run_id: str, event: str, **payload: Any) -> None:
        original_progress(run_id, event, **payload)
        if trainer.distributed.is_primary:
            telemetry_payload = dict(payload)
            multiplier = int(getattr(trainer, "telemetry_token_multiplier", 1))
            if "consumed_tokens" in telemetry_payload:
                telemetry_payload["consumed_tokens"] = (
                    int(telemetry_payload["consumed_tokens"]) * multiplier
                )
            # vvv THOG session tokens need the same global multiplier so Processing tok/s exactly matches console semantics under DDP
            if "session_consumed_tokens" in telemetry_payload:
                telemetry_payload["session_consumed_tokens"] = (
                    int(telemetry_payload["session_consumed_tokens"]) * multiplier
                )
            # ^^^ THOG
            telemetry.log_event(event, telemetry_payload)
            # vvv THOG
            if event == "evaluation_completed":
                completed_updates = int(payload.get("completed_updates", 0))
                final = completed_updates >= int(getattr(trainer.config, "max_updates", completed_updates + 1))
                telemetry.log_depth_curve_figures(
                    getattr(trainer, "raw_model", None),
                    completed_updates,
                    final=final,
                )
            # ^^^ THOG

    trainer._print_progress = progress

    # vvv THOG processing diagnostics need the local run directory regardless of Premat Recapitulation or scalar backend
    if (
        trainer.distributed.is_primary
        and str(getattr(trainer.config, "premat_processing_logging", "disabled")) == "enabled"
    ):
        processing_store = ensure_local_chart_store(telemetry)
        register_processing_handoff(
            processing_store.path.parent,
            run_name=telemetry.name,
            config=telemetry.config,
        )
    # ^^^ THOG

    # vvv THOG capture all original-forward microsteps at each established update interval; first-only remains opt-in
    premat_reporter_setter = getattr(
        getattr(trainer, "raw_model", None),
        "set_premat_live_reporter",
        None,
    )
    premat_instra_enabled = (
        str(getattr(trainer.config, "premat_instra", "disabled")) == "enabled"
    )
    if (
        callable(premat_reporter_setter)
        and trainer.distributed.is_primary
        and premat_instra_enabled
    ):
        local_store = ensure_local_chart_store(telemetry)
        from . import instra_integration
        live_sink = _PrematLiveSink(
            local_store.path,
            recording_owner=telemetry if instra_integration.enabled() else None,
            retain_detailed_history=bool(
                getattr(trainer.config, "premat_retain_detailed_premat_history", False)
            ),
        )
        telemetry._thog_premat_live_sink = live_sink
        captured_update: Optional[int] = None
        captured_pass_sequence: Optional[int] = None
        captured_pass_updates: Dict[int, int] = {}

        def publish_premat(snapshot: Mapping[str, Any]) -> None:
            if snapshot.get("phase") == "checkpoint_recompute":
                return
            pass_sequence = int(snapshot.get("pass_sequence", 0))
            update = captured_pass_updates.pop(
                pass_sequence,
                max(1, int(trainer.state.completed_updates) + 1),
            )
            captured_snapshot = dict(snapshot)
            captured_snapshot["optimizer_update"] = update
            captured_snapshot["capture_microsteps"] = vars(trainer.config).get("premat_instra_microsteps", "all")
            captured_snapshot["playback_mode"] = vars(trainer.config).get("premat_instra_playback", "complete_step")
            live_sink.publish(update, captured_snapshot)

        def capture_premat_update(pass_sequence: int) -> bool:
            nonlocal captured_update, captured_pass_sequence
            runtime = getattr(getattr(trainer, "raw_model", None), "_premat_runtime", None)
            if getattr(runtime, "cpu_phase", None) == "checkpoint_recompute":
                return False
            update = max(1, int(trainer.state.completed_updates) + 1)
            interval = max(1, int(trainer.config.log_interval))
            sampled = (
                update == 1
                or update == int(trainer.config.max_updates)
                or update % interval == 0
            )
            if not sampled:
                return False
            if captured_update != update:
                captured_update = update
                captured_pass_sequence = int(pass_sequence)
            selected = vars(trainer.config).get("premat_instra_microsteps", "all") == "all" or int(pass_sequence) == captured_pass_sequence
            if selected:
                captured_pass_updates[int(pass_sequence)] = update
            return selected

        premat_reporter_setter(publish_premat, capture_premat_update)
    # ^^^ THOG


__all__ = [
    "INSTRUMENTATION_BACKENDS",
    "WandbTelemetry",
    "_debug_wandb_enabled",
    "verbose_wandb_console_enabled",
    "selected_gpu_index",
    "instrumentation_environment_configuration",
    "_wandb_scalar_metrics",
    "attach_telemetry",
]
# ^^^ THOG
