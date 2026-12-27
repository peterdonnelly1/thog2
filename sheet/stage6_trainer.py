# vvv THOG
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

from .stage4_trainer import Stage4Trainer
from .stage6_diagnostics import gradient_report, stage6_sheet_diagnostics
from .training_model import TrainingSheetGPT


def trace_digest(trace) -> str:
    payload = json.dumps(trace, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# vvv THOG resumed runs retain lifetime token totals but measure throughput from this process session only
def _session_consumed_tokens(
    starting_completed_updates: int,
    completed_updates: int,
    tokens_per_update: int,
) -> int:
    session_completed_updates = completed_updates - starting_completed_updates
    if session_completed_updates < 0:
        raise ValueError("completed updates moved backwards during the training session")
    return session_vars(self.batch_source).get('training_tokens_seen', completed_updates * tokens_per_update)
# ^^^ THOG


# vvv THOG soft wall-clock budget helpers for equal-time geometry grids
def _max_wall_seconds(max_wall_minutes: int) -> Optional[float]:
    if max_wall_minutes <= 0:
        return None
    return float(max_wall_minutes) * 60.0


def _wall_limit_reached(
    wall_started: float,
    max_wall_seconds: Optional[float],
) -> bool:
    if max_wall_seconds is None:
        return False
    return (time.perf_counter() - wall_started) >= max_wall_seconds
# ^^^ THOG


# vvv THOG optionally skip the update-zero validation tax for known-good long runs
def _initial_eval_enabled() -> bool:
    value = os.environ.get("THOG2_INITIAL_EVAL", "0").strip().lower()
    return value not in {"0", "false", "no", "off"}
# ^^^ THOG


# vvv THOG compact timestamped progress rows with exact interval timing and two-level validation emphasis
_PROGRESS_FIELD_LABELS = {
    "mean_step_seconds": "Δstep",
    "consumed_tokens": "tokens",
    "training_loss": "training loss",
    "training_loss_delta": "Δloss",
    "validation_loss": "validation loss",
    "learning_rate": "learning rate",
    "gradient_norm": "gradient norm",
}
_PROGRESS_LOSS_LABEL_WIDTH = len("validation loss")
_PROGRESS_VALIDATION_ROW_STYLE_START = "\033[33m"
_PROGRESS_VALIDATION_FIELD_STYLE_START = "\033[1;93m"
_PROGRESS_VALIDATION_STYLE_END = "\033[0m"
_PROGRESS_LOSS_DECREASE_STYLE_START = "\033[1;32m"
_PROGRESS_LOSS_INCREASE_STYLE_START = "\033[1;31m"
_PROGRESS_LOSS_DELTA_STYLE_END = "\033[0m"


def _progress_timestamp() -> str:
    return datetime.now().strftime("%d%m%y-%H%M")


def _progress_field(label: str, value: Any) -> str:
    if label in {"training loss", "validation loss"}:
        return f"{label:<{_PROGRESS_LOSS_LABEL_WIDTH}}={value}"
    if label == "Δstep":
        return f"{label}={value}s"
    return f"{label}={value}"


# vvv THOG transition-only PLASTIC scalar samples use compact UI precision without polluting ordinary progress rows
def _format_plastic_sampled_value(value: Any) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        return str(numeric)
    magnitude = abs(numeric)
    if magnitude != 0.0 and (magnitude < 0.01 or magnitude >= 1000.0):
        return f"{numeric:.2e}"
    return f"{numeric:.2f}"


def _format_plastic_probe_loss(value: Any) -> str:
    if value is None:
        return "-"
    numeric = float(value)
    if not math.isfinite(numeric):
        return str(numeric)
    return f"{numeric:.3f}"


def _format_plastic_loss_gain(value: Any) -> str:
    if value is None:
        return f"{'-':>8}"
    numeric = float(value)
    if not math.isfinite(numeric):
        return f"{str(numeric):>8}"
    magnitude = abs(numeric)
    if magnitude != 0.0 and (magnitude < 0.001 or magnitude >= 1000.0):
        return f"{numeric:+8.2e}"
    return f"{numeric:+8.3f}"


def _format_depth_sample_point(value: Any) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        return str(numeric)
    return f"{numeric:.1f}"


def _optimizer_progress_due(
    *,
    completed_updates: int,
    max_updates: int,
    log_interval: int,
    sampled_values: Optional[Tuple[float, ...]],
) -> bool:
    return (
        completed_updates == 1
        or completed_updates == max_updates
        or completed_updates % log_interval == 0
        or sampled_values is not None
    )
# ^^^ THOG


# vvv THOG linear heatmap mode promotes every completed probe update; Instra owns the reversible viewer window
def _linear_heatmap_probe_progress_due(
    *,
    config: Any,
    completed_updates: int,
    probe_update: Optional[int],
) -> bool:
    if getattr(config, "instrumentation__delta_loss_v_layer_heatmap", None) != "linear":
        return False
    if (
        getattr(
            config,
            "instrumentation__delta_loss_v_layer_heatmap__destination",
            "local",
        )
        == "none"
    ):
        return False
    if probe_update is None or int(probe_update) != int(completed_updates):
        return False
    return True
# ^^^ THOG


# vvv THOG step one remains immediately legible in seconds; all later elapsed values use compact HHMM
# def _progress_elapsed_seconds(value: Any) -> str:
#     return f"{value}s"
def _progress_elapsed(value: Any, completed_updates: Any) -> str:
    elapsed_seconds = max(0, int(round(float(str(value).strip()))))
    if int(str(completed_updates).strip()) == 1:
        return f"{elapsed_seconds:2d}s"
    elapsed_minutes = elapsed_seconds // 60
    hours, minutes = divmod(elapsed_minutes, 60)
    return f"{hours:02d}{minutes:02d}"
# ^^^ THOG


def format_progress_line(run_id: str, event: str, payload: Dict[str, Any]) -> str:
    if event == "optimizer_progress":
        ordered_fields = (
            "completed_updates",
            "timestamp",
            "cumulative_training_seconds",
            "mean_step_seconds",
            "tok/s",
            "consumed_tokens",
            "training_loss",
            "training_loss_delta",
            "learning_rate",
            "gradient_norm",
        )
        prefix = "T"
    elif event == "evaluation_completed":
        ordered_fields = (
            "completed_updates",
            "timestamp",
            "cumulative_training_seconds",
            "mean_step_seconds",
            "tok/s",
            "consumed_tokens",
            "training_loss",
            "validation_loss",
        )
        prefix = "V"
    else:
        fields = [event]
        fields.extend(
            _progress_field(key.replace("_", " "), value)
            for key, value in payload.items()
        )
        fields.append(_progress_field("run_id", run_id))
        return "  ".join(fields)

    fields = [prefix]
    for key in ordered_fields:
        if key not in payload:
            continue
        if key in {"completed_updates", "timestamp"}:
            fields.append(str(payload[key]))
            continue
        if key == "cumulative_training_seconds":
            fields.append(_progress_elapsed(payload[key], payload.get("completed_updates", 0)))
            continue
        label = _PROGRESS_FIELD_LABELS.get(key, key)
        field = _progress_field(label, payload[key])
        if key == "validation_loss":
            field = (
                f"{_PROGRESS_VALIDATION_FIELD_STYLE_START}{field}"
                f"{_PROGRESS_VALIDATION_ROW_STYLE_START}"
            )
        elif key == "training_loss_delta":
            delta_text = str(payload[key]).strip()
            if delta_text.startswith("-"):
                field = f"{_PROGRESS_LOSS_DECREASE_STYLE_START}{field}{_PROGRESS_LOSS_DELTA_STYLE_END}"
            elif delta_text.startswith("+"):
                field = f"{_PROGRESS_LOSS_INCREASE_STYLE_START}{field}{_PROGRESS_LOSS_DELTA_STYLE_END}"
        fields.append(field)
    # vvv THOG show the active PLASTIC DEPTH layer count on every training and validation progress row
    if "current_layer_count" in payload:
        fields.append(f"current_layer_count = {int(payload['current_layer_count'])}")
    # ^^^ THOG
    # vvv THOG append one post-transition generated-scalar sample field to the optimizer row only
    if event == "optimizer_progress" and "sampled_values" in payload:
        sampled_values = ", ".join(
            _format_plastic_sampled_value(value)
            for value in payload["sampled_values"]
        )
        fields.append(f"sampled_values = [{sampled_values}]")
    # ^^^ THOG
    # vvv THOG show learned-count probe losses and raw lowest-loss improvement before the active public layer-index ruler
    if "plastic_probe_losses" in payload:
        losses = tuple(payload["plastic_probe_losses"])
        plastic_probe_losses = ", ".join(
            _format_plastic_probe_loss(value)
            for value in losses
        )
        fields.append(f"probe_losses = [{plastic_probe_losses}]")
        if len(losses) == 3:
            current_loss = losses[1]
            loss_gains = tuple(
                None if current_loss is None or candidate_loss is None else float(current_loss) - float(candidate_loss)
                for candidate_loss in (losses[0], losses[2])
            )
            formatted_loss_gains = ", ".join(
                _format_plastic_loss_gain(value)
                for value in loss_gains
            )
            fields.append(f"loss_gain [L-1, L+1] = [{formatted_loss_gains}]")
    # ^^^ THOG
    # vvv THOG append active public DEPTH sample points last so learned geometry movement is visible without opening plots
    if "depth_sample_points" in payload:
        depth_sample_points = ", ".join(
            _format_depth_sample_point(value)
            for value in payload["depth_sample_points"]
        )
        fields.append(f"layer indices = [{depth_sample_points}]")
    # ^^^ THOG
    line = "  ".join(fields)
    if event == "evaluation_completed":
        return (
            f"{_PROGRESS_VALIDATION_ROW_STYLE_START}{line}"
            f"{_PROGRESS_VALIDATION_STYLE_END}"
        )
    return line
# ^^^ THOG


class Stage6Trainer(Stage4Trainer):
    """Stage 4 trainer with controlled-pilot timing and detached diagnostics."""

    def __init__(
        self,
        config,
        train_tokens: Tensor,
        validation_tokens: Tensor,
    ) -> None:
        super().__init__(config, train_tokens, validation_tokens)
        self.gradient_diagnostics: List[Dict[str, Any]] = []
        # vvv THOG retain exact optimizer timing independently of the whole-second cumulative console field
        self._console_previous_completed_updates = int(self.state.completed_updates)
        self._console_previous_training_seconds = 0.0
        self._console_exact_training_seconds = 0.0
        self._console_latest_mean_step_seconds: Optional[float] = None
        self._console_previous_reported_training_loss: Optional[float] = None
        # ^^^ THOG

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _timed(self, function):
        self._synchronize()
        started = time.perf_counter()
        result = function()
        self._synchronize()
        elapsed = time.perf_counter() - started
        # vvv THOG capture overhead is separately reported, outside complete training-update time
        if isinstance(result, dict):
            elapsed = max(0.0, elapsed - float(result.get("width_instrumentation_seconds", 0.0)))
        # ^^^ THOG
        if getattr(function, "__name__", "") == "train_one_update":
            self._console_exact_training_seconds += elapsed
        return result, elapsed

    # vvv THOG derive display-only interval timing from exact optimizer timings and compact fixed-width number fields
    @staticmethod
    def _console_int(value: Any) -> int:
        return int(str(value).strip().replace(",", ""))

    @staticmethod
    def _console_float(value: Any) -> float:
        return float(str(value).strip())

    # vvv THOG recover the most recent inline-probe validation-loss triplet in N-1/N/N+1 order for console-only display
    def _latest_plastic_probe_losses(self) -> Optional[Tuple[Optional[float], Optional[float], Optional[float]]]:
        if not bool(getattr(getattr(self, "config", None), "plastic__do_learn_layer_count", False)):
            return None
        for event in reversed(self.events):
            if event.name != "plastic_depth_count_decision":
                continue
            payload = event.payload
            if "previous_active_layers" not in payload:
                return None
            current_count = int(payload["previous_active_layers"])
            losses_by_count: Dict[int, float] = {}
            for item in payload.get("candidates", ()):
                try:
                    count = int(item["active_layers"])
                    loss = item["validation_loss"]
                except (KeyError, TypeError, ValueError):
                    continue
                if loss is None:
                    continue
                losses_by_count[count] = float(loss)
            return tuple(
                losses_by_count.get(current_count + offset)
                for offset in (-1, 0, 1)
            )
        return None
    # ^^^ THOG

    def _prepare_console_progress_payload(self, event: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        values = dict(payload)
        if event == "run_started":
            self._console_previous_completed_updates = int(self.state.completed_updates)
            self._console_previous_training_seconds = 0.0
            self._console_exact_training_seconds = 0.0
            self._console_latest_mean_step_seconds = None
            self._console_previous_reported_training_loss = None
            return values

        if "tok/s" in values:
            values["tok/s"] = f"{self._console_float(values['tok/s']):6.0f}"
        if "consumed_tokens" in values:
            values["consumed_tokens"] = f"{self._console_int(values['consumed_tokens']):11,d}"

        if event == "optimizer_progress":
            completed_updates = self._console_int(values["completed_updates"])
            training_seconds = self._console_exact_training_seconds
            current_training_loss = self._console_float(values["training_loss"])
            if getattr(self, "_console_previous_reported_training_loss", None) is None:
                values["training_loss_delta"] = f"{'n/a':>8}"
            else:
                training_loss_delta = current_training_loss - self._console_previous_reported_training_loss
                values["training_loss_delta"] = f"{training_loss_delta:+8.3f}"
            self._console_previous_reported_training_loss = current_training_loss
            update_delta = completed_updates - self._console_previous_completed_updates
            if update_delta > 0:
                second_delta = training_seconds - self._console_previous_training_seconds
                self._console_latest_mean_step_seconds = max(0.0, second_delta / update_delta)
                self._console_previous_completed_updates = completed_updates
                self._console_previous_training_seconds = training_seconds
        if event in {"optimizer_progress", "evaluation_completed"}:
            values["timestamp"] = _progress_timestamp()
            if self._console_latest_mean_step_seconds is not None:
                values["mean_step_seconds"] = f"{self._console_latest_mean_step_seconds:6.2f}"
            # vvv THOG expose the actual active PLASTIC DEPTH count, probe losses and public sample coordinates without changing ordinary console rows
            if bool(getattr(getattr(self, "config", None), "plastic__enabled", False)):
                lattice = self._plastic_depth_lattice()
                if lattice is None:
                    raise RuntimeError("PLASTIC DEPTH lattice unexpectedly absent while formatting progress")
                values["current_layer_count"] = int(lattice.current_active_layers)
                probe_losses = self._latest_plastic_probe_losses()
                if probe_losses is not None:
                    values["plastic_probe_losses"] = probe_losses
                with torch.no_grad():
                    active_coordinates = (
                        lattice.active_public_coordinates()
                        .detach()
                        .to(device="cpu", dtype=torch.float64)
                    )
                values["depth_sample_points"] = tuple(
                    float(value) for value in active_coordinates.tolist()
                )
            # ^^^ THOG
        return values
    # ^^^ THOG

    # vvv THOG sampled transition values are transient console state and are consumed exactly once
    def _consume_plastic_depth_console_sampled_values(self) -> Optional[Tuple[float, ...]]:
        sampled_values = getattr(
            self,
            "_plastic_depth_pending_console_sampled_values",
            None,
        )
        self._plastic_depth_pending_console_sampled_values = None
        if sampled_values is None:
            return None
        return tuple(float(value) for value in sampled_values)
    # ^^^ THOG

    def _print_progress(self, run_id: str, event: str, **payload: Any) -> None:
        if not self.distributed.is_primary:
            return
        values = Stage6Trainer._prepare_console_progress_payload(self, event, payload)                                                                    # <<< THOG support direct unbound console tests while applying the active class policy
        print(format_progress_line(run_id, event, values), flush=True)                                                                                    # <<< THOG emit compact T/V progress without redundant per-row run_id
        if event == "run_started":
            print(flush=True)                                                                                                                            # <<< THOG separate startup summary from progress rows

    def _before_optimizer_step(self) -> None:
        next_update = self.state.completed_updates + 1
        capture = (
            next_update == 1
            or next_update == self.config.max_updates
            or next_update % self.config.log_interval == 0
        )
        if not capture or not isinstance(self.raw_model, TrainingSheetGPT):
            return
        self.gradient_diagnostics.append(
            {
                "completed_update": next_update,
                "families": gradient_report(self.raw_model),
            }
        )

    def optimizer_batch_trace(self):
        return tuple(
            tuple(int(value) for value in event.payload["starts"])
            for event in self.events
            if event.name == "microbatch"
        )

    def _record_evaluation(
        self,
        *,
        run_id: str,
        evaluation_rows: List[Dict[str, Any]],
        training_seconds: float,
        evaluation_seconds: float,
        wall_started: float,
        tokens_per_update: int,
        session_consumed_tokens: int,
    ) -> float:
        losses, eval_elapsed = self._timed(self.evaluate)
        evaluation_seconds += eval_elapsed
        completed_updates = self.state.completed_updates
        evaluation_rows.append(
            {
                "completed_updates": completed_updates,
                "consumed_tokens": vars(self.batch_source).get('training_tokens_seen', completed_updates * tokens_per_update),
                "session_consumed_tokens": session_consumed_tokens,
                "training_seconds": training_seconds,
                "wall_seconds": time.perf_counter() - wall_started,
                "evaluation_seconds": eval_elapsed,
                **losses,
            }
        )
        self._print_progress(
            run_id,
            "evaluation_completed",
            completed_updates=completed_updates,
            consumed_tokens=vars(self.batch_source).get('training_tokens_seen', completed_updates * tokens_per_update),
            session_consumed_tokens=session_consumed_tokens,
            cumulative_training_seconds=training_seconds,                                                                                               # <<< THOG expose cumulative training time and tok/s on validation rows
            validation_loss=losses["val"],
            training_loss=losses["train"],
        )
        return evaluation_seconds

    def run_pilot(
        self,
        *,
        run_id: str,
        protocol_sha256: str,
        dataset: Dict[str, Any],
        result_path: Union[str, Path],
    ) -> Dict[str, Any]:
        target = Path(result_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tokens_per_update = self.config.batch_size * self.config.gradient_accumulation_steps * self.config.block_size
        starting_consumed_tokens = vars(self.batch_source).get('training_tokens_seen', 0)
        starting_completed_updates = self.state.completed_updates                                                                                        # <<< THOG anchor resumed-session timing before the first update in this process
        training_seconds = 0.0
        evaluation_seconds = 0.0
        checkpoint_seconds = 0.0
        update_rows: List[Dict[str, Any]] = []
        evaluation_rows: List[Dict[str, Any]] = []
        wall_started = time.perf_counter()
        max_wall_seconds = _max_wall_seconds(int(self.config.max_wall_minutes))                                                                           # <<< THOG stop equal-time geometry screens before starting an update after the budget expires
        stop_reason = "max_updates"
        self._print_progress(
            run_id,
            "run_started",
            max_updates=self.config.max_updates,
            max_wall_minutes=self.config.max_wall_minutes,
            tokens_per_update=tokens_per_update,
        )

        if self.config.eval_interval > 0 and self.state.completed_updates == 0 and _initial_eval_enabled():
            evaluation_seconds = self._record_evaluation(
                run_id=run_id,
                evaluation_rows=evaluation_rows,
                training_seconds=0.0,
                evaluation_seconds=evaluation_seconds,
                wall_started=wall_started,
                tokens_per_update=tokens_per_update,
                session_consumed_tokens=0,
            )

        while self.state.completed_updates < self.config.max_updates:
            if _wall_limit_reached(wall_started, max_wall_seconds):
                stop_reason = "max_wall_minutes"
                self._print_progress(
                    run_id,
                    "wall_time_limit_reached",
                    completed_updates=self.state.completed_updates,
                    cumulative_wall_seconds=time.perf_counter() - wall_started,
                    max_wall_minutes=self.config.max_wall_minutes,
                )
                break
            metrics, elapsed = self._timed(self.train_one_update)
            training_seconds += elapsed
            completed_updates = self.state.completed_updates
            current_session_consumed_tokens = vars(self.batch_source).get('training_tokens_seen', 0) - starting_consumed_tokens                 # <<< THOG separate lifetime token accounting from tokens processed since this resume/start
            update_rows.append(
                {
                    **metrics,
                    "update_seconds": elapsed,
                    "cumulative_training_seconds": training_seconds,
                    "cumulative_wall_seconds": time.perf_counter() - wall_started,
                    "consumed_tokens": vars(self.batch_source).get('training_tokens_seen', completed_updates * tokens_per_update),
                    "session_consumed_tokens": current_session_consumed_tokens,
                }
            )
            # report_update = completed_updates == 1 or completed_updates == self.config.max_updates or completed_updates % self.config.log_interval == 0
            # vvv THOG count transitions force their ordinary optimizer row and consume sampled values without creating another line
            sampled_values = self._consume_plastic_depth_console_sampled_values()
            pause_path = os.environ.get("INSTRA_PAUSE")
            pausing = (pause_path and completed_updates < self.config.max_updates
                       and self.distributed.world_size == 1 and os.path.isfile(pause_path))
            report_update = pausing or _optimizer_progress_due(
                completed_updates=completed_updates,
                max_updates=self.config.max_updates,
                log_interval=self.config.log_interval,
                sampled_values=sampled_values,
            )
            # vvv THOG linear heatmap mode emits one progress/W&B opportunity for every probe, even between ordinary log intervals
            report_update = report_update or _linear_heatmap_probe_progress_due(
                config=self.config,
                completed_updates=completed_updates,
                probe_update=getattr(self, "_depth_probe_optimizer_update", None),
            )
            # ^^^ THOG
            # vvv THOG sampling chaos bump entry and exact restoration always receive a visible optimizer row
            report_update = report_update or bool(
                metrics.get("chaos_bump__sampling__transition")
            )
            # ^^^ THOG
            if report_update:
                # self._print_progress(
                #     run_id,
                #     "optimizer_progress",
                #     completed_updates=completed_updates,
                #     consumed_tokens=vars(self.batch_source).get('training_tokens_seen', completed_updates * tokens_per_update),
                #     session_consumed_tokens=current_session_consumed_tokens,
                #     training_loss=metrics["training_loss"],
                #     learning_rate=metrics["learning_rate"],
                #     gradient_norm=metrics["gradient_norm"],
                #     cumulative_training_seconds=training_seconds,
                # )
                progress_payload = {
                    "completed_updates": completed_updates,
                    "consumed_tokens": vars(self.batch_source).get('training_tokens_seen', completed_updates * tokens_per_update),
                    "session_consumed_tokens": current_session_consumed_tokens,
                    "training_loss": metrics["training_loss"],
                    "learning_rate": metrics["learning_rate"],
                    "gradient_norm": metrics["gradient_norm"],
                    "cumulative_training_seconds": training_seconds,
                }
                if sampled_values is not None:
                    progress_payload["sampled_values"] = sampled_values
                # vvv THOG every premat run persists aggregate evidence; Instra additionally retains the detailed live snapshot
                if getattr(self.config, "premat", "disabled") == "enabled":
                    premat_reporter = getattr(self.raw_model, "premat_report", None)
                    if callable(premat_reporter):
                        premat_snapshot = premat_reporter()
                        if premat_snapshot is not None:
                            progress_payload["premat"] = premat_snapshot
                # ^^^ THOG
                self._print_progress(
                    run_id,
                    "optimizer_progress",
                    **progress_payload,
                )
            # ^^^ THOG
            if self.config.eval_interval > 0 and completed_updates % self.config.eval_interval == 0:
                evaluation_seconds = self._record_evaluation(
                    run_id=run_id,
                    evaluation_rows=evaluation_rows,
                    training_seconds=training_seconds,
                    evaluation_seconds=evaluation_seconds,
                    wall_started=wall_started,
                    tokens_per_update=tokens_per_update,
                    session_consumed_tokens=current_session_consumed_tokens,
                )
            if pausing:
                from instra_recovery import pause_checkpoint
                if pause_checkpoint(pause_path, completed_updates,
                                    lambda: self.save_checkpoint(Path(self.config.out_dir) / "ckpt.pt")):
                    return {"paused": True}
            elif self.config.checkpoint_interval > 0 and completed_updates % self.config.checkpoint_interval == 0:
                _, save_elapsed = self._timed(lambda: self.save_checkpoint(Path(self.config.out_dir) / "ckpt.pt"))
                checkpoint_seconds += save_elapsed

        final_session_consumed_tokens = vars(self.batch_source).get('training_tokens_seen', 0) - starting_consumed_tokens             # <<< THOG final session token count is independent of lifetime completed updates
        if self.config.eval_interval > 0 and (not evaluation_rows or evaluation_rows[-1]["completed_updates"] != self.state.completed_updates):
            evaluation_seconds = self._record_evaluation(
                run_id=run_id,
                evaluation_rows=evaluation_rows,
                training_seconds=training_seconds,
                evaluation_seconds=evaluation_seconds,
                wall_started=wall_started,
                tokens_per_update=tokens_per_update,
                session_consumed_tokens=final_session_consumed_tokens,
            )

        checkpoint_path = Path(self.config.out_dir) / "ckpt.pt"
        self._print_progress(run_id, "final_checkpoint_started", completed_updates=self.state.completed_updates)
        _, final_checkpoint_seconds = self._timed(lambda: self.save_checkpoint(checkpoint_path))
        checkpoint_seconds += final_checkpoint_seconds
        wall_seconds = time.perf_counter() - wall_started

        diagnostics: Optional[Dict[str, Any]] = None
        premat_diagnostics: Optional[Dict[str, Any]] = None
        if isinstance(self.raw_model, TrainingSheetGPT):
            diagnostics = stage6_sheet_diagnostics(self.raw_model)
            premat_reporter = getattr(self.raw_model, "premat_report", None)
            if callable(premat_reporter):
                premat_diagnostics = premat_reporter()

        optimizer_trace = self.optimizer_batch_trace()
        train_stream_trace = self.batch_source.training_trace()
        validation_trace = self.batch_source.validation_trace()
        optimizer_trace_sha256 = trace_digest(optimizer_trace)
        result: Dict[str, Any] = {
            "stage": 6,
            "suite": "controlled_pilot_run",
            "status": "completed",
            "run_id": run_id,
            "protocol_sha256": protocol_sha256,
            "dataset": dataset,
            # vvv THOG preserve the pre-PLASTIC result configuration serialization for source history
            # "training_config": asdict(self.config),
            "training_config": self.config.persistent_dict(),
            # ^^^ THOG
            "parameter_report": self.parameter_report,
            "distributed": self.distributed.report(),
            "hardware": {
                "device": str(self.device),
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "cuda_device_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                "cuda_total_memory_bytes": int(torch.cuda.get_device_properties(self.device).total_memory) if self.device.type == "cuda" else None,
            },
            "budget": {
                "completed_updates": self.state.completed_updates,
                "tokens_per_update": tokens_per_update,
                "consumed_tokens": vars(self.batch_source).get('training_tokens_seen', self.state.completed_updates * tokens_per_update),
                "stop_reason": stop_reason,
                "max_wall_minutes": self.config.max_wall_minutes,
                "session_completed_updates": self.state.completed_updates - starting_completed_updates,
                "session_consumed_tokens": final_session_consumed_tokens,
            },
            "timing": {
                "training_seconds": training_seconds,
                "evaluation_seconds": evaluation_seconds,
                "checkpoint_seconds": checkpoint_seconds,
                "wall_seconds": wall_seconds,
                "max_wall_seconds": max_wall_seconds,
                "tokens_per_training_second": final_session_consumed_tokens / training_seconds if training_seconds > 0.0 else 0.0,
            },
            "updates": update_rows,
            "evaluations": evaluation_rows,
            "trace": {
                "training_sha256": optimizer_trace_sha256,
                "training_starts": optimizer_trace,
                "optimizer_training_sha256": optimizer_trace_sha256,
                "optimizer_training_starts": optimizer_trace,
                "train_stream_sha256": trace_digest(train_stream_trace),
                "train_stream_starts": train_stream_trace,
                "validation_sha256": trace_digest(validation_trace),
                "validation_starts": validation_trace,
                "all_sha256": self.batch_source.trace_digest("all"),
            },
            "memory": self.memory_telemetry.report(),
            "gradient_diagnostics": self.gradient_diagnostics,
            "sheet_diagnostics": diagnostics,
            "checkpoint": {"path": str(checkpoint_path), "bytes": checkpoint_path.stat().st_size},
        }
        if premat_diagnostics is not None:
            result["premat"] = premat_diagnostics
        finite_values = [training_seconds, evaluation_seconds, checkpoint_seconds, wall_seconds]
        if not all(math.isfinite(value) and value >= 0.0 for value in finite_values):
            raise FloatingPointError("non-finite Stage 6 timing evidence")
        if self.distributed.is_primary:
            target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.distributed.barrier()
        final_validation_loss = evaluation_rows[-1]["val"] if evaluation_rows else None
        self._print_progress(
            run_id,
            "run_completed",
            completed_updates=self.state.completed_updates,
            consumed_tokens=vars(self.batch_source).get('training_tokens_seen', self.state.completed_updates * tokens_per_update),
            session_consumed_tokens=final_session_consumed_tokens,
            final_validation_loss=final_validation_loss,
            training_seconds=training_seconds,
            checkpoint_bytes=checkpoint_path.stat().st_size,
        )
        return result


__all__ = ["Stage6Trainer", "format_progress_line", "trace_digest"]
# ^^^ THOG
# vvv THOG preserved superseded source lines for exact history audit
# return f"{value}s"
# fields.append(_progress_elapsed_seconds(payload[key]))
# values = self._prepare_console_progress_payload(event, payload)                                                                                   # <<< THOG add timestamp, exact mean step duration and compact number formatting before rendering
# ^^^ THOG

# vvv THOG exact retired progress-call lines preserved for source-history audit
# from typing import Any, Dict, List, Optional, Union
# training_loss=metrics["training_loss"],
# learning_rate=metrics["learning_rate"],
# gradient_norm=metrics["gradient_norm"],
# cumulative_training_seconds=training_seconds,
# ^^^ THOG
