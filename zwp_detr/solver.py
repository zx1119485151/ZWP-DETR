from __future__ import annotations

import copy
import datetime
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any

import numpy as np
import torch

from engine.misc import dist_utils
from engine.optim.lr_scheduler import FlatCosineLRScheduler
from engine.solver._solver import BaseSolver
from engine.solver.det_engine import evaluate, train_one_epoch

PROTOCOL_VERSION = "letterbox_continuous_v1"
_COMPONENTS = ("model", "criterion", "postprocessor", "optimizer", "lr_scheduler",
               "lr_warmup_scheduler", "ema", "scaler")

def capture_rng_state() -> dict[str, Any]:

    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": {"name": name, "keys": torch.tensor(keys.astype(np.int64)),
                      "pos": int(pos), "has_gauss": int(has_gauss), "cached_gaussian": float(cached)},
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng_state(state: dict[str, Any]) -> None:
    cuda_states = state["torch_cuda"]
    if len(cuda_states) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError("Resume CUDA RNG device count differs from checkpoint")
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value["name"], value["keys"].cpu().numpy().astype(np.uint32),
                         value["pos"], value["has_gauss"], value["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if cuda_states:
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])

def validate_checkpoint(state: Any) -> None:

    required = {"protocol_version", "last_epoch", "evaluated_epoch", "stage", "stage_transition_epoch",
                "best", "rng_state", "scheduler_config", "ema_runtime", *_COMPONENTS}
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Incomplete ZWP-DETR checkpoint; required keys: " + ", ".join(sorted(required)))
    if state["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Resume requires protocol_version=" + PROTOCOL_VERSION)
    epoch = state["last_epoch"]
    if type(epoch) is not int or epoch < 0 or state["evaluated_epoch"] != epoch:
        raise ValueError("ZWP-DETR checkpoint must identify its completed, evaluated epoch")
    transition = state["stage_transition_epoch"]
    if type(transition) is not int or transition < 0 or state["stage"] != (1 if epoch < transition else 2):
        raise ValueError("Invalid ZWP-DETR stage metadata")
    if not isinstance(state["scheduler_config"], dict) or not {"type", "steps_per_epoch", "epoches", "lr_gamma", "warmup_iter", "flat_epoch", "no_aug_epoch"}.issubset(state["scheduler_config"]):
        raise ValueError("Missing ZWP-DETR scheduler reconstruction metadata")
    for name in _COMPONENTS:
        if state[name] is not None and not isinstance(state[name], dict):
            raise ValueError(f"Invalid {name} state dictionary")
    if not state["model"] or not state["optimizer"] or not {"param_groups", "state"}.issubset(state["optimizer"]):
        raise ValueError("ZWP-DETR resume requires full model and optimizer states")
    if state["ema"] is not None:
        if not {"module", "updates"}.issubset(state["ema"]) or not isinstance(state["ema_runtime"], dict):
            raise ValueError("Incomplete ZWP-DETR EMA state")
        if not {"decay", "warmups", "start", "before_start"}.issubset(state["ema_runtime"]):
            raise ValueError("Incomplete ZWP-DETR EMA runtime state")
    elif state["ema_runtime"] is not None:
        raise ValueError("Unexpected EMA runtime state")
    best = state["best"]
    if not isinstance(best, dict) or set(best) != {"global", "stage1", "stage2"}:
        raise ValueError("Missing ZWP-DETR global/stage best tracking")
    for key, value in best.items():
        if not isinstance(value, dict) or not {"epoch", "ap", "metrics"}.issubset(value):
            raise ValueError(f"Incomplete {key} best metadata")
        best_epoch = value["epoch"]
        if type(best_epoch) is not int or not -1 <= best_epoch <= epoch:
            raise ValueError(f"Invalid {key} best epoch")
        if best_epoch == -1:
            if key == "global" or value["ap"] is not None or value["metrics"]:
                raise ValueError(f"Invalid unevaluated {key} best metadata")
        else:
            if not isinstance(value["ap"], (float, int)) or not math.isfinite(value["ap"]):
                raise ValueError(f"Invalid {key} best AP")
            metrics = value["metrics"]
            if not isinstance(metrics, dict) or not metrics.get("coco_eval_bbox") or metrics["coco_eval_bbox"][0] != value["ap"]:
                raise ValueError(f"Invalid {key} best metrics")
            if key == "stage1" and best_epoch >= transition or key == "stage2" and best_epoch < transition:
                raise ValueError(f"Invalid {key} best stage")
    if best["stage2" if epoch >= transition else "stage1"]["epoch"] < 0:
        raise ValueError("Evaluated stage best is missing")
    stage_aps = [value["ap"] for key, value in best.items() if key != "global" and value["ap"] is not None]
    if best["global"]["ap"] != max(stage_aps):
        raise ValueError("Global best does not match stage bests")
    rng = state["rng_state"]
    if not isinstance(rng, dict) or not {"python", "numpy", "torch_cpu", "torch_cuda"}.issubset(rng):
        raise ValueError("Incomplete ZWP-DETR RNG state")
    if not isinstance(rng["numpy"], dict) or not {"name", "keys", "pos", "has_gauss", "cached_gaussian"}.issubset(rng["numpy"]):
        raise ValueError("Incomplete NumPy RNG state")
    if not isinstance(rng["torch_cpu"], torch.Tensor) or not isinstance(rng["numpy"]["keys"], torch.Tensor):
        raise ValueError("Invalid ZWP-DETR RNG tensors")
    if not isinstance(rng["torch_cuda"], list) or any(not isinstance(item, torch.Tensor) for item in rng["torch_cuda"]):
        raise ValueError("Invalid CUDA RNG states")

def atomic_save(state: dict[str, Any], path: Path) -> None:

    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(state, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

class ZWPDetSolver(BaseSolver):

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self.best = {key: {"epoch": -1, "ap": None, "metrics": {}}
                     for key in ("global", "stage1", "stage2")}
        self.self_lr_scheduler = getattr(cfg, "lrsheduler", None) is not None

    def _single_process(self) -> None:
        if dist_utils.get_world_size() != 1:
            raise ValueError("ZWPDetSolver supports only one process/GPU")
        if isinstance(getattr(self, "model", None), torch.nn.DataParallel):
            raise ValueError("ZWPDetSolver does not support DataParallel")

    def _scheduler_config(self) -> dict[str, Any]:
        args = self.cfg
        return {"type": getattr(args, "lrsheduler", None), "steps_per_epoch": len(self.train_dataloader),
                **{name: getattr(args, name, None) for name in
                   ("epoches", "lr_gamma", "warmup_iter", "flat_epoch", "no_aug_epoch")}}

    def train(self) -> None:
        self._single_process()

        super().train()
        self._single_process()
        self._epoch_lr_scheduler = self.lr_scheduler
        if self.self_lr_scheduler:
            args = self.cfg
            self.lr_scheduler = FlatCosineLRScheduler(
                self.optimizer, args.lr_gamma, len(self.train_dataloader), total_epochs=args.epoches,
                warmup_iter=args.warmup_iter, flat_epochs=args.flat_epoch, no_aug_epochs=args.no_aug_epoch)
            if args.warmup_iter == 0:

                schedule = self.lr_scheduler.lr_func
                self.lr_scheduler.lr_func = lambda step, initial, minimum: (
                    initial if step == 0 else schedule(step, initial, minimum))

    def state_dict(self) -> dict[str, Any]:
        state = {"protocol_version": PROTOCOL_VERSION, "date": datetime.datetime.now().isoformat(),
                 "last_epoch": self.last_epoch, "evaluated_epoch": self.last_epoch,
                 "stage_transition_epoch": int(self.train_dataloader.collate_fn.stop_epoch),
                 "stage": 1 if self.last_epoch < self.train_dataloader.collate_fn.stop_epoch else 2,
                 "best": copy.deepcopy(self.best), "rng_state": capture_rng_state(),
                 "scheduler_config": self._scheduler_config(), "ema_runtime": None}
        for name in _COMPONENTS:
            value = getattr(self, name, None)
            if name == "lr_scheduler":
                value = getattr(self, "_epoch_lr_scheduler", value)
            state[name] = dist_utils.de_parallel(value).state_dict() if hasattr(value, "state_dict") else None
        if self.ema is not None:
            state["ema_runtime"] = {name: getattr(self.ema, name)
                                    for name in ("decay", "warmups", "start", "before_start")}
        validate_checkpoint(state)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        validate_checkpoint(state)
        training = hasattr(self, "optimizer")
        if training:
            if state["scheduler_config"] != self._scheduler_config():
                raise ValueError("Resume scheduler configuration differs from checkpoint")
            if state["stage_transition_epoch"] != self.train_dataloader.collate_fn.stop_epoch:
                raise ValueError("Resume data-policy transition differs from checkpoint")
        for name in _COMPONENTS:
            value = getattr(self, name, None)
            if name == "lr_scheduler":
                value = getattr(self, "_epoch_lr_scheduler", value)
            if not training and name in ("optimizer", "lr_scheduler", "lr_warmup_scheduler"):
                continue
            can_load = hasattr(value, "load_state_dict")
            if can_load != (state[name] is not None):
                raise ValueError(f"Resume {name} availability differs from checkpoint")
            if can_load:
                dist_utils.de_parallel(value).load_state_dict(state[name])
        if self.ema is not None:
            for name, value in state["ema_runtime"].items():
                if name != "before_start" and getattr(self.ema, name) != value:
                    raise ValueError(f"Resume EMA {name} differs from checkpoint")
            self.ema.before_start = state["ema_runtime"]["before_start"]
        self.last_epoch = state["last_epoch"]
        self.best = copy.deepcopy(state["best"])

        restore_rng_state(state["rng_state"])

    def load_resume_state(self, path: str) -> None:
        self.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def fit(self) -> None:
        self.train()
        args = self.cfg
        frequency = getattr(args, "checkpoint_freq", 20)
        if type(frequency) is not int or frequency < 1:
            raise ValueError("checkpoint_freq must be a positive integer")
        n_parameters = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        started = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):

            self.train_dataloader.set_epoch(epoch)
            train_stats, _ = train_one_epoch(
                self.self_lr_scheduler, self.lr_scheduler, self.model, self.criterion,
                self.train_dataloader, self.optimizer, self.device, epoch,
                max_norm=args.clip_max_norm, print_freq=args.print_freq, ema=self.ema,
                scaler=self.scaler, lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer, teacher_model=self.teacher_model)
            if not self.self_lr_scheduler and self.lr_scheduler is not None:
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()
            module = self.ema.module if self.ema is not None else self.model
            test_stats, _ = evaluate(module, self.criterion, self.postprocessor,
                                     self.val_dataloader, self.evaluator, self.device)
            ap = float(test_stats["coco_eval_bbox"][0])
            if not math.isfinite(ap):
                raise ValueError(f"Nonfinite validation AP at epoch {epoch}")
            stage = 1 if epoch < self.train_dataloader.collate_fn.stop_epoch else 2
            self.last_epoch = epoch
            improved = []
            for key in ("global", f"stage{stage}"):
                if self.best[key]["ap"] is None or ap > self.best[key]["ap"]:
                    self.best[key] = {"epoch": epoch, "ap": ap, "metrics": copy.deepcopy(test_stats)}
                    improved.append(key)
            log_stats = {**{f"train_{key}": value for key, value in train_stats.items()},
                         **{f"test_{key}": value for key, value in test_stats.items()},
                         "epoch": epoch, "evaluated_epoch": epoch, "stage": stage,
                         "n_parameters": n_parameters, "best_epoch": self.best["global"]["epoch"],
                         "best_ap": self.best["global"]["ap"]}
            if self.writer:
                for key, values in test_stats.items():
                    for index, value in enumerate(values):
                        self.writer.add_scalar(f"Test/{key}_{index}", value, epoch)

            state = self.state_dict()
            atomic_save(state, self.output_dir / "last.pth")
            for key in improved:
                filename = "best.pth" if key == "global" else f"best_stg{stage}.pth"
                atomic_save(state, self.output_dir / filename)
            if (epoch + 1) % frequency == 0:
                atomic_save(state, self.output_dir / f"checkpoint{epoch:04}.pth")
            with (self.output_dir / "log.txt").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(log_stats, allow_nan=False) + "\n")
            print(f"ZWP-DETR epoch={epoch} stage={stage} AP={ap:.6f} best={self.best['global']}", flush=True)
        print("Training time " + str(datetime.timedelta(seconds=int(time.time() - started))))

    def val(self) -> dict[str, Any]:
        self._single_process()
        self.eval()
        module = self.ema.module if self.ema is not None else self.model
        test_stats, _ = evaluate(module, self.criterion, self.postprocessor,
                                 self.val_dataloader, self.evaluator, self.device)
        return test_stats
