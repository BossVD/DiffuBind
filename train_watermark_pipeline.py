"""Run Warmup -> Balance -> Full by step budget, then open-ended Stage 2.

Invoke with the wadiff environment's Python. Child trainers use the same Python.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
import yaml

from train_watermark_diffusion import load_config


PHASES = ("warmup", "balance", "full", "stage2")
ROOT = Path(__file__).resolve().parent


def build_plan(stage1, stage2, steps):
    if steps <= 0:
        raise ValueError("--steps-per-phase must be positive")
    if set(stage1.get("train", {}).get("stages", {})) != set(PHASES[:3]):
        raise ValueError("Stage 1 must define warmup, balance and full in train.stages")
    if not stage2.get("joint_training", {}).get("enabled", False):
        raise ValueError("Stage 2 must enable joint_training")
    if stage1["model"] != stage2["model"]:
        # The existing Stage 2 changes the gate floor, not the architecture.
        first, second = copy.deepcopy(stage1["model"]), copy.deepcopy(stage2["model"])
        first.pop("wm_map_flat_floor", None)
        second.pop("wm_map_flat_floor", None)
        if first != second:
            raise ValueError("Stage 1 and Stage 2 model configurations must match")
    if stage1.get("decoder") != stage2.get("decoder"):
        raise ValueError("Stage 1 and Stage 2 decoder configurations must match")
    for key in ("image_size", "watermark_length"):
        if stage1["data"][key] != stage2["data"][key]:
            raise ValueError(f"Stage 1 and Stage 2 data.{key} must match")
    # Prevent accidentally reintroducing an ablated component in Stage 2.
    for key in ("residual_constraint", "region_guidance"):
        flags = [stage1["train"].get(key, {}).get("enabled", False)]
        flags += [stage1["train"]["stages"][p].get(key, stage1["train"].get(key, {})).get("enabled", False) for p in PHASES[:3]]
        flags.append(stage2["train"].get(key, {}).get("enabled", False))
        if len(set(flags)) != 1:
            raise ValueError(f"{key}.enabled must agree across all pipeline phases")
    signature = hashlib.sha256(json.dumps(
        [stage1, stage2, steps], sort_keys=True, ensure_ascii=False
    ).encode("utf-8")).hexdigest()
    plan = []
    for phase in PHASES:
        cfg = copy.deepcopy(stage2 if phase == "stage2" else stage1)
        for key in ("_resume_path", "_init_from_path"):
            cfg.pop(key, None)
        cfg["train"].pop("stage_schedule", None)
        cfg["train"]["epochs"] = None
        cfg["train"]["max_steps"] = 0 if phase == "stage2" else steps
        cfg["train"]["save_interval"] = 1
        if phase != "stage2":
            cfg["train"]["stage"] = phase
        output = cfg["output"]
        checkpoint_root = Path(output["checkpoint_dir"])
        output["checkpoint_dir"] = str((checkpoint_root if phase == "stage2" else checkpoint_root / phase).resolve())
        for key, folder in (("log_dir", "logs"), ("sample_dir", "sample")):
            stage_root = Path(output[key]).parent
            phase_root = stage_root if phase == "stage2" else stage_root / phase
            output[key] = str((phase_root / folder).resolve())
        output["log_subdir"] = ""
        cfg["pipeline"] = {"signature": signature, "phase": phase}
        plan.append((phase, cfg))
    return plan


def read_progress(path, cfg):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("config", {}).get("pipeline") != cfg["pipeline"]:
        raise ValueError(f"Checkpoint belongs to another pipeline/configuration: {path}")
    return int(checkpoint["global_step"])


def checkpoint_directories(phase, cfg):
    """Prefer the simplified layout, with read-only fallback to old runs."""
    directory = Path(cfg["output"]["checkpoint_dir"])
    stage_root = directory if phase == "stage2" else directory.parent
    return directory, stage_root / "pipeline" / phase


def find_checkpoint(phase, cfg, name):
    return next((directory / name for directory in checkpoint_directories(phase, cfg)
                 if (directory / name).is_file()), None)


def run_pipeline(plan, continue_run=False, dry_run=False):
    # Preflight all destinations before starting any expensive training.
    for phase, cfg in plan:
        directories = checkpoint_directories(phase, cfg)
        if not dry_run and not continue_run:
            for directory in directories:
                if directory.exists() and any(directory.iterdir()):
                    raise FileExistsError(f"Existing run at {directory}; use --continue to continue it")
        if not dry_run and continue_run:
            for name in ("latest.pt", "final.pt"):
                for directory in directories:
                    candidate = directory / name
                    if candidate.is_file():
                        read_progress(candidate, cfg)
    previous = None
    for phase, cfg in plan:
        directory = Path(cfg["output"]["checkpoint_dir"])
        final = directory / "final.pt"
        config_path = directory / "config.yaml"
        print(f"[Pipeline] {phase}: max_steps={cfg['train']['max_steps'] or 'unlimited'}, epochs=unlimited", flush=True)
        print(f"  checkpoint_dir={directory}", flush=True)
        completed = find_checkpoint(phase, cfg, "final.pt") if continue_run else None
        if completed and not dry_run and phase != "stage2":
            if read_progress(completed, cfg) != cfg["train"]["max_steps"]:
                raise ValueError(f"Completed checkpoint has unexpected step count: {completed}")
            print(f"  already complete; using {completed}", flush=True)
            previous = completed
            continue
        resume = find_checkpoint(phase, cfg, "latest.pt") if continue_run else None
        # A crash after validation but before final.pt can leave a completed latest.pt.
        if resume and not dry_run and phase != "stage2" and read_progress(resume, cfg) == cfg["train"]["max_steps"]:
            previous = resume
            print(f"  step budget already complete; using {resume}", flush=True)
            continue
        command = [sys.executable, str(ROOT / "train_watermark_diffusion.py"), "--config", str(config_path)]
        if resume:
            command += ["--resume", str(resume)]
        elif previous is not None:
            command += ["--init_from", str(previous)]
        print(f"  command={subprocess.list2cmdline(command)}", flush=True)
        if not dry_run:
            directory.mkdir(parents=True, exist_ok=True)
            config_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            subprocess.run(command, cwd=ROOT, check=True)
            if phase != "stage2":
                if not final.is_file() or read_progress(final, cfg) != cfg["train"]["max_steps"]:
                    raise RuntimeError(f"{phase} did not finish its exact step budget; refusing to advance")
        previous = final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-config", required=True)
    parser.add_argument("--stage2-config", required=True)
    parser.add_argument("--steps-per-phase", type=int, default=10000)
    parser.add_argument("--continue", dest="continue_run", action="store_true", help="Skip finished phases and resume the current phase's latest.pt")
    parser.add_argument("--dry-run", action="store_true", help="Print all phases/commands without creating files or starting training")
    args = parser.parse_args()
    # Resolve both source paths first, then use project-relative output/data paths.
    stage1_path, stage2_path = Path(args.stage1_config).resolve(), Path(args.stage2_config).resolve()
    import os
    os.chdir(ROOT)
    try:
        plan = build_plan(load_config(str(stage1_path)), load_config(str(stage2_path)), args.steps_per_phase)
        run_pipeline(plan, args.continue_run, args.dry_run)
    except KeyboardInterrupt:
        print("\n[Pipeline] Stopped. No next phase will start. Rerun with --continue to resume latest.pt.", flush=True)
        return 130
    except (ValueError, FileExistsError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"[Pipeline] {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
