"""Differentiable digital attacks and fixed, real-JPEG validation.

All image operations consume/return floating RGB tensors in [0, 1]. This module
is deliberately independent of the screen simulation factory and the existing
offline digital-attack evaluation scripts.
"""

import csv
import io
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF


ATTACKS = ("jpeg", "resize", "gaussian_blur", "gaussian_noise", "random_crop", "color")
RANGES = {
    "jpeg": ("quality_range", (50.0, 95.0), 1.0, 100.0),
    "resize": ("scale_range", (0.5, 1.0), 0.01, 1.0),
    "gaussian_blur": ("sigma_range", (0.3, 1.5), 0.001, 10.0),
    "gaussian_noise": ("std_range", (0.005, 0.03), 0.0, 1.0),
    "random_crop": ("area_range", (0.75, 1.0), 0.01, 1.0),
}
DEFAULT_PRESETS = {
    "jpeg": [90, 70, 50], "resize": [0.75, 0.5, 0.25],
    "gaussian_blur": [0.5, 1.0, 1.5], "gaussian_noise": [0.01, 0.03, 0.05],
    "random_crop": [0.9, 0.75, 0.5],
    "brightness": [0.8, 1.2], "contrast": [0.8, 1.2], "saturation": [0.8, 1.2],
}


def _range(values, name, lower, upper):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"{name} must contain [minimum, maximum]")
    lo, hi = map(float, values)
    if not all(math.isfinite(v) for v in (lo, hi)) or not lower <= lo <= hi <= upper:
        raise ValueError(f"{name} must satisfy {lower} <= minimum <= maximum <= {upper}")
    return lo, hi


def get_digital_attack_state(config, stage, stage_step):
    """Resolve manual/automatic stage-local ramps; absent config is a no-op."""
    settings = config.get("digital_attacks", {})
    if not isinstance(settings, dict):
        raise TypeError("digital_attacks must be a mapping")
    enabled = settings.get("enabled", False)
    if type(enabled) is not bool:
        raise TypeError("digital_attacks.enabled must be boolean")
    stages = settings.get("stages", {})
    if not isinstance(stages, dict):
        raise TypeError("digital_attacks.stages must be a mapping")
    # A configured stage map is an allowlist, keeping unrelated stages disabled.
    phase = stages.get(stage, {})
    if not isinstance(phase, dict):
        raise TypeError("Each digital attack stage must be a mapping")
    phase = dict(settings, **phase)
    phase_enabled = phase.get("enabled", True)
    if type(phase_enabled) is not bool:
        raise TypeError("digital attack stage enabled must be boolean")
    state = {
        "enabled": enabled and phase_enabled and (not stages or stage in stages),
        "apply_prob": float(phase.get("apply_prob", settings.get("apply_prob", 1.0))),
        "loss_weight": float(phase.get("loss_weight", settings.get("loss_weight", 1.0))),
    }
    ramp_steps = int(phase.get("ramp_steps", 0))
    start = float(phase.get("start_strength", 1.0))
    end = float(phase.get("end_strength", 1.0))
    if ramp_steps < 0 or not 0.0 <= start <= end <= 1.0:
        raise ValueError("digital attack strength must satisfy 0 <= start <= end <= 1")
    if not 0 <= state["apply_prob"] <= 1 or not math.isfinite(state["loss_weight"]) or state["loss_weight"] < 0:
        raise ValueError("Invalid digital apply_prob or loss_weight")
    progress = min(max(int(stage_step), 0) / ramp_steps, 1.0) if ramp_steps else 1.0
    # Existing Stage-1 configs keep fixed probability/weight; new configs may
    # ramp all three independently of the screen curriculum.
    for key, lower, upper in (("apply_prob", 0.0, 1.0), ("loss_weight", 0.0, float('inf'))):
        first = float(phase.get('start_' + key, state[key]))
        last = float(phase.get('end_' + key, state[key]))
        if not all(math.isfinite(value) and lower <= value <= upper for value in (first, last)):
            raise ValueError(f'Invalid digital attack {key} ramp')
        state[key] = first + (last - first) * progress
    state["strength"] = start + (end - start) * progress
    return state


def build_digital_attack_layer(config):
    settings = config.get("digital_attacks", {})
    # Validate even the disabled state without constructing/importing JPEG code.
    get_digital_attack_state(config, str(config.get("train", {}).get("stage", "")), 0)
    if not settings.get("enabled", False):
        return None
    if str(config.get("noise_layer", {}).get("type", "none")).lower() != "none":
        from joint_training import get_joint_training_settings
        if not get_joint_training_settings(config)['enabled']:
            raise ValueError("Digital attacks with screen simulation require joint_training.enabled=true")
        if not get_digital_attack_state(config, str(config['train'].get('stage', '')), 0)['enabled']:
            raise ValueError('Joint training requires an enabled digital stage, including baseline validation')
    for stage in settings.get("stages", {}):
        get_digital_attack_state(config, stage, 0)
    return DigitalTrainingAttacks(settings)


class DigitalTrainingAttacks:
    def __init__(self, settings):
        from kornia.enhance import jpeg_codec_differentiable
        from kornia.filters import gaussian_blur2d

        self.jpeg = jpeg_codec_differentiable
        self.blur = gaussian_blur2d
        self.ranges = {}
        for family, (key, default, lower, upper) in RANGES.items():
            self.ranges[family] = _range(settings.get(family, {}).get(key, default), family, lower, upper)
        for operation in ("brightness", "contrast", "saturation"):
            self.ranges[operation] = _range(
                settings.get("color", {}).get(f"{operation}_range", [0.8, 1.2]), operation, 0.0, 3.0
            )
        self.validation = settings.get("validation", {})
        self.max_batches = int(self.validation.get("max_batches", 8))
        if self.max_batches < 0:
            raise ValueError("digital validation.max_batches must be >= 0 (0 means all)")
        self.presets = []
        presets = self.validation.get("presets", DEFAULT_PRESETS)
        if not isinstance(presets, dict) or not presets:
            raise ValueError("digital validation.presets must be a non-empty mapping")
        for family, values in presets.items():
            if family not in DEFAULT_PRESETS or not isinstance(values, list) or not values:
                raise ValueError(f"Invalid digital validation preset: {family}")
            lower, upper = RANGES[family][2:] if family in RANGES else (0.0, 3.0)
            for value in values:
                value = float(value)
                _range([value, value], family, lower, upper)
                name = f"{family}_{value:g}"
                if any(item[0] == name for item in self.presets):
                    raise ValueError(f"Duplicate digital validation preset: {name}")
                self.presets.append((name, family, value))

    def apply(self, image, family, strength=1.0, value=None, real_jpeg=False):
        """Random per-image parameters; crop keeps aspect ratio and area semantics."""
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("Expected floating RGB tensor [B,3,H,W]")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Digital attack strength must be in [0,1]")
        if family not in ATTACKS and family not in ("brightness", "contrast", "saturation"):
            raise ValueError(f"Unknown digital attack: {family}")
        image = image.float()
        if strength == 0:
            return image.clamp(0, 1)
        if family == "color":
            family = ("brightness", "contrast", "saturation")[int(torch.randint(3, (), device=image.device))]
        lo, hi = self.ranges[family]
        parameters = image.new_empty(image.shape[0]).uniform_(lo, hi) if value is None else image.new_full((image.shape[0],), value)
        identity = 100.0 if family == "jpeg" else (1.0 if family in ("resize", "random_crop", "brightness", "contrast", "saturation") else 0.0)
        parameters = identity + strength * (parameters - identity)
        if family == "jpeg":
            if real_jpeg:
                if torch.is_grad_enabled() and image.requires_grad:
                    raise ValueError("Real JPEG is validation-only; use differentiable JPEG for training")
                outputs = []
                for sample, quality in zip(image, parameters):
                    pixels = sample.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                    stream = io.BytesIO()
                    Image.fromarray(pixels).save(stream, format="JPEG", quality=int(round(quality.item())), subsampling=2)
                    stream.seek(0)
                    with Image.open(stream) as decoded:
                        outputs.append(TF.to_tensor(decoded.convert("RGB")))
                result = torch.stack(outputs).to(image.device)
            else:
                result = self.jpeg(image, parameters)
        elif family == "gaussian_noise":
            result = image + torch.randn_like(image) * parameters[:, None, None, None]
        elif family == "gaussian_blur":
            result = self.blur(image, (11, 11), parameters.clamp_min(1e-3)[:, None].expand(-1, 2))
        elif family in ("resize", "random_crop"):
            height, width = image.shape[-2:]
            outputs = []
            for sample, parameter in zip(image.split(1), parameters):
                ratio = math.sqrt(parameter.item()) if family == "random_crop" else parameter.item()
                h, w = max(1, round(height * ratio)), max(1, round(width * ratio))
                if family == "random_crop":
                    top = int(torch.randint(height - h + 1, (), device=image.device))
                    left = int(torch.randint(width - w + 1, (), device=image.device))
                    sample = sample[..., top:top + h, left:left + w]
                else:
                    sample = F.interpolate(sample, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
                outputs.append(F.interpolate(sample, size=(height, width), mode="bilinear", align_corners=False, antialias=True))
            result = torch.cat(outputs)
        else:
            operation = getattr(TF, f"adjust_{family}")
            result = torch.stack([operation(sample, factor.item()) for sample, factor in zip(image, parameters)])
        return result.clamp(0, 1)


def digital_training_objective(layer, decoder, source, bits, state, base_weight, amp_enabled=False):
    """An additional attacked BCE; clean BCE and image losses stay in the caller."""
    loss = source.new_zeros(())
    result = {"loss": loss, "weighted_loss": loss, "attack": "none", "bit_acc": float("nan"), "weight": 0.0}
    if layer is None or not state["enabled"] or state["loss_weight"] == 0 or base_weight == 0:
        return result
    if state["apply_prob"] == 0 or torch.rand((), device=source.device).item() >= state["apply_prob"]:
        return result
    family = ATTACKS[int(torch.randint(len(ATTACKS), (), device=source.device))]
    with torch.amp.autocast(device_type=source.device.type, enabled=False):
        attacked = layer.apply(source, family, strength=state["strength"])
    with torch.amp.autocast(device_type=source.device.type, enabled=amp_enabled):
        logits = decoder(attacked.mul(2).sub(1))
        loss = F.binary_cross_entropy_with_logits(logits, bits.float())
    weight = float(base_weight) * state["loss_weight"]
    return {"loss": loss, "weighted_loss": weight * loss, "attack": family,
            "bit_acc": ((logits.detach() > 0) == bits.bool()).float().mean().item(), "weight": weight}


@torch.no_grad()
def evaluate_digital_batch(layer, decoder, source, bits, batch_index, seed):
    """Fixed strengths/RNG independent of epoch and training curriculum; real JPEG."""
    rows = {}
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        for index, (name, family, value) in enumerate(layer.presets):
            torch.manual_seed(int(seed) + batch_index * len(layer.presets) + index)
            with torch.amp.autocast(device_type=source.device.type, enabled=False):
                attacked = layer.apply(source, family, value=value, real_jpeg=(family == "jpeg"))
                logits = decoder(attacked.mul(2).sub(1))
                correct = (logits > 0) == bits.bool()
                rows[name] = {"correct_bits": int(correct.sum()), "num_bits": bits.numel(),
                              "correct_messages": int(correct.all(dim=1).sum()), "num_images": bits.shape[0],
                              "loss_sum": F.binary_cross_entropy_with_logits(logits, bits.float(), reduction="sum").item()}
    return rows


def summarize_digital_validation(totals):
    if not totals:
        return None
    per_attack = {}
    for name, counts in totals.items():
        accuracy = counts["correct_bits"] / counts["num_bits"]
        per_attack[name] = {"bit_acc": accuracy, "ber": 1.0 - accuracy,
                            "message_acc": counts["correct_messages"] / counts["num_images"],
                            "bce": counts["loss_sum"] / counts["num_bits"],
                            "num_images": counts["num_images"]}
    return {"per_attack": per_attack,
            "macro_acc": sum(row["bit_acc"] for row in per_attack.values()) / len(per_attack),
            "worst_acc": min(row["bit_acc"] for row in per_attack.values()),
            "macro_bce": sum(row["bce"] for row in per_attack.values()) / len(per_attack)}


def write_digital_validation(path, summary, epoch, global_step):
    path = Path(path)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "global_step", "attack", "bit_acc", "ber", "message_acc", "bce", "num_images"])
        if not exists:
            writer.writeheader()
        for name, row in summary["per_attack"].items():
            writer.writerow({"epoch": epoch, "global_step": global_step, "attack": name, **row})
