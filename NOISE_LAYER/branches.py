"""Ordered operator recipes and compatibility names for degradation branches."""
import copy
from types import SimpleNamespace

import torch
import torch.nn as nn

from .operators import DegradationOperator, PARAMETER_TYPES


LEGACY_TO_BRANCH = {"pimog": "branch_1", "oled": "branch_2",
                    "projector": "branch_3", "led": "branch_4"}
BRANCH_TO_LEGACY = {value: key for key, value in LEGACY_TO_BRANCH.items()}
BRANCH_ORDER = ("branch_1", "branch_2", "branch_4", "branch_3")


def canonical_noise_name(name):
    name = str(name).lower()
    return LEGACY_TO_BRANCH.get(name, name)


def recipe(*items):
    return [{"op": op, "mode": mode} for op, mode in items]


DEFAULT_OPERATORS = {
    "branch_1": recipe(("perspective", "reference"), ("illumination_moire", "reference"),
                       ("gaussian_noise", "reference_cpu")),
    "branch_2": recipe(("tone_response", "chromatic"), ("subpixel_structure", "staggered_or_stripe"),
                       ("blur", "emission_spread"), ("perspective", "smooth_grid"),
                       ("blur", "camera_mix"), ("brightness_banding", "dual_wave"),
                       ("color_shift", "spatial_view"), ("sensor_noise", "signal_dependent"),
                       ("motion_blur", "line_kernel"), ("reflection", "haze"),
                       ("resample", "bilinear_roundtrip"), ("compression_proxy", "pooled_quantization")),
    "branch_3": recipe(("gamma_gain", "power"), ("brightness_falloff", "radial"),
                       ("hotspot", "gaussian"), ("surface_texture", "coarse_random"),
                       ("pixel_grid", "periodic"), ("moire", "colored_wave"),
                       ("blur", "spatial_defocus"), ("perspective", "keystone_grid"),
                       ("lens_distortion", "radial_grid"), ("ambient_contrast", "additive_light"),
                       ("color_shift", "gain_bias"), ("sensor_noise", "additive_gaussian")),
    "branch_4": recipe(("shared_parameters", "point_sampling"), ("point_array", "sample_and_modulate"),
                       ("tone_bloom", "highlight_spread"), ("color_response", "channel_displacement"),
                       ("brightness_banding", "rolling_scan"), ("moire", "resampled_wave"),
                       ("camera_capture", "warp_blur_resample_noise")),
}


class OrderedDegradationBranch(nn.Module):
    """A real composition of selectable operators, not a wrapped simulator."""
    def __init__(self, name, parameters=None, operators=None):
        super().__init__()
        self.name = canonical_noise_name(name)
        if self.name not in DEFAULT_OPERATORS:
            raise ValueError(f"Unknown degradation branch: {name}")
        self.variant = int(self.name[-1])
        self.parameters_config = copy.deepcopy(parameters or {})
        if self.variant == 1:
            if set(self.parameters_config) - {"p"}:
                raise TypeError("branch_1 reference parameters only accept p")
            self.settings = SimpleNamespace(p=float(self.parameters_config.get("p", 1.0)))
            if not 0.0 <= self.settings.p <= 1.0:
                raise ValueError("p must be in [0, 1]")
        else:
            self.settings = PARAMETER_TYPES[self.variant](**self.parameters_config)
        self.p = self.settings.p
        self.operator_specs = copy.deepcopy(DEFAULT_OPERATORS[self.name] if operators is None else operators)
        if not isinstance(self.operator_specs, list) or not self.operator_specs:
            raise ValueError("branch operators must be a non-empty ordered list")
        self.operators = nn.ModuleList([
            DegradationOperator(spec, self.variant, self.settings, self.parameters_config)
            for spec in self.operator_specs
        ])
        seen_sampler = False
        for operator in self.operators:
            if operator.op == "shared_parameters":
                if seen_sampler:
                    raise ValueError("Shared point parameters must be sampled only once per call")
                seen_sampler = True
            if operator.definition.uses_shared and not seen_sampler:
                raise ValueError("point_sampling must precede operators that consume shared parameters")

    def forward(self, x):
        if x.ndim != 4 or (self.variant != 4 and x.shape[1] != 3):
            raise ValueError(f"{self.name} expects a BCHW tensor" + (" with 3 channels" if self.variant != 4 else ""))
        if self.variant == 4:
            clean, was_signed = self.settings._to_unit_range(x)
        else:
            clean = x.clamp(0.0, 1.0)
        if self.p == 0.0 or (self.p < 1.0 and torch.rand((), device=x.device) >= self.p):
            if self.variant == 4:
                return self.settings._from_unit_range(clean, was_signed).to(dtype=x.dtype)
            return clean.to(dtype=x.dtype) if self.variant == 2 else clean
        # Context is allocated per invocation, never cached on the module.
        context = {}
        y = clean
        if self.variant == 1:
            y = clean.mul(2.0).sub(1.0)
            context["reference"] = y
        for operator in self.operators:
            y = operator(y, context)
        if self.variant == 1:
            return y.float().add(1.0).mul(0.5).clamp(0.0, 1.0).to(dtype=x.dtype)
        if self.variant == 4:
            return self.settings._from_unit_range(y.clamp(0.0, 1.0), was_signed).to(dtype=x.dtype)
        if self.variant == 2:
            return y.clamp(0.0, 1.0).to(dtype=x.dtype)
        return y.clamp(0.0, 1.0)


def build_branch(name, noise_config):
    canonical = canonical_noise_name(name)
    if canonical not in DEFAULT_OPERATORS:
        raise ValueError(f"Unsupported degradation branch: {name}")
    legacy = BRANCH_TO_LEGACY[canonical]
    definition = noise_config.get("branches", {}).get(canonical, {})
    if not isinstance(definition, dict) or set(definition) - {"parameters", "operators"}:
        raise ValueError(f"{canonical} must contain parameters and/or operators")
    # Explicit branch configuration overrides legacy parameters, including p
    # overrides set by evaluation. Callers should use force_branch_probability.
    parameters = copy.deepcopy(noise_config.get(legacy, {}))
    if not isinstance(definition.get("parameters", {}), dict):
        raise TypeError(f"{canonical}.parameters must be a mapping")
    parameters.update(copy.deepcopy(definition.get("parameters", {})))
    return OrderedDegradationBranch(canonical, parameters, definition.get("operators"))


def force_branch_probability(noise_config, name, p=1.0):
    """Return a copy overriding p in the winning configuration namespace."""
    config = copy.deepcopy(noise_config)
    canonical = canonical_noise_name(name)
    if canonical not in BRANCH_TO_LEGACY:
        raise ValueError(f"Unknown branch: {name}")
    legacy = BRANCH_TO_LEGACY[canonical]
    config.setdefault(legacy, {})["p"] = p
    if canonical in config.get("branches", {}):
        config["branches"][canonical].setdefault("parameters", {})["p"] = p
    return config


def normalize_noise_config(config):
    """Normalize only identifiers, preserving every list's order and numbers."""
    result = copy.deepcopy(config)
    noise = result.get("noise_layer", {})
    if "type" in noise:
        noise["type"] = canonical_noise_name(noise["type"])
    mixed = noise.get("mixed", {})
    if "candidates" in mixed:
        mixed["candidates"] = [canonical_noise_name(name) for name in mixed["candidates"]]
    for phase in result.get("train", {}).get("noise_curriculum", []):
        if phase.get("candidates") is not None:
            phase["candidates"] = [canonical_noise_name(name) for name in phase["candidates"]]
    validation = result.get("validation", {})
    if "fixed_candidates" in validation:
        validation["fixed_candidates"] = [canonical_noise_name(name) for name in validation["fixed_candidates"]]
    experiment = result.get("experiment", {})
    for key in ("expected_noise_candidates", "excluded_noise_candidates"):
        if key in experiment:
            experiment[key] = [canonical_noise_name(name) for name in experiment[key]]
    return result
