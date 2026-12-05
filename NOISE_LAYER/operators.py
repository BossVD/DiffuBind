"""Configurable basic/composite operators; all call state is explicitly local."""
from dataclasses import dataclass
import copy

import numpy as np
import torch
import torch.nn as nn

from . import operator_kernels as kernels
from .operator_parameters import Variant2Parameters, Variant3Parameters, Variant4Parameters


PARAMETER_TYPES = {2: Variant2Parameters, 3: Variant3Parameters, 4: Variant4Parameters}


@dataclass(frozen=True)
class OperatorDefinition:
    kernel: object
    variant: int
    composite: bool = False
    gate: str = ""
    uses_shared: bool = False


def reference_perspective(settings, x, context):
    return kernels.perspective(x, x.device, 2)


def reference_illumination_moire(settings, x, context):
    # Preserve the joint expression, NumPy sampling order and float64 masks.
    reference = context["reference"]
    light = kernels._light_distortion(np.random.randint(0, 2), reference)
    moire = kernels._moire_distortion(reference) * 2 - 1
    return (x * torch.from_numpy(light.copy()).to(x.device) * 0.85
            + torch.from_numpy(moire.copy()).to(x.device) * 0.15)


def reference_gaussian(settings, x, context):
    # The reference samples on CPU even for CUDA input. Do not use randn_like.
    return x + 0.001 ** 0.5 * torch.randn(x.size()).to(x.device)


def sample_point_parameters(settings, x, context):
    context["sampled"] = settings._sample_params(x)
    return x


def point_array(settings, x, context):
    params = context["sampled"]
    x = kernels.v4_simulate_lowres_display(settings, x, params)
    pattern = kernels.v4_build_led_pattern(settings, x, params)
    return kernels.v4_apply_subpixel_pattern(settings, x, pattern, params)


def basic(kernel):
    def execute(settings, x, context):
        return kernel(settings, x)
    return execute


def sampled(kernel):
    def execute(settings, x, context):
        return kernel(settings, x, context["sampled"])
    return execute


# Mode names describe implementations. The schema number preserves their
# parameter interpretation and boundary conventions, without a screen factory.
REGISTRY = {
    ("perspective", "reference"): OperatorDefinition(reference_perspective, 1),
    ("illumination_moire", "reference"): OperatorDefinition(reference_illumination_moire, 1, True),
    ("gaussian_noise", "reference_cpu"): OperatorDefinition(reference_gaussian, 1),
    ("tone_response", "chromatic"): OperatorDefinition(basic(kernels.v2_apply_oled_tone), 2, True, "enable_tone"),
    ("subpixel_structure", "staggered_or_stripe"): OperatorDefinition(basic(kernels.v2_apply_subpixel_pentile), 2, True),
    ("blur", "emission_spread"): OperatorDefinition(basic(kernels.v2_apply_display_blur), 2),
    ("perspective", "smooth_grid"): OperatorDefinition(basic(kernels.v2_apply_perspective), 2),
    ("blur", "camera_mix"): OperatorDefinition(basic(kernels.v2_apply_camera_blur), 2),
    ("brightness_banding", "dual_wave"): OperatorDefinition(basic(kernels.v2_apply_pwm_banding), 2),
    ("color_shift", "spatial_view"): OperatorDefinition(basic(kernels.v2_apply_view_color_shift), 2),
    ("sensor_noise", "signal_dependent"): OperatorDefinition(basic(kernels.v2_apply_sensor_noise), 2),
    ("motion_blur", "line_kernel"): OperatorDefinition(basic(kernels.v2_apply_motion_blur), 2),
    ("reflection", "haze"): OperatorDefinition(basic(kernels.v2_apply_reflection_haze), 2, True),
    ("resample", "bilinear_roundtrip"): OperatorDefinition(basic(kernels.v2_apply_resample), 2),
    ("compression_proxy", "pooled_quantization"): OperatorDefinition(basic(kernels.v2_apply_jpeg_proxy), 2, True),
    ("gamma_gain", "power"): OperatorDefinition(basic(kernels.v3_apply_projector_gamma), 3, True, "enable_gamma"),
    ("brightness_falloff", "radial"): OperatorDefinition(basic(kernels.v3_apply_brightness_falloff), 3, False, "enable_falloff"),
    ("hotspot", "gaussian"): OperatorDefinition(basic(kernels.v3_apply_hotspot), 3, False, "enable_hotspot"),
    ("surface_texture", "coarse_random"): OperatorDefinition(basic(kernels.v3_apply_surface_texture), 3, False, "enable_texture"),
    ("pixel_grid", "periodic"): OperatorDefinition(basic(kernels.v3_apply_projector_pixel_grid), 3, False, "enable_pixel_grid"),
    ("moire", "colored_wave"): OperatorDefinition(basic(kernels.v3_apply_moire), 3, False, "enable_moire"),
    ("blur", "spatial_defocus"): OperatorDefinition(basic(kernels.v3_apply_defocus_blur), 3, True, "enable_blur"),
    ("perspective", "keystone_grid"): OperatorDefinition(basic(kernels.v3_apply_perspective_or_keystone_warp), 3, False, "enable_perspective"),
    ("lens_distortion", "radial_grid"): OperatorDefinition(basic(kernels.v3_apply_lens_distortion), 3, False, "enable_lens"),
    ("ambient_contrast", "additive_light"): OperatorDefinition(basic(kernels.v3_apply_ambient_light_and_contrast), 3, True, "enable_ambient"),
    ("color_shift", "gain_bias"): OperatorDefinition(basic(kernels.v3_apply_color_shift), 3, False, "enable_color"),
    ("sensor_noise", "additive_gaussian"): OperatorDefinition(basic(kernels.v3_apply_camera_noise), 3, False, "enable_noise"),
    ("shared_parameters", "point_sampling"): OperatorDefinition(sample_point_parameters, 4, True),
    ("point_array", "sample_and_modulate"): OperatorDefinition(point_array, 4, True, uses_shared=True),
    ("tone_bloom", "highlight_spread"): OperatorDefinition(sampled(kernels.v4_apply_bloom), 4, True, uses_shared=True),
    ("color_response", "channel_displacement"): OperatorDefinition(basic(kernels.v4_apply_color_response), 4, True),
    ("brightness_banding", "rolling_scan"): OperatorDefinition(sampled(kernels.v4_apply_scanline_artifact), 4, True, uses_shared=True),
    ("moire", "resampled_wave"): OperatorDefinition(sampled(kernels.v4_apply_moire_artifact), 4, True, uses_shared=True),
    ("camera_capture", "warp_blur_resample_noise"): OperatorDefinition(sampled(kernels.v4_apply_camera_degradation), 4, True, uses_shared=True),
}


class DegradationOperator(nn.Module):
    """One selectable kernel, with optional local static parameter overrides.

    Shared sampled parameters must be set at branch level, so point-sampling
    operators always see the same values. No extra probability draw is added.
    """
    def __init__(self, spec, variant, settings, raw_parameters):
        super().__init__()
        if not isinstance(spec, dict) or set(spec) - {"op", "mode", "parameters"}:
            raise ValueError("operator must contain op, mode and optional parameters")
        self.op = spec.get("op")
        self.mode = spec.get("mode")
        key = (self.op, self.mode)
        if key not in REGISTRY:
            raise ValueError(f"Unknown degradation operator/mode: {key}")
        self.definition = REGISTRY[key]
        if self.definition.variant != variant:
            raise ValueError(f"{key} requires parameter schema {self.definition.variant}, got {variant}")
        self.settings = settings
        overrides = spec.get("parameters", {})
        if not isinstance(overrides, dict):
            raise TypeError("operator parameters must be a mapping")
        if overrides:
            if "p" in overrides:
                raise ValueError("Branch application probability p must be configured at branch level")
            if variant in (1, 4):
                raise ValueError("Reference/shared point parameters must be configured at branch level")
            params = copy.deepcopy(raw_parameters)
            params.update(overrides)
            self.settings = PARAMETER_TYPES[variant](**params)

    def forward(self, x, context):
        if self.definition.gate and not getattr(self.settings, self.definition.gate):
            return x
        return self.definition.kernel(self.settings, x, context)
