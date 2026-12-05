"""Parameter parsers and sampling policies preserved from the original layers.

These are plain parameter objects, not image simulators: they have no forward
method. Variant numbers identify parameter schemas, not runtime screen labels.
"""


import math
import numpy as np
import torch
import torch.nn.functional as F
from .utils import gaussian_blur, sample_uniform, validate_range




class Variant2Parameters:
    """Original variant 2 parameter defaults, validation and helpers."""

    def __init__(
        self,
        config=None,
        p=1.0,
        enable_tone=True,
        enable_subpixel=True,
        enable_display_blur=True,
        enable_perspective=True,
        enable_camera_blur=True,
        enable_banding=True,
        enable_view_color_shift=True,
        enable_noise=True,
        enable_reflection=True,
        enable_resample=False,
        use_jpeg=False,
        subpixel_mode="pentile",
        gamma_range=(0.85, 1.25),
        contrast_range=(1.05, 1.35),
        saturation_range=(1.05, 1.45),
        black_crush_range=(0.00, 0.08),
        highlight_clip_prob=0.3,
        highlight_clip_range=(0.92, 1.00),
        brightness_jitter=0.03,
        color_gain_range=(0.96, 1.04),
        subpixel_prob=0.7,
        subpixel_strength_range=(0.03, 0.15),
        subpixel_blur_sigma_range=(0.2, 0.8),
        display_blur_sigma_range=(0.2, 0.8),
        perspective_strength_range=(0.0, 0.018),
        camera_blur_sigma_range=(0.4, 1.5),
        banding_prob=0.5,
        banding_strength_range=(0.015, 0.08),
        banding_frequency_range=(4.0, 32.0),
        banding_tilt_range=(-0.15, 0.15),
        view_color_shift_prob=0.5,
        view_color_shift_strength_range=(0.01, 0.08),
        reflection_prob=0.35,
        reflection_strength_range=(0.02, 0.12),
        haze_strength_range=(0.00, 0.06),
        noise_std_range=(0.002, 0.02),
        motion_blur_prob=0.2,
        motion_blur_kernel_range=(3, 9),
        resample_scale_range=(0.92, 1.08),
        jpeg_quality_range=(55.0, 95.0),
        **kwargs,
    ):
        super().__init__()
        params = dict(
            p=p,
            enable_tone=enable_tone,
            enable_subpixel=enable_subpixel,
            enable_display_blur=enable_display_blur,
            enable_perspective=enable_perspective,
            enable_camera_blur=enable_camera_blur,
            enable_banding=enable_banding,
            enable_view_color_shift=enable_view_color_shift,
            enable_noise=enable_noise,
            enable_reflection=enable_reflection,
            enable_resample=enable_resample,
            use_jpeg=use_jpeg,
            subpixel_mode=subpixel_mode,
            gamma_range=gamma_range,
            contrast_range=contrast_range,
            saturation_range=saturation_range,
            black_crush_range=black_crush_range,
            highlight_clip_prob=highlight_clip_prob,
            highlight_clip_range=highlight_clip_range,
            brightness_jitter=brightness_jitter,
            color_gain_range=color_gain_range,
            subpixel_prob=subpixel_prob,
            subpixel_strength_range=subpixel_strength_range,
            subpixel_blur_sigma_range=subpixel_blur_sigma_range,
            display_blur_sigma_range=display_blur_sigma_range,
            perspective_strength_range=perspective_strength_range,
            camera_blur_sigma_range=camera_blur_sigma_range,
            banding_prob=banding_prob,
            banding_strength_range=banding_strength_range,
            banding_frequency_range=banding_frequency_range,
            banding_tilt_range=banding_tilt_range,
            view_color_shift_prob=view_color_shift_prob,
            view_color_shift_strength_range=view_color_shift_strength_range,
            reflection_prob=reflection_prob,
            reflection_strength_range=reflection_strength_range,
            haze_strength_range=haze_strength_range,
            noise_std_range=noise_std_range,
            motion_blur_prob=motion_blur_prob,
            motion_blur_kernel_range=motion_blur_kernel_range,
            resample_scale_range=resample_scale_range,
            jpeg_quality_range=jpeg_quality_range,
        )
        if config is not None:
            params.update(dict(config))
        params.update(kwargs)

        # Backward-compatible aliases from the first OLED implementation.
        if "gamma_min" in params or "gamma_max" in params:
            params["gamma_range"] = (
                params.pop("gamma_min", params["gamma_range"][0]),
                params.pop("gamma_max", params["gamma_range"][1]),
            )
        if "contrast_jitter" in params:
            jitter = float(params.pop("contrast_jitter"))
            params["contrast_range"] = (max(0.0, 1.0 - jitter), 1.0 + jitter)
        if "saturation_jitter" in params:
            jitter = float(params.pop("saturation_jitter"))
            params["saturation_range"] = (max(0.0, 1.0 - jitter), 1.0 + jitter)
        if "color_shift" in params:
            shift = float(params.pop("color_shift"))
            params["color_gain_range"] = (1.0 - shift, 1.0 + shift)
        if "grid_strength" in params:
            strength = float(params.pop("grid_strength"))
            params["subpixel_strength_range"] = (strength, max(strength, 0.12))
        if "glare_strength" in params:
            strength = float(params.pop("glare_strength"))
            params["reflection_strength_range"] = (0.0, max(strength, 0.0))
        if "noise_std" in params:
            std = float(params.pop("noise_std"))
            params["noise_std_range"] = (0.0, max(std, 0.0))
        if "blur_sigma" in params:
            params["camera_blur_sigma_range"] = params.pop("blur_sigma")
        if "blur_prob" in params:
            params["enable_camera_blur"] = float(params.pop("blur_prob")) > 0.0
        params.pop("moire_strength", None)
        params.pop("falloff_strength", None)

        self.p = float(params.pop("p"))
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must be in [0, 1]")

        for key in (
            "enable_tone",
            "enable_subpixel",
            "enable_display_blur",
            "enable_perspective",
            "enable_camera_blur",
            "enable_banding",
            "enable_view_color_shift",
            "enable_noise",
            "enable_reflection",
            "enable_resample",
            "use_jpeg",
        ):
            setattr(self, key, bool(params.pop(key)))

        self.subpixel_mode = str(params.pop("subpixel_mode")).lower()
        if self.subpixel_mode not in {"stripe", "pentile"}:
            raise ValueError("subpixel_mode must be 'stripe' or 'pentile'")

        self.gamma_range = validate_range("gamma_range", params.pop("gamma_range"))
        self.contrast_range = validate_range("contrast_range", params.pop("contrast_range"))
        self.saturation_range = validate_range("saturation_range", params.pop("saturation_range"))
        self.black_crush_range = validate_range("black_crush_range", params.pop("black_crush_range"))
        self.highlight_clip_range = validate_range("highlight_clip_range", params.pop("highlight_clip_range"))
        self.color_gain_range = validate_range("color_gain_range", params.pop("color_gain_range"))
        self.subpixel_strength_range = validate_range("subpixel_strength_range", params.pop("subpixel_strength_range"))
        self.subpixel_blur_sigma_range = validate_range("subpixel_blur_sigma_range", params.pop("subpixel_blur_sigma_range"))
        self.display_blur_sigma_range = validate_range("display_blur_sigma_range", params.pop("display_blur_sigma_range"))
        self.perspective_strength_range = validate_range("perspective_strength_range", params.pop("perspective_strength_range"))
        self.camera_blur_sigma_range = validate_range("camera_blur_sigma_range", params.pop("camera_blur_sigma_range"))
        self.banding_strength_range = validate_range("banding_strength_range", params.pop("banding_strength_range"))
        self.banding_frequency_range = validate_range("banding_frequency_range", params.pop("banding_frequency_range"))
        self.banding_tilt_range = validate_range("banding_tilt_range", params.pop("banding_tilt_range"))
        self.view_color_shift_strength_range = validate_range(
            "view_color_shift_strength_range", params.pop("view_color_shift_strength_range")
        )
        self.reflection_strength_range = validate_range("reflection_strength_range", params.pop("reflection_strength_range"))
        self.haze_strength_range = validate_range("haze_strength_range", params.pop("haze_strength_range"))
        self.noise_std_range = validate_range("noise_std_range", params.pop("noise_std_range"))
        self.motion_blur_kernel_range = validate_range("motion_blur_kernel_range", params.pop("motion_blur_kernel_range"))
        self.resample_scale_range = validate_range("resample_scale_range", params.pop("resample_scale_range"))
        self.jpeg_quality_range = validate_range("jpeg_quality_range", params.pop("jpeg_quality_range"))

        self.highlight_clip_prob = self._validate_prob("highlight_clip_prob", params.pop("highlight_clip_prob"))
        self.subpixel_prob = self._validate_prob("subpixel_prob", params.pop("subpixel_prob"))
        self.banding_prob = self._validate_prob("banding_prob", params.pop("banding_prob"))
        self.view_color_shift_prob = self._validate_prob(
            "view_color_shift_prob", params.pop("view_color_shift_prob")
        )
        self.reflection_prob = self._validate_prob("reflection_prob", params.pop("reflection_prob"))
        self.motion_blur_prob = self._validate_prob("motion_blur_prob", params.pop("motion_blur_prob"))
        self.brightness_jitter = float(params.pop("brightness_jitter"))

    @staticmethod
    def _validate_prob(name, value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return value

    def _coordinate_grid(self, x):
        _, _, height, width = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        return yy, xx



class Variant3Parameters:
    """Original variant 3 parameter defaults, validation and helpers."""

    def __init__(
        self,
        p=0.8,
        gamma_range=(1.1, 1.8),
        brightness_gain=(1.00, 1.15),
        falloff_strength=(0.06, 0.20),
        hotspot_strength=(0.00, 0.10),
        hotspot_sigma=(0.5, 1.2),
        texture_strength=(0.015, 0.06),
        pixel_grid_strength=(0.00, 0.02),
        moire_strength=(0.00, 0.02),
        blur_sigma=(0.15, 0.8),
        blur_kernel_choices=(3, 5),
        blur_mix_range=(0.20, 0.70),
        perspective_distortion=(0.015, 0.06),
        lens_distortion=(0.00, 0.03),
        contrast_range=(0.78, 1.00),
        ambient_light_range=(0.00, 0.10),
        color_gain_range=(0.92, 1.08),
        color_bias_range=(-0.015, 0.015),
        noise_std_range=(0.000, 0.012),
        enable_gamma=True,
        enable_falloff=True,
        enable_hotspot=True,
        enable_texture=True,
        enable_pixel_grid=False,
        enable_moire=False,
        enable_blur=True,
        enable_perspective=True,
        enable_lens=False,
        enable_ambient=True,
        enable_color=True,
        enable_noise=True,
    ):
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p = float(p)
        self.gamma_range = validate_range("gamma_range", gamma_range)
        self.brightness_gain = validate_range("brightness_gain", brightness_gain)
        self.falloff_strength = validate_range("falloff_strength", falloff_strength)
        self.hotspot_strength = validate_range("hotspot_strength", hotspot_strength)
        self.hotspot_sigma = validate_range("hotspot_sigma", hotspot_sigma)
        self.texture_strength = validate_range("texture_strength", texture_strength)
        self.pixel_grid_strength = validate_range(
            "pixel_grid_strength", pixel_grid_strength
        )
        self.moire_strength = validate_range("moire_strength", moire_strength)
        self.blur_sigma = validate_range("blur_sigma", blur_sigma)
        self.blur_mix_range = validate_range("blur_mix_range", blur_mix_range)
        self.perspective_distortion = validate_range(
            "perspective_distortion", perspective_distortion
        )
        self.lens_distortion = validate_range("lens_distortion", lens_distortion)
        self.contrast_range = validate_range("contrast_range", contrast_range)
        self.ambient_light_range = validate_range(
            "ambient_light_range", ambient_light_range
        )
        self.color_gain_range = validate_range("color_gain_range", color_gain_range)
        self.color_bias_range = validate_range("color_bias_range", color_bias_range)
        self.noise_std_range = validate_range("noise_std_range", noise_std_range)

        kernels = tuple(int(k) for k in blur_kernel_choices)
        if not kernels or any(k <= 0 or k % 2 == 0 for k in kernels):
            raise ValueError("blur_kernel_choices must contain positive odd integers")
        self.blur_kernel_choices = kernels

        self.enable_gamma = bool(enable_gamma)
        self.enable_falloff = bool(enable_falloff)
        self.enable_hotspot = bool(enable_hotspot)
        self.enable_texture = bool(enable_texture)
        self.enable_pixel_grid = bool(enable_pixel_grid)
        self.enable_moire = bool(enable_moire)
        self.enable_blur = bool(enable_blur)
        self.enable_perspective = bool(enable_perspective)
        self.enable_lens = bool(enable_lens)
        self.enable_ambient = bool(enable_ambient)
        self.enable_color = bool(enable_color)
        self.enable_noise = bool(enable_noise)

    def _coordinate_grid(self, x):
        _, _, height, width = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        return yy, xx

_SEVERITY_PRESETS = {
    "mild": {
        "downsample_scale": (0.68, 0.90),
        "led_pitch": (4, 7),
        "dot_radius": (0.34, 0.44),
        "gap_strength": (0.10, 0.22),
        "dot_strength": (0.90, 1.05),
        "bloom_strength": (0.02, 0.07),
        "brightness_gain": (0.98, 1.08),
        "contrast_gain": (0.94, 1.06),
        "gamma": (0.90, 1.12),
        "noise_std": (0.000, 0.006),
        "blur_sigma": (0.10, 0.35),
        "perspective": (0.000, 0.010),
        "resample_jitter": (0.96, 1.04),
        "scanline_strength": (0.01, 0.035),
        "moire_strength": (0.01, 0.035),
    },
    "medium": {
        "downsample_scale": (0.45, 0.75),
        "led_pitch": (5, 10),
        "dot_radius": (0.28, 0.40),
        "gap_strength": (0.18, 0.36),
        "dot_strength": (0.95, 1.16),
        "bloom_strength": (0.05, 0.14),
        "brightness_gain": (0.98, 1.18),
        "contrast_gain": (0.90, 1.14),
        "gamma": (0.82, 1.22),
        "noise_std": (0.002, 0.014),
        "blur_sigma": (0.20, 0.65),
        "perspective": (0.004, 0.025),
        "resample_jitter": (0.92, 1.08),
        "scanline_strength": (0.02, 0.070),
        "moire_strength": (0.025, 0.080),
    },
    "strong": {
        "downsample_scale": (0.30, 0.55),
        "led_pitch": (7, 14),
        "dot_radius": (0.22, 0.34),
        "gap_strength": (0.30, 0.55),
        "dot_strength": (1.02, 1.32),
        "bloom_strength": (0.10, 0.24),
        "brightness_gain": (1.02, 1.30),
        "contrast_gain": (0.84, 1.22),
        "gamma": (0.72, 1.35),
        "noise_std": (0.006, 0.026),
        "blur_sigma": (0.35, 1.10),
        "perspective": (0.012, 0.050),
        "resample_jitter": (0.86, 1.14),
        "scanline_strength": (0.04, 0.120),
        "moire_strength": (0.050, 0.140),
    },
}



class Variant4Parameters:
    """Original variant 4 parameter defaults, validation and helpers."""

    def __init__(
        self,
        config=None,
        p=1.0,
        severity="medium",
        input_range="auto",
        subpixel_mode="rgb_triplet",
        dot_shape="gaussian",
        enable_scanline=True,
        scanline_prob=0.35,
        enable_moire=True,
        enable_perspective=True,
        highlight_clip=True,
        **kwargs,
    ):
        super().__init__()
        params = dict(
            p=p,
            severity=severity,
            input_range=input_range,
            subpixel_mode=subpixel_mode,
            dot_shape=dot_shape,
            enable_scanline=enable_scanline,
            scanline_prob=scanline_prob,
            enable_moire=enable_moire,
            enable_perspective=enable_perspective,
            highlight_clip=highlight_clip,
        )
        if config is not None:
            params.update(dict(config))
        params.update(kwargs)

        self.p = float(params.pop("p"))
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must be in [0, 1]")

        self.severity = str(params.pop("severity")).lower()
        if self.severity not in {"mild", "medium", "strong", "random"}:
            raise ValueError("severity must be one of: mild, medium, strong, random")

        self.input_range = str(params.pop("input_range")).lower()
        if self.input_range not in {"auto", "0_1", "-1_1"}:
            raise ValueError("input_range must be 'auto', '0_1', or '-1_1'")

        self.subpixel_mode = str(params.pop("subpixel_mode")).lower()
        if self.subpixel_mode not in {"mono_dot", "rgb_triplet"}:
            raise ValueError("subpixel_mode must be 'mono_dot' or 'rgb_triplet'")

        self.dot_shape = str(params.pop("dot_shape")).lower()
        if self.dot_shape not in {"gaussian", "soft_disk"}:
            raise ValueError("dot_shape must be 'gaussian' or 'soft_disk'")

        self.enable_scanline = bool(params.pop("enable_scanline"))
        self.scanline_prob = float(params.pop("scanline_prob"))
        if not 0.0 <= self.scanline_prob <= 1.0:
            raise ValueError("scanline_prob must be in [0, 1]")
        self.enable_moire = bool(params.pop("enable_moire"))
        self.enable_perspective = bool(params.pop("enable_perspective"))
        self.highlight_clip = bool(params.pop("highlight_clip"))

        # Backward-compatible aliases from the first LED implementation.
        self.led_pitch = self._range_from_params(
            params, "led_pitch", "pixel_pitch_min", "pixel_pitch_max", None
        )
        self.downsample_scale = self._range_from_params(
            params, "downsample_scale", "downsample_min", "downsample_max", None
        )
        self.dot_radius = self._range_from_params(
            params, "dot_radius", None, None, None
        )
        self.gap_strength = self._range_from_params(
            params, "gap_strength", None, None, params.pop("grid_strength", None)
        )
        self.dot_strength = self._range_from_params(
            params, "dot_strength", None, None, None
        )
        self.bloom_strength = self._range_from_params(
            params, "bloom_strength", None, None, None
        )
        self.brightness_gain = self._range_from_params(
            params,
            "brightness_gain",
            None,
            None,
            self._jitter_to_gain(params.pop("brightness_jitter", None)),
        )
        self.contrast_gain = self._range_from_params(
            params, "contrast_gain", None, None, None
        )
        self.gamma = self._range_from_params(params, "gamma", None, None, None)
        self.color_shift = float(params.pop("color_shift", 0.08))
        self.noise_std = self._range_from_params(
            params, "noise_std", None, None, params.pop("noise_std_max", None)
        )
        self.blur_sigma = self._range_from_params(
            params, "blur_sigma", None, None, None
        )
        self.perspective = self._range_from_params(
            params, "perspective", None, None, None
        )
        self.resample_jitter = self._range_from_params(
            params, "resample_jitter", None, None, None
        )
        self.scanline_strength = self._range_from_params(
            params, "scanline_strength", None, None, None
        )
        self.scanline_frequency = self._range_from_params(
            params, "scanline_frequency", None, None, (4.0, 18.0)
        )
        self.moire_strength = self._range_from_params(
            params, "moire_strength", None, None, None
        )
        self.view_falloff_strength = float(params.pop("view_falloff_strength", 0.10))

    @staticmethod
    def _jitter_to_gain(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return value
        value = float(value)
        return (1.0, 1.0 + max(value, 0.0))

    @staticmethod
    def _as_range(name, value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError(f"{name} must contain exactly two values")
            return validate_range(name, value)
        value = float(value)
        return (value, value)

    def _range_from_params(self, params, key, min_key, max_key, default):
        if key in params:
            return self._as_range(key, params.pop(key))
        if min_key is not None and max_key is not None and min_key in params and max_key in params:
            return validate_range(key, (params.pop(min_key), params.pop(max_key)))
        return self._as_range(key, default)

    def _select_severity(self):
        if self.severity != "random":
            return self.severity
        choices = ("mild", "medium", "strong")
        return choices[int(torch.randint(0, 3, ()).item())]

    def _range_for(self, key, severity):
        override = getattr(self, key)
        return override if override is not None else _SEVERITY_PRESETS[severity][key]

    def _sample_params(self, x):
        severity = self._select_severity()
        pitch_range = self._range_for("led_pitch", severity)
        pitch_min, pitch_max = int(round(pitch_range[0])), int(round(pitch_range[1]))
        pitch = int(torch.randint(pitch_min, pitch_max + 1, (), device=x.device).item())
        return {
            "severity": severity,
            "pitch": max(2, pitch),
            "downsample_scale": sample_uniform(x, self._range_for("downsample_scale", severity), ()).item(),
            "dot_radius": sample_uniform(x, self._range_for("dot_radius", severity), ()).item(),
            "gap_strength": sample_uniform(x, self._range_for("gap_strength", severity), ()).item(),
            "dot_strength": sample_uniform(x, self._range_for("dot_strength", severity), ()).item(),
            "bloom_strength": sample_uniform(x, self._range_for("bloom_strength", severity), (x.shape[0], 1, 1, 1)),
            "brightness_gain": sample_uniform(x, self._range_for("brightness_gain", severity), (x.shape[0], 1, 1, 1)),
            "contrast_gain": sample_uniform(x, self._range_for("contrast_gain", severity), (x.shape[0], 1, 1, 1)),
            "gamma": sample_uniform(x, self._range_for("gamma", severity), (x.shape[0], 1, 1, 1)),
            "noise_std": sample_uniform(x, self._range_for("noise_std", severity), (x.shape[0], 1, 1, 1)),
            "blur_sigma": sample_uniform(x, self._range_for("blur_sigma", severity), (x.shape[0],)),
            "perspective": sample_uniform(x, self._range_for("perspective", severity), (x.shape[0], 1, 1)),
            "resample_jitter": sample_uniform(x, self._range_for("resample_jitter", severity), ()).item(),
            "scanline_strength": sample_uniform(x, self._range_for("scanline_strength", severity), (x.shape[0], 1, 1, 1)),
            "scanline_frequency": sample_uniform(x, self.scanline_frequency, (x.shape[0], 1, 1, 1)),
            "moire_strength": sample_uniform(x, self._range_for("moire_strength", severity), (x.shape[0], 1, 1, 1)),
        }

    def _to_unit_range(self, x):
        if self.input_range == "-1_1" or (
            self.input_range == "auto" and x.detach().amin() < -0.05
        ):
            return x.add(1.0).mul(0.5).clamp(0.0, 1.0), True
        return x.clamp(0.0, 1.0), False

    def _from_unit_range(self, x, was_minus_one_to_one):
        if was_minus_one_to_one:
            return x.mul(2.0).sub(1.0).clamp(-1.0, 1.0)
        return x.clamp(0.0, 1.0)

    def _coordinate_grid(self, x):
        _, _, height, width = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        return yy, xx
