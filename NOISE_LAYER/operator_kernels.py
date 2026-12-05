"""Basic and composite degradation kernels, preserving original arithmetic.

The reference perspective/light/moire kernels originate in PIMoG (Fang et al.,
ACM MM 2022) and were adapted for the DiffuBind operator pipeline as
distributed on 2026-12-05. See THIRD_PARTY_NOTICES.md and LICENSE.
The reflectance kernels retain the original DeProCams-inspired
approximation. No complete legacy simulator is instantiated.
The first argument holds validated parameters; per-call shared tensors live in
the branch context managed by operators.py.
"""


import math
import numpy as np
import torch
import torch.nn.functional as F
from .utils import gaussian_blur, sample_uniform, validate_range


def v2_apply_oled_tone(self, x):
    # OLED display response: high saturation / contrast, deep blacks and
    # mild highlight roll-off or clipping before camera capture.
    batch = x.shape[0]
    gamma = sample_uniform(x, self.gamma_range, (batch, 1, 1, 1))
    contrast = sample_uniform(x, self.contrast_range, (batch, 1, 1, 1))
    saturation = sample_uniform(x, self.saturation_range, (batch, 1, 1, 1))
    black = sample_uniform(x, self.black_crush_range, (batch, 1, 1, 1))
    brightness = sample_uniform(
        x, (-self.brightness_jitter, self.brightness_jitter), (batch, 1, 1, 1)
    )
    gain = sample_uniform(x, self.color_gain_range, (batch, 3, 1, 1))

    x = x.clamp(1e-6, 1.0).pow(gamma)
    x = ((x - black).clamp_min(0.0) / (1.0 - black).clamp_min(1e-4)).pow(1.04)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + brightness
    luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (luma + (x - luma) * saturation) * gain

    if torch.rand((), device=x.device) < self.highlight_clip_prob:
        clip = sample_uniform(x, self.highlight_clip_range, (batch, 1, 1, 1))
        x = clip * torch.tanh(x / clip.clamp_min(1e-4))
    else:
        x = x - 0.10 * (x - 1.0).clamp_min(0.0)
    return x.clamp(0.0, 1.0)

def v2_apply_subpixel_pentile(self, x):
    # PenTile / stripe masks make high-contrast edges show subtle colored
    # serration without destroying the image content.
    if not self.enable_subpixel or torch.rand((), device=x.device) >= self.subpixel_prob:
        return x
    batch, channels, height, width = x.shape
    if channels != 3:
        return x
    rows = torch.arange(height, device=x.device).reshape(height, 1)
    cols = torch.arange(width, device=x.device).reshape(1, width)
    parity = torch.remainder(rows + cols, 2).to(dtype=x.dtype)
    col3 = torch.remainder(cols, 3)

    if self.subpixel_mode == "stripe":
        mask = torch.stack(
            ((col3 == 0).to(x.dtype), (col3 == 1).to(x.dtype), (col3 == 2).to(x.dtype)),
            dim=0,
        )
        mask = 0.82 + 0.36 * mask
    else:
        red = (1.0 - parity) * 1.20 + parity * 0.84
        green = torch.ones_like(red) * 1.08
        blue = parity * 1.20 + (1.0 - parity) * 0.84
        mask = torch.stack((red, green, blue), dim=0)

    strength = sample_uniform(x, self.subpixel_strength_range, (batch, 1, 1, 1))
    mask = mask.unsqueeze(0)
    patterned = x * (1.0 + strength * (mask - 1.0))

    shifted = torch.cat(
        (
            torch.roll(patterned[:, 0:1], shifts=1, dims=3),
            patterned[:, 1:2],
            torch.roll(patterned[:, 2:3], shifts=-1, dims=3),
        ),
        dim=1,
    )
    sigma = sample_uniform(x, self.subpixel_blur_sigma_range, (batch,))
    edge = (x - gaussian_blur(x, 3, sigma)).abs().mean(dim=1, keepdim=True).clamp(0.0, 1.0)
    return x * (1.0 - strength) + (0.78 * patterned + 0.22 * shifted) * strength + edge * (patterned - x)

def v2_apply_display_blur(self, x):
    # Screen emission diffuses slightly through OLED stack and cover glass.
    if not self.enable_display_blur:
        return x
    sigma = sample_uniform(x, self.display_blur_sigma_range, (x.shape[0],))
    blurred = gaussian_blur(x, 3, sigma)
    return 0.82 * x + 0.18 * blurred

def v2_apply_perspective(self, x):
    if not self.enable_perspective:
        return x
    batch, _, _, _ = x.shape
    yy, xx = self._coordinate_grid(x)
    xx = xx[None].expand(batch, -1, -1)
    yy = yy[None].expand(batch, -1, -1)
    strength = sample_uniform(x, self.perspective_strength_range, (batch, 1, 1))
    sign = torch.where(
        torch.rand(batch, 2, 1, device=x.device) < 0.5,
        -torch.ones(batch, 2, 1, device=x.device, dtype=x.dtype),
        torch.ones(batch, 2, 1, device=x.device, dtype=x.dtype),
    )
    grid_x = xx + strength * sign[:, 0:1] * yy + 0.5 * strength * yy.square()
    grid_y = yy + strength * sign[:, 1:2] * xx
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

def v2_apply_camera_blur(self, x):
    # Camera defocus / lens PSF after the displayed image is photographed.
    if not self.enable_camera_blur:
        return x
    sigma = sample_uniform(x, self.camera_blur_sigma_range, (x.shape[0],))
    blurred = gaussian_blur(x, 5, sigma)
    return 0.35 * x + 0.65 * blurred

def v2_apply_pwm_banding(self, x):
    # OLED PWM plus rolling shutter produces horizontal brightness bands;
    # tilt approximates phone/camera misalignment.
    if not self.enable_banding or torch.rand((), device=x.device) >= self.banding_prob:
        return x
    batch, _, height, width = x.shape
    yy, xx = self._coordinate_grid(x)
    rows = yy[:, :1].reshape(1, 1, height, 1)
    cols = xx[:1, :].reshape(1, 1, 1, width)
    strength = sample_uniform(x, self.banding_strength_range, (batch, 1, 1, 1))
    freq = sample_uniform(x, self.banding_frequency_range, (batch, 1, 1, 1))
    phase = sample_uniform(x, (0.0, 2.0 * math.pi), (batch, 1, 1, 1))
    tilt = sample_uniform(x, self.banding_tilt_range, (batch, 1, 1, 1))
    coord = rows + tilt * cols
    high = torch.sin(2.0 * math.pi * freq * (coord + 1.0) * 0.5 + phase)
    low = torch.sin(2.0 * math.pi * (freq * 0.25) * (coord + 1.0) * 0.5 + 0.37 * phase)
    band = 1.0 + strength * (0.65 * high + 0.35 * low)
    return x * band

def v2_apply_view_color_shift(self, x):
    # Viewing-angle color shift is low frequency and channel dependent.
    if not self.enable_view_color_shift or torch.rand((), device=x.device) >= self.view_color_shift_prob:
        return x
    batch, channels, height, width = x.shape
    if channels != 3:
        return x
    yy, xx = self._coordinate_grid(x)
    rows = yy[:, :1].reshape(1, 1, height, 1)
    cols = xx[:1, :].reshape(1, 1, 1, width)
    ax = sample_uniform(x, (-1.0, 1.0), (batch, 1, 1, 1))
    ay = sample_uniform(x, (-1.0, 1.0), (batch, 1, 1, 1))
    field = ax * cols + ay * rows
    field = field / field.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-4)
    strength = sample_uniform(x, self.view_color_shift_strength_range, (batch, 1, 1, 1))
    channel_vec = sample_uniform(x, (-1.0, 1.0), (batch, 3, 1, 1))
    channel_vec = channel_vec - channel_vec.mean(dim=1, keepdim=True)
    return x * (1.0 + strength * field * channel_vec)

def v2_apply_sensor_noise(self, x):
    if not self.enable_noise:
        return x
    std = sample_uniform(x, self.noise_std_range, (x.shape[0], 1, 1, 1))
    # sqrt has an infinite derivative at zero. OLED tone mapping creates
    # exact black pixels, so sqrt(clamp_min(0)) produced finite images but
    # Inf/NaN gradients back to the watermark U-Net. A small positive floor
    # preserves signal-dependent shot noise while bounding its Jacobian.
    shot_scale = x.clamp_min(1e-4).sqrt()
    shot = torch.randn_like(x) * std * shot_scale
    read = torch.randn_like(x) * (0.45 * std)
    return x + shot + read

def v2_apply_motion_blur(self, x):
    if self.motion_blur_prob == 0.0 or torch.rand((), device=x.device) >= self.motion_blur_prob:
        return x
    low, high = int(round(self.motion_blur_kernel_range[0])), int(round(self.motion_blur_kernel_range[1]))
    if low % 2 == 0:
        low += 1
    if high % 2 == 0:
        high -= 1
    kernel_size = max(3, low if high < low else int(torch.randint(low, high + 1, (), device=x.device).item()) | 1)
    pad = kernel_size // 2
    kernel = torch.zeros((x.shape[1], 1, kernel_size, kernel_size), device=x.device, dtype=x.dtype)
    if torch.rand((), device=x.device) < 0.5:
        kernel[:, 0, pad, :] = 1.0 / kernel_size
    else:
        kernel[:, 0, :, pad] = 1.0 / kernel_size
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(padded, kernel, groups=x.shape[1])

def v2_apply_reflection_haze(self, x):
    # Glass cover adds weak haze and localized white/gray reflection.
    if not self.enable_reflection or torch.rand((), device=x.device) >= self.reflection_prob:
        return x
    batch, _, height, width = x.shape
    yy, xx = self._coordinate_grid(x)
    rows = yy[:, :1].reshape(1, 1, height, 1)
    cols = xx[:1, :].reshape(1, 1, 1, width)
    haze = sample_uniform(x, self.haze_strength_range, (batch, 1, 1, 1))
    haze_color = sample_uniform(x, (0.82, 1.0), (batch, 3, 1, 1))
    x = x * (1.0 - haze) + haze_color * haze

    cx = sample_uniform(x, (-0.8, 0.8), (batch, 1, 1, 1))
    cy = sample_uniform(x, (-0.8, 0.8), (batch, 1, 1, 1))
    sx = sample_uniform(x, (0.18, 0.75), (batch, 1, 1, 1))
    sy = sample_uniform(x, (0.08, 0.42), (batch, 1, 1, 1))
    angle = sample_uniform(x, (-0.9, 0.9), (batch, 1, 1, 1))
    x0 = cols - cx
    y0 = rows - cy
    xr = torch.cos(angle) * x0 + torch.sin(angle) * y0
    yr = -torch.sin(angle) * x0 + torch.cos(angle) * y0
    mask = torch.exp(-(xr.square() / sx.square().clamp_min(1e-4) + yr.square() / sy.square().clamp_min(1e-4)))
    strength = sample_uniform(x, self.reflection_strength_range, (batch, 1, 1, 1))
    return x + mask * strength

def v2_apply_resample(self, x):
    if not self.enable_resample:
        return x
    _, _, height, width = x.shape
    scale = float(sample_uniform(x, self.resample_scale_range, ()).item())
    mid_h = max(2, int(round(height * scale)))
    mid_w = max(2, int(round(width * scale)))
    if mid_h == height and mid_w == width:
        return x
    x = F.interpolate(x, size=(mid_h, mid_w), mode="bilinear", align_corners=False)
    return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)

def v2_apply_jpeg_proxy(self, x):
    # Differentiable JPEG proxy: block-average mixing and soft quantization.
    # It is off by default for training stability.
    if not self.use_jpeg:
        return x
    batch, channels, height, width = x.shape
    pad_h = (8 - height % 8) % 8
    pad_w = (8 - width % 8) % 8
    padded = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    pooled = F.avg_pool2d(padded, kernel_size=8, stride=8)
    blocky = F.interpolate(pooled, size=padded.shape[-2:], mode="nearest")[..., :height, :width]
    quality = sample_uniform(x, self.jpeg_quality_range, (batch, 1, 1, 1))
    mix = ((100.0 - quality) / 100.0).clamp(0.0, 0.45)
    quant = torch.round(x * 255.0) / 255.0
    quant = x + (quant - x).detach()
    return x * (1.0 - mix) + (0.75 * quant + 0.25 * blocky) * mix

def v3_apply_projector_gamma(self, x):
    gamma = sample_uniform(x, self.gamma_range, (x.shape[0], 1, 1, 1))
    gain = sample_uniform(x, self.brightness_gain, (x.shape[0], 1, 1, 1))
    return x.clamp(0.0, 1.0).pow(gamma) * gain

def v3_apply_brightness_falloff(self, x):
    batch = x.shape[0]
    yy, xx = self._coordinate_grid(x)
    center_x = sample_uniform(x, (-0.20, 0.20), (batch, 1, 1, 1))
    center_y = sample_uniform(x, (-0.20, 0.20), (batch, 1, 1, 1))
    radius2 = ((xx[None, None] - center_x) ** 2 + (yy[None, None] - center_y) ** 2) / 2.0
    strength = sample_uniform(x, self.falloff_strength, (batch, 1, 1, 1))
    mask = (1.0 - strength * radius2).clamp(0.75, 1.0)
    return x * mask

def v3_apply_hotspot(self, x):
    batch = x.shape[0]
    yy, xx = self._coordinate_grid(x)
    center_x = sample_uniform(x, (-0.20, 0.20), (batch, 1, 1, 1))
    center_y = sample_uniform(x, (-0.20, 0.20), (batch, 1, 1, 1))
    radius2 = (xx[None, None] - center_x).square() + (yy[None, None] - center_y).square()
    strength = sample_uniform(x, self.hotspot_strength, (batch, 1, 1, 1))
    sigma = sample_uniform(x, self.hotspot_sigma, (batch, 1, 1, 1))
    hotspot = 1.0 + strength * torch.exp(-radius2 / sigma.square().clamp_min(1e-6))
    return x * hotspot

def v3_apply_surface_texture(self, x):
    batch, _, height, width = x.shape
    small_h, small_w = max(4, height // 24), max(4, width // 24)
    texture = torch.randn(
        batch, 1, small_h, small_w, device=x.device, dtype=x.dtype
    )
    texture = F.interpolate(
        texture, size=(height, width), mode="bilinear", align_corners=False
    )
    minimum = texture.amin(dim=(2, 3), keepdim=True)
    maximum = texture.amax(dim=(2, 3), keepdim=True)
    texture = 2.0 * (texture - minimum) / (maximum - minimum).clamp_min(1e-6) - 1.0
    strength = sample_uniform(x, self.texture_strength, (batch, 1, 1, 1))
    return x * (1.0 + strength * texture)

def v3_apply_projector_pixel_grid(self, x):
    batch = x.shape[0]
    yy, xx = self._coordinate_grid(x)
    phase_x = sample_uniform(x, (0.0, 6.283185307), (batch, 1, 1, 1))
    phase_y = sample_uniform(x, (0.0, 6.283185307), (batch, 1, 1, 1))
    freq_x = sample_uniform(x, (22.0, 58.0), (batch, 1, 1, 1))
    freq_y = sample_uniform(x, (22.0, 58.0), (batch, 1, 1, 1))
    vertical = torch.sin(freq_x * xx[None, None] + phase_x)
    horizontal = torch.sin(freq_y * yy[None, None] + phase_y)
    grid = 0.5 * (vertical + horizontal)
    strength = sample_uniform(x, self.pixel_grid_strength, (batch, 1, 1, 1))
    return x * (1.0 + strength * grid)

def v3_apply_moire(self, x):
    batch = x.shape[0]
    yy, xx = self._coordinate_grid(x)
    theta = sample_uniform(x, (0.0, 3.141592654), (batch, 1, 1, 1))
    freq = sample_uniform(x, (7.0, 20.0), (batch, 1, 1, 1))
    phase = sample_uniform(x, (0.0, 6.283185307), (batch, 1, 1, 1))
    directional = torch.sin(
        freq * (torch.cos(theta) * xx[None, None] + torch.sin(theta) * yy[None, None])
        + phase
    )
    radius = torch.sqrt(xx.square() + yy.square()).clamp_min(1e-6)
    radial = torch.sin(freq * 1.7 * radius[None, None] + phase)
    pattern = 0.5 * directional + 0.5 * radial
    color = sample_uniform(x, (0.7, 1.3), (batch, 3, 1, 1))
    strength = sample_uniform(x, self.moire_strength, (batch, 1, 1, 1))
    return x + strength * pattern * color

def v3_apply_defocus_blur(self, x):
    sigma = sample_uniform(x, self.blur_sigma, (x.shape[0],))
    index = torch.randint(
        len(self.blur_kernel_choices), (), device=x.device
    ).item()
    blurred = gaussian_blur(x, self.blur_kernel_choices[index], sigma)

    batch = x.shape[0]
    yy, xx = self._coordinate_grid(x)
    center_x = sample_uniform(x, (-0.7, 0.7), (batch, 1, 1, 1))
    center_y = sample_uniform(x, (-0.7, 0.7), (batch, 1, 1, 1))
    radius = torch.sqrt(
        (xx[None, None] - center_x).square()
        + (yy[None, None] - center_y).square()
    )
    radius = radius / radius.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    blur_mix = sample_uniform(x, self.blur_mix_range, (batch, 1, 1, 1))
    mask = (0.25 + 0.75 * radius) * blur_mix
    return x * (1.0 - mask).clamp_min(0.0) + blurred * mask.clamp(0.0, 1.0)

def v3_apply_lens_distortion(self, x):
    batch, _, _, _ = x.shape
    yy, xx = self._coordinate_grid(x)
    xx = xx[None].expand(batch, -1, -1)
    yy = yy[None].expand(batch, -1, -1)
    radius2 = xx.square() + yy.square()
    strength = sample_uniform(x, self.lens_distortion, (batch, 1, 1))
    sign = torch.where(
        torch.rand(batch, 1, 1, device=x.device) < 0.5,
        -torch.ones(batch, 1, 1, device=x.device, dtype=x.dtype),
        torch.ones(batch, 1, 1, device=x.device, dtype=x.dtype),
    )
    scale = 1.0 + sign * strength * radius2
    grid = torch.stack((xx * scale, yy * scale), dim=-1)
    return F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=True
    )

def v3_apply_perspective_or_keystone_warp(self, x):
    batch, _, height, width = x.shape
    yy, xx = self._coordinate_grid(x)
    xx = xx[None].expand(batch, -1, -1)
    yy = yy[None].expand(batch, -1, -1)
    magnitude = sample_uniform(x, self.perspective_distortion, (batch, 1, 1))
    signs = torch.where(
        torch.rand(batch, 3, 1, device=x.device) < 0.5,
        -torch.ones(batch, 3, 1, device=x.device, dtype=x.dtype),
        torch.ones(batch, 3, 1, device=x.device, dtype=x.dtype),
    )
    kx = magnitude * signs[:, 0:1]
    ky = magnitude * signs[:, 1:2]
    qx = magnitude * signs[:, 2:3]
    grid_x = xx + kx * yy + qx * yy.square()
    grid_y = yy + ky * xx
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=True
    )

def v3_apply_ambient_light_and_contrast(self, x):
    shape = (x.shape[0], 1, 1, 1)
    contrast = sample_uniform(x, self.contrast_range, shape)
    ambient = sample_uniform(x, self.ambient_light_range, shape)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    return x * (1.0 - ambient) + ambient

def v3_apply_color_shift(self, x):
    shape = (x.shape[0], 3, 1, 1)
    gain = sample_uniform(x, self.color_gain_range, shape)
    bias = sample_uniform(x, self.color_bias_range, shape)
    return x * gain + bias

def v3_apply_camera_noise(self, x):
    std = sample_uniform(x, self.noise_std_range, (x.shape[0], 1, 1, 1))
    return x + torch.randn_like(x) * std

def v4_simulate_lowres_display(self, x, params):
    # LED walls have a lower effective spatial resolution than the camera
    # output. Rendering low-res first creates true detail loss and blocky
    # edges before bead structure is applied.
    _, _, height, width = x.shape
    scale = float(params["downsample_scale"])
    pitch = int(params["pitch"])
    low_h = max(2, min(height, int(round(height * scale))))
    low_w = max(2, min(width, int(round(width * scale))))
    low_h = max(2, min(low_h, max(2, height // max(1, pitch // 2))))
    low_w = max(2, min(low_w, max(2, width // max(1, pitch // 2))))
    low = F.interpolate(x, size=(low_h, low_w), mode="area")
    blocky = F.interpolate(low, size=(height, width), mode="nearest")
    smooth = F.interpolate(low, size=(height, width), mode="bilinear", align_corners=False)
    mix = sample_uniform(x, (0.25, 0.65), (x.shape[0], 1, 1, 1))
    return blocky * mix + smooth * (1.0 - mix)

def v4_build_led_pattern(self, x, params):
    # The mask represents light emitted by LED beads and darker gaps
    # between beads. It is built in display coordinates, not overlaid as an
    # independent texture after camera capture.
    _, channels, height, width = x.shape
    pitch = int(params["pitch"])
    radius = float(params["dot_radius"])
    yy = torch.arange(height, device=x.device, dtype=x.dtype).reshape(height, 1)
    xx = torch.arange(width, device=x.device, dtype=x.dtype).reshape(1, width)
    phase_x = torch.randint(0, pitch, (), device=x.device).to(dtype=x.dtype)
    phase_y = torch.randint(0, pitch, (), device=x.device).to(dtype=x.dtype)
    jitter = 0.08 * pitch * torch.sin(0.19 * yy + 0.13 * xx)
    cell_x = torch.remainder(xx + phase_x + jitter, pitch) / max(pitch - 1, 1)
    cell_y = torch.remainder(yy + phase_y - jitter, pitch) / max(pitch - 1, 1)

    if self.subpixel_mode == "rgb_triplet" and channels == 3:
        centers = x.new_tensor([0.28, 0.50, 0.72]).reshape(3, 1, 1)
        dx = cell_x[None] - centers
        dy = cell_y[None] - 0.50
        distance2 = dx.square() + dy.square()
    else:
        dx = cell_x - 0.50
        dy = cell_y - 0.50
        distance2 = (dx.square() + dy.square())[None].expand(channels, -1, -1)

    if self.dot_shape == "soft_disk":
        bead = (1.0 - torch.sqrt(distance2.clamp_min(1e-6)) / radius).clamp(0.0, 1.0)
    else:
        bead = torch.exp(-distance2 / max(2.0 * radius * radius, 1e-6))
    bead = bead / bead.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return bead[None]

def v4_apply_subpixel_pattern(self, x, pattern, params):
    # Dark gaps reduce emitted light while bead centers keep or amplify it.
    gap = float(params["gap_strength"])
    dot = float(params["dot_strength"])
    emission = (1.0 - gap) + gap * pattern
    return x * emission * dot

def v4_apply_bloom(self, x, params):
    # Bright LED content bleeds into neighboring pixels in camera capture.
    gamma = params["gamma"]
    contrast = params["contrast_gain"]
    gain = params["brightness_gain"]
    x = x.clamp(1e-6, 1.0).pow(gamma)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean
    x = x * gain
    highlight = (x - 0.62).clamp_min(0.0)
    bloom = gaussian_blur(highlight, 5, sample_uniform(x, (0.8, 1.7), (x.shape[0],)))
    x = x + params["bloom_strength"] * bloom
    if self.highlight_clip:
        x = x - 0.08 * (x - 1.0).clamp_min(0.0)
    return x

def v4_apply_color_response(self, x):
    if x.shape[1] != 3:
        return x
    gain = sample_uniform(
        x, (1.0 - self.color_shift, 1.0 + self.color_shift), (x.shape[0], 3, 1, 1)
    )
    shifted = torch.cat(
        (
            torch.roll(x[:, 0:1], shifts=1, dims=3),
            x[:, 1:2],
            torch.roll(x[:, 2:3], shifts=-1, dims=2),
        ),
        dim=1,
    )
    return 0.86 * x * gain + 0.14 * shifted

def v4_apply_scanline_artifact(self, x, params):
    # Scanlines approximate rolling shutter / LED refresh mismatch.
    if not self.enable_scanline or torch.rand((), device=x.device) >= self.scanline_prob:
        return x
    batch, _, height, _ = x.shape
    rows = torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype)
    phase = sample_uniform(x, (0.0, 6.283185307), (batch, 1, 1, 1))
    band_center = sample_uniform(x, (-1.0, 1.0), (batch, 1, 1, 1))
    freq = params["scanline_frequency"]
    stripe = torch.sin(freq * rows.reshape(1, 1, height, 1) + phase)
    rolling_band = torch.exp(
        -((rows.reshape(1, 1, height, 1) - band_center).square()) / 0.08
    )
    modulation = 1.0 + params["scanline_strength"] * (0.6 * stripe - 0.4 * rolling_band)
    return x * modulation

def v4_apply_moire_artifact(self, x, params):
    # A tiny resample plus directional waves creates sampling interference
    # between the LED grid and the camera sensor.
    if not self.enable_moire:
        return x
    batch, _, height, width = x.shape
    scale = float(params["resample_jitter"])
    mid_h = max(2, int(round(height * scale)))
    mid_w = max(2, int(round(width * scale)))
    if mid_h != height or mid_w != width:
        x = F.interpolate(x, size=(mid_h, mid_w), mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)

    yy, xx = self._coordinate_grid(x)
    theta = sample_uniform(x, (0.0, 3.141592654), (batch, 1, 1, 1))
    freq = sample_uniform(x, (10.0, 36.0), (batch, 1, 1, 1))
    phase = sample_uniform(x, (0.0, 6.283185307), (batch, 1, 1, 1))
    wave = torch.sin(
        freq * (torch.cos(theta) * xx[None, None] + torch.sin(theta) * yy[None, None])
        + phase
    )
    tilt = sample_uniform(x, (-1.0, 1.0), (batch, 1, 1, 1))
    view = 1.0 - self.view_falloff_strength * (tilt * xx[None, None]).abs()
    return x * view + params["moire_strength"] * wave

def v4_perspective_warp_if_available(self, x, params):
    if not self.enable_perspective:
        return x
    batch, _, _, _ = x.shape
    yy, xx = self._coordinate_grid(x)
    xx = xx[None].expand(batch, -1, -1)
    yy = yy[None].expand(batch, -1, -1)
    strength = params["perspective"]
    signs = torch.where(
        torch.rand(batch, 3, 1, device=x.device) < 0.5,
        -torch.ones(batch, 3, 1, device=x.device, dtype=x.dtype),
        torch.ones(batch, 3, 1, device=x.device, dtype=x.dtype),
    )
    grid_x = xx + strength * signs[:, 0:1] * yy + strength * signs[:, 1:2] * yy.square()
    grid_y = yy + strength * signs[:, 2:3] * xx
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)

def v4_apply_camera_degradation(self, x, params):
    # Camera capture adds optical blur, small geometric disturbance,
    # resampling loss and sensor noise after the LED image is emitted.
    x = v4_perspective_warp_if_available(self, x, params)
    x = gaussian_blur(x, 3, params["blur_sigma"])
    if torch.rand((), device=x.device) < 0.5:
        _, _, height, width = x.shape
        scale = sample_uniform(x, (0.94, 1.06), ()).item()
        mid_h = max(2, int(round(height * scale)))
        mid_w = max(2, int(round(width * scale)))
        x = F.interpolate(x, size=(mid_h, mid_w), mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    x = x + torch.randn_like(x) * params["noise_std"]
    return x

import kornia
import math
import numpy as np
import random
import torch
import torch.nn as nn
from kornia.geometry.transform import (
    get_perspective_transform,
    get_rotation_matrix2d,
    warp_affine,
    warp_perspective,
)


# The vendored official implementation uses Kornia's former top-level API.
_KORNIA_COMPAT_ALIASES = {
    "get_perspective_transform": get_perspective_transform,
    "get_rotation_matrix2d": get_rotation_matrix2d,
    "warp_affine": warp_affine,
    "warp_perspective": warp_perspective,
}
for _name, _function in _KORNIA_COMPAT_ALIASES.items():
    if not hasattr(kornia, _name):
        setattr(kornia, _name, _function)

def perspective(image, device, d=8):
    """Original PIMoG random four-corner perspective transform."""
    batch, _, height, width = image.shape
    image_size = height
    points_src = torch.ones(batch, 4, 2)
    points_dst = torch.ones(batch, 4, 2)
    for i in range(batch):
        points_src[i] = torch.tensor([
            [0.0, 0.0], [width - 1.0, 0.0],
            [width - 1.0, height - 1.0], [0.0, height - 1.0],
        ])
        offsets = [random.uniform(-d, d) for _ in range(8)]
        tl_x, tl_y, bl_x, bl_y, tr_x, tr_y, br_x, br_y = offsets
        points_dst[i] = torch.tensor([
            [tl_x, tl_y],
            [tr_x + image_size, tr_y],
            [br_x + image_size, br_y + image_size],
            [bl_x, bl_y + image_size],
        ])
    matrix = kornia.get_perspective_transform(points_src, points_dst).to(device)
    return kornia.warp_perspective(image.float(), matrix, dsize=(height, width)).to(device)


def _moire_pattern(size, theta, center_x, center_y):
    pattern = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            radial = 0.5 + 0.5 * math.cos(
                2 * math.pi * np.sqrt((i + 1 - center_x) ** 2 + (j + 1 - center_y) ** 2)
            )
            directional = 0.5 + 0.5 * math.cos(
                math.cos(theta / 180 * math.pi) * (j + 1)
                + math.sin(theta / 180 * math.pi) * (i + 1)
            )
            pattern[i, j] = np.min([radial, directional])
    return (pattern + 1) / 2


def _light_distortion(kind, image):
    mask = np.zeros(image.shape)
    mask_2d = np.zeros((image.shape[2], image.shape[3]))
    a = 0.7 + np.random.rand(1) * 0.2
    b = 1.1 + np.random.rand(1) * 0.2
    if kind == 0:
        direction = np.random.randint(1, 5)
        for i in range(image.shape[2]):
            mask_2d[i, :] = -((b - a) / (mask.shape[2] - 1)) * (i - mask.shape[3]) + a
        if direction in (2, 3, 4):
            mask_2d = np.rot90(mask_2d, 1)
        for batch in range(image.shape[0]):
            for channel in range(image.shape[1]):
                mask[batch, channel] = mask_2d
    else:
        x = np.random.randint(0, mask.shape[2])
        y = np.random.randint(0, mask.shape[3])
        # Preserve the official PIMoG reference geometry.
        max_len = np.max([
            np.sqrt(x ** 2 + y ** 2), np.sqrt((x - 255) ** 2 + y ** 2),
            np.sqrt(x ** 2 + (y - 255) ** 2),
            np.sqrt((x - 255) ** 2 + (y - 255) ** 2),
        ])
        for i in range(mask.shape[2]):
            for j in range(mask.shape[3]):
                mask[:, :, i, j] = np.sqrt((i - x) ** 2 + (j - y) ** 2) / max_len * (a - b) + b
    return mask


def _moire_distortion(image):
    texture = np.zeros(image.shape)
    for channel in range(3):
        theta = np.random.randint(0, 180)
        center_x = np.random.rand(1) * image.shape[2]
        center_y = np.random.rand(1) * image.shape[3]
        texture[:, channel] = _moire_pattern(image.shape[2], theta, center_x, center_y)
    return texture



