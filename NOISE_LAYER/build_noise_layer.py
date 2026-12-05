"""Factory and composition utilities for degradation layers."""

import torch
import torch.nn as nn

from .branches import build_branch, canonical_noise_name, BRANCH_TO_LEGACY


class MixedNoiseLayer(nn.Module):
    """Select one degradation layer for the whole batch on each forward call."""

    def __init__(self, layers, probs=None, names=None):
        super().__init__()
        if not layers:
            raise ValueError("layers must not be empty")
        self.layers = nn.ModuleList(layers)
        if names is None:
            names = [layer.__class__.__name__ for layer in layers]
        if len(names) != len(layers):
            raise ValueError("names must match layers")
        self.names = [canonical_noise_name(name) for name in names]
        self.last_index = None
        self.last_name = None
        if probs is None:
            probs = [1.0 / len(layers)] * len(layers)
        if len(probs) != len(layers) or any(float(p) < 0 for p in probs):
            raise ValueError("probs must be non-negative and match layers")
        probs_tensor = torch.tensor(probs, dtype=torch.float32)
        if probs_tensor.sum() <= 0:
            raise ValueError("at least one probability must be positive")
        self.register_buffer("probs", probs_tensor / probs_tensor.sum())

    def _distribution(self, candidates=None, probs=None):
        if candidates is None:
            indices = list(range(len(self.layers)))
        else:
            requested = [canonical_noise_name(name) for name in candidates]
            if not requested:
                raise ValueError("candidates must not be empty")
            unknown = [name for name in requested if name not in self.names]
            if unknown:
                raise ValueError(
                    f"Unknown mixed noise candidates: {unknown}. Available: {self.names}"
                )
            indices = [self.names.index(name) for name in requested]

        if probs is None:
            selected_probs = self.probs[indices]
        else:
            if len(probs) != len(indices) or any(float(p) < 0 for p in probs):
                raise ValueError(
                    "probs must be non-negative and match the selected candidates"
                )
            selected_probs = self.probs.new_tensor(probs)
        if selected_probs.sum() <= 0:
            raise ValueError("at least one selected probability must be positive")
        return indices, selected_probs / selected_probs.sum()

    def forward(self, x, candidates=None, probs=None):
        """Apply one layer, optionally using a curriculum-specific distribution."""
        indices, selected_probs = self._distribution(candidates, probs)
        local_index = torch.multinomial(selected_probs, 1).item()
        index = indices[local_index]
        self.last_index = index
        self.last_name = self.names[index]
        return self.layers[index](x)

    def get_last_name(self):
        return self.last_name


def get_noise_layer_type(config):
    """Return the degradation type selected by ``noise_layer.type``."""
    return canonical_noise_name(config.get("noise_layer", {}).get("type", "none"))


class PIMoGReferenceAdapter(nn.Module):
    """Adapt the vendored, signed-range PIMoG layer to the unit-range API.

    Range conversion/clipping belongs to DiffuBind, not the reference source.
    The reference intentionally retains its original sampling and arithmetic.
    """

    def __init__(self):
        super().__init__()
        from .pimog_reference import ScreenShooting
        self.reference = ScreenShooting()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != x.shape[3]:
            raise ValueError("pimog_reference expects square BCHW RGB images")
        signed = x.clamp(0.0, 1.0).mul(2.0).sub(1.0)
        return self.reference(signed).float().add(1.0).mul(0.5).clamp(0.0, 1.0).to(x.dtype)


def _build_single_noise_layer(noise_type, noise_cfg):
    """Compose one branch from basic/composite operators and its recipe."""
    if canonical_noise_name(noise_type) == "pimog_reference":
        return PIMoGReferenceAdapter()
    return build_branch(noise_type, noise_cfg)


def build_noise_layer(config):
    """Build identity, an operator recipe, or a sampled mixture of recipes."""
    noise_cfg = config.get("noise_layer", {})
    noise_type = get_noise_layer_type(config)

    if noise_type == "none":
        return nn.Identity()
    if noise_type in BRANCH_TO_LEGACY or noise_type == "pimog_reference":
        return _build_single_noise_layer(noise_type, noise_cfg)
    if noise_type == "mixed":
        mixed_cfg = noise_cfg.get("mixed", {})
        candidates = mixed_cfg.get("candidates", None)
        if candidates is None:
            # Backward compatible default for existing configs with
            # mixed_probs: [pimog_prob, projector_prob].
            candidates = ["pimog", "projector"]
            probs = noise_cfg.get("mixed_probs", [0.5, 0.5])
        else:
            candidates = [str(candidate).lower() for candidate in candidates]
            probs = mixed_cfg.get("probs", noise_cfg.get("mixed_probs", None))
        return MixedNoiseLayer(
            layers=[_build_single_noise_layer(candidate, noise_cfg) for candidate in candidates],
            probs=probs,
            names=candidates,
        )
    raise ValueError(
        f"Unsupported noise layer type: {noise_type}. "
        "Expected none, mixed, pimog_reference or branch_1 through branch_4 "
        "(legacy aliases accepted)"
    )
