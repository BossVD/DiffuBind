"""Digital distortions for watermark EVALUATION, with explicit fixed presets.

Input/output: RGB float tensors [B, 3, H, W] in [0, 1], same device and shape.
Output is float32. JPEG uses a real Pillow encode/decode on CPU (not a training
surrogate); this module is not intended as a differentiable training noise layer.
No attack modifies its input. Crop ratios denote retained AREA, resize ratios
denote retained SIDE LENGTH. All geometry is restored to the input H x W.

Preview an existing watermarked image (no decoder/checkpoint needed)::

    python digital_attacks.py \
        --input watermarked.png --output_dir outputs/digital_preview

For extraction metrics use eval_watermark_robustness.py --digital_attacks all.
Folder workflow: --input_dir <watermarked folder> --output_dir <attack folder>,
then decode_attacked_watermarks.py --input_dir <attack folder> --checkpoint ...
"""

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


# Starting protocol, not a claimed standard benchmark or measured performance.
DIGITAL_ATTACK_PRESETS = {
    **{f'jpeg_q{q}': {'type': 'jpeg', 'quality': q, 'subsampling': 2}
       for q in (90, 70, 50)},
    **{f'gaussian_noise_s{s}': {'type': 'gaussian_noise', 'sigma': float(s)}
       for s in ('0.01', '0.03', '0.05')},
    **{f'gaussian_blur_s{s}': {
        'type': 'gaussian_blur', 'sigma': float(s), 'kernel_size': 11,
        'padding': 'reflect',
    } for s in ('0.5', '1.0', '1.5')},
    **{f'resize_r{r}': {
        'type': 'resize', 'side_ratio': float(r),
        'interpolation': 'bilinear', 'antialias': True,
    } for r in ('0.75', '0.5', '0.25')},
    **{f'{mode}_crop_a{a}': {
        'type': 'crop', 'area_ratio': float(a), 'position': mode,
        'aspect_ratio': 'same_as_input',
        'interpolation': 'bilinear', 'antialias': True,
    } for mode in ('center', 'random') for a in ('0.9', '0.75', '0.5')},
    **{f'brightness_f{f}': {'type': 'brightness', 'factor': float(f)}
       for f in ('0.8', '1.2')},
}


def parse_digital_attacks(value):
    """Accept 'all', 'none'/empty, or comma-separated preset names."""
    value = value.strip().lower()
    if value in ('', 'none'):
        return []
    if value == 'all':
        return list(DIGITAL_ATTACK_PRESETS)
    names = [part.strip() for part in value.split(',') if part.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError('Digital attacks must be nonempty and contain no duplicates')
    unknown = [name for name in names if name not in DIGITAL_ATTACK_PRESETS]
    if unknown:
        raise ValueError(
            f'Unknown digital attack(s): {unknown}. '
            f'Available: {", ".join(DIGITAL_ATTACK_PRESETS)}'
        )
    return names


def attack_seed(base_seed, dataset_index, attack_name, repeat_index):
    """Stable local RNG seed, independent of attack order and Python hash seed."""
    key = f'{base_seed}:{dataset_index}:{attack_name}:{repeat_index}'
    return int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'big') % (2**63)


class DigitalAttack:
    """One fixed attack. Randomness can use a caller-owned torch.Generator."""

    def __init__(self, name):
        if name not in DIGITAL_ATTACK_PRESETS:
            raise ValueError(f'Unknown digital attack: {name}')
        self.name = name
        self.parameters = copy.deepcopy(DIGITAL_ATTACK_PRESETS[name])
        self.is_random = (
            self.parameters['type'] == 'gaussian_noise'
            or self.parameters.get('position') == 'random'
        )

    def __call__(self, image_01, generator=None):
        if (image_01.ndim != 4 or image_01.shape[1] != 3
                or min(image_01.shape[0], *image_01.shape[-2:]) < 1):
            raise ValueError('Expected nonempty RGB tensor [B, 3, H, W]')
        if not image_01.is_floating_point():
            raise ValueError('Expected floating point pixels in [0, 1]')
        if (not torch.isfinite(image_01).all()
                or image_01.min() < 0 or image_01.max() > 1):
            raise ValueError('Attack input must be finite and in [0, 1]')
        x = image_01.float()
        height, width = x.shape[-2:]
        params = self.parameters
        kind = params['type']

        if kind == 'jpeg':
            outputs = []
            for item in x:
                pixels = (item.detach().cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                with io.BytesIO() as buffer:
                    Image.fromarray(pixels).save(
                        buffer, format='JPEG', quality=params['quality'],
                        subsampling=params['subsampling'], optimize=False,
                    )
                    buffer.seek(0)
                    with Image.open(buffer) as compressed:
                        outputs.append(TF.pil_to_tensor(compressed.convert('RGB')).float() / 255.0)
            result = torch.stack(outputs).to(x.device)
        elif kind == 'gaussian_noise':
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
            result = x + params['sigma'] * noise
        elif kind == 'gaussian_blur':
            kernel = params['kernel_size']
            if min(height, width) <= kernel // 2:
                raise ValueError(f'{self.name} needs H and W > {kernel // 2} for reflect padding')
            result = TF.gaussian_blur(x, [kernel, kernel], [params['sigma']] * 2)
        elif kind == 'resize':
            small_size = [max(1, round(height * params['side_ratio'])),
                          max(1, round(width * params['side_ratio']))]
            result = self._resize(self._resize(x, small_size), [height, width])
        elif kind == 'crop':
            # Integer dimensions approximate retained area; no random aspect ratio.
            side = math.sqrt(params['area_ratio'])
            crop_h = max(1, min(height, round(height * side)))
            crop_w = max(1, min(width, round(width * side)))
            outputs = []
            for item in x:
                if params['position'] == 'random':
                    top = int(torch.randint(height - crop_h + 1, (), device=x.device, generator=generator))
                    left = int(torch.randint(width - crop_w + 1, (), device=x.device, generator=generator))
                else:
                    top, left = (height - crop_h) // 2, (width - crop_w) // 2
                cropped = item[:, top:top + crop_h, left:left + crop_w]
                outputs.append(self._resize(cropped, [height, width]))
            result = torch.stack(outputs)
        elif kind == 'brightness':
            result = x * params['factor']
        else:
            raise ValueError(f'Unsupported attack type: {kind}')
        return result.clamp(0.0, 1.0)

    @staticmethod
    def _resize(x, size):
        return TF.resize(x, size, interpolation=InterpolationMode.BILINEAR, antialias=True)

    def apply_seeded(self, image_01, dataset_indices, base_seed=42, repeat_index=0):
        """Per-image local RNG; never advances the embedding/global RNG stream.

        For a fixed source tensor, results are independent of batch partitioning,
        attack selection/order, and the number of repeats of OTHER attacks.
        Reproducibility is within the same software/device environment.
        """
        if len(dataset_indices) != image_01.shape[0]:
            raise ValueError('dataset_indices must have one index per image')
        if not self.is_random:
            return self(image_01)
        outputs = []
        for index, item in zip(dataset_indices, image_01):
            generator = torch.Generator(device=image_01.device)
            generator.manual_seed(attack_seed(base_seed, int(index), self.name, repeat_index))
            outputs.append(self(item.unsqueeze(0), generator=generator))
        return torch.cat(outputs)


def save_tensor_png(image_01, path):
    """Round to 8-bit once, then store losslessly without further compression loss."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    TF.to_pil_image((image_01[0].cpu() * 255).round().to(torch.uint8)).save(path)


def attack_image_folder(input_dir, output_dir, names, seed=42, repeats=1):
    """Attack only images directly in input_dir; retain a clean disk baseline.

    Each record identifies the original filename, attack and random repeat.
    PNG outputs intentionally include 8-bit storage quantization, just as the
    subsequent standalone decoder will see them. No embedding is performed.
    """
    if repeats < 1:
        raise ValueError('repeats must be positive')
    source_dir = Path(input_dir).resolve()
    destination = Path(output_dir).resolve()
    if not source_dir.is_dir():
        raise ValueError(f'Input directory does not exist: {source_dir}')
    if destination == source_dir:
        raise ValueError('Input and output directories must be different')
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    sources = sorted(
        (path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() in extensions),
        key=lambda path: (path.name.lower(), path.name),
    )
    if not sources:
        raise ValueError(f'No supported images directly in {source_dir}')
    # Validate before writing. A new/empty destination prevents stale images
    # from earlier attack selections from contaminating the next evaluation.
    attacks = {name: DigitalAttack(name) for name in names}
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f'Use a new or empty output directory: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {
        'format': 'digital-attacks-folder-v1', 'status': 'running',
        'input_dir': str(source_dir), 'seed': seed, 'random_repeats': repeats,
        'num_sources': len(sources),
        'storage': '8-bit RGB PNG, rounded after each independent attack',
        'attacks': {'clean': {'type': 'clean'}, **{
            name: attack.parameters for name, attack in attacks.items()
        }},
        'records': [],
    }

    def write_manifest():
        with (destination / 'manifest.json').open('w', encoding='utf-8') as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)

    write_manifest()
    try:
        with torch.inference_mode():
            for index, source_path in enumerate(sources):
                with Image.open(source_path) as source:
                    image_01 = TF.pil_to_tensor(ImageOps.exif_transpose(source).convert('RGB')).float().unsqueeze(0) / 255.0
                # The index prefix prevents same-stem files (a.jpg / a.png)
                # from colliding when saved as PNG.
                output_name = f'{index:06d}_{source_path.stem}.png'
                for name, attack in {'clean': None, **attacks}.items():
                    count = repeats if attack is not None and attack.is_random else 1
                    for repeat in range(count):
                        attacked = image_01 if attack is None else attack.apply_seeded(image_01, [index], seed, repeat)
                        relative = Path(name) / f'r{repeat}' / output_name
                        save_tensor_png(attacked, destination / relative)
                        manifest['records'].append({
                            'source_index': index, 'source_image': source_path.name,
                            'attack': name, 'repeat_index': repeat,
                            'output_image': relative.as_posix(),
                            'image_size_hw': list(image_01.shape[-2:]),
                        })
                write_manifest()
                print(f'[Digital attacks] {index + 1}/{len(sources)}: {source_path.name}')
    except BaseException:
        manifest['status'] = 'incomplete'
        write_manifest()
        raise
    manifest['status'] = 'completed'
    write_manifest()
    print(f'[Digital attacks] Saved {len(manifest["records"])} images and manifest to {destination}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description='Apply digital attacks to existing watermarked images')
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input', help='Single existing watermarked image; preview mode')
    inputs.add_argument('--input_dir', help='Folder of existing watermarked images (non-recursive)')
    parser.add_argument('--output_dir', default='./outputs/digital_preview')
    parser.add_argument('--attacks', default='all', help='all or comma-separated preset names')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=1, help='Repeats for random attacks only')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    names = parse_digital_attacks(args.attacks)
    if args.input_dir:
        attack_image_folder(args.input_dir, args.output_dir, names, args.seed, args.repeats)
        return
    with Image.open(args.input) as source:
        source_rgb = ImageOps.exif_transpose(source).convert('RGB')
        image_01 = TF.pil_to_tensor(source_rgb).float().unsqueeze(0) / 255.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rgb.save(output_dir / 'clean.png')
    manifest = {
        'input': str(Path(args.input).resolve()), 'seed': args.seed,
        'image_size_hw': list(image_01.shape[-2:]),
        'note': 'Preview only; no message extraction. Outputs saved as lossless PNG after attack.',
        'attacks': {},
    }
    with torch.inference_mode():
        for name in names:
            attack = DigitalAttack(name)
            files = []
            for repeat in range(args.repeats if attack.is_random else 1):
                attacked = attack.apply_seeded(image_01, [0], args.seed, repeat)
                filename = f'{name}_r{repeat}.png'
                TF.to_pil_image((attacked[0] * 255).round().to(torch.uint8)).save(output_dir / filename)
                files.append(filename)
            manifest['attacks'][name] = {'parameters': attack.parameters, 'files': files}
    with (output_dir / 'manifest.json').open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f'[Digital attacks] Saved {len(names)} attack settings to {output_dir.resolve()}')


if __name__ == '__main__':
    main()
