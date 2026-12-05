"""Decode saved digital-attack images, without embedding or applying attacks.

Reads the manifest produced by digital_attacks.py --input_dir. Ground truth is
optional: --watermark for one shared message, or --watermark_file for a JSON
object {original_filename: actual_embedded_bits}. Never infer labels from clean
decoder predictions. All decoder weights must load successfully.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

from models.watermark_decoder import build_watermark_decoder, load_watermark_decoder_state


def validate_bits(value, length, label):
    if not isinstance(value, str):
        raise ValueError(f'{label}: bits must be a string, including any leading zeros')
    value = value.strip()
    if len(value) != length or any(bit not in '01' for bit in value):
        raise ValueError(f'{label}: expected exactly {length} binary digits (no padding/truncation)')
    return value


def read_attack_records(input_dir):
    root = Path(input_dir).resolve()
    with (root / 'manifest.json').open(encoding='utf-8-sig') as handle:
        manifest = json.load(handle)
    if manifest.get('format') != 'digital-attacks-folder-v1':
        raise ValueError('Expected a folder generated with digital_attacks.py --input_dir')
    if manifest.get('status') != 'completed':
        raise ValueError('Attack generation is incomplete; use a completed attack folder')
    records = manifest.get('records', [])
    if not records:
        raise ValueError('Attack manifest has no image records')
    seen = set()
    for record in records:
        image_path = (root / record['output_image']).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError(f'Image path is outside the attack folder: {record["output_image"]}')
        if image_path in seen:
            raise ValueError(f'Duplicate image record: {record["output_image"]}')
        seen.add(image_path)
        if record['attack'] not in manifest['attacks']:
            raise ValueError(f'Unknown attack in manifest: {record["attack"]}')
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
    return root, manifest, records


def decode_attack_folder(checkpoint_path, input_dir, output=None, watermark=None,
                         watermark_file=None, batch_size=16, device='cuda',
                         config_path=None):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if watermark is not None and watermark_file is not None:
        raise ValueError('Choose watermark OR watermark_file')
    root, manifest, records = read_attack_records(input_dir)
    output = Path(output) if output else root / 'decoded_results.csv'
    if output.suffix.lower() != '.csv':
        raise ValueError('output must be a .csv path')
    selected_device = torch.device(device if torch.cuda.is_available() else 'cpu')
    # Project checkpoints contain config and a dedicated decoder state. The
    # diffusion U-Net is never constructed or loaded onto the GPU here.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or not checkpoint.get('decoder'):
        raise ValueError('Checkpoint must contain trained weights under the decoder key')
    config = checkpoint.get('config', {})
    if config_path:
        import yaml
        with open(config_path, encoding='utf-8-sig') as handle:
            config = yaml.safe_load(handle)
    image_size = int(config.get('data', {}).get('image_size', 128))
    length = int(config.get('data', {}).get('watermark_length', 30))
    if image_size <= 0 or length <= 0:
        raise ValueError('image_size and watermark_length must be positive')
    decoder = build_watermark_decoder(config, watermark_length=length)
    missing, unexpected, mismatched = load_watermark_decoder_state(decoder, checkpoint['decoder'])
    if missing or unexpected or mismatched:
        raise ValueError(
            f'Decoder weights do not match config; missing={missing}, '
            f'unexpected={unexpected}, mismatched={mismatched}. '
            'Use the config that was used to train this checkpoint.'
        )
    decoder.to(selected_device).eval()
    del checkpoint

    expected = {}
    source_names = {record['source_image'] for record in records}
    if watermark is not None:
        shared = validate_bits(watermark, length, '--watermark')
        expected = dict.fromkeys(source_names, shared)
    elif watermark_file is not None:
        with open(watermark_file, encoding='utf-8-sig') as handle:
            mapping = json.load(handle)
        if not isinstance(mapping, dict):
            raise ValueError('watermark_file must contain a JSON object keyed by original filename')
        for name in source_names:
            if name not in mapping:
                raise ValueError(f'Missing original watermark in JSON for {name}')
            expected[name] = validate_bits(mapping[name], length, name)

    # Validate dimensions before producing any results. Applying a hidden
    # resize/center crop here would change the attack being evaluated.
    for record in records:
        if record['image_size_hw'] != [image_size, image_size]:
            raise ValueError(
                f'{record["source_image"]}: saved size {record["image_size_hw"]}, '
                f'checkpoint expects {image_size}x{image_size}. '
                'Use the model-resolution watermarked images; no implicit resizing is performed.'
            )

    rows = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            images = []
            for record in batch:
                with Image.open(root / record['output_image']) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB')
                    if image.size != (image_size, image_size):
                        raise ValueError(f'Image dimensions differ from manifest: {record["output_image"]}')
                    images.append(TF.pil_to_tensor(image).float() / 255.0)
            inputs = torch.stack(images).to(selected_device).mul(2.0).sub(1.0)
            logits = decoder(inputs)
            if logits.shape != (len(batch), length) or not torch.isfinite(logits).all():
                raise ValueError('Decoder returned invalid logits')
            predictions = logits.sigmoid().gt(0.5).cpu().tolist()
            for record, prediction in zip(batch, predictions):
                decoded = ''.join('1' if bit else '0' for bit in prediction)
                original = expected.get(record['source_image'], '')
                errors = sum(a != b for a, b in zip(decoded, original)) if original else None
                rows.append({
                    'source_image': record['source_image'],
                    'attack': record['attack'], 'repeat_index': record['repeat_index'],
                    'image': record['output_image'], 'original_bits': original,
                    'decoded_bits': decoded,
                    'bit_accuracy': 1 - errors / length if errors is not None else '',
                    'ber': errors / length if errors is not None else '',
                    'message_success': int(errors == 0) if errors is not None else '',
                })
            print(f'[Decode] {min(start + batch_size, len(records))}/{len(records)} images')

    grouped = defaultdict(list)
    for row in rows:
        grouped[row['attack']].append(row)
    summary = []
    for name, group in grouped.items():
        summary.append({
            'attack': name, 'num_sources': len({row['source_image'] for row in group}),
            'num_observations': len(group),
            **{output_key: sum(row[input_key] for row in group) / len(group) if expected else ''
               for output_key, input_key in (
                   ('bit_accuracy_mean', 'bit_accuracy'), ('ber_mean', 'ber'),
                   ('message_success_rate', 'message_success'),
               )},
            'parameters': json.dumps(manifest['attacks'][name], sort_keys=True),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_name(f'{output.stem}_by_attack.csv')
    metadata_path = output.with_name(f'{output.stem}_metadata.json')
    for path, data in ((output, rows), (summary_path, summary)):
        with path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    with metadata_path.open('w', encoding='utf-8') as handle:
        json.dump({
            'status': 'completed', 'checkpoint': str(Path(checkpoint_path).resolve()),
            'manifest': str(root / 'manifest.json'),
            'config_override': str(Path(config_path).resolve()) if config_path else None,
            'device': str(selected_device), 'batch_size': batch_size,
            'image_size': image_size, 'watermark_length': length,
            'ground_truth': 'shared' if watermark is not None else 'per_image' if watermark_file else 'none',
            'num_observations': len(rows), 'attack_parameters': manifest['attacks'],
            'preprocessing': 'saved RGB / 255 -> [-1,1]; no resize or crop',
        }, handle, ensure_ascii=False, indent=2)
    print(f'[Decode] Per-image results: {output.resolve()}')
    print(f'[Decode] By-attack results: {summary_path.resolve()}')
    if not expected:
        print('[Decode] No original bits supplied: decoded bits saved; accuracy/BER are blank.')
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description='Decode existing attack-folder images using only the watermark decoder')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input_dir', required=True, help='Output folder from digital_attacks.py --input_dir')
    parser.add_argument('--output', help='Per-image CSV; defaults to input_dir/decoded_results.csv')
    truth = parser.add_mutually_exclusive_group()
    truth.add_argument('--watermark', help='Actual embedded binary string shared by every source image')
    truth.add_argument('--watermark_file', help='JSON object: original_filename -> actual embedded binary string')
    parser.add_argument('--config', help='Optional training YAML if checkpoint config needs an override')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    decode_attack_folder(
        args.checkpoint, args.input_dir, args.output, args.watermark,
        args.watermark_file, args.batch_size, args.device, args.config,
    )


if __name__ == '__main__':
    main()
