"""Joint digital/screen checkpoint selection and atomic checkpoint writes."""

import math
import os

import torch


def get_joint_training_settings(config):
    settings = config.get('joint_training', {})
    if not isinstance(settings, dict):
        raise TypeError('joint_training must be a mapping')
    enabled = settings.get('enabled', False)
    if type(enabled) is not bool:
        raise TypeError('joint_training.enabled must be boolean')
    result = dict(settings, enabled=enabled)
    if not enabled:
        return result
    if not config.get('digital_attacks', {}).get('enabled', False):
        raise ValueError('Joint training requires digital_attacks.enabled=true')
    if str(config.get('noise_layer', {}).get('type', 'none')).lower() == 'none':
        raise ValueError('Joint training requires a screen noise layer')
    validation = config.get('validation', {})
    if (not validation.get('use_fixed_matrix_for_checkpoint', False)
            or not validation.get('fixed_strengths')
            or int(validation.get('fixed_matrix_interval', 1)) != 1):
        raise ValueError('Joint training requires a fixed screen matrix every epoch')
    weight = float(settings.get('screen_score_weight', 0.5))
    if not math.isfinite(weight) or not 0 < weight < 1:
        raise ValueError('joint_training.screen_score_weight must be between 0 and 1')
    result['screen_score_weight'] = weight
    for key in ('max_screen_macro_drop', 'max_screen_worst_drop', 'max_psnr_drop'):
        value = settings.get(key)
        if value is not None:
            value = float(value)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'joint_training.{key} must be finite and nonnegative')
        result[key] = value
    return result


def joint_selection_metrics(screen, digital, quality, settings, score_function, baseline=None):
    """Equal domain weighting, independent of the number of cells per domain."""
    if digital is None:
        raise ValueError('Joint selection requires digital validation in every epoch')
    def score(domain):
        return score_function(
            degraded_macro_acc=domain['macro_acc'],
            degraded_worst_acc=domain['worst_acc'],
            degraded_macro_bce=domain['macro_bce'], **quality,
        )[0]
    screen_score, digital_score = score(screen), score(digital)
    weight = settings['screen_score_weight']
    combined = weight * screen_score + (1 - weight) * digital_score
    current = {
        'screen_macro_acc': screen['macro_acc'],
        'screen_worst_acc': screen['worst_acc'], 'psnr': quality['psnr'],
    }
    baseline = dict(current) if baseline is None else dict(baseline)
    eligible = all(math.isfinite(value) for value in (screen_score, digital_score, combined))
    reasons = []
    for key, metric in (
        ('max_screen_macro_drop', 'screen_macro_acc'),
        ('max_screen_worst_drop', 'screen_worst_acc'),
        ('max_psnr_drop', 'psnr'),
    ):
        limit = settings.get(key)
        if limit is not None and current[metric] < baseline[metric] - limit:
            eligible = False
            reasons.append(metric)
    return {
        'screen_score': screen_score, 'digital_score': digital_score,
        'joint_score': combined, 'joint_eligible': eligible,
        'joint_rejection_reasons': reasons, 'joint_baseline': baseline,
    }


def save_checkpoint_atomic(checkpoint, path):
    """Keep the previous complete file until serialization and fsync succeed.

    An interrupted .tmp is retained for inspection, never used for resume.
    """
    temporary = os.fspath(path) + '.tmp'
    with open(temporary, 'wb') as stream:
        torch.save(checkpoint, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def save_joint_winners(checkpoint, directory):
    """Maintain independent digital, screen and eligible joint bests."""
    status = {}
    for domain in ('digital', 'screen', 'joint'):
        path = os.path.join(directory, f'best_{domain}.pt')
        metric = f'{domain}_score'
        value = float(checkpoint[metric])
        if not math.isfinite(value) or (domain == 'joint' and not checkpoint['joint_eligible']):
            status[domain] = False
            continue
        previous = float('-inf')
        if os.path.exists(path):
            old = torch.load(path, map_location='cpu', weights_only=False)
            if old.get('selection_metric') == metric:
                previous = float(old.get('selection_value', previous))
        updated = value > previous
        if updated:
            candidate = dict(checkpoint, selection_metric=metric, selection_value=value)
            save_checkpoint_atomic(candidate, path)
        status[domain] = updated
    return status
