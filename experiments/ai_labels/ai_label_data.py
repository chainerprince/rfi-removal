"""Label-free input normalization and source-group isolation for the AI-label grid.

Dataset-specific readers must provide native features and verified source IDs.
This module does not infer the annotation format or access human test scores.
"""
from collections import Counter

import numpy as np

IQR_DIVISOR = 1.3489795003921634


def normalize_features(features):
    """Normalize each local/mean B/A image independently using its median/IQR.

    Input order is [local B, local A, mean B, mean A], before normalization.
    Context is averaged across aligned antennas before entering this function.
    Float context uses exact float percentiles, never uint8 histogram rounding.
    """
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 3 or values.shape[0] != 4 or not all(values.shape[1:]):
        raise ValueError('Expected four nonempty native time-frequency images.')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Power features must be finite and nonnegative.')
    quantiles = np.percentile(values, [25, 50, 75], axis=(1, 2), method='linear')
    location = quantiles[1].astype(np.float32)
    scale = np.maximum((quantiles[2] - quantiles[0]) / IQR_DIVISOR, 1.).astype(np.float32)
    normalized = (values - location[:, None, None]) / scale[:, None, None]
    if not np.isfinite(normalized).all():
        raise ValueError('Nonfinite normalized features.')
    return normalized, dict(median=location.tolist(), scale=scale.tolist())


def split_source_groups(records, *, validation_fraction=.2, seed=163,
                        reserved_frames=(), reserved_blocks=(), reserved_groups=()):
    """Assign entire source groups to one split, after excluding human reserves.

    Each row needs frame_id, block and source_group strings. A dataset reader
    must resolve source_group from observing provenance, not from image IDs.
    Exact human frames/blocks are excluded even when source exclusion is empty.
    Returned identifiers and exclusions belong in private experiment storage.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError('Validation fraction must lie strictly between zero and one.')
    rows = list(records)
    keys = ('frame_id', 'block', 'source_group')
    if any(not all(isinstance(r.get(k), str) and r[k] for k in keys) for r in rows):
        raise ValueError('Require nonempty frame_id, block and source_group strings.')
    if len({r['frame_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate frame IDs.')
    block_groups = {}
    for r in rows:
        if r['block'] in block_groups and block_groups[r['block']] != r['source_group']:
            raise ValueError('One block cannot belong to different source groups.')
        block_groups[r['block']] = r['source_group']
    reserved_frames, reserved_blocks, reserved_groups = map(
        set, (reserved_frames, reserved_blocks, reserved_groups))
    excluded = [r for r in rows if r['frame_id'] in reserved_frames
                or r['block'] in reserved_blocks or r['source_group'] in reserved_groups]
    excluded_ids = {r['frame_id'] for r in excluded}
    retained = [r for r in rows if r['frame_id'] not in excluded_ids]
    counts = Counter(r['source_group'] for r in retained)
    groups = sorted(counts)
    if len(groups) < 2:
        raise ValueError('Need at least two nonreserved source groups for independent splits.')
    rng = np.random.default_rng(seed)
    best = None
    # Group sizes may preclude exactly 80:20. Search seeded orders and retain
    # the closest attainable prefix, with no label or test-score dependence.
    target = len(retained) * validation_fraction
    for _ in range(512):
        order = rng.permutation(groups).tolist()
        cumulative = np.cumsum([counts[g] for g in order])[:-1]
        index = int(np.argmin(np.abs(cumulative - target)))
        distance = float(abs(cumulative[index] - target))
        if best is None or distance < best[0]:
            best = (distance, set(order[:index + 1]))
    validation_groups = best[1]
    assignments = {r['frame_id']: ('validation' if r['source_group'] in validation_groups else 'train')
                   for r in retained}
    return dict(seed=seed, requested_validation_fraction=validation_fraction,
                assignments=assignments,
                excluded_frame_ids=sorted(excluded_ids),
                group_assignment={g: ('validation' if g in validation_groups else 'train') for g in groups},
                frame_counts=dict(Counter(assignments.values())))
