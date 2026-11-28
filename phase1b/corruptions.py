"""Display-domain audit approximations; parameters require source-only calibration."""
import hashlib
import json
import numpy as np
from scipy.ndimage import gaussian_filter

KINDS = ('speckle_like', 'gaussian', 'contrast', 'gain', 'blur', 'attenuation', 'reverberation_like')

def corrupt(image, kind, strength, *, sample_id, seed=1729, bounds=None):
    if bounds is None:
        raise ValueError('Explicit audited bounds required')
    lo, hi = map(float, bounds)
    x = np.asarray(image)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite 2D image')
    if not np.isfinite([lo, hi, strength]).all() or hi <= lo or strength < 0:
        raise ValueError('Invalid bounds or strength')
    if x.min() < lo or x.max() > hi:
        raise ValueError('Input outside audited bounds; no silent rescaling')
    if kind not in KINDS or not sample_id:
        raise ValueError('Known corruption and stable sample ID required')
    if kind in ('contrast', 'attenuation') and strength > 1:
        raise ValueError('Strength must be at most one')
    key = json.dumps([int(seed), str(sample_id), kind], separators=(',', ':')).encode()
    derived_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
    rng = np.random.Generator(np.random.PCG64(derived_seed))
    z = (x.astype(np.float64) - lo) / (hi - lo)
    if strength == 0:
        return x.copy(), {'clipped_fraction': 0., 'derived_seed': derived_seed}
    if kind == 'speckle_like':
        # Positive mean-one lognormal multiplier; CV is strength.
        sigma = np.sqrt(np.log1p(strength**2))
        y = z * np.exp(sigma * rng.normal(size=z.shape) - sigma**2 / 2)
    elif kind == 'gaussian':
        y = z + strength * rng.normal(size=z.shape)
    elif kind == 'contrast':
        y = z.mean() + (1-strength) * (z-z.mean())
    elif kind == 'gain':
        y = z * np.exp(rng.choice([-1, 1]) * strength)
    elif kind == 'blur':
        y = gaussian_filter(z, sigma=strength, mode='reflect', truncate=4.)
    elif kind == 'attenuation':
        yy, xx = np.mgrid[0:z.shape[0], 0:z.shape[1]]
        cy, cx = rng.uniform(.25, .75, 2) * np.asarray(z.shape)
        mask = np.exp(-.5*((yy-cy)/(.2*z.shape[0]))**2-.5*((xx-cx)/(.2*z.shape[1]))**2)
        y = z * (1-strength*mask)
    else:
        # Smooth positive clutter field, not a propagation/reverberation simulator.
        field = gaussian_filter(rng.exponential(size=z.shape), sigma=3., mode='reflect')
        y = z + strength * field / field.mean()
    fraction = float(np.mean((y < 0) | (y > 1)))
    result = (np.clip(y, 0, 1)*(hi-lo)+lo).astype(np.float32)
    return result, {'clipped_fraction': fraction, 'derived_seed': derived_seed,
                    'raw_min': float(y.min()), 'raw_max': float(y.max())}
