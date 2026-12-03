"""Original-starter CNN with axial pooling and ten-antenna mean context."""
import numpy as np
from .context_models import ContextSegmentationModel


class GlobalCNN(ContextSegmentationModel):
    """Predict one local mask from local-power and antenna-mean features.

    The two inputs are features of the same single polarization, not two feeds.
    State keys match the reference no-skip, width-8 contextual CNN exactly.
    """
    def __init__(self):
        super().__init__(use_skips=False,base=8,in_channels=2,out_channels=1)


def make_global_features(local, antenna_mean, normalization):
    """Normalize aligned 2D power features at their native shape, without resizing.

    Fixed training statistics are reused across domains; no statistics are fitted
    to the input image. Channels remain local power and same-feed array mean.
    """
    local=np.asarray(local,dtype=np.float32)
    mean=np.asarray(antenna_mean,dtype=np.float32)
    if local.ndim!=2 or mean.shape!=local.shape or not all(local.shape):
        raise ValueError('Expected aligned nonempty time/frequency power images.')
    if not np.isfinite(local).all() or not np.isfinite(mean).all() or (local<0).any() or (mean<0).any():
        raise ValueError('Power must be finite and nonnegative.')
    keys=('local_mean','local_std','mean_mean','mean_std')
    stats={k:np.float32(normalization[k]) for k in keys}
    if not all(np.isfinite(v) for v in stats.values()) or stats['local_std']<=0 or stats['mean_std']<=0:
        raise ValueError('Normalization requires finite locations and positive scales.')
    return np.stack([(local-stats['local_mean'])/stats['local_std'],
                     (mean-stats['mean_mean'])/stats['mean_std']],axis=0)


def make_global_input(power, antenna, normalization):
    """Return float32 [2,T,128] from original-v1 [T,10,128,1] power.

    Statistics use local_mean/local_std and mean_mean/mean_std. The second
    feature averages all ten aligned antennas, never masks or polarizations.
    """
    p=np.asarray(power,dtype=np.float32)
    if p.ndim!=4 or p.shape[1:]!=(10,128,1) or not len(p):
        raise ValueError('Expected original-v1 power [T,10,128,1].')
    if not isinstance(antenna,(int,np.integer)) or not 0<=antenna<10:
        raise ValueError('Antenna must be an integer from 0 to 9.')
    if not np.isfinite(p).all() or (p<0).any():
        raise ValueError('Power must be finite and nonnegative.')
    mean=p[:,:,:,0].mean(axis=1,dtype=np.float32)
    return make_global_features(p[:,antenna,:,0],mean,normalization)
