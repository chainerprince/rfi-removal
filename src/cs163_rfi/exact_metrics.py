"""Exact binary AP from raw scores, with one sort reused by group bootstrap.

Inputs stay on their torch device. Dense group IDs must be shared across arms.
Bootstrap weights are caller owned: generate once, then reuse across every arm.
Floating scores retain their dtype; no sigmoid is applied. Boolean score
flags are losslessly promoted to float32 for searchsorted support. Integer pixel
counts accumulate exactly; precision, recall and AP arithmetic use float64.
Ties are inclusive score thresholds, matching sklearn average precision.
Point AP and the fallback return zero for no-positive support; the optimized
bootstrap can return NaN instead, preserving caller-defined valid-draw counts.
Strict deterministic CUDA with fractional point-AP weights falls back to CPU.
Point AP sort: O(N) memory. paired_bootstrap is the O(B*N) fallback, with
O(N + B*G) memory. Optimized threshold_bootstrap is O(B*G*K), retaining
O(G*K) sufficient statistics and O(batch_size*K) workspace. Preparation
also requires O(N) masks and per-group sort workspace. Counts and weighted
count sums must remain below 2**53 for exact float64 integer representation.
"""
from dataclasses import dataclass
import torch

@dataclass
class PreparedAP:
    positive: torch.Tensor
    group: torch.Tensor
    tie_end: torch.Tensor
    group_count: int


def prepare_ap(scores, labels, group_ids=None, group_count=None):
    """Sort finite binary-label scores once, retaining original score ties."""
    scores = torch.as_tensor(scores).reshape(-1)
    if scores.dtype == torch.bool:
        scores = scores.to(torch.float32)
    labels = torch.as_tensor(labels, device=scores.device).reshape(-1)
    if scores.numel() != labels.numel() or not scores.numel():
        raise ValueError('scores and labels must have the same nonzero size')
    if not torch.isfinite(scores).all():
        raise ValueError('scores must be finite')
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError('labels must be binary')
    group = (torch.zeros_like(labels, dtype=torch.int64) if group_ids is None
             else torch.as_tensor(group_ids, device=scores.device).reshape(-1))
    if group.numel() != scores.numel() or group.dtype not in (torch.int32, torch.int64):
        raise ValueError('group_ids must be integer and match scores')
    count = int(group.max().item()) + 1 if group_count is None else int(group_count)
    if count < 1 or (group < 0).any() or (group >= count).any():
        raise ValueError('invalid group IDs/count')
    order = torch.argsort(scores, descending=True, stable=False)
    sorted_scores = scores[order]
    end = torch.cat((torch.nonzero(sorted_scores[:-1] != sorted_scores[1:]).flatten(),
                     torch.tensor([scores.numel()-1], device=scores.device)))
    return PreparedAP(labels[order].to(torch.bool), group[order].to(torch.int64), end, count)


def average_precision(prepared, group_weights=None):
    """Return a float64 scalar AP; absent positive support returns zero."""
    p = prepared
    if group_weights is None:
        weights = torch.ones(p.positive.numel(), dtype=torch.int64, device=p.positive.device)
    else:
        gw = torch.as_tensor(group_weights, dtype=torch.float64, device=p.positive.device)
        if gw.ndim != 1 or gw.numel() != p.group_count or not torch.isfinite(gw).all() or (gw < 0).any():
            raise ValueError('group weights must be finite nonnegative vector of group_count')
        weights = gw[p.group]
    # Integer counts avoid CUDA floating-cumsum nondeterminism under strict
    # training settings. Integer bootstrap weights also take this path.
    if weights.dtype.is_floating_point and torch.equal(weights, weights.round()):
        weights = weights.to(torch.int64)
    if weights.is_cuda and weights.dtype.is_floating_point and torch.are_deterministic_algorithms_enabled():
        # Arbitrary fractional sample weights are a generic CPU fallback;
        # primary unweighted AP and bootstrap integer counts remain on CUDA.
        weights = weights.cpu()
        positive = p.positive.cpu()
        ends = p.tie_end.cpu()
    else:
        positive, ends = p.positive, p.tie_end
    tp = torch.cumsum(weights * positive, 0)[ends].to(torch.float64)
    total = torch.cumsum(weights, 0)[ends].to(torch.float64)
    # Empty/negative-only resamples return zero, consistent with sklearn AP.
    delta_tp = torch.diff(tp, prepend=tp.new_zeros(1))
    precision = torch.where(total > 0, tp / total, torch.zeros_like(total))
    return torch.where(tp[-1] > 0, (delta_tp * precision).sum() / tp[-1], tp.new_zeros(()))


def paired_bootstrap(prepared_arms, multiplicities):
    """Return [B,A] float64 AP. Same multiplicities used for every arm.

    Generate multiplicities using the study's ORIGINAL RNG and sampling order;
    this routine never samples, reseeds, or substitutes a different RNG.
    """
    if not prepared_arms:
        raise ValueError('need at least one arm')
    if multiplicities.ndim != 2 or multiplicities.shape[1] != prepared_arms[0].group_count:
        raise ValueError('multiplicities must have shape [B,group_count]')
    if any(p.group_count != prepared_arms[0].group_count for p in prepared_arms):
        raise ValueError('arms must share group_count and identical group-ID semantics')
    return torch.stack([torch.stack([average_precision(p, row) for p in prepared_arms])
                        for row in multiplicities])

@dataclass
class GroupThresholdAP:
    # [G,K] float64 counts at descending globally unique positive thresholds.
    tp: torch.Tensor
    total: torch.Tensor


def prepare_group_threshold_ap(scores, labels, group_ids, group_count):
    """Exact sufficient statistics with O(G*K) retained storage.

    Preparation scans O(G*N) pixels for group masks, finds unique positive
    thresholds, and sorts each group's positive and total scores. Sort work
    is O(N_positive*log(N_positive) + sum_g N_g*log(N_g)); threshold searches
    add O(G*K*log(max_g N_g)). Preparation workspace is O(N + G*K).

    Retain only thresholds having a positive: other thresholds contribute zero
    recall increment for EVERY nonnegative group reweighting. Inclusive >=
    comparisons preserve ties. Per-group positive and total scores are each
    sorted once; never per resample.
    """
    scores = torch.as_tensor(scores).reshape(-1)
    if scores.dtype == torch.bool:
        scores = scores.to(torch.float32)
    labels = torch.as_tensor(labels,device=scores.device).reshape(-1)
    group = torch.as_tensor(group_ids,device=scores.device).reshape(-1)
    if scores.numel() == 0 or labels.numel()!=scores.numel() or group.numel()!=scores.numel():
        raise ValueError('inputs must have same nonzero size')
    if not torch.isfinite(scores).all() or not ((labels==0)|(labels==1)).all():
        raise ValueError('need finite scores and binary labels')
    if group.dtype not in (torch.int32,torch.int64) or (group<0).any() or (group>=group_count).any():
        raise ValueError('invalid dense group IDs')
    positive=labels.bool()
    thresholds=torch.unique(scores[positive],sorted=True) # ascending for searchsorted
    tp=[]; total=[]
    for g in range(group_count):
        member=group==g
        for dest, mask in [(tp,member & positive),(total,member)]:
            v=torch.sort(scores[mask]).values
            dest.append((v.numel()-torch.searchsorted(v,thresholds,right=False)).flip(0).to(torch.float64))
    return GroupThresholdAP(torch.stack(tp),torch.stack(total))


def threshold_bootstrap(prepared, multiplicities, batch_size=8, undefined_nan=False):
    """Exact [B] AP, O(B*G*K) work; bounded O(batch_size*K) workspace.

    Use same caller-generated multiplicities for every arm. No randomness here.
    A no-positive draw returns zero, or NaN when undefined_nan=True; callers
    decide how to count valid draws and whether sufficient groups support a CI.
    K is the number of distinct positive scores; G is the number of groups.
    CUDA GEMM float64 uses exact integer arithmetic for pixel counts <2**53;
    leave weights integer for bootstrap. Noninteger weights may round differently
    from a full pixel scan, within floating point tolerance.
    """
    w=torch.as_tensor(multiplicities,dtype=torch.float64,device=prepared.tp.device)
    if w.ndim!=2 or w.shape[1]!=prepared.tp.shape[0] or not torch.isfinite(w).all() or (w<0).any():
        raise ValueError('invalid multiplicities')
    if prepared.tp.shape[1]==0:
        return w.new_full((w.shape[0],), float("nan") if undefined_nan else 0.)
    out=[]
    for chunk in w.split(batch_size):
        tp=chunk @ prepared.tp
        total=chunk @ prepared.total
        delta=torch.diff(tp,dim=1,prepend=tp.new_zeros((tp.shape[0],1)))
        precision=torch.where(total>0,tp/total,torch.zeros_like(total))
        ap=(delta*precision).sum(dim=1)
        out.append(torch.where(tp[:,-1]>0,ap/tp[:,-1],torch.full_like(ap,float("nan") if undefined_nan else 0.)))
    return torch.cat(out)


def _scores(values, device=None):
    x = torch.as_tensor(values, device=device).reshape(-1)
    if x.dtype == torch.bool:
        x = x.to(torch.float32)
    if x.is_complex() or not torch.isfinite(x).all():
        raise ValueError('scores must be finite real values')
    return x


class StreamingAveragePrecision:
    """Exact unweighted AP with O(P+C) peak memory and O(K) retained state.

    P positives, K unique positive scores, C maximum negative chunk. Positive
    sorting costs O(P log P); unsorted negative chunk c costs O(c log c +
    c log K), presorted costs O(c log K); finalization is O(K). Int64 counts
    and float64 AP are used; counts must remain below 2**53. Compressed unique
    bucket indices avoid repeated-index writes/atomics. No-positive AP is zero.
    """
    def __init__(self, positive_scores, *, device=None):
        positive = _scores(positive_scores, device)
        self.thresholds, counts = torch.unique(positive, sorted=True, return_counts=True)
        self.positive_counts = counts.to(torch.int64)
        self.negative_buckets = torch.zeros(self.thresholds.numel()+1, dtype=torch.int64, device=positive.device)
        self.positive_pixels = positive.numel()
        self.negative_pixels = 0
        self.score_dtype = positive.dtype if positive.numel() else None
        self.device = positive.device

    @classmethod
    def from_positive_chunks(cls, chunks, *, device=None):
        """Collect positive chunks only; constructor avoids concatenation copy.

        Use constructor with a single preallocated vector for large P. Device
        defaults to the first nonempty positive chunk, or CPU for empty input.
        """
        parts = [_scores(chunk, device) for chunk in chunks]
        parts = [part for part in parts if part.numel()]
        if not parts:
            return cls(torch.empty(0, dtype=torch.float32, device=device), device=device)
        if any(part.dtype != parts[0].dtype or part.device != parts[0].device for part in parts):
            raise ValueError('positive chunks must share dtype and device')
        return cls(torch.cat(parts), device=device)

    def update_negative(self, negative_scores, *, sorted=False):
        """Consume a bounded negative chunk; sorted=True asserts ascending order.

        Device copies, when needed, concern this chunk only. Inclusive >= ties
        follow from right=True buckets, with equality going in bucket i+1.
        """
        scores = _scores(negative_scores, self.device)
        if not scores.numel():
            return
        if self.score_dtype is not None and scores.dtype != self.score_dtype:
            raise ValueError('all nonempty scores must share dtype')
        if self.score_dtype is None:
            self.score_dtype = scores.dtype
        if sorted:
            if (scores[1:] < scores[:-1]).any():
                raise ValueError('sorted=True requires ascending scores')
        else:
            scores = torch.sort(scores).values
        buckets = torch.searchsorted(self.thresholds, scores, right=True)
        unique, counts = torch.unique_consecutive(buckets, return_counts=True)
        # unique is strictly increasing: exactly one write to each destination.
        self.negative_buckets[unique] = self.negative_buckets[unique] + counts
        self.negative_pixels += scores.numel()

    def finalize(self):
        """Return a float64 torch scalar on target device; calls are repeatable."""
        if not self.positive_pixels:
            return torch.zeros((), dtype=torch.float64, device=self.device)
        tp = torch.cumsum(self.positive_counts.flip(0), 0, dtype=torch.int64)
        fp = torch.cumsum(self.negative_buckets[1:].flip(0), 0, dtype=torch.int64)
        precision = tp.to(torch.float64) / (tp + fp).to(torch.float64)
        return (self.positive_counts.flip(0).to(torch.float64) * precision).sum() / self.positive_pixels
