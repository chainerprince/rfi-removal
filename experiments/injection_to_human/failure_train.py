"""Train ``gcnn_inj96``: the Global CNN of the failure analysis, from scratch on the injected full-96 data.

The architecture is the original Global CNN (``cs163_rfi/global_cnn.py``) unchanged. Only its second input
differs from the synthetic model: the mean over every good antenna of the recording (``antenna_mean_all``)
instead of a 10-antenna mean. Copied from the kit's ``scripts/full96.py train --frames given``
(``finetune_dsa110.train_gcnn96``), with the same data, seed, normalisation, loss and selection:

* training frames: the 10 target antennas x 2 pols of each of the 200 train recordings (4,000 frames);
* validation frames: the same of the 20 val recordings (400 frames); the epoch with the best pixel AP is kept;
* inputs: local power and the all-good-antenna mean, normalised with statistics fitted once on the training
  frames (saved in the checkpoint);
* loss: BCE over pixels outside the ignore mask; Adam, lr 1e-3, batch 8, 40 epochs, seed 2026.

    python -m cs163_rfi.failure_train            # GPU; sbatch slurm/train_gcnn_inj96.sh

Writes ``results/failure_analysis/training/gcnn_inj96.pt`` and ``gcnn_inj96_history.json`` (never the
weights the analysis reads). To analyse the new weights, copy the .pt to
``$RFI_CHECKPOINTS_ROOT/$RFI_NAME/failure_analysis/``. GPU training is not bit-for-bit deterministic, so a
rerun gives close but not identical weights.
"""
import argparse
import json
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

from . import failure_common as C
from . import global_cnn

SEED = 2026
OUT = C.RESULTS / "training"
# Validation AP from GPU histograms of logits (0.002-wide bins over [-40, 40]).
LBINS, LMAX = 40000, 40.0


class Full96Cache:
    """The 10 target antennas x 2 pols of every recording of one full96 split, in RAM."""

    def __init__(self, split):
        rs = C.rows(split)
        t0 = time.time()

        def one(r):
            row = rs[r]
            power, rfi, ig = C.read(row)
            good = row["good"]
            picks = [(a, q) for q in (0, 1) for a in row["targets"]]
            ign = ig[:, good[0], :, 0]
            assert all(np.array_equal(ig[:, a, :, q], ign) for a, q in picks)
            gm = np.stack([C.antenna_mean_all(power[..., q][:, good]) for q in (0, 1)]).astype(np.float16)
            return (np.stack([power[:, a, :, q] for a, q in picks]), np.stack([rfi[:, a, :, q] for a, q in picks]),
                    np.ascontiguousarray(ign), gm, [q for _, q in picks])

        with ThreadPool(8) as pool:
            out = pool.map(one, range(len(rs)))
        self.power = np.concatenate([o[0] for o in out])           # (N, 4096, 384) uint8
        self.rfi = np.concatenate([o[1] for o in out])             # (N, 4096, 48) packed
        self.ignore = np.stack([o[2] for o in out])                # (recordings, 4096, 48) packed
        self.gmean = np.stack([o[3] for o in out])                 # (recordings, 2, 4096, 384) float16
        self.pol = np.concatenate([o[4] for o in out])
        self.rec = np.concatenate([np.full(len(o[4]), r) for r, o in enumerate(out)])
        print(f"{split}: {len(self.power)} frames from {len(rs)} recordings ({time.time() - t0:.0f}s), "
              f"RFI {self.mean_rfi():.4f} of labelled pixels", flush=True)

    def __len__(self):
        return len(self.power)

    def labels(self, idx):
        """(B, 4096, 384) RFI truth and pixels that count (not in the ignore mask)."""
        y = np.unpackbits(self.rfi[idx], axis=2, count=C.H).astype(bool)
        valid = ~np.unpackbits(self.ignore[self.rec[idx]], axis=2, count=C.H).astype(bool)
        return y, valid

    def mean_rfi(self):
        idx = np.arange(0, len(self), max(1, len(self) // 200))
        y, v = self.labels(idx)
        return y[v].mean()


def hist_update(h, logits, y, valid):
    import torch
    b = ((logits.float().clamp(-LMAX, LMAX - 1e-3) + LMAX) * (LBINS / (2 * LMAX))).long()
    h[0] += torch.bincount(b[valid & y], minlength=LBINS)
    h[1] += torch.bincount(b[valid & ~y], minlength=LBINS)


def masked_bce(logits, y, valid):
    import torch
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
    return (loss * valid).sum() / valid.sum().clamp_min(1)


def normalization(tr):
    """Fixed input normalisation fitted once on the training frames (as the original model did)."""
    s = np.zeros((2, 3))                                    # [local, mean] x [n, sum, sum of squares]
    for i in range(len(tr)):
        for j, a in enumerate((tr.power[i], tr.gmean[tr.rec[i], tr.pol[i]])):
            a = a.astype(np.float64)
            s[j] += a.size, a.sum(), (a * a).sum()
    mu = s[:, 1] / s[:, 0]
    sd = np.sqrt(s[:, 2] / s[:, 0] - mu ** 2)
    return dict(local_mean=float(mu[0]), local_std=float(sd[0]), mean_mean=float(mu[1]), mean_std=float(sd[1]))


def train(device, tr, va, name="gcnn_inj96", out=OUT, epochs=40, batch=8, lr=1e-3):
    import torch
    torch.manual_seed(SEED)
    norm = normalization(tr)
    print("normalisation", json.dumps(norm), flush=True)
    stats = torch.tensor([norm[k] for k in ("local_mean", "local_std", "mean_mean", "mean_std")], device=device)

    def inputs(c, idx):
        p = torch.from_numpy(c.power[idx]).to(device).float()
        m = torch.from_numpy(c.gmean[c.rec[idx], c.pol[idx]]).to(device).float()
        x = torch.stack([(p - stats[0]) / stats[1], (m - stats[2]) / stats[3]], 1)   # (B,2,4096,384)
        y, v = c.labels(idx)
        return x, torch.from_numpy(y).to(device), torch.from_numpy(v).to(device)

    model = global_cnn.GlobalCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(SEED)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for ep in range(1, epochs + 1):
        t0, losses = time.time(), []
        model.train()
        order = rng.permutation(len(tr))
        for i in range(0, len(order) - batch + 1, batch):
            x, y, v = inputs(tr, np.sort(order[i:i + batch]))
            loss = masked_bce(model(x)[:, 0], y, v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        h = torch.zeros(2, LBINS, dtype=torch.long, device=device)
        with torch.no_grad():
            for i in range(0, len(va), batch):
                x, y, v = inputs(va, np.arange(i, min(i + batch, len(va))))
                hist_update(h, model(x)[:, 0], y, v)
        ap = C.ap_from_hist(h.cpu().numpy())
        history.append(dict(epoch=ep, train_loss=float(np.mean(losses)), val_ap=ap, seconds=time.time() - t0))
        print(f"epoch {ep:2d}  train BCE {np.mean(losses):.5f}  val pixel AP {ap:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if ap > best:
            best = ap
            tmp = out / f"{name}.tmp.pt"
            torch.save(dict(state_dict={k: t.cpu() for k, t in model.state_dict().items()},
                            normalization=norm, epoch=ep, val_ap=ap), tmp)
            tmp.rename(out / f"{name}.pt")
            print(f"  saved {out / f'{name}.pt'} (epoch {ep}, val AP {ap:.4f})", flush=True)
    (out / f"{name}_history.json").write_text(json.dumps(history, indent=1) + "\n")


def main():
    import os
    import torch
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=OUT, help="output folder (default: %(default)s)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    train(a.device, Full96Cache("train"), Full96Cache("val"), out=a.out)


if __name__ == "__main__":
    main()
