"""Prepare PPG inputs using preprocessing statistics fitted on training records."""
from dataclasses import dataclass, asdict
import numpy as np
import torch
from scipy.stats import kurtosis

FEATURE_NAMES = ["area_K", "peak_phase", "PW50", "PW25", "PW75", "kurtosis",
                 "max_phase_slope", "postpeak_area_ratio", "prepeak_mean_ratio", "heart_rate"]


def validate_record(record):
    w = np.asarray(record["wave"])
    d = np.asarray(record["duration"])
    q = np.asarray(record["quality"])
    if w.ndim != 2 or w.shape[1] != 256 or not 2 <= len(w) <= 32:
        raise ValueError("wave must be [N,256], 2 <= N <= 32; pre-segment upstream")
    if d.shape != (len(w),) or q.shape != (len(w),):
        raise ValueError("duration and quality must be [N]")
    if not all(np.isfinite(x).all() for x in (w, d, q)):
        raise ValueError("PPG inputs must be finite")
    if np.any(d <= 0) or np.any(np.ptp(w, axis=1) < 1e-9):
        raise ValueError("Positive beat duration and nonconstant beats required")
    if np.any(q < 0) or np.any(q > 1):
        raise ValueError("quality must be a compatible score in [0,1]")
    return w, d, q


def load_record(path):
    with np.load(path, allow_pickle=False) as a:
        record = {k: a[k] for k in ("wave", "duration", "quality")}
    validate_record(record)
    return record


def extract_features(record):
    w, duration, _ = validate_record(record)
    x = w.astype(float)
    x = (x-x.min(1, keepdims=True)) / np.ptp(x, axis=1, keepdims=True)
    phase = np.linspace(0, 1, 256)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    rows = []
    for b, d in zip(x, duration):
        peak = b.argmax()
        area = integrate(b, phase)
        widths = []
        for threshold in (.25, .5, .75):
            ix = np.flatnonzero(b >= threshold)
            widths.append((ix[-1]-ix[0])/255)
        pre = integrate(b[:peak+1], phase[:peak+1]) if peak else 0.
        rows.append([area, peak/255, widths[1], widths[0], widths[2],
                     kurtosis(b), np.gradient(b, phase).max(),
                     (area-pre)/max(area, 1e-9),
                     b[:peak+1].mean()/max(b.mean(), 1e-9), 60/d])
    return np.median(rows, axis=0).astype(np.float32)


@dataclass
class Preprocessor:
    h_mean: list
    h_sd: list
    duration_mean: float
    duration_sd: float
    target_mean: float
    target_sd: float
    knots: list

    @classmethod
    def fit(cls, train_records, train_targets_cm_s):
        records = list(train_records)
        y = np.asarray(train_targets_cm_s, dtype=float)
        if y.shape != (len(records),) or len(records) < 2 or not np.isfinite(y).all():
            raise ValueError("Provide >=2 train records and one finite target per record")
        if np.any(y <= 0) or y.std() < 1e-6:
            raise ValueError("PWV labels must be positive and nonconstant, in cm/s")
        h = np.array([extract_features(r) for r in records])
        d = np.concatenate([np.asarray(r["duration"]) for r in records])
        hm, hs = h.mean(0), np.maximum(h.std(0), 1e-5)
        knots = np.quantile((h-hm)/hs, [0, .2, .4, .6, .8, 1], axis=0).T.astype(np.float32)
        for j in range(10):
            for k in range(1, 6):
                knots[j, k] = max(knots[j, k], knots[j, k-1]+1e-4)
        return cls(hm.tolist(), hs.tolist(), float(d.mean()), float(max(d.std(), 1e-5)),
                   float(y.mean()), float(y.std()), knots.tolist())

    def batch(self, records, device="cpu", targets_cm_s=None):
        records = list(records)
        if not records:
            raise ValueError("Empty batches are not supported")
        count = len(records)
        wave = np.zeros((count, 32, 256), np.float32)
        d = np.zeros((count, 32), np.float32)
        quality = np.zeros_like(d)
        mask = np.zeros((count, 32), bool)
        h = []
        for i, r in enumerate(records):
            w, duration, q = validate_record(r)
            n = len(w)
            wave[i, :n] = w
            d[i, :n] = (duration-self.duration_mean)/self.duration_sd
            quality[i, :n] = np.clip((q-.45)/.55, .05, 1)
            mask[i, :n] = True
            h.append((extract_features(r)-np.array(self.h_mean))/np.array(self.h_sd))
        batch = {k: torch.as_tensor(v, device=device) for k, v in
                 dict(wave=wave, duration=d, quality=quality, mask=mask,
                      h=np.asarray(h, np.float32)).items()}
        if targets_cm_s is not None:
            y = np.asarray(targets_cm_s, float)
            if y.shape != (count,) or not np.isfinite(y).all() or np.any(y <= 0):
                raise ValueError("targets_cm_s must contain one positive finite value per record")
            batch["target"] = torch.tensor((y-self.target_mean)/self.target_sd,
                                           dtype=torch.float32, device=device)
        return batch

    def decode(self, prediction):
        return prediction*self.target_sd+self.target_mean

    def state_dict(self):
        return asdict(self)
