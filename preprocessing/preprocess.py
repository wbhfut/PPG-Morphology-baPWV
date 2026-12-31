"""Convert a single-channel 200 Hz PPG recording to a model-ready NPZ."""
from pathlib import Path
import argparse
import hashlib
import json
from collections import Counter
import numpy as np
from preprocessing_core import process_signal, deterministic_selection, MORPHOLOGY_CORRELATION_THRESHOLD


def preprocess_signal(samples, fs=200):
    if fs != 200:
        raise ValueError("Frozen pipeline supports 200 Hz only; other rates require revalidation")
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2000 or not np.isfinite(x).all() or np.ptp(x) < 1e-9:
        raise ValueError("Require >=10 seconds of finite nonconstant single-channel 200 Hz PPG")
    record = process_signal(x, fs)
    selected = deterministic_selection(record, len(x)/fs, 32)
    indices = np.array([i for _, i in selected], dtype=int)
    strata = len({s for s, _ in selected})
    eligible = len(record.waveforms) >= 16 and strata >= 16
    correlations = record.morphology_correlations
    quality = correlations[correlations >= MORPHOLOGY_CORRELATION_THRESHOLD][record.gross_amplitude_keep_mask]
    result = dict(wave=record.waveforms[indices], duration=record.durations[indices],
                  quality=quality[indices])
    report = dict(fs=fs, raw_samples=len(x), recording_seconds=len(x)/fs,
                  detected_peaks=record.detected_peaks, candidate_beats=record.candidate_beats,
                  rejected_beats=record.rejected_beats, reasons=dict(Counter(record.rejection_reasons)),
                  clean_beats=len(record.waveforms), selected_beats=len(indices),
                  nonempty_strata=strata, eligible=eligible,
                  selected_clean_indices=indices.tolist(),
                  selected_raw_intervals=record.valid_intervals[indices].tolist(),
                  record_scale=record.record_scale)
    return result, report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="UTF-8 single-channel numeric TXT")
    p.add_argument("--output", required=True, help="Model-compatible NPZ")
    args = p.parse_args()
    out = Path(args.output)
    if out.suffix.lower() != ".npz":
        raise ValueError("output must end in .npz")
    qc = out.with_suffix(".qc.json")
    if out.exists() or qc.exists():
        raise FileExistsError("Output or QC report already exists")
    raw = Path(args.input).read_bytes()
    samples = np.array([float(v) for v in raw.decode("utf-8-sig").split()])
    arrays, report = preprocess_signal(samples)
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    qc.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["eligible"]:
        raise SystemExit("QC failed: report saved; no model NPZ exported")
    np.savez_compressed(out, **arrays)
    print(json.dumps(dict(output=str(out), qc=str(qc), selected_beats=report["selected_beats"])))


if __name__ == "__main__":
    main()
