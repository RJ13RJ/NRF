"""
BIDMC Dataset Loader
====================
Loads real respiratory signals from the BIDMC PhysioNet dataset.
Place this file in D:\cla\ and put your downloaded BIDMC CSV files in D:\cla\bidmc_data\

Dataset: BIDMC PPG and Respiration Dataset
Source:  https://physionet.org/content/bidmc/1.0.0/
Subjects: 53 ICU patients
Signals:  125 Hz sampling rate, respiratory impedance signal

Usage:
    from data_loader import load_bidmc_dataset
    X, y = load_bidmc_dataset('bidmc_data')
"""

import numpy as np
import os
import glob


def load_bidmc_signals(data_dir):
    """
    Load all BIDMC signal CSV files from a directory.
    Returns list of (subject_id, respiratory_signal) tuples.
    """
    pattern = os.path.join(data_dir, '*Signals*.csv')
    files   = sorted(glob.glob(pattern))

    if len(files) == 0:
        raise FileNotFoundError(
            f"\n\n  ✗ No BIDMC signal files found in: {data_dir}"
            f"\n  Make sure files are named like: bidmc_01_Signals.csv"
            f"\n  Download from: https://physionet.org/content/bidmc/1.0.0/bidmc_csv/\n"
        )

    print(f"  Found {len(files)} subject files in {data_dir}")
    subjects = []

    for fpath in files:
        fname = os.path.basename(fpath)
        # Extract subject ID from filename e.g. bidmc_01_Signals.csv → 1
        try:
            sid = int(fname.split('_')[1])
        except:
            continue

        try:
            # Read CSV — BIDMC format has header row
            with open(fpath, 'r') as f:
                lines = f.readlines()

            # Find header
            header = lines[0].strip().split(',')
            header = [h.strip().strip('"').lower() for h in header]

            # Find respiratory column (RESP or impedance)
            resp_col = None
            for i, h in enumerate(header):
                if 'resp' in h or 'imp' in h or 'rr' in h:
                    resp_col = i
                    break

            if resp_col is None:
                # Try column index 2 (common position in BIDMC)
                resp_col = 2

            # Parse signal
            signal = []
            for line in lines[1:]:
                parts = line.strip().split(',')
                if len(parts) > resp_col:
                    try:
                        val = float(parts[resp_col].strip())
                        if not np.isnan(val):
                            signal.append(val)
                    except:
                        continue

            if len(signal) > 1000:
                subjects.append((sid, np.array(signal, dtype=np.float32)))
                print(f"    Subject {sid:02d}: {len(signal)} samples ({len(signal)/125:.0f}s at 125Hz)")

        except Exception as e:
            print(f"    Warning: Could not load {fname}: {e}")
            continue

    print(f"\n  Successfully loaded {len(subjects)} subjects")
    return subjects


def resample_signal(signal, orig_fs=125, target_fs=100):
    """Resample signal from orig_fs to target_fs using linear interpolation."""
    orig_len   = len(signal)
    target_len = int(orig_len * target_fs / orig_fs)
    orig_t     = np.linspace(0, 1, orig_len)
    target_t   = np.linspace(0, 1, target_len)
    return np.interp(target_t, orig_t, signal).astype(np.float32)


def segment_signal(signal, fs=100, segment_length=512, overlap=0.5):
    """Split signal into overlapping segments."""
    step = int(segment_length * (1 - overlap))
    segments = []
    s = 0
    while s + segment_length <= len(signal):
        seg = signal[s:s + segment_length]
        mu, sd = seg.mean(), seg.std()
        if sd > 1e-6:
            seg = (seg - mu) / sd  # normalize
        segments.append(seg.astype(np.float32))
        s += step
    return segments


def load_bidmc_dataset(data_dir='bidmc_data', segment_length=512,
                       overlap=0.5, min_segments=5):
    """
    Full pipeline: load → resample → segment → return (X, y).

    Args:
        data_dir:        folder containing BIDMC CSV files
        segment_length:  samples per segment (512 = 5.12s at 100Hz)
        overlap:         overlap between segments (0.5 = 50%)
        min_segments:    minimum segments required to include a subject

    Returns:
        X: np.ndarray shape (N, segment_length)
        y: np.ndarray shape (N,) — subject IDs
    """
    print(f"\n{'='*55}")
    print(f"  Loading BIDMC Real Respiratory Dataset")
    print(f"{'='*55}")

    subjects = load_bidmc_signals(data_dir)

    if len(subjects) == 0:
        raise ValueError("No subjects loaded! Check your data directory.")

    X_all, y_all = [], []
    valid_subjects = 0

    for sid, raw_signal in subjects:
        # Resample from 125Hz to 100Hz
        signal_100hz = resample_signal(raw_signal, orig_fs=125, target_fs=100)

        # Segment
        segments = segment_signal(signal_100hz, fs=100,
                                  segment_length=segment_length,
                                  overlap=overlap)

        if len(segments) < min_segments:
            print(f"    Subject {sid:02d}: only {len(segments)} segments — skipping")
            continue

        X_all.extend(segments)
        y_all.extend([sid] * len(segments))
        valid_subjects += 1

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.int32)

    # Remap labels to 0..N-1
    unique_ids = np.unique(y)
    id_map     = {old: new for new, old in enumerate(unique_ids)}
    y_remapped = np.array([id_map[label] for label in y], dtype=np.int32)

    print(f"\n  ✓ Dataset ready:")
    print(f"    Subjects:          {valid_subjects}")
    print(f"    Total segments:    {len(X)}")
    print(f"    Segment shape:     {X.shape}")
    print(f"    Avg per subject:   {len(X) // valid_subjects}")
    print(f"    Segment duration:  {segment_length / 100:.2f}s at 100Hz")

    return X, y_remapped


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'bidmc_data'
    try:
        X, y = load_bidmc_dataset(data_dir)
        print(f"\n  X shape: {X.shape}")
        print(f"  y shape: {y.shape}")
        print(f"  Subjects: {len(np.unique(y))}")
        print(f"\n  ✓ Data loader working correctly!")
    except FileNotFoundError as e:
        print(e)
