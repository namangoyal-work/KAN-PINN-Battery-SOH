"""End-to-end pipeline: load MIT battery data, train AL-PKAN, evaluate."""

import argparse
import os

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from evaluate import evaluate_model
from src.data_processor import BatteryDataProcessor
from src.dataset import BatterySOHDataset
from train import train_al_pkan


def _deref(field, i):
    """Dereference entry i of a MATLAB v7.3 cell array of any orientation."""
    return field[i, 0] if field.shape[0] > 1 else field[0, i]


def load_mat_data(data_path: str, max_cells: int | None = None):
    """Extract per-cycle features from MATLAB v7.3 .mat files.

    Expects the MIT/Stanford fast-charging dataset layout: a ``batch`` group
    whose ``cycles`` field holds, per cell, arrays of voltage (V),
    temperature (T) and discharge capacity (Qd) references.

    Returns (features, soh, t_norm) arrays, or None if no .mat files exist.
    """
    print(f"Scanning directory: {os.path.abspath(data_path)}", flush=True)
    processor = BatteryDataProcessor()
    all_features, all_soh, all_t_norm = [], [], []

    files = [f for f in os.listdir(data_path) if f.endswith(".mat")]
    if not files:
        print("No .mat files found.", flush=True)
        return None

    for file in files:
        print(f"Opening {file}...", flush=True)
        with h5py.File(os.path.join(data_path, file), "r") as f:
            cycles_field = f["batch"]["cycles"]
            num_cells = max(cycles_field.shape)
            print(f"Found {num_cells} battery cells.", flush=True)

            for i in range(num_cells):
                if max_cells is not None and i >= max_cells:
                    break
                try:
                    cell_cycles = f[_deref(cycles_field, i)]
                    qd_name = "Qd" if "Qd" in cell_cycles else "Qdch"
                    v_refs = cell_cycles["V"]
                    t_refs = cell_cycles["T"]
                    qd_refs = cell_cycles[qd_name]
                    num_cycles = max(v_refs.shape)

                    # Nominal capacity from cycle 2 (cycles 0-1 can be noisy).
                    q_nominal = np.max(np.array(f[_deref(qd_refs, 2)]).flatten())
                    if np.isnan(q_nominal) or q_nominal < 0.5:
                        print(f"Skipping cell {i}: bad nominal capacity {q_nominal}", flush=True)
                        continue

                    for j in range(1, num_cycles - 1):
                        try:
                            v_raw = np.array(f[_deref(v_refs, j)]).flatten()
                            t_raw = np.array(f[_deref(t_refs, j)]).flatten()
                            qd = np.max(np.array(f[_deref(qd_refs, j)]).flatten())
                            if len(v_raw) < 10:
                                continue

                            v_scaled, t_scaled = processor.interpolate_and_scale(
                                np.arange(len(v_raw)), v_raw, t_raw
                            )
                            t_norm = j / 2000.0
                            dch_time = len(v_raw) / 100.0
                            all_features.append(
                                processor.build_feature_vector(v_scaled, t_scaled, dch_time, t_norm)
                            )
                            all_soh.append(qd / q_nominal)
                            all_t_norm.append(t_norm)
                        except Exception:
                            continue

                    if (i + 1) % 10 == 0:
                        print(
                            f"Processed {i + 1}/{num_cells} cells ({len(all_features)} cycles).",
                            flush=True,
                        )
                except Exception:
                    print(f"Skipping cell {i}: unexpected structure.", flush=True)

    return np.array(all_features), np.array(all_soh), np.array(all_t_norm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AL-PKAN on battery SOH data.")
    parser.add_argument("--data-path", default="data/raw", help="Directory with .mat files")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-cells", type=int, default=None, help="Limit cells per file (useful for smoke tests)"
    )
    parser.add_argument("--output", default="kan_pinn_model.pth", help="Checkpoint path")
    args = parser.parse_args()

    result = load_mat_data(args.data_path, max_cells=args.max_cells)
    if result is None or len(result[0]) == 0:
        raise SystemExit("Data extraction yielded 0 cycles; check --data-path.")

    features, soh, t_norm = result
    print(f"Extraction complete: {len(features)} cycles.", flush=True)

    dataset = BatterySOHDataset(features, soh, t_norm)
    train_ds, test_ds = random_split(dataset, [0.8, 0.2])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    print("Starting AL-PKAN training...", flush=True)
    model, _ = train_al_pkan(train_loader, epochs=args.epochs)

    torch.save(model.state_dict(), args.output)
    print(f"Model saved to {args.output}.", flush=True)

    evaluate_model(test_loader, model_path=args.output)


if __name__ == "__main__":
    main()
