"""Hidden-state width sweep for the multi-circuit quantum reservoir (MCR).

Builds one MCR track per --hidden size, with the same settings as
notebooks/quantum_reservoir_prep.ipynb (Track B inputs scaled with causal
min-max, 12-month windows, random efficient_su2 ansatz, Aer sampler with 4096
shots, seed 42), and writes

    data/processed/track_MCR_<encoding>_<getter>_h<hidden>_<target>.parquet

The notebook's own tracks are the remaining sweep points: MCR_su_z uses
hidden = number of inputs (10 or 12) and MCR_heisenberg_z uses 3.

The z getter reads one qubit per hidden value, so su (two values per qubit)
can't go past hidden = number of inputs; heisenberg uses inputs + hidden + 1
qubits, about 30 min per target at 21 qubits on Aer.

Usage:
    python scripts/sweep_mcr_hidden.py --encoding su --hidden 2 4 6 8
    python scripts/sweep_mcr_hidden.py --encoding heisenberg --hidden 2 4 6 8
    python scripts/sweep_mcr_hidden.py --encoding su --hidden 2 --max-windows 20   # timing check, not saved
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
TARGETS = ["INDPRO", "PAYEMS", "CPIAUCSL", "S&P 500"]

WINDOW = 12
SEED = 42
SHOTS = 4096
NUM_TROTTER_STEPS = 6
ANSATZ_REPS = 1


def causal_minmax(df: pd.DataFrame) -> pd.DataFrame:
    """Scale each column to [0, 1] using min/max over rows up to and including t."""
    lo, hi = df.expanding().min(), df.expanding().max()
    return ((df - lo) / (hi - lo).replace(0, np.nan)).fillna(0.5).clip(0, 1)


def trailing_windows(n_rows: int, window: int) -> list[list[int]]:
    """Row-index sequences [t-window+1, ..., t] for every t with a full window."""
    return [list(range(t - window + 1, t + 1)) for t in range(window - 1, n_rows)]


def make_encoding(name: str, n_values: int):
    from src.features.quantum.encoding_strategy import heisenberg_encoding_strategy, su_encoding_strategy

    if name == "su":
        return su_encoding_strategy(n_qubits=int(np.ceil(n_values / 2)), reps=1, su2_gates=["ry", "rx"],
                                    entanglement="full", scale=False)
    return heisenberg_encoding_strategy(n_features=n_values, num_trotter_steps=NUM_TROTTER_STEPS,
                                        seed=SEED, scale=False)


def random_su2(n_qubits: int):
    """Reservoir ansatz: efficient_su2 with fixed random angles."""
    from qiskit.circuit.library import efficient_su2

    ansatz = efficient_su2(n_qubits, reps=ANSATZ_REPS)
    rng = np.random.default_rng(SEED)
    return ansatz.assign_parameters(2 * np.pi * rng.random(ansatz.num_parameters))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoding", choices=["su", "heisenberg"], required=True)
    parser.add_argument("--hidden", type=int, nargs="+", required=True)
    parser.add_argument("--target", choices=TARGETS, action="append", help="repeatable; default all")
    parser.add_argument("--max-windows", type=int, help="first N windows only, nothing saved (timing check)")
    parser.add_argument("--resume", action="store_true", help="skip track files that already exist")
    args = parser.parse_args()

    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2

    from src.features.quantum import multi_circuit_quantum_reservoir
    from src.features.quantum.result_getters import single_bit_sampler_result_getter

    sampler = SamplerV2(mode=AerSimulator(seed_simulator=SEED), options={"default_shots": SHOTS})

    for n_hidden in args.hidden:
        track = f"MCR_{args.encoding}_z_h{n_hidden}"
        for target in args.target or TARGETS:
            path = DATA_DIR / f"track_{track}_{target}.parquet"
            if args.resume and args.max_windows is None and path.exists():
                print(f"exists  {path.name}", flush=True)
                continue

            raw = pd.read_parquet(DATA_DIR / f"track_b_{target}.parquet").sort_index()
            data = causal_minmax(raw)
            series = trailing_windows(len(data), WINDOW)[:args.max_windows]

            encoding = make_encoding(args.encoding, data.shape[1] + n_hidden)
            if n_hidden > encoding.n_qubits:
                print(f"skip    {track} {target}: z reads one qubit per hidden value", flush=True)
                continue

            t0 = time.time()
            features = multi_circuit_quantum_reservoir(
                data=data, series_indicies=series, num_hidden_features=n_hidden,
                ansatz=random_su2(encoding.n_qubits), encoding_strategy=encoding,
                result_getter=single_bit_sampler_result_getter(n_hidden, sampler=sampler, shots=SHOTS),
                hidden_bounds=(0.0, 1.0),
            )
            features.index = data.index[[s[-1] for s in series]]
            features.columns = [f"{track}_{c}" for c in features.columns]
            if args.max_windows is None:
                features.to_parquet(path)
            print(f"{'wrote' if args.max_windows is None else 'timed'}   {track:<22} {target:<9} "
                  f"{encoding.n_qubits:>2} qubits  {features.shape[1]:>2} features  {time.time() - t0:7.1f}s",
                  flush=True)


if __name__ == "__main__":
    main()
