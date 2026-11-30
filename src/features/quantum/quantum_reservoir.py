from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import efficient_su2
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector

import numpy as np
import pandas as pd
from typing import List

from src.features.quantum.encoding_strategy.encoding_strategy import encoding_strategy
from src.features.quantum.result_getters.result_getter import result_getter


def quantum_reservoir(data : pd.DataFrame,
                      series_indicies : List[List[int]],
                      encoding_strategy : encoding_strategy,
                      ansatz : QuantumCircuit,
                      result_getter : result_getter,
                      return_circuit : bool = False
                      ):
    """
    Constructs and evaluates a quantum reservoir circuit for sequential time series data.

    This function builds a reservoir-style quantum circuit by repeatedly:
        1. Encoding a feature vector into a quanutm state,
        2. Applying a shared, untrained ansatz circuit to the encoding and hidden qubits,
        3. Resetting the encoding qubits,
    across all indices in each input sequence.

    The workflow is designed for sequential or temporal modeling tasks where
    each sequence in `series_indicies` represents an ordered collection of
    observations from `data`.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataframe containing the classical feature vectors to encode
        into quantum states.

    series_indicies : list[list[int]]
        A list of sequences, where each inner list contains row indices
        corresponding to ordered observations in `data`.

        Example:
            [[0,1,2], [5,6,7], [10,11,12]]

        Each inner list defines one reservoir trajectory.

    encoding_strategy : encoding_strategy
        Object responsible for converting classical data rows into
        quantum encoding circuits.

    ansatz : QuantumCircuit
        Quantum circuit applied after each encoding step.

        The ansatz acts as the reservoir dynamics layer and is repeatedly
        applied between encoded observations.

        The total number of qubits in the ansatz must equal:
            encoding_strategy.n_qubits + result_getter.num_qubits

    result_getter : result_getter
        Object responsible for executing or evaluating the generated
        reservoir circuits.

        Required attributes/methods:
            - num_qubits
            - get_results(reservoir_pubs)

    Returns
    -------
    result
        A pd.Dataframe of the extracted features for each sequence, where each row corresponds to the respective
        sequence in sequence_indices.

    Notes
    -----
    Circuit construction process:
        - Encoding circuits are generated only once per unique dataframe row.
        - Each sequence produces a single quantum circuit.
        - After each encoding + ansatz application, encoding qubits are reset.
        - Reservoir qubits persist throughout the sequence, allowing temporal
          information to accumulate across time steps.

    Reservoir Design
    ----------------
    The circuit architecture resembles a quantum reservoir computer:
        - Encoding qubits act as transient input channels,
        - Reservoir qubits maintain latent quantum state information,
        - The ansatz governs state evolution and feature mixing,
        - Mid-circuit resets allow sequential data injection.

    Raises
    ------
    ValueError
        If the ansatz qubit count does not equal the combined number of
        encoding and reservoir qubits.
    """
    tot_qubits = ansatz.num_qubits
    if not tot_qubits == encoding_strategy.n_qubits + result_getter.num_qubits:
        raise ValueError(f"The number of qubits in the ansatz ({tot_qubits}) does not match the sum of encoding strategy qubits ({encoding_strategy.n_qubits}) and result getter qubits ({result_getter.num_qubits}).")

    encoding_qubits = list(range(tot_qubits-encoding_strategy.n_qubits, tot_qubits))
    mask = list(set(x for sublist in series_indicies for x in sublist))

    filtered_df = data.iloc[mask]

    encoding_pubs = encoding_strategy.generate_pubs(filtered_df)

    # Exact mode (no primitive): simulate only the hidden qubits, see _exact_hidden_states.
    if getattr(result_getter, "estimator", None) is None and getattr(result_getter, "sampler", None) is None:
        states = _exact_hidden_states(series_indicies, mask, encoding_pubs, ansatz, result_getter.num_qubits)
        return result_getter.results_from_states(states)

    reservoir_pubs = []
    for series in series_indicies:
        circ = QuantumCircuit(tot_qubits)
        # Keyed by parameter: circuit.parameters sorts plain Parameters by name as
        # strings ("p0_10" before "p0_2"), so a flat list would bind the wrong values.
        params = {}

        param_prefix = 0
        for idx in series:
            pub_idx = mask.index(idx)

            enc_circ, enc_params = encoding_pubs[pub_idx]
            renamed = {p: Parameter(f"p{param_prefix}_{i}") for i, p in enumerate(enc_circ.parameters)}
            enc_circ = enc_circ.copy().assign_parameters(renamed)
            circ.append(enc_circ, qargs=encoding_qubits)
            circ.append(ansatz, qargs=circ.qubits)
            circ.reset(encoding_qubits)

            params.update(zip(renamed.values(), enc_params))
            param_prefix += 1
            
        reservoir_pubs.append((circ, params))

    result = result_getter.get_results(reservoir_pubs)
    if return_circuit:
        return result, reservoir_pubs[0][0]
    else:
        return result


def _exact_hidden_states(series_indicies, mask, encoding_pubs, ansatz, n_hidden):
    """
    Exact final state of the hidden qubits for every sequence, without
    simulating the full circuit.

    Every step resets the encoding qubits, so the next encoding starts them in
    the pure state |e(x)> whatever the hidden state is. One step is therefore a
    fixed channel on the hidden qubits alone,

        rho -> Tr_enc[ U (|e(x)><e(x)| (x) rho) U^dag ],

    with Kraus operators K_j = (<j| (x) I) U (|e(x)> (x) I). It depends only on
    the row x, so it is built once per row (one statevector evolution per hidden
    basis state) and shared by every sequence that contains the row. A sequence
    is then a product of small 4^h x 4^h matrices. This matches the density
    matrix simulation of the reservoir circuit exactly, but scales with the
    hidden qubits instead of the whole register, which makes wide encodings
    (e.g. Heisenberg) feasible.

    Hidden qubits are 0..n_hidden-1 and encoding qubits come after them, so a
    full statevector reshapes to (2^n_enc, 2^n_hidden) in little-endian order.
    """
    dim_h = 2 ** n_hidden

    # Superoperator of each row's step, acting on row-major vec(rho).
    channels = {}
    for idx, (enc_circ, enc_params) in zip(mask, encoding_pubs):
        e = Statevector(enc_circ.assign_parameters(enc_params)).data
        # Column h: U (|e> (x) |h>), reshaped to Kraus blocks K[j] = cols[j, :, h].
        cols = np.stack([
            Statevector(np.kron(e, np.eye(dim_h)[h])).evolve(ansatz).data
            for h in range(dim_h)
        ], axis=1).reshape(len(e), dim_h, dim_h)
        channels[idx] = np.einsum("jab,jcd->acbd", cols, cols.conj()).reshape(dim_h ** 2, dim_h ** 2)

    states = []
    start = np.zeros(dim_h ** 2, dtype=complex)
    start[0] = 1.0   # hidden qubits start in |0...0>
    for series in series_indicies:
        rho = start
        for idx in series:
            rho = channels[idx] @ rho
        states.append(DensityMatrix(rho.reshape(dim_h, dim_h)))
    return states