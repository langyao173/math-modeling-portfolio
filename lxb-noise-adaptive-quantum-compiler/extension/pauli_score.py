"""Exact Track A scores with real Pauli coordinates and fused depolarisation."""
import random

import cirq
import numpy as np
import opt_einsum as oe
from opt_einsum.path_random import RandomGreedy

from channel_network import local_channel, output_factors

# Columns vectorise I, X, Y and Z in the same interleaved ket/bra order as E8.
BASIS = np.array([[1, 0, 0, 1], [0, 1, -1j, 0], [0, 1, 1j, 0], [1, 0, 0, -1]]) / np.sqrt(2)
BASIS2 = np.kron(BASIS, BASIS)
ZERO = np.array([1., 0., 0., 1.]) / np.sqrt(2)


def transfer(op, probability, channels):
    """The n-wire depolariser scales all traceless output rows equally."""
    key = op.gate, probability
    if key not in channels:
        n = len(op.qubits)
        assert n in (1, 2) and cirq.has_unitary(op)
        basis = BASIS if n == 1 else BASIS2
        t = basis.conj().T @ local_channel(op).reshape(basis.shape) @ basis
        assert np.max(np.abs(t.imag)) < 1e-11
        r = t.real.copy()
        r[1:] *= 1 - probability*4**n/(4**n-1)
        channels[key] = r
    return channels[key]


def contract_table(tensors, outputs):
    """Choose a contraction order by the largest intermediate before allocating it."""
    path, info = oe.contract_path(*tensors, outputs, optimize="greedy")
    initial = int(info.largest_intermediate)
    if initial > 2**22:
        # The first trial is deterministic greedy. Subsequent trials use their
        # trial numbers as seeds. Leave the compiler's random state unchanged.
        state = random.getstate()
        try:
            search = RandomGreedy(max_repeats=12, minimize="size", parallel=False)
            path, info = oe.contract_path(*tensors, outputs, optimize=search)
        finally:
            random.setstate(state)
    peak = int(info.largest_intermediate)
    if peak > 2**22:
        raise MemoryError("No order within the intermediate size limit")
    return oe.contract(*tensors, outputs, optimize=path), initial, peak


def fused_score(circuit, backend, rule, channels, *, fuse=True, readout_bounds=None, bounded=False):
    """Contract only the measured past. Consecutive one-wire maps multiply locally."""
    measurement, = [op for op in circuit.all_operations() if isinstance(op.gate, cirq.MeasurementGate)]
    assert circuit.are_all_measurements_terminal() and not any(measurement.gate.invert_mask)
    facts = output_factors(rule, len(measurement.qubits), True)
    if not facts:
        return 1. if readout_bounds is None else ((), np.array(1.), 1, 1)
    outputs = {measurement.qubits[i] for pos, _ in facts for i in pos}
    live, retained = set(outputs), []
    for op in reversed(list(circuit.all_operations())):
        if op == measurement or isinstance(op.gate, cirq.IdentityGate) or live.isdisjoint(op.qubits):
            continue
        live.update(op.qubits)
        retained.append(op)

    # A pending array maps an earlier Pauli index to the current one.
    # At the start a wire carries the state vector itself and has no free input.
    pending = {q: (ZERO, []) for q in live}
    tensors = []
    label = 0
    if not fuse:
        # The matched ablation keeps a separate tensor for each gate.
        for q in sorted(live):
            tensors.extend((ZERO, [label]))
            pending[q] = np.eye(4), [label]
            label += 1
    for op in reversed(retained):
        if len(op.qubits) == 1:
            q, = op.qubits
            current, index = pending[q]
            gate = transfer(op, backend.single_qubit_error, channels)
            if fuse:
                pending[q] = gate @ current, index
            else:
                tensors.extend((gate, [label]+index))
                pending[q] = np.eye(4), [label]
                label += 1
            continue
        a, b = op.qubits
        error = backend.edge_error(a.x, b.x)
        gate = transfer(op, error, channels)
        left, i = pending[a]
        right, j = pending[b]
        # Each input has either one external index or none.
        if fuse:
            pair = (left.reshape(4, 1, -1, 1)*right.reshape(1, 4, 1, -1)).reshape(16, -1)
            block = (gate @ pair).reshape((4,)*(2+len(i)+len(j)))
        else:
            block = gate.reshape(4, 4, 4, 4)
        tensors.extend((block, [label, label+1]+i+j))
        pending[a] = np.eye(4), [label]
        pending[b] = np.eye(4), [label+1]
        label += 2

    for q in sorted(live-outputs):
        t, i = pending[q]
        tensors.extend((np.sqrt(2)*t[0], i))
    axes = {}
    for positions, accepted in facts:
        bits = []
        for pos in positions:
            q = measurement.qubits[pos]
            t, i = pending[q]
            if readout_bounds is None:
                z = (1-2*backend.readout(q.x))*t[3]
                indices = i
            else:
                # Keep a binary axis per physical wire for the two error endpoints.
                axes[q.x] = label
                label += 1
                z = (1-2*np.asarray(readout_bounds)).reshape((2,)+(1,)*len(i))*t[3]
                indices = [axes[q.x]]+i
            probabilities = np.stack((t[0]+z, t[0]-z))/np.sqrt(2)
            tensors.extend((probabilities, [label]+indices))
            bits.append(label)
            label += 1
        mask = np.zeros([2]*len(bits))
        for string in accepted:
            mask[tuple(map(int, string))] = 1.
        tensors.extend((mask, bits))
    if readout_bounds is not None:
        wires = tuple(sorted(axes))
        return wires, *contract_table(tensors, [axes[q] for q in wires])
    if bounded:
        return float(contract_table(tensors, [])[0])
    return float(oe.contract(*tensors, [], optimize="greedy"))
