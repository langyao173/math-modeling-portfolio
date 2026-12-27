"""Contract the success probability of a routed noisy circuit without a full density matrix."""
from dataclasses import dataclass

import cirq
import numpy as np
import opt_einsum as oe

from noise_adaptive_hackathon.simulator.cirq_runner import _inject_cirq_noise


def local_channel(op):
    # Combine ket and bra indices of each wire, in the order 00, 01, 10, 11.
    n = len(op.qubits)
    ket_bra = sum(np.kron(k, k.conj()) for k in cirq.kraus(op))
    axes = [j for i in range(n) for j in (i, i+n)]
    return ket_bra.reshape([2]*(4*n)).transpose(axes + [a+2*n for a in axes]).reshape([4]*(2*n))


def output_factors(rule, n, simplify):
    """Each factor lists measured positions and their jointly accepted strings."""
    if rule.rule_type == "bitstring":
        return [((i,), (b,)) for i, b in enumerate(rule.bitstring)]
    if rule.rule_type == "allowed_bitstrings":
        accepted = set(rule.allowed_bitstrings)
    else:
        accepted = {bits for bits in (format(j, f"0{n}b") for j in range(2**n)) if rule.is_correct(bits)}
    if not simplify or not accepted:
        return [(tuple(range(n)), accepted)]
    fixed, joint = [], []
    for i in range(n):
        values = {s[i] for s in accepted}
        if len(values) == 1:
            fixed.append(((i,), values))
        elif any(s[:i]+str(1-int(s[i]))+s[i+1:] not in accepted for s in accepted):
            joint.append(i)
    if joint:
        fixed.append((tuple(joint), {''.join(s[i] for i in joint) for s in accepted}))
    return fixed


@dataclass
class NetworkPlan:
    operands: list
    path: list
    peak_elements: int
    flops: int

    def evaluate(self, channels=None):
        if not self.operands:  # All possible measurement strings are accepted.
            return 1.
        # Pricing requires only tensor shapes. Build channels after shortlisting.
        if channels is None:
            channels = {}
        arguments = self.operands.copy()
        for i in range(0,len(arguments),2):
            op = arguments[i]
            if isinstance(op,cirq.Operation):
                if op.gate not in channels:
                    channels[op.gate] = local_channel(op)
                arguments[i] = channels[op.gate]
        probability = oe.contract(*arguments, [], optimize=self.path)
        return float(np.real_if_close(probability, tol=10000))


def operations(circuit, backend):
    noisy = _inject_cirq_noise(circuit, backend)
    if not noisy.are_all_measurements_terminal():
        raise ValueError("A terminal measurement is required")
    readout, = [op for op in noisy.all_operations() if isinstance(op.gate, cirq.MeasurementGate)]
    if any(readout.gate.invert_mask):
        raise ValueError("Inverted measurement bits are outside the Track A convention")
    return noisy, readout


def plan_output(noisy, readout, rule, simplify):
    factors = output_factors(rule, len(readout.qubits), simplify)
    measured = {readout.qubits[i] for positions, _ in factors for i in positions}
    if not factors:
        return NetworkPlan([], [], 1, 0)
    ops = [op for op in noisy.all_operations() if op != readout]
    live = set(measured)
    if simplify:
        # A trace-preserving channel on unobserved outputs has adjoint I -> I.
        retained = []
        for op in reversed(ops):
            if not live.isdisjoint(op.qubits):
                retained.append(op)
                live.update(op.qubits)
        ops = reversed(retained)
    else:
        live.update(noisy.all_qubits())
    wires = {q: i for i, q in enumerate(sorted(live))}
    label = len(wires)
    zero = np.array([1., 0., 0., 0.])
    operands = []
    for i in wires.values():
        operands.extend((zero, [i]))
    for op in ops:
        new = list(range(label, label+len(op.qubits)))
        operands.extend((op, new + [wires[q] for q in op.qubits]))
        wires.update(zip(op.qubits, new))
        label += len(new)
    for q in wires:
        if q not in measured:
            operands.extend((np.array([1., 0., 0., 1.]), [wires[q]]))
    for positions, accepted in factors:
        mask = np.zeros([4]*len(positions))
        for bits in accepted:
            mask[tuple(3*int(b) for b in bits)] = 1.
        operands.extend((mask, [wires[readout.qubits[i]] for i in positions]))
    shapes = operands.copy()
    for i in range(0,len(shapes),2):
        if isinstance(shapes[i],cirq.Operation):
            shapes[i] = np.empty((4,)*len(shapes[i+1]))
    path, info = oe.contract_path(*shapes, [], optimize="greedy")
    return NetworkPlan(operands, path, int(info.largest_intermediate), int(info.opt_cost))


def network_plan(circuit, backend, rule, *, simplify=False):
    return plan_output(*operations(circuit,backend),rule,simplify)


def price_plans(circuit, backend, rule):
    """The original price and the cheapest of the two plans."""
    noisy, readout = operations(circuit,backend)
    original = plan_output(noisy,readout,rule,False)
    if rule.rule_type=="bitstring" and len(readout.qubits)==len(noisy.all_qubits()):
        return original.flops, original
    other = plan_output(noisy,readout,rule,True)
    return original.flops, min(original,other,key=lambda plan:plan.flops)


def cheaper_plan(circuit, backend, rule):
    """Compare the two contraction orders before carrying out either contraction."""
    return price_plans(circuit, backend, rule)[1]


def network_success(circuit, backend, rule, *, profile=False, simplify=False):
    plan = network_plan(circuit, backend, rule, simplify=simplify)
    value = plan.evaluate()
    if profile:
        return value, plan.peak_elements, plan.flops
    return value
