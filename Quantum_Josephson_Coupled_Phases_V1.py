# Quantum_Josephson_Coupled_Phases



from pathlib import Path
from itertools import combinations
from math import comb
import csv
import random
import time

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation, RYGate
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)
set_num_threads(4)

 

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)



N = 39
K = 7
COUPLINGS = (0.35, 0.90)
REGULARIZATIONS = (0.01, 0.001)

PHASE_PULSE = 0.45
CONDITIONING = 0.06
GRAD_TOL = 2e-5
MAX_ITER = 300
DETAILS = False


def read_csv(path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
        except csv.Error:
            dialect = csv.excel

        for line_number, row in enumerate(csv.reader(stream, dialect), 1):
            row = [cell.strip() for cell in row if cell.strip()]
            if not row:
                continue

            if len(row) != K:
                raise ValueError(
                    f"Red {line_number}: potrebno je sedam brojeva."
                )

            try:
                values = [int(cell) for cell in row]
            except ValueError as exc:
                raise ValueError(
                    f"Red {line_number}: CSV mora biti bez zaglavlja."
                ) from exc

            if (
                len(set(values)) != K
                or min(values) < 1
                or max(values) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna kombinacija."
                )

            rows.append(sorted(value - 1 for value in values))

    draws = np.asarray(rows, dtype=np.int64)
    if len(draws) < 150:
        raise ValueError("Potrebno je najmanje 150 istorijskih kola.")

    return draws


def indicators(draws):
    result = np.zeros((len(draws), N), dtype=np.float64)
    result[np.arange(len(draws))[:, None], draws] = 1.0
    return result


def learn_ring(training_draws):
    """
    Prsten se uci iz vremenskih povezanosti, ne iz numericke blizine.
    Procena strukture koristi samo dati trening deo.
    """
    observations = indicators(training_draws)

    left = observations[:-1].copy()
    right = observations[1:].copy()
    left -= left.mean(axis=0, keepdims=True)
    right -= right.mean(axis=0, keepdims=True)

    covariance = left.T @ right / len(left)
    denominator = np.sqrt(
        np.mean(left * left, axis=0)[:, None]
        * np.mean(right * right, axis=0)[None, :]
    )

    correlation = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > 1e-14,
    )
    strength = 0.5 * (
        np.abs(correlation) + np.abs(correlation.T)
    )
    np.fill_diagonal(strength, 0.0)

    if np.max(strength) <= 1e-12:
        raise ValueError("Nema razlucivih veza za konstrukciju prstena.")

    first, second = np.unravel_index(
        int(np.argmax(strength)), strength.shape
    )
    order = [int(first), int(second)]

    remaining = np.ones(N, dtype=bool)
    remaining[first] = False
    remaining[second] = False

    while np.any(remaining):
        eligible = np.flatnonzero(remaining)
        left_scores = strength[order[0], eligible]
        right_scores = strength[order[-1], eligible]

        left_index = int(np.argmax(left_scores))
        right_index = int(np.argmax(right_scores))

        if left_scores[left_index] > right_scores[right_index]:
            chosen = int(eligible[left_index])
            order.insert(0, chosen)
        else:
            chosen = int(eligible[right_index])
            order.append(chosen)

        remaining[chosen] = False

    order = np.asarray(order, dtype=np.int64)
    weights = strength[order, np.roll(order, -1)]
    weights = np.clip(weights / weights.mean(), 0.30, 2.0)

    return order, np.ascontiguousarray(weights)


def propagator(weights, coupling):
    """
    H = suma_e w_e (|i>-|j>)(<i|-<j|).
    Vandijagonalni elementi opisuju tunelovanje.
    Dijagonala kompenzuje razlicite ukupne sprege cvorova.
    """
    n = len(weights)
    hamiltonian = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        j = (i + 1) % n
        weight = weights[i]
        hamiltonian[i, i] += weight
        hamiltonian[j, j] += weight
        hamiltonian[i, j] -= weight
        hamiltonian[j, i] -= weight

    values, vectors = np.linalg.eigh(hamiltonian)
    return (
        vectors * np.exp(-1j * coupling * values)[None, :]
    ) @ vectors.T


def causal_features(draws, order, weights, coupling):
    """
    Posle kola t koristi samo podatke zakljucno sa kolom t.

    Za spregu i--j:
        J_ij = 2*kappa*w_ij*Im(conj(psi_i)*psi_j).

    To je diskretna struja zavisna od razlike faza.
    Slabo uslovljavanje je normalizovan dijagonalni Krausov korak.
    """
    observations = indicators(draws)[:, order]
    evolution = propagator(weights, coupling)

    node = np.empty((len(draws), N, 2), dtype=np.float64)
    edge = np.empty_like(node)

    state = np.ones(N, dtype=np.complex128) / np.sqrt(N)
    previous_density = np.abs(state) ** 2

    for t, observed in enumerate(observations):
        state = evolution @ state
        state *= np.exp(-1j * PHASE_PULSE * observed)
        state *= np.exp(CONDITIONING * (observed - 1.0))
        state /= np.linalg.norm(state)

        density = np.abs(state) ** 2
        coherence = np.conjugate(state) * np.roll(state, -1)
        current = 2.0 * coupling * weights * coherence.imag

        node[t, :, 0] = np.tanh(N * density - 1.0)
        node[t, :, 1] = np.tanh(
            N * (density - previous_density)
        )

        edge[t, :, 0] = np.tanh(N * current)
        edge[t, :, 1] = np.tanh(N * coherence.real - 1.0)
        previous_density = density

    return np.ascontiguousarray(node), np.ascontiguousarray(edge)


@njit
def fields(theta, node, edge):
    n = len(node)
    a = np.empty(n, dtype=np.float64)
    b = np.empty(n, dtype=np.float64)
    da = np.zeros((n, 4), dtype=np.float64)
    db = np.zeros((n, 4), dtype=np.float64)

    for i in range(n):
        a[i] = -theta[0] * node[i, 0] - theta[1] * node[i, 1]
        b[i] = theta[2] * edge[i, 0] + theta[3] * edge[i, 1]

        da[i, 0] = -node[i, 0]
        da[i, 1] = -node[i, 1]
        db[i, 2] = edge[i, 0]
        db[i, 3] = edge[i, 1]

    return a, b, da, db


@njit
def ring_normalizer(a, b, da, db, k):
    """
    Tacna suma po svim binarnim stanjima sa tacno k jedinica:

      Z = suma_y exp(
          suma_i a_i*y_i
          + suma_i b_i*(y_i XOR y_(i+1))
      ).

    Prvi bit se fiksira na 0, zatim na 1.
    Poslednja sprega zatvara prsten.

    Skaliraju se i tezine i njihovi neskalirani izvodi istim
    faktorom. Odnos izvod/Z zato ostaje tacan.
    """
    n = len(a)
    branch_logz = np.full(2, -np.inf)
    branch_gradient = np.zeros((2, 4), dtype=np.float64)

    for first in range(2):
        if first > k:
            continue

        dp = np.zeros((k + 1, 2), dtype=np.float64)
        derivative = np.zeros((k + 1, 2, 4), dtype=np.float64)

        log_scale = max(0.0, a[0] * first)
        initial_weight = np.exp(a[0] * first - log_scale)
        dp[first, first] = initial_weight

        for p in range(4):
            derivative[first, first, p] = (
                initial_weight * first * da[0, p]
            )

        for i in range(1, n):
            updated = np.zeros((k + 1, 2), dtype=np.float64)
            updated_derivative = np.zeros(
                (k + 1, 2, 4), dtype=np.float64
            )
            offset = max(0.0, a[i]) + max(0.0, b[i - 1])

            for count in range(min(k, i) + 1):
                for previous in range(2):
                    old_weight = dp[count, previous]
                    if old_weight == 0.0:
                        continue

                    for current in range(2):
                        new_count = count + current
                        if new_count > k:
                            continue

                        different = int(current != previous)
                        weight = np.exp(
                            a[i] * current
                            + b[i - 1] * different
                            - offset
                        )

                        updated[new_count, current] += (
                            old_weight * weight
                        )

                        for p in range(4):
                            local_derivative = (
                                da[i, p] * current
                                + db[i - 1, p] * different
                            )
                            updated_derivative[
                                new_count, current, p
                            ] += weight * (
                                derivative[count, previous, p]
                                + old_weight * local_derivative
                            )

            scale = np.max(updated)
            if scale <= 0.0:
                raise ValueError("Numericki neuspeh normalizacije.")

            dp = updated / scale
            derivative = updated_derivative / scale
            log_scale += offset + np.log(scale)

        closing_offset = max(0.0, b[n - 1])
        total = 0.0
        total_derivative = np.zeros(4, dtype=np.float64)

        for last in range(2):
            different = int(last != first)
            weight = np.exp(
                b[n - 1] * different - closing_offset
            )
            total += dp[k, last] * weight

            for p in range(4):
                total_derivative[p] += weight * (
                    derivative[k, last, p]
                    + dp[k, last] * db[n - 1, p] * different
                )

        if total > 0.0:
            branch_logz[first] = (
                log_scale + closing_offset + np.log(total)
            )
            branch_gradient[first] = total_derivative / total

    maximum = np.max(branch_logz)
    if not np.isfinite(maximum):
        raise ValueError("Normalizacija nema dozvoljena stanja.")

    w0 = np.exp(branch_logz[0] - maximum)
    w1 = np.exp(branch_logz[1] - maximum)
    denominator = w0 + w1

    logz = maximum + np.log(denominator)
    gradient = (
        w0 * branch_gradient[0] + w1 * branch_gradient[1]
    ) / denominator

    return logz, gradient


@njit
def sample_statistics(theta, node, edge, target, k):
    a, b, da, db = fields(theta, node, edge)
    logz, expected = ring_normalizer(a, b, da, db, k)

    n = len(a)
    selected = np.zeros(n, dtype=np.int64)
    for index in target:
        selected[index] = 1

    score = 0.0
    observed = np.zeros(4, dtype=np.float64)

    for i in range(n):
        different = int(selected[i] != selected[(i + 1) % n])
        score += a[i] * selected[i] + b[i] * different

        for p in range(4):
            observed[p] += (
                da[i, p] * selected[i] + db[i, p] * different
            )

    return logz - score, expected - observed, logz


@njit(parallel=True)
def batch_statistics(theta, node, edge, targets, k):
    size = len(targets)
    losses = np.empty(size, dtype=np.float64)
    gradients = np.empty((size, 4), dtype=np.float64)

    for row in prange(size):
        loss, gradient, _ = sample_statistics(
            theta, node[row], edge[row], targets[row], k
        )
        losses[row] = loss
        gradients[row] = gradient

    return losses, gradients


def objective(theta, node, edge, targets, regularization):
    losses, gradients = batch_statistics(
        theta, node, edge, targets, K
    )
    value = (
        float(losses.mean())
        + 0.5 * regularization * float(theta @ theta)
    )
    gradient = (
        gradients.mean(axis=0) + regularization * theta
    )

    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise FloatingPointError("Nefinitan cilj ili gradijent.")

    return value, gradient


def fit_parameters(node, edge, targets, regularization):
    """
    Log-particiona funkcija minus linearni posmatrani skor,
    uz pozitivnu kvadratnu regularizaciju: strogo konveksan cilj.
    """
    theta = np.zeros(4, dtype=np.float64)
    last_report = [time.monotonic()]
    iterations = [0]

    def callback(current):
        iterations[0] += 1
        now = time.monotonic()

        if now - last_report[0] >= 30.0:
            _, gradient = objective(
                current, node, edge, targets, regularization
            )
            print(
                f"Ucenje: iteracija {iterations[0]} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_report[0] = now

    for attempt in range(2):
        result = minimize(
            objective,
            theta,
            args=(node, edge, targets, regularization),
            method="BFGS",
            jac=True,
            callback=callback,
            options={"gtol": GRAD_TOL, "maxiter": MAX_ITER},
        )

        theta = np.asarray(result.x, dtype=np.float64)
        _, gradient = objective(
            theta, node, edge, targets, regularization
        )
        norm = float(np.max(np.abs(gradient)))

        if norm <= GRAD_TOL:
            return theta

        if attempt == 0:
            print(
                f"Nastavak optimizacije: gradijent={norm:.6g}.",
                flush=True,
            )

    raise RuntimeError(
        f"Optimizacija nije konvergirala; gradijent={norm:.6g}."
    )


def prepare_data(draws, training_pairs, coupling):
    order, weights = learn_ring(draws[:training_pairs + 1])
    node, edge = causal_features(draws, order, weights, coupling)

    inverse = np.empty(N, dtype=np.int64)
    inverse[order] = np.arange(N)
    targets = np.ascontiguousarray(inverse[draws[1:]])

    return order, weights, node, edge, targets


def evaluate(theta, node, edge, targets, start, stop):
    losses, _ = batch_statistics(
        theta,
        np.ascontiguousarray(node[start:stop]),
        np.ascontiguousarray(edge[start:stop]),
        np.ascontiguousarray(targets[start:stop]),
        K,
    )
    return float(losses.mean())


def decoding_fields(theta, node, edge, order):
    a, b, _, _ = fields(theta, node, edge)
    n = len(order)

    unary = np.empty(n, dtype=np.float64)
    interaction = np.empty(n, dtype=np.float64)
    successor = np.empty(n, dtype=np.int64)

    for position in range(n):
        original = order[position]
        unary[original] = (
            a[position] + b[position - 1] + b[position]
        )
        interaction[original] = -2.0 * b[position]
        successor[original] = order[(position + 1) % n]

    return unary, interaction, successor


@njit
def exhaustive_maximum(unary, interaction, successor, k, max_run):
    """
    Skor je tacno jednak skoru prstenaste raspodele.
    Bit-maska ubrzava proveru naucenih parnih interakcija.
    """
    n = len(unary)
    choice = np.arange(k, dtype=np.int64)
    best = choice.copy()
    maximum = -np.inf
    minimum = np.inf
    visited = 0
    permitted = 0

    while True:
        visited += 1
        valid = True
        run = 1

        for j in range(1, k):
            if choice[j] == choice[j - 1] + 1:
                run += 1
                if run > max_run:
                    valid = False
                    break
            else:
                run = 1

        if valid:
            permitted += 1
            mask = 0
            for j in range(k):
                mask |= 1 << choice[j]

            score = 0.0
            for j in range(k):
                index = choice[j]
                score += unary[index]
                if mask & (1 << successor[index]):
                    score += interaction[index]

            if score > maximum:
                maximum = score
                best = choice.copy()

            if score < minimum:
                minimum = score

        position = k - 1
        while position >= 0 and choice[position] == n - k + position:
            position -= 1

        if position < 0:
            break

        choice[position] += 1
        for j in range(position + 1, k):
            choice[j] = choice[j - 1] + 1

    return best, maximum, minimum, visited, permitted


def gate_angle(field, sign):
    return np.arctan(np.exp(0.5 * sign * field))


def qiskit_checks():
    """
    Proverava propagaciju i Krausov korak na jednom 6-qubitnom
    registru, a zatim Bornove cvorne i parne faktore.

    Sedam registara i uslov razlicitosti koriste se u analitickoj
    konstrukciji raspodele; ne alocira se statevector od 2^43.
    """
    weights = np.linspace(0.5, 1.5, N)
    evolution = propagator(weights, 0.35)

    initial = np.zeros(64, dtype=np.complex128)
    initial[:N] = np.exp(0.21j * np.arange(N)) / np.sqrt(N)

    extended = np.eye(64, dtype=np.complex128)
    extended[:N, :N] = evolution

    observed = np.zeros(64, dtype=np.float64)
    observed[[1, 4, 9, 15, 22, 30, 37]] = 1.0

    phases = np.exp(-1j * PHASE_PULSE * observed)
    attenuation = np.exp(CONDITIONING * (observed - 1.0))
    complement = np.sqrt(1.0 - attenuation * attenuation)

    dilation = np.zeros((128, 128), dtype=np.complex128)
    dilation[:64, :64] = np.diag(attenuation)
    dilation[:64, 64:] = -np.diag(complement)
    dilation[64:, :64] = np.diag(complement)
    dilation[64:, 64:] = np.diag(attenuation)

    circuit = QuantumCircuit(7)
    circuit.append(StatePreparation(initial), list(range(6)))
    circuit.unitary(extended, list(range(6)))
    circuit.unitary(np.diag(phases), list(range(6)))
    circuit.unitary(dilation, list(range(7)))

    actual = Statevector.from_instruction(circuit).data[:64]
    expected = attenuation * phases * (extended @ initial)

    if not np.allclose(actual, expected, atol=2e-10, rtol=2e-10):
        raise AssertionError("Qiskit: propagacija nije prosla.")

    # Dva bita prisustva i tri pomocna qubita za tri faktora.
    circuit = QuantumCircuit(5)
    circuit.h(0)
    circuit.h(1)

    h = (0.31, -0.27)
    g = 0.42

    for node_index in range(2):
        for value in range(2):
            if value == 0:
                circuit.x(node_index)

            angle = gate_angle(h[node_index], 2 * value - 1)
            circuit.cry(2.0 * angle, node_index, node_index + 2)

            if value == 0:
                circuit.x(node_index)

    for first in range(2):
        for second in range(2):
            if first == 0:
                circuit.x(0)
            if second == 0:
                circuit.x(1)

            parity = (2 * first - 1) * (2 * second - 1)
            angle = gate_angle(g, parity)
            circuit.append(
                RYGate(2.0 * angle).control(2), [0, 1, 4]
            )

            if second == 0:
                circuit.x(1)
            if first == 0:
                circuit.x(0)

    actual = Statevector.from_instruction(circuit).data[:4]
    expected = np.empty(4, dtype=np.complex128)

    for index in range(4):
        first = index & 1
        second = (index >> 1) & 1
        parity = (2 * first - 1) * (2 * second - 1)

        expected[index] = (
            0.5
            * np.cos(gate_angle(h[0], 2 * first - 1))
            * np.cos(gate_angle(h[1], 2 * second - 1))
            * np.cos(gate_angle(g, parity))
        )

    if not np.allclose(actual, expected, atol=2e-10, rtol=2e-10):
        raise AssertionError("Qiskit: Bornovi faktori nisu prosli.")

    # Odnosi Bornovih tezina moraju dati A=-h i B=g.
    born_scores = np.abs(expected) ** 2
    relative_scores = np.array([
        np.exp(
            -h[0] * (index & 1)
            -h[1] * ((index >> 1) & 1)
            + g * int((index & 1) != ((index >> 1) & 1))
        )
        for index in range(4)
    ])

    if not np.allclose(
        born_scores / born_scores.sum(),
        relative_scores / relative_scores.sum(),
        atol=2e-12,
    ):
        raise AssertionError("Bornovi odnosi nisu jednaki modelu.")


def internal_checks():
    n = 9
    k = 3
    theta = np.array([0.31, -0.22, 0.19, 0.27])
    node = np.sin(np.arange(n * 2).reshape(n, 2) * 0.31)
    edge = np.cos(np.arange(n * 2).reshape(n, 2) * 0.23)
    target = np.array([0, 3, 8], dtype=np.int64)

    loss, gradient, logz = sample_statistics(
        theta, node, edge, target, k
    )
    a, b, _, _ = fields(theta, node, edge)

    scores = []
    for candidate in combinations(range(n), k):
        mask = np.zeros(n, dtype=np.int64)
        mask[list(candidate)] = 1
        scores.append(
            float(a @ mask + b @ (mask != np.roll(mask, -1)))
        )

    exact_logz = np.logaddexp.reduce(np.asarray(scores))
    if not np.isclose(logz, exact_logz, atol=2e-11):
        raise AssertionError("Normalizacija nije tacna.")

    epsilon = 1e-5
    for p in range(4):
        plus = theta.copy()
        minus = theta.copy()
        plus[p] += epsilon
        minus[p] -= epsilon

        lp = sample_statistics(plus, node, edge, target, k)[0]
        lm = sample_statistics(minus, node, edge, target, k)[0]
        numerical = (lp - lm) / (2.0 * epsilon)

        if not np.isclose(
            numerical, gradient[p], atol=2e-7, rtol=2e-5
        ):
            raise AssertionError(f"Neispravan gradijent: parametar {p}.")

    for boundary_k in (0, n):
        boundary_target = np.arange(boundary_k, dtype=np.int64)
        boundary_loss, boundary_gradient, _ = sample_statistics(
            theta, node, edge, boundary_target, boundary_k
        )
        if (
            abs(boundary_loss) > 2e-10
            or np.max(np.abs(boundary_gradient)) > 2e-10
        ):
            raise AssertionError("Granicni slucaj nije ispravan.")

    zero_loss = sample_statistics(
        np.zeros(4), node, edge, target, k
    )[0]
    if not np.isclose(zero_loss, np.log(comb(n, k)), atol=2e-12):
        raise AssertionError("Nulta sprega nije pravilno normalizovana.")

    shift = 3
    shifted_loss = sample_statistics(
        theta,
        np.ascontiguousarray(np.roll(node, shift, axis=0)),
        np.ascontiguousarray(np.roll(edge, shift, axis=0)),
        np.ascontiguousarray((target + shift) % n),
        k,
    )[0]
    if not np.isclose(loss, shifted_loss, atol=2e-11):
        raise AssertionError("Prsten zavisi od pocetne pozicije.")

    order = np.array([6, 0, 8, 2, 1, 7, 4, 3, 5], dtype=np.int64)
    unary, interaction, successor = decoding_fields(
        theta, node, edge, order
    )
    _, maximum, _, visited, _ = exhaustive_maximum(
        unary, interaction, successor, k, 4
    )
    if visited != comb(n, k):
        raise AssertionError("Nepotpuna NEXT pretraga.")
    if not np.isclose(maximum, max(scores), atol=2e-11):
        raise AssertionError("NEXT maksimum nije tacan.")

    # Provera ogranicenja od najvise cetiri uzastopna.
    restricted_scores = []
    for candidate in combinations(range(n), 5):
        if all(candidate[j] == candidate[0] + j for j in range(5)):
            continue
        selected = set(candidate)
        score = sum(unary[i] for i in candidate)
        score += sum(
            interaction[i]
            for i in candidate if successor[i] in selected
        )
        restricted_scores.append(score)

    _, maximum, _, visited, _ = exhaustive_maximum(
        unary, interaction, successor, 5, 4
    )
    if (
        visited != comb(n, 5)
        or not np.isclose(maximum, max(restricted_scores), atol=2e-11)
    ):
        raise AssertionError("Ogranicena NEXT pretraga nije tacna.")

    toy_draws = np.array([
        sorted((t + 5 * j) % N for j in range(K))
        for t in range(45)
    ], dtype=np.int64)
    fixed_order = np.arange(N, dtype=np.int64)
    fixed_weights = np.ones(N)

    full_node, full_edge = causal_features(
        toy_draws, fixed_order, fixed_weights, 0.35
    )
    prefix_node, prefix_edge = causal_features(
        toy_draws[:30], fixed_order, fixed_weights, 0.35
    )
    if (
        not np.array_equal(full_node[:30], prefix_node)
        or not np.array_equal(full_edge[:30], prefix_edge)
    ):
        raise AssertionError("Karakteristike narusavaju hronologiju.")

    qiskit_checks()


def process_csv(path):
    draws = read_csv(path)
    pair_count = len(draws) - 1
    training_end = int(0.70 * pair_count)
    validation_end = int(0.85 * pair_count)

    print()
    print(f"CSV: {path.name}", flush=True)

    candidates = []

    for coupling in COUPLINGS:
        _, _, node, edge, targets = prepare_data(
            draws, training_end, coupling
        )

        for regularization in REGULARIZATIONS:
            print(
                f"Ucenje sprega: kappa={coupling:g} | "
                f"reg={regularization:g}.",
                flush=True,
            )
            try:
                theta = fit_parameters(
                    node[:training_end],
                    edge[:training_end],
                    targets[:training_end],
                    regularization,
                )
                validation_nll = evaluate(
                    theta, node, edge, targets,
                    training_end, validation_end,
                )
                candidates.append(
                    (validation_nll, coupling, regularization)
                )
            except (RuntimeError, FloatingPointError) as exc:
                print(f"PROVERA: kandidat odbacen: {exc}", flush=True)

    if not candidates:
        raise RuntimeError("Nijedan kandidat nije prosao provere.")

    validation_nll, coupling, regularization = min(candidates)
    print(
        f"Validacija NLL: {validation_nll:.6f} | "
        f"kappa: {coupling:g} | reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    _, _, node, edge, targets = prepare_data(
        draws, validation_end, coupling
    )
    theta = fit_parameters(
        node[:validation_end],
        edge[:validation_end],
        targets[:validation_end],
        regularization,
    )
    test_nll = evaluate(
        theta, node, edge, targets, validation_end, pair_count
    )
    print(f"Test NLL: {test_nll:.6f}", flush=True)

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    order, weights, node, edge, targets = prepare_data(
        draws, pair_count, coupling
    )
    theta = fit_parameters(
        node[:pair_count],
        edge[:pair_count],
        targets,
        regularization,
    )

    unary, interaction, successor = decoding_fields(
        theta, node[-1], edge[-1], order
    )

    print(
        f"Pretraga NEXT: svih {comb(N, K)} kombinacija.",
        flush=True,
    )
    selected, maximum, minimum, visited, permitted = exhaustive_maximum(
        unary, interaction, successor, K, 4
    )

    if visited != comb(N, K) or permitted == 0:
        raise RuntimeError("NEXT pretraga nije kompletna.")
    if maximum - minimum <= 1e-10:
        raise RuntimeError("Raspodela je numericki ravna; NEXT nije razluciv.")

    result = (selected + 1).tolist()
    print(f"NEXT: {result}", flush=True)

    if np.array_equal(selected, draws[-1]):
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.", flush=True)

    lower = sum(value <= 19 for value in result)
    if lower >= 6 or lower <= 1:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini.",
            flush=True,
        )

    if DETAILS:
        print(f"Parametri: {theta.tolist()}")
        print(f"Raspon NEXT log-skorova: {maximum - minimum:.6g}")

    pair_matrix = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        j = successor[i]
        pair_matrix[i, j] = interaction[i]
        pair_matrix[j, i] = interaction[i]

    return {
        "path": path,
        "draws": draws,
        "next": tuple(result),
        "unary": unary,
        "pairs": pair_matrix,
    }


def main():
    print("Quantum Josephson Coupled Phases V1.")
    print("Naucene sprege, fazne struje i zajednicki Bornovi faktori.")
    print("Sedam 6-qubitnih registara; lokalna analiticka simulacija.")
    print("Qiskit proverava blokove; optimizacija i NEXT pretraga su klasicni.")
    print("Tacan NLL cele sedmorke; konveksno ucenje cetiri parametra.")
    print("NEXT: najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    try:
        internal_checks()
    except KeyboardInterrupt:
        print()
        print("Provera prekinuta korisnickim zahtevom.")
        return 130
    except Exception as exc:
        print(f"STOP: interna provera nije prosla: {exc}", flush=True)
        return 1

    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            results.append(process_csv(path))
        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.", flush=True)
            return 130
        except Exception as exc:
            failed = True
            print(f"STOP za ovaj CSV: {exc}", flush=True)

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            left = results[i]
            right = results[j]

            if left["next"] != right["next"]:
                continue

            same_input = np.array_equal(left["draws"], right["draws"])
            node_difference = np.linalg.norm(
                left["unary"] - right["unary"]
            )
            pair_difference = np.linalg.norm(
                left["pairs"] - right["pairs"]
            )

            print()
            print(
                f"PROVERA: isti NEXT za {left['path'].name} "
                f"i {right['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: {same_input} | "
                f"razlika cvorova: {node_difference:.6g} | "
                f"razlika sprega: {pair_difference:.6g}",
                flush=True,
            )

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



"""
Quantum Josephson Coupled Phases V1.
Naucene sprege, fazne struje i zajednicki Bornovi faktori.
Sedam 6-qubitnih registara; lokalna analiticka simulacija.
Qiskit proverava blokove; optimizacija i NEXT pretraga su klasicni.
Tacan NLL cele sedmorke; konveksno ucenje cetiri parametra.
NEXT: najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje sprega: kappa=0.35 | reg=0.01.
Ucenje sprega: kappa=0.35 | reg=0.001.
Ucenje sprega: kappa=0.9 | reg=0.01.
Ucenje sprega: kappa=0.9 | reg=0.001.
Validacija NLL: 16.547412 | kappa: 0.9 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.551381
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [1, 5, 20, 21, 25, 33, 39]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje sprega: kappa=0.35 | reg=0.01.
Ucenje sprega: kappa=0.35 | reg=0.001.
Ucenje sprega: kappa=0.9 | reg=0.01.
Ucenje sprega: kappa=0.9 | reg=0.001.
Validacija NLL: 16.551230 | kappa: 0.9 | reg: 0.01
Ucenje modela za test.
Test NLL: 16.543585
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [9, 14, 15, 17, 21, 29, 36]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje sprega: kappa=0.35 | reg=0.01.
Ucenje sprega: kappa=0.35 | reg=0.001.
Ucenje sprega: kappa=0.9 | reg=0.01.
Ucenje sprega: kappa=0.9 | reg=0.001.
Validacija NLL: 16.546447 | kappa: 0.9 | reg: 0.001
Ucenje modela za test.
Test NLL: 16.548044
Zavrsno ucenje: svi istorijski prelazi.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [3, 6, 7, 13, 20, 28, 39]
"""



"""
Josephsonov spoj i spregnuta fazna dinamika.

- Josephsonov spoj: prenos između spregnutih stanja zavisi od razlike njihovih faza. Za NEXT model uči međusobne veze i njihovu promenu kroz kola, pa zajednički razvija amplitude. To je konkretan pravac za modelovanje promenljivih zavisnosti. Feynman, poglavlje 21-9. 
- Rasejanje i lokalizacija: za modelovanje zadržavanja i prekidanja obrazaca, ali se više preklapaju sa već obrađenom dinamikom. Poglavlje 13
- Simetrije: sprečavanje veštačke prednosti numerički susednih oznaka, prvenstveno kao uslov ispravnosti konstrukcije. Poglavlje 17

V1: učena mreža Josephsonovih sprega. Potencijal je u međusobnom uticaju faza tokom evolucije.

Josephsonove amplitude razvijaju se kroz naučene veze. Zajednička raspodela ima interakcije između brojeva, tačnu normalizaciju i konveksno učenje četiri parametra. Interne provere uključuju Qiskit, gradijent, normalizaciju i NEXT maksimum.
"""
