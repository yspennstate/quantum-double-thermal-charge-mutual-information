"""Brute-force check of the exact identities on small spheres (numpy only).

Each disk has one interior vertex joined to L rim vertices, so it has 2L edges and L faces.
With the L spokes the sphere has 5L edges.  The mutual information of the full Gibbs state is
compared with the value computed from the disk charge laws and the belt algebra.
"""
import itertools

import numpy as np


def cyclic(n):
    return [[(a + b) % n for b in range(n)] for a in range(n)]


def symmetric3():
    els = list(itertools.permutations(range(3)))
    idx = {p: i for i, p in enumerate(els)}
    return [[idx[tuple(a[b[i]] for i in range(3))] for b in els] for a in els]


class Group:
    def __init__(self, table):
        self.g = len(table)
        self.mul = np.array(table)
        self.e = next(i for i in range(self.g) if all(table[i][j] == j for j in range(self.g)))
        self.inv = np.array([next(j for j in range(self.g) if table[i][j] == self.e) for i in range(self.g)])
        g, mul, inv = self.g, self.mul, self.inv
        self.cls = []
        seen = set()
        for c in range(g):
            if c not in seen:
                orbit = sorted({int(mul[mul[t, c], inv[t]]) for t in range(g)})
                seen.update(orbit)
                self.cls.append(orbit)
        self.centralizer = [[k for k in range(g) if mul[k, c] == mul[c, k]] for c in range(g)]

    def characters(self, elements):
        """Irreducible characters of a subgroup, from the eigenvectors of the class sums."""
        mul, inv = self.mul, self.inv
        classes, seen = [], set()
        for c in elements:
            if c not in seen:
                orbit = sorted({int(mul[mul[t, c], inv[t]]) for t in elements})
                seen.update(orbit)
                classes.append(orbit)
        n = len(classes)
        which = {x: i for i, cl in enumerate(classes) for x in cl}
        matrices = []
        for i in range(n):
            m = np.zeros((n, n))
            for j in range(n):
                for k in range(n):
                    z = classes[k][0]
                    m[j, k] = sum(1 for x in classes[i] if which[int(mul[inv[x], z])] == j)
            matrices.append(m)
        rng = np.random.default_rng(1)
        combined = sum(rng.random() * m for m in matrices)
        _, vectors = np.linalg.eig(combined)
        result = []
        for v in vectors.T:
            values = []
            pivot = int(np.argmax(np.abs(v)))
            for m in matrices:
                values.append((m @ v)[pivot] / v[pivot])
            norm = sum(abs(values[i]) ** 2 / len(classes[i]) for i in range(n))
            dim = int(round(np.sqrt(len(elements) / norm)))
            chi = {x: dim * values[which[x]] / len(classes[which[x]]) for x in elements}
            result.append((dim, chi))
        assert sum(d * d for d, _ in result) == len(elements)
        return result


def entropy(eigenvalues):
    p = eigenvalues[eigenvalues > 1e-15]
    return float(-(p * np.log(p)).sum())


def brute_force(G, L, q):
    """I(X:Y) from the Gibbs state on all 5L edges, block by block over gauge orbits."""
    g, mul, inv, e = G.g, G.mul, G.inv, G.e
    # edges: X rim 0..L-1, X inward L..2L-1 | Y rim 2L..3L-1, Y inward 3L..4L-1, spokes 4L..5L-1
    n_edges = 5 * L
    o, v, o2, w = 0, [1 + i for i in range(L)], 1 + L, [2 + L + i for i in range(L)]
    ends = ([(v[i], v[(i + 1) % L]) for i in range(L)] + [(o, v[i]) for i in range(L)]
            + [(w[i], w[(i + 1) % L]) for i in range(L)] + [(o2, w[i]) for i in range(L)]
            + [(v[i], w[i]) for i in range(L)])
    faces = []
    for base, inward in ((0, L), (2 * L, 3 * L)):
        for i in range(L):
            faces.append([(inward + i, 1), (base + i, 1), (inward + (i + 1) % L, -1)])
    for i in range(L):
        faces.append([(4 * L + i, 1), (2 * L + i, 1), (4 * L + (i + 1) % L, -1), (i, -1)])
    n_vertices = 2 + 2 * L
    size = g ** n_edges
    weights = g ** np.arange(n_edges - 1, -1, -1)
    configs = (np.arange(size)[:, None] // weights) % g
    bad = np.zeros(size, dtype=int)
    for face in faces:
        hol = np.full(size, e)
        for edge, sign in face:
            value = configs[:, edge] if sign == 1 else inv[configs[:, edge]]
            hol = mul[value, hol]
        bad += hol != e
    gauges = np.array(list(itertools.product(range(g), repeat=n_vertices)))
    coefficient = np.prod(np.where(gauges == e, q + (1 - q) / g, (1 - q) / g), axis=1)
    size_x, size_y = g ** (2 * L), g ** (3 * L)
    rho_x = np.zeros((size_x, size_x))
    rho_y = np.zeros((size_y, size_y))
    done = np.zeros(size, dtype=bool)
    spectrum = []
    trace = 0.0
    for start in range(size):
        if done[start]:
            continue
        x0 = configs[start]
        images = np.zeros(len(gauges), dtype=int)
        for edge, (a, b) in enumerate(ends):
            images += weights[edge] * mul[mul[gauges[:, b], x0[edge]], inv[gauges[:, a]]]
        orbit = np.unique(images)
        done[orbit] = True
        position = {int(c): i for i, c in enumerate(orbit)}
        block = np.zeros((len(orbit), len(orbit)))
        for row, c in enumerate(orbit):
            x = configs[c]
            moved = np.zeros(len(gauges), dtype=int)
            for edge, (a, b) in enumerate(ends):
                moved += weights[edge] * mul[mul[gauges[:, b], x[edge]], inv[gauges[:, a]]]
            columns = np.fromiter((position[int(m)] for m in moved), int, len(moved))
            np.add.at(block[:, row], columns, coefficient)
        block *= q ** bad[orbit][:, None]
        block = (block + block.T) / 2
        trace += np.trace(block)
        spectrum.append(np.linalg.eigvalsh(block))
        hi, lo = orbit // size_y, orbit % size_y
        same_lo = lo[:, None] == lo[None, :]
        same_hi = hi[:, None] == hi[None, :]
        r, c = np.nonzero(same_lo)
        np.add.at(rho_x, (hi[r], hi[c]), block[r, c])
        r, c = np.nonzero(same_hi)
        np.add.at(rho_y, (lo[r], lo[c]), block[r, c])
    values = np.concatenate(spectrum) / trace
    return (entropy(np.linalg.eigvalsh(rho_x / trace)) + entropy(np.linalg.eigvalsh(rho_y / trace))
            - entropy(values))


def disk_law(G, q, M, N):
    """The charge law p(a) of the paper for a disk with M summed stars and N faces."""
    g = G.g
    r = (1 - q) / (1 + (g - 1) * q)
    law = []
    for cl in G.cls:
        c = cl[0]
        for dim, chi in G.characters(G.centralizer[c]):
            total = 0
            for k in G.centralizer[c]:
                z = len(G.centralizer[k])
                b = r + (1 - r) * z / g
                total += (np.conj(chi[k]) * r ** (M if k != G.e else 0)
                          * (r ** N * (c == G.e) + (b ** N - r ** N) / z))
            p = len(cl) * dim / len(G.centralizer[c]) * total
            assert abs(p.imag) < 1e-9
            law.append((cl, dim, chi, float(p.real)))
    assert abs(sum(item[3] for item in law) - 1) < 1e-9
    return law


def belt(G, L, q, law_x, law_y):
    """I(X:Y) for h = wvC/Z on the two copies of the belt algebra, and Z."""
    g, mul, inv, e = G.g, G.mul, G.inv, G.e
    r = (1 - q) / (1 + (g - 1) * q)
    labels = list(itertools.product(range(g), repeat=L))
    states = [(x, s) for x in labels for s in labels]
    index = {state: i for i, state in enumerate(states)}
    n = len(states)

    def act(kappa):
        matrix = np.zeros((n, n))
        for (x, s), j in index.items():
            x2 = tuple(int(mul[mul[kappa[(i + 1) % L], x[i]], inv[kappa[i]]]) for i in range(L))
            s2 = tuple(int(mul[s[i], inv[kappa[i]]]) for i in range(L))
            matrix[index[(x2, s2)], j] = 1
        return matrix

    U = {kappa: act(kappa) for kappa in labels}

    def holonomy(x):
        h = e
        for i in range(L):
            h = int(mul[x[i], h])
        return h

    def density(law):
        total = np.zeros((n, n), dtype=complex)
        for cl, dim, chi, p in law:
            c = cl[0]
            z = np.zeros((n, n), dtype=complex)
            for x in labels:
                h = holonomy(x)
                if h not in cl:
                    continue
                t = next(t for t in range(g) if mul[mul[t, c], inv[t]] == h)
                project = np.array([1.0 if state[0] == x else 0.0 for state in states])
                for kappa in labels:
                    if all(mul[mul[kappa[(i + 1) % L], x[i]], inv[kappa[i]]] == x[i] for i in range(L)):
                        k0 = int(mul[mul[inv[t], inv[kappa[0]]], t])
                        z += chi[k0] * project[:, None] * U[kappa]
            z *= dim / len(G.centralizer[c])
            pi = (len(cl) * dim) ** 2 / g ** 2
            assert np.allclose(z @ z, z) and abs(np.trace(z) / n - pi) < 1e-9
            total += p / pi * z
        return total

    w, v = density(law_x), density(law_y)
    size = n * n
    C = np.eye(size)
    identity = np.eye(size)
    for i in range(L):
        single = [tuple(k if j == i else e for j in range(L)) for k in range(g)]
        star = identity + r * sum(np.kron(U[single[k]], U[single[k]]) for k in range(g) if k != e)
        match = np.array([1.0 if a[0][i] == b[0][i] else 0.0 for a in states for b in states])
        C = C @ star * (1 + r * (g * match - 1))[None, :]
    h = np.kron(w, v) @ C
    Z = np.trace(h).real / size
    h = h / Z
    h = (h + h.conj().T) / 2
    reshaped = h.reshape(n, n, n, n)
    h_x = np.einsum('ajbj->ab', reshaped) / n
    h_y = np.einsum('jajb->ab', reshaped) / n

    def tau_log(a):
        values = np.linalg.eigvalsh(a)
        values = values[values > 1e-13]
        return float((values * np.log(values)).sum()) / len(a)

    return tau_log(h) - tau_log(h_x) - tau_log(h_y), float(Z)


def sphere_sum(G, L, q):
    """The partition sum: 2L disk faces, L belt faces, 2 + L disk stars and L belt stars."""
    g = G.g
    r = (1 - q) / (1 + (g - 1) * q)
    total = 0.0
    for k in range(g):
        z = len(G.centralizer[k])
        b = r + (1 - r) * z / g
        lam = r ** (2 + L + L) if k != G.e else 1.0
        total += lam * (b ** (3 * L) / z + (1 - 1 / z) * r ** (3 * L))
    return g * total


if __name__ == "__main__":
    cases = [("Z2", cyclic(2), 1), ("Z2", cyclic(2), 2), ("Z3", cyclic(3), 1), ("S3", symmetric3(), 1)]
    worst = 0.0
    for name, table, L in cases:
        G = Group(table)
        for q in (0.03, 0.2, 0.7):
            direct = brute_force(G, L, q)
            law_x = disk_law(G, q, 1, L)
            law_y = disk_law(G, q, 1 + L, L)
            reduced, Z = belt(G, L, q, law_x, law_y)
            formula = sphere_sum(G, L, q)
            worst = max(worst, abs(direct - reduced), abs(Z - formula))
            print(f"{name} L={L} q={q}: I(full state)={direct:.10f} I(belt)={reduced:.10f} "
                  f"Z={Z:.10f} Z(formula)={formula:.10f}")
    print(f"largest difference {worst:.2e}")
    assert worst < 1e-7
