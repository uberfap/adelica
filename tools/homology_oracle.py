#!/usr/bin/env python3
"""Independent verifier for the exact homology example's emitted TSV.

Uses standard-library Fraction elimination and separately checks the topology
of the signed simplicial boundary matrices. Does not import tensor-geometry,
repeat its Smith reduction, or assume its matrix ranks.
"""
import math
import sys
from collections import defaultdict, deque
from fractions import Fraction


PRIMES = (2, 3, 5, 101)
SURFACES = {
    "sphere": (True, 2),
    "torus": (True, 0),
    "projective_plane": (False, 1),
    "klein_bottle": (False, 0),
}
NAMES = set(SURFACES) | {"moore_wedge"}


def parse(path):
    matrices, entries, homology, fields = {}, defaultdict(dict), {}, {}
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip() or line.startswith("#"):
                continue
            kind, name, *data = line.strip().split("\t")
            assert name in NAMES, name
            if kind == "matrix":
                boundary, rows, cols, nnz, rank, *accounting = map(int, data)
                assert len(accounting) == 7
                key = name, boundary
                assert key not in matrices
                matrices[key] = rows, cols, nnz, rank
            elif kind == "entry":
                boundary, row, col, value = map(int, data)
                key = name, boundary
                assert value
                assert (row, col) not in entries[key]
                entries[key][row, col] = value
            elif kind == "homology":
                b0, b1, b2, h0, h1 = data
                assert name not in homology
                homology[name] = (
                    tuple(map(int, (b0, b1, b2))),
                    () if h0 == "-" else tuple(map(int, h0.split(":"))),
                    () if h1 == "-" else tuple(map(int, h1.split(":"))),
                )
            elif kind == "field":
                prime, b0, b1, b2 = map(int, data)
                key = name, prime
                assert key not in fields
                fields[key] = b0, b1, b2
            else:
                raise ValueError(f"unknown line: {line!r}")
    assert set(matrices) == {(name, b) for name in NAMES for b in (1, 2)}
    assert set(entries) <= set(matrices)
    assert set(homology) == NAMES
    assert set(fields) == {(name, p) for name in NAMES for p in PRIMES}
    for key, (rows, cols, nnz, rank) in matrices.items():
        assert rows > 0 and cols > 0 and 0 <= rank <= min(rows, cols)
        assert len(entries[key]) == nnz
        assert all(0 <= i < rows and 0 <= j < cols for i, j in entries[key])
    return matrices, entries, homology, fields


def columns(entries, count):
    result = [dict() for _ in range(count)]
    for (row, col), value in entries.items():
        result[col][row] = value
    return result


def independent_rank(cols, prime=None):
    """Incremental sparse column elimination, with a different layout/order."""
    cast = Fraction if prime is None else lambda x: x % prime

    def quotient(a, b):
        return a / b if prime is None else (a * pow(b, -1, prime)) % prime

    basis = {}
    for orig in reversed(cols):
        col = {i: cast(v) for i, v in orig.items() if cast(v)}
        while col:
            pivot = max(col)
            if pivot not in basis:
                basis[pivot] = {i: quotient(v, col[pivot]) for i, v in col.items()}
                break
            factor = col[pivot]
            for i, v in basis[pivot].items():
                val = cast(col.get(i, 0) - factor * v)
                if val:
                    col[i] = val
                else:
                    col.pop(i, None)
    return len(basis)


def check_composition(d1, d2):
    for col in d2:
        totals = defaultdict(int)
        for e, value in col.items():
            for v, sign in d1[e].items():
                totals[v] += sign * value
        assert all(v == 0 for v in totals.values()), "d1*d2 != 0 over Z"


def connected(adjacency, vertices):
    if not vertices:
        return False
    seen = {next(iter(vertices))}
    queue = deque(seen)
    while queue:
        for other in adjacency[queue.popleft()]:
            if other not in seen:
                seen.add(other)
                queue.append(other)
    return seen == vertices


def surface_oracle(d1, d2, nvertices):
    """Read facets from actual emitted boundary coefficients; classify
    connected closed triangulated surfaces by orientation and Euler number.
    """
    endpoints = []
    vertex_adjacency = defaultdict(set)
    for col in d1:
        assert len(col) == 2 and sorted(col.values()) == [-1, 1]
        a, b = sorted(col)
        endpoints.append((a, b))
        vertex_adjacency[a].add(b)
        vertex_adjacency[b].add(a)
    assert len(set(endpoints)) == len(endpoints), "duplicate edges"
    assert connected(vertex_adjacency, set(range(nvertices)))

    faces = set()
    links = defaultdict(lambda: defaultdict(set))
    edge_uses = defaultdict(list)
    for index, col in enumerate(d2):
        assert len(col) == 3 and all(abs(v) == 1 for v in col.values())
        vertices = set(v for e in col for v in endpoints[e])
        assert len(vertices) == 3
        face = tuple(sorted(vertices))
        assert face not in faces, "duplicate facets"
        faces.add(face)
        for center in face:
            a, b = sorted(vertices - {center})
            links[center][a].add(b)
            links[center][b].add(a)
        for e, sign in col.items():
            edge_uses[e].append((index, sign))
    assert set(edge_uses) == set(range(len(d1)))
    assert all(len(uses) == 2 for uses in edge_uses.values()), "not closed"
    for v in range(nvertices):
        link = links[v]
        assert link and all(len(neighbors) == 2 for neighbors in link.values())
        assert connected(link, set(link)), "disconnected vertex link"

    dual = defaultdict(list)
    for ((i, s), (j, t)) in edge_uses.values():
        dual[i].append((j, -s * t))
        dual[j].append((i, -s * t))
    orientable = True
    orientations = {0: 1}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j, transition in dual[i]:
            expected = orientations[i] * transition
            if j in orientations:
                orientable &= orientations[j] == expected
            else:
                orientations[j] = expected
                queue.append(j)
    assert len(orientations) == len(d2), "disconnected face adjacency"
    chi = nvertices - len(d1) + len(d2)
    top_rank = int(orientable)
    numerical = (1, 1 + top_rank - chi, top_rank)
    return (orientable, chi), numerical, () if orientable else (2,)


def betti(cells, r1, r2):
    v, e, f = cells
    return v - r1, e - r1 - r2, f - r2


def check(path):
    matrices, entries, homology, fields = parse(path)
    for name in sorted(NAMES):
        v, e, _, smith1 = matrices[name, 1]
        e2, f, _, smith2 = matrices[name, 2]
        assert e == e2
        d1 = columns(entries[name, 1], e)
        d2 = columns(entries[name, 2], f)
        check_composition(d1, d2)

        # Verify the ranks through a second, rational arithmetic implementation.
        r1, r2 = independent_rank(d1), independent_rank(d2)
        assert (r1, r2) == (smith1, smith2), (name, r1, r2)
        free, h0torsion, h1torsion = homology[name]
        assert free == betti((v, e, f), r1, r2)
        assert h0torsion == ()
        if name in SURFACES:
            classification, expected, torsion = surface_oracle(d1, d2, v)
            assert classification == SURFACES[name], (name, classification)
            assert free == expected and h1torsion == torsion, name
        else:
            assert (v, e, f) == (1, 2, 2)
            assert not entries[name, 1]
            assert entries[name, 2] == {(0, 0): 6, (1, 1): 10}
            expected = math.gcd(6, 10), math.lcm(6, 10)
            assert h1torsion == expected and free == (1, 0, 0)

        for p in PRIMES:
            rank1, rank2 = independent_rank(d1, p), independent_rank(d2, p)
            assert fields[name, p] == betti((v, e, f), rank1, rank2), (name, p)
        print(f"{name}: verified exact ranks, torsion, and {len(PRIMES)} prime fields")
    print(f"Checked {len(NAMES)} complexes and {2 * len(NAMES) * (1 + len(PRIMES))} matrix ranks.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: homology_oracle.py PATH_TO_EXAMPLE_TSV")
    check(sys.argv[1])

