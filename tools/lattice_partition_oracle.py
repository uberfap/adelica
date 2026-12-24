#!/usr/bin/env python3
"""Independent exact strip-transfer oracle for the lattice partition example."""
import itertools
import math
import sys
from collections import defaultdict

FIXTURES = {
    "isolated": (1, 1, 3, 0, 1),
    "path": (1, 4, 3, 0, 1),
    "square": (2, 2, 3, 0, 1),
    "grid3x4": (3, 4, 3, 0, 1),
    "grid4x6": (4, 6, 3, 0, 1),
    "grid5x6": (5, 6, 3, 0, 1),
    "weighted_small": (3, 4, 2, 2, 1),
    "zero_interactions": (2, 2, 2, 0, 0),
    "weighted_wide": (5, 8, 2, 2, 1),
}
PRIMES = (18446744073709551557, 18446744073709551533)


def transfer(width, height, q, same, different):
    """Integer row-state DP; does not construct tensors or contract a network."""
    states = list(itertools.product(range(q), repeat=width))
    weight = lambda x, y: same if x == y else different
    horizontal = [math.prod(weight(x, y) for x, y in zip(s, s[1:])) for s in states]
    vertical = [
        [math.prod(weight(x, y) for x, y in zip(s, t)) for s in states]
        for t in states
    ]
    counts = horizontal[:]
    for _ in range(1, height):
        counts = [
            h * sum(a * b for a, b in zip(counts, transition))
            for h, transition in zip(horizontal, vertical)
        ]
    return sum(counts)


def check(path, compare=False):
    oracle = {name: transfer(*params) for name, params in FIXTURES.items()}
    routes = ("support", "dimension") + (
        ("private_axes", "shape_capped") if compare else ()
    )
    values, metrics, failures, residues, reconstructions = {}, defaultdict(list), {}, {}, {}
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip() or line.startswith("#"):
                continue
            kind, trial, name, *data = line.strip().split("\t")
            trial = int(trial)
            assert name in FIXTURES and trial >= 1
            key = trial, name
            if kind == "value":
                *params, value = map(int, data)
                assert tuple(params) == FIXTURES[name]
                assert key not in values
                assert value == oracle[name], (key, value, oracle[name])
                values[key] = value
            elif kind == "metric":
                route, output, *stats = data
                assert len(stats) == 9
                counts = tuple(map(int, stats))
                assert all(n >= 0 for n in counts)
                metrics[key].append((route, int(output), counts))
            elif kind == "failure":
                route, stage, error = data
                assert route in routes + ("signed_strip",)
                assert stage in ("planning", "execution")
                assert (key, route) not in failures
                failures[key, route] = error
            elif kind == "residue":
                field, value = map(int, data)
                assert (key, field) not in residues
                residues[key, field] = value
            elif kind == "crt":
                assert key not in reconstructions
                reconstructions[key] = tuple(map(int, data))
            else:
                raise ValueError(f"unknown line: {line!r}")
    trials = {trial for trial, _ in values}
    assert trials == set(range(1, max(trials) + 1))
    assert set(values) == {(trial, name) for trial in trials for name in FIXTURES}
    assert set(metrics) == set(values)
    baseline = {}
    seen_failures = set()
    for trial, name in sorted(values):
        key = trial, name
        expected = oracle[name]
        seen = defaultdict(list)
        for route, output, counts in metrics[key]:
            seen[route].append(output)
            deterministic = counts[:5] + counts[7:]  # omit elapsed times
            reference = name, route, output
            assert baseline.setdefault(reference, deterministic) == deterministic
        if name != "weighted_wide":
            assert seen["strip"] == [expected]
            assert set(seen) <= {"strip", *routes}
            for route in routes:
                if route in seen:
                    assert seen[route] == [expected]
                    assert (key, route) not in failures
                else:
                    error = failures[key, route]
                    seen_failures.add((key, route))
                    assert any(word in error for word in (
                        "LimitExceeded", "WorkLimit", "ShapeOverflow",
                        "SupportCountOverflow", "AmbientShapeOverflow",
                        "ContractionOverflow", "InputShapeCap", "ShapeCapExhausted",
                    )), error
            if compare and "shape_capped" in seen:
                peaks = {route: counts[4] for route, _, counts in metrics[key]}
                assert peaks["shape_capped"] <= peaks["dimension"]
        else:
            assert set(seen) == {"prime_strip", "wide_rational_strip"}
            assert seen["wide_rational_strip"] == [expected]
            assert len(seen["prime_strip"]) == 2
            assert "ArithmeticOverflow" in failures[key, "signed_strip"]
            seen_failures.add((key, "signed_strip"))
            assert expected > 2**63 - 1
            width, height, q, same, different = FIXTURES[name]
            vertices = width * height
            edges = (width - 1) * height + width * (height - 1)
            bound, modulus, recovered = reconstructions[key]
            assert bound == q**vertices * max(same, different)**edges
            assert modulus == math.prod(PRIMES) and modulus > 2 * bound >= 2 * expected
            assert math.gcd(*PRIMES) == 1
            assert recovered == expected
            actual = [residues[key, p] for p in PRIMES]
            assert seen["prime_strip"] == actual
            assert actual == [expected % p for p in PRIMES]
    assert set(failures) == seen_failures
    assert set(reconstructions) == {(trial, "weighted_wide") for trial in trials}
    assert set(residues) == {((trial, "weighted_wide"), p) for trial in trials for p in PRIMES}
    for name in FIXTURES:
        print(f"{name}: {oracle[name]}")
    print(f"Verified {len(values)} partition values, {sum(map(len, metrics.values()))} successful route results, {len(failures)} explicit failures.")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (
        len(sys.argv) == 3 and sys.argv[2] != "--compare-shape-plans"
    ):
        sys.exit("usage: lattice_partition_oracle.py PATH_TO_EXAMPLE_TSV [--compare-shape-plans]")
    check(sys.argv[1], compare=len(sys.argv) == 3)
