#!/usr/bin/env python3
"""Independent canonical-mask controls for the deferred, jointly laminar solver.

This script uses Python's unbounded integer masks and independently generated
multiway hierarchies; it does not call production Rust. Small rank objectives
are checked over every proper cut. Large cases test the stronger pointwise
dominance property, not the global optimum by exhaustive enumeration.
"""

import random


def draw_tree(n, rng):
    """Agglomerative merges give an ordered list of actual child partitions."""
    components = [1 << i for i in range(n)]
    internal = []
    while len(components) > 1:
        rng.shuffle(components)
        fan = rng.randint(2, min(len(components), 5))
        children = tuple(components[:fan])
        parent = sum(children)  # disjoint components
        internal.append((parent, children))
        components = components[fan:] + [parent]
    return internal


def split(support, cut):
    a = support & cut
    return 0 < a < support


def reversed_membership_mask(mask, n):
    """Independent equivalent to numeric mask order, excluding site zero."""
    return tuple(bool(mask & (1 << site)) for site in reversed(range(1, n)))


def candidates(tree, n):
    out = []
    for _, children in tree:
        legal = [child for child in children if child & 1 == 0]
        # Use the arbitrary-width comparator a Rust implementation can use.
        out.append(min(legal, key=lambda x: reversed_membership_mask(x, n)))
    return out


def nested_monotone_objective(tree, n, rng):
    """Products and activated full blocks; repeated nodes are counted."""
    nodes = [(support, 2 + rng.randrange(3), 0, ()) for support, _ in tree]
    for _ in range(10):
        support, *_ = rng.choice(nodes)
        children = [i for i, (s, *_rest) in enumerate(nodes) if s & support == s]
        if len(children) < 2:
            continue
        terms = tuple(rng.choice(children) for _ in range(rng.randrange(2, 5)))
        nodes.append((support, 0, rng.randrange(2), terms))
    total = (1 << n) - 1
    assert nodes[-1][0] <= total

    def rank(mask):
        values = []
        for support, dimension, is_sum, indices in nodes:
            if dimension:
                out = dimension if split(support, mask) else 1
            elif is_sum:
                out = sum(values[i] for i in indices) if split(support, mask) else 1
            else:
                out = 1
                for i in indices:
                    out *= values[i]
            values.append(out)
        # A tensor product at V with overlap and repetition removed solely
        # from this construction, not from its joint support hierarchy.
        out = 1
        for value in values:
            out *= value
        return out

    return rank


def run():
    rng = random.Random(0x0401_4A4D)
    small_trees = small_cuts = wide_cuts = wide_trees = 0
    for n in range(2, 12):
        for _ in range(36):
            tree = draw_tree(n, rng)
            support = [s for s, _ in tree]
            can = candidates(tree, n)
            assert len(can) <= n - 1 and len(can) == len(set(can))
            rank = nested_monotone_objective(tree, n, rng)
            exhaustive = min((rank(cut), cut) for cut in range(2, 1 << n, 2))
            assert min((rank(cut), cut) for cut in can) == exhaustive
            for cut in range(2, 1 << n, 2):
                allowed = {s for s in support if split(s, cut)}
                assert any(
                    c <= cut and {s for s in support if split(s, c)} <= allowed
                    for c in can
                )
                small_cuts += 1
            small_trees += 1
    for n in (65, 98, 129, 257):
        for _ in range(12):
            tree = draw_tree(n, rng)
            wide_trees += 1
            can = candidates(tree, n)
            for s in can:
                assert s > 0 and not s & 1
            for _ in range(48):
                cut = rng.getrandbits(n) & ~1
                if not cut:
                    continue
                # Choose a bottom-up first split parent, hence minimal.
                idx = next(i for i, (s, _) in enumerate(tree) if split(s, cut))
                assert (can[idx] <= cut) == (
                    reversed_membership_mask(can[idx], n)
                    <= reversed_membership_mask(cut, n)
                )
                assert can[idx] <= cut
                assert all(not split(s, can[idx]) or split(s, cut) for s, _ in tree)
                wide_cuts += 1
    print(
        f"{small_trees} small hierarchies / {small_cuts} exhaustive cuts; "
        f"{wide_trees} wide hierarchies / {wide_cuts} sampled cuts; no counterexample"
    )


if __name__ == "__main__":
    run()
