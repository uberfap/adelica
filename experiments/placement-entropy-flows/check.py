"""Isolated exact-model spot checks; no dependency or production API changes."""
from decimal import Decimal as D, localcontext
from itertools import product
import unittest


def log2(x):
    return x.ln() / D(2).ln()


def power2(x):
    return (D(2).ln() * x).exp()


def local(h, t, counts):
    if not t:
        return max(h), None
    masses = [D(m) * power2(y/t) for m, y in zip(counts, h)]
    z = sum(masses)
    return t*log2(z), [x/z for x in masses]


def entropy(q, counts):
    return -sum(x*log2(x/D(m)) for x, m in zip(q, counts) if x)


def kl(q, p):
    return sum(x*log2(x/y) for x, y in zip(q, p) if x)


def evaluate(graph, heights, scales, policy=None):
    """Bottom-up direct recursive-rule oracle."""
    values = {}
    gibbs = {}
    for i, (kind, edges) in reversed(list(enumerate(graph))):
        if kind == "leaf":
            values[i] = heights[i]
        elif kind == "linear":
            values[i] = sum(c*values[j] for j, c in edges)
        else:
            h, counts = [values[j] for j, _ in edges], [c for _, c in edges]
            if policy is None:
                values[i], gibbs[i] = local(h, scales[i], counts)
            else:
                q = policy[i]
                values[i] = sum(x*y for x, y in zip(q, h)) + scales[i]*entropy(q, counts)
    return values, gibbs


def transport(graph, policy):
    """Parent-first, one forward pass; no path expansion."""
    reach = [D(1)] + [D(0)]*(len(graph)-1)
    outgoing = {}
    for i, (kind, edges) in enumerate(graph):
        if kind == "block":
            x = [reach[i]*p for p in policy[i]]
            outgoing[i] = x
        else:
            x = [reach[i]*c for _, c in edges]
        for (j, _), f in zip(edges, x):
            reach[j] += f
    return reach, outgoing


def perspective(reach, flow, counts):
    return -sum(x*log2(x/(m*reach)) for x, m in zip(flow, counts) if x)


def flow_objective(graph, heights, scales, reach, edges):
    out = sum(reach[i]*x for i, x in heights.items())
    for i, x in edges.items():
        out += scales[i]*perspective(reach[i], x, [m for _, m in graph[i][1]])
    return out


def paths(graph, q, i=0, prefix=(), weight=D(1)):
    """Tiny pure-branching oracle: retain distinct occurrence paths."""
    kind, edges = graph[i]
    if kind == "leaf":
        return {prefix: weight}
    assert kind == "block"
    out = {}
    for k, ((j, _), prob) in enumerate(zip(edges, q[i])):
        out.update(paths(graph, q, j, prefix+(k,), weight*prob))
    return out


def distance(a, b):
    return sum((x-y)**2 for x, y in zip(a, b)).sqrt()


def half_triangle(x):
    return sum(distance(x[i-1], x[i]) for i in range(3))/2


class CheckFlows(unittest.TestCase):
    def setUp(self):
        self.decimal = localcontext()
        self.decimal.__enter__().prec = 100
        self.addCleanup(self.decimal.__exit__, None, None, None)
        self.eps = D("1e-88")

    def within(self, a, b, tolerance=None):
        self.assertLessEqual(abs(a-b), tolerance or self.eps)

    @staticmethod
    def shared():
        return [
            ("linear", ((1, 2), (2, 1))),
            ("block", ((2, 2), (3, 1))),
            ("block", ((3, 3), (4, 2))),
            ("leaf", ()),
            ("leaf", ()),
        ]

    def test_flow_program_matches_recursion_and_grid_policies(self):
        graph = self.shared()
        heights, scales = {3: D("0.3"), 4: D("2.1")}, {1: D(2), 2: D(3)}
        value, policy = evaluate(graph, heights, scales)
        reach, flows = transport(graph, policy)
        self.assertGreater(reach[2], 1)
        self.within(flow_objective(graph, heights, scales, reach, flows), value[0])
        for a, b in product(range(13), repeat=2):
            q = {1: [D(a)/12, 1-D(a)/12], 2: [D(b)/12, 1-D(b)/12]}
            reach, flows = transport(graph, q)
            frozen, _ = evaluate(graph, heights, scales, q)
            objective = flow_objective(graph, heights, scales, reach, flows)
            self.within(objective, frozen[0])
            self.assertLessEqual(objective, value[0]+self.eps)

    def test_flow_mixing_recovers_policies_and_dominates_mixed_entropies(self):
        graph = self.shared()
        p = {1: [D("0.8"), D("0.2")], 2: [D("0.1"), D("0.9")]}
        q = {1: [D("0.3"), D("0.7")], 2: [D("0.7"), D("0.3")]}
        reach_p, x_p = transport(graph, p)
        reach_q, x_q = transport(graph, q)
        w = D("0.4")
        reach_m = [w*a+(1-w)*b for a, b in zip(reach_p, reach_q)]
        x_m = {i: [w*a+(1-w)*b for a, b in zip(x_p[i], x_q[i])] for i in x_p}
        p_m = {i: [x/reach_m[i] for x in x_m[i]] for i in x_m}
        reach, x = transport(graph, p_m)
        for a, b in zip(reach, reach_m):
            self.within(a, b)
        for i in x_m:
            for a, b in zip(x[i], x_m[i]):
                self.within(a, b)
            counts = [m for _, m in graph[i][1]]
            mix = w*perspective(reach_p[i], x_p[i], counts) + (1-w)*perspective(
                reach_q[i], x_q[i], counts
            )
            self.assertGreater(perspective(reach_m[i], x_m[i], counts), mix)

    def test_shared_scaled_kl_regret_uses_true_target_heights(self):
        graph = self.shared()
        h0, t0 = {3: D("0.3"), 4: D("2.1")}, {1: D(2), 2: D(3)}
        h1, t1 = {3: D("2.4"), 4: D("-0.2")}, {1: D("1.3"), 2: D(4)}
        value0, q = evaluate(graph, h0, t0)
        value1, p = evaluate(graph, h1, t1)
        frozen, _ = evaluate(graph, h1, t1, q)
        reach, _ = transport(graph, q)
        deltas = []
        for i in q:
            div = kl(q[i], p[i])
            tv = sum(abs(a-b) for a,b in zip(q[i], p[i]))/2
            z = [value1[j]/t1[i]-value0[j]/t0[i] for j, _ in graph[i][1]]
            self.assertLessEqual(2*tv*tv/D(2).ln(), div+self.eps)
            self.assertLessEqual(div, D(2).ln()*(max(z)-min(z))**2/8+self.eps)
            deltas.append(reach[i]*t1[i]*div)
        self.assertGreater(min(deltas), 0)
        self.within(value1[0]-frozen[0], sum(deltas))

    def test_zero_scale_ties_and_zero_outgoing_flow(self):
        graph = [("block", ((1, 2), (2, 5), (3, 7)))] + [("leaf", ())]*3
        heights, scales = {1: D(2), 2: D(2), 3: D(1)}, {0: D(0)}
        value, gibbs = evaluate(graph, heights, scales)
        self.assertIsNone(gibbs[0])
        for q, expected in [([D("0.25"), D("0.75"), D(0)], D(0)),
                            ([D("0.25"), D("0.25"), D("0.5")], D("0.5"))]:
            reach, x = transport(graph, {0: q})
            self.assertEqual(value[0]-flow_objective(graph, heights, scales, reach, x), expected)
        self.assertEqual(perspective(D(0), [D(0), D(0)], [2, 5]), 0)

    def test_variable_scales_are_not_one_root_temperature_times_path_kl(self):
        graph = [
            ("block", ((1, 1), (2, 2))),
            ("block", ((3, 1), (4, 1))),
            ("block", ((3, 1), (4, 2))),
            ("leaf", ()),
            ("leaf", ()),
        ]
        h, scales = {3: D(1), 4: D(2)}, {0: D(4), 1: D(1), 2: D(3)}
        value, p = evaluate(graph, h, scales)
        p_path = paths(graph, p)
        for i in (1, 2):
            q = dict(p)
            q[i] = [D("0.5"), D("0.5")]
            q_path = paths(graph, q)
            path_kl = kl([q_path[k] for k in q_path], [p_path[k] for k in q_path])
            frozen, _ = evaluate(graph, h, scales, q)
            self.assertGreater(path_kl, 0)
            self.within(value[0]-frozen[0], scales[i]*path_kl)
            self.assertGreater(abs(value[0]-frozen[0]-scales[0]*path_kl), self.eps)

    def test_planar_retargeting_decomposes_geometric_and_kl_slack(self):
        x = [(D(0), D(0)), (D("0.5"), D(0)), (D(1), D(0))]
        y = [(D("0.1"), D("0.2")), (D("0.75"), D("0.7")), (D("1.15"), D("0.1"))]
        t0, t1 = half_triangle(x), half_triangle(y)
        d0, d1 = distance(x[0], x[1]), distance(y[0], y[1])
        a0, q = local([D(0), 4*d0], t0, [1, 1])
        a1, p = local([D(0), 4*d1], t1, [1, 1])
        n = D(4)
        wire_force = n*q[1]*4
        hull_force = n*entropy(q, [1, 1])
        dx = [b[0]-a[0] for a, b in zip(x, y)]
        linear_prediction = wire_force*(dx[1]-dx[0]) + hull_force*(dx[2]-dx[0])
        geometry = wire_force*(d1-d0-dx[1]+dx[0]) + hull_force*(t1-t0-dx[2]+dx[0])
        policy = n*t1*kl(q, p)
        self.assertGreater(min(geometry, policy), 0)
        self.within(n*(a1-a0)-linear_prediction, geometry+policy)

    def test_fixed_winner_does_not_keep_policy_and_products_amplify(self):
        _, old = local([D(0), D(2)], D(1), [1, 1])
        _, new = local([D(0), D(3)], D(1), [1, 1])
        self.assertEqual(old, [D(1)/5, D(4)/5])
        self.assertGreater(min(old[1], new[1]), D("0.5"))
        loss = log2(D(9)/5)-D(4)/5
        self.within(kl(old, new), loss)
        n = 7
        root, _ = evaluate([("linear", ((1, n),)), ("block", ((2, 1), (3, 1))),
                            ("leaf", ()), ("leaf", ())],
                           {2: D(0), 3: D(3)}, {1: D(1)}, {1: old})
        self.within(n*log2(D(9))-root[0], n*loss)

    def test_repeated_extreme_labels_but_not_interior_labels_make_a_cusp(self):
        s = D("1e-18")
        a, b = (D(0), D(0)), (D(1), D(0))
        inward = half_triangle([a, (s, D(0)), b])
        outward = half_triangle([a, (-s, D(0)), b])
        self.assertEqual((inward-1)/s, 0)
        self.assertEqual((outward-1)/s, 1)
        # With one duplicate interior label moved vertically, its old
        # partner remains inside this three-vertex hull.
        for sign in (-1, 1):
            raised = half_triangle([a, (D("0.5"), sign*s), b])
            self.assertTrue(0 < raised-1 <= 2*s*s+self.eps)


if __name__ == "__main__":
    unittest.main()
