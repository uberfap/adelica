"""Independent 100-digit height differences for expression coordinate tests."""
from decimal import Decimal as D, localcontext


def length(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)).sqrt()


def triangle(points):
    a, b, c = points
    d_ab, d_ac, d_bc = length(a, b), length(a, c), length(b, c)
    return d_ab, d_ac, (d_ab + d_ac + d_bc) / 2


def difference(points, velocities, value, step):
    points = [[D(x) for x in p] for p in points]
    moved = lambda t: [[x+t*v for x, v in zip(p, u)] for p, u in zip(points, velocities)]
    middle = value(points)
    forward = (value(moved(step)) - middle) / step
    backward = (middle - value(moved(-step))) / step
    return forward, backward, (forward + backward) / 2


with localcontext() as ctx:
    ctx.prec = 100
    ln2 = D(2).ln()

    def nested(points):
        ab, ac, scale = triangle(points)
        masses = 2*(ln2*ab/scale).exp() + 3*(ln2*ac/scale).exp()
        return 7*scale*masses.ln()/ln2

    step = D(2)**-20
    # At t=0 every label is collinear. The direct triangle length formula
    # applies on either side, with no sorting or hull predicate.
    collinear = difference([(0, 0), (2, 0), (5, 0)], [(1, 2), (-3, 4), (3, -1)],
                           lambda p: triangle(p)[2], step)
    nested = difference([(0, 0), (3, 0), (0, 4)], [(1, 2), (-3, 4), (3, -1)],
                         nested, step)
    for name, results in [("collinear", collinear), ("nested", nested)]:
        for side, result in zip(("forward", "backward", "central"), results):
            print(f"{name}_{side}: {result:.30f}")

    # Normalize in Decimal before multiplying the adjoint, avoiding
    # subnormal binary64 intermediates that would lose the y component.
    tiny = D(2)**-1074
    power = D(2)**127
    wire_y = power*tiny/length([D(0), D(0)], [D(10), tiny])
    left_edge = length([D(0), D(0)], [D(10), tiny])
    right_edge = length([D(10), tiny], [D(20), 3*tiny])
    middle_y = power*(tiny/left_edge - 2*tiny/right_edge)/2
    print(f"amplified_wire_y: {wire_y:.30E}")
    print(f"amplified_triangle_middle_y: {middle_y:.30E}")
