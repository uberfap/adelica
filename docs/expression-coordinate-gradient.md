# Coordinate gradients for distinct-site expression placements

Refs #47 and #66. This API extends the scalar sensitivity of #81 to Cartesian
site movement in the same checked planar shared-index model. It does not
differentiate arbitrary tensors or a rounded binary64 program. It is not a
rounding certificate, a subgradient API, or a general placement optimizer.

## First derivative of one placement scale

Write `u(θ) = (cos θ, sin θ)` and
`M(X,θ) = max_i ⟨x_i,u(θ)⟩`. By the planar Cauchy perimeter formula, half
the hull perimeter is

```text
s(X) = 1/2 ∫₀^π [M(X,θ) + M(X,θ+π)] dθ.
```

With distinct labels (x_i), the angles where any given pair of dot
products is equal are finite. Off the union of those angles the maximizing
label is unique and stable in a neighborhood of the placement for that
fixed angle. Its derivative in a coordinate perturbation `V` is exactly
`⟨v_i,u(θ)⟩`. The pointwise linearization error divided by `max_i ||v_i||`
is bounded by 2 and tends to zero at each such angle as `V` tends to zero.
Dominated convergence on the finite interval gives a Fréchet derivative
of the angular integral, not just a one-sided directional derivative.
The Cauchy formula includes the degenerate segment by continuity and
uses twice its length as perimeter.

For a polygon hull, the angles assigned to a vertex form the interval
between its adjacent outward edge normals. Integrating `u` over this
interval yields the sum of the two unit vectors pointing **from its
neighbors toward that vertex**, divided by two. An edge-interior label
is exposed only at an exceptional angle, and a strictly interior label
is never exposed. Both contribute zero locally. For a fully collinear
placement with distinct endpoints `a,b`, the winning label is one endpoint
on each of the two half-circles. Integrating gives `(a-b)/||a-b||` at
`a`, its negative at `b`, and zero elsewhere. Equivalently differentiate
interval length in the parallel component; the angular proof shows the
same first derivative for arbitrary small planar perturbations. A single
site has a constant zero placement scale. Neighboring hull changes can
still affect higher derivatives.

## Expression and API

`plan.sensitivity()?.coordinate_gradient(root)` combines these local
geometric derivatives using the rooted scalar placement-scale adjoints.
A shared placement contributes once with the combined coefficient of all
reachable uses. Repeated children and counted powers remain compressed.
A singleton full-block sum may not have a supported free two-sided scalar
scale derivative, but as a function of its one site's coordinates it is
identically zero: both its geometric scale and all child heights remain
zero. This does not change `scalar_adjoints` or its error behavior.
Nontrivial active placements with multiple distinct sites have positive
real scale. Other operation types use the existing linear scalar
pullback.

Result pairs are in input site order, or may be queried by scoped
`SiteId`. Unrelated sites report zero. The same geometry identities give
zero net gradient and torque (translation and rotation invariance),
rotation covariance, and the Euler identity
`sum_i ⟨x_i, grad_i⟩ = h(X)` from degree-one homogeneity. These are
exact-real identities; observed numeric residuals are not certified.

Coinciding labels remain typed errors at arena construction. A typed
`CoordinateSensitivityError` distinguishes unavailable numerical
components from errors in the scalar snapshot or rooted adjoints. Hull
decisions are exact on the stored finite inputs; weights, directions
and signed sums are binary64 estimates. Tiny nonzero edge components are
kept in signed logarithmic form through the hull average and scalar
weighting when direct normalization would round them to subnormal or zero.
Cancellation can reduce accuracy,
and intermediate overflow can return no result even if the exact final
component is finite. Angles and coordinate positions near collisions
are not entitled to a relative error bound.

## Reproduce

```sh
cargo test --locked --test expression_coordinate_gradient
python tools/coordinate_sensitivity_oracle.py
cargo run --locked --example expression_anchored_gradient
```

The Python oracle uses 100-digit direct triangular lengths without Rust
hulls or derivatives, including perturbations to either side of an exactly
collinear triple. The executable fixes outside anchors at 0 and 8, confines
the middle site to `[2,6]`, and uses the two padded binary wire blocks as
a simple motion objective. For this particular slice the exact symmetry
and convexity of the scalar log-sum yield the analytic minimum `x=4`,
height 12. The bounded demonstration checks that numerical motion against
the closed form; it does not certify a general optimization result.
