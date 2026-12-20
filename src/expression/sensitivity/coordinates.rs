use super::{ExpressionSensitivity, LogMagnitude, SensitivityError};
use crate::expression::{Arena, NodeId, SiteId};
use crate::{Point, convex_hull};
use std::fmt;

/// Failure to estimate a coordinate gradient of a checked expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CoordinateSensitivityError {
    /// The scalar snapshot or its rooted adjoints could not be evaluated.
    Sensitivity(SensitivityError),
    /// A direction, weighted component, or accumulated component at this
    /// site could not be estimated as finite binary64.
    Unrepresentable { site: SiteId },
}

impl From<SensitivityError> for CoordinateSensitivityError {
    fn from(error: SensitivityError) -> Self {
        Self::Sensitivity(error)
    }
}

impl fmt::Display for CoordinateSensitivityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sensitivity(error) => error.fmt(f),
            Self::Unrepresentable { site } => {
                write!(f, "no finite coordinate gradient estimate at site {site:?}")
            }
        }
    }
}

impl std::error::Error for CoordinateSensitivityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sensitivity(error) => Some(error),
            Self::Unrepresentable { .. } => None,
        }
    }
}

/// Estimated first derivatives of one expression height in site-table order.
///
/// Each pair is `(∂height/∂x, ∂height/∂y)`. Coefficients and directions are
/// rounded independently; this is neither a numerical certificate nor a
/// derivative of the rounded program itself.
pub struct CoordinateGradient<'a> {
    arena: &'a Arena,
    components: Vec<(f64, f64)>,
}

impl fmt::Debug for CoordinateGradient<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoordinateGradient")
            .field("components", &self.components)
            .finish_non_exhaustive()
    }
}

impl CoordinateGradient<'_> {
    /// The coordinate pairs in the arena's original site-table order.
    /// Unreachable and unused sites contribute zero.
    pub fn components(&self) -> &[(f64, f64)] {
        &self.components
    }

    /// The coordinate pair for a site in the originating arena, or `None`
    /// if the ID belongs to another arena.
    pub fn site(&self, site: SiteId) -> Option<(f64, f64)> {
        (self.arena.site(site.index()).ok()? == site).then(|| self.components[site.index()])
    }
}

impl<'a> ExpressionSensitivity<'_, 'a> {
    /// Estimate the gradient in the labeled site coordinates of a root in
    /// this snapshot. Reuses scalar placement-scale adjoints and exact hull
    /// decisions. It does not expand repeated blocks or powers.
    ///
    /// For distinct sites, the exceptional directions in which support
    /// maximizers tie form a finite set. Integrating directional width
    /// therefore gives a first derivative even when a site lies between
    /// hull-edge endpoints. Such sites have zero local contribution. For
    /// a fully collinear placement only the extreme endpoints contribute;
    /// for a singleton the scale is identically zero under movement.
    ///
    /// Coincident sites are outside the arena domain; this API does not
    /// estimate a subgradient at a collision. A singleton block can have
    /// a coordinate derivative even when its free scalar scale has no
    /// supported two-sided derivative.
    ///
    /// # Errors
    ///
    /// Rejects a root outside the plan and an unavailable numerical estimate.
    /// An intermediate overflow can prevent a result even when a final
    /// component would be representable. Cancellation can reduce accuracy.
    /// No partial gradient is returned.
    pub fn coordinate_gradient(
        &self,
        root: NodeId,
    ) -> Result<CoordinateGradient<'a>, CoordinateSensitivityError> {
        let arena = self.plan.arena();
        let adjoints = self.adjoints(root, true)?;
        let mut active: Vec<_> = adjoints.placement_scales.into_iter().collect();
        active.sort_unstable_by_key(|x| x.0);
        let mut accumulator = vec![[Sum::default(); 2]; arena.points().len()];

        for (placement, slope) in active {
            let sites = arena
                .placement_sites(placement)
                .map_err(SensitivityError::from)?;
            if sites.len() == 1 {
                continue;
            }
            let mut labels: Vec<_> = sites
                .iter()
                .map(|&id| (arena.points()[id.index()], id))
                .collect();
            // The hull is canonical by coordinates, but contributions are
            // indexed by the original label, not by geometric sort position.
            labels.sort_unstable_by(|a, b| cmp_points(a.0, b.0));
            let points: Vec<_> = labels.iter().map(|x| x.0).collect();
            let hull = convex_hull(&points);
            for (i, &point) in hull.iter().enumerate() {
                let j = labels
                    .binary_search_by(|x| cmp_points(x.0, point))
                    .expect("hull vertex is an input site");
                let site = labels[j].1;
                let failure = CoordinateSensitivityError::Unrepresentable { site };
                let n = hull.len();
                let previous = direction(point, hull[(i + n - 1) % n]).ok_or(failure)?;
                let components = if n == 2 {
                    previous
                } else {
                    let next = direction(point, hull[(i + 1) % n]).ok_or(failure)?;
                    [previous[0].half_sum(next[0]), previous[1].half_sum(next[1])]
                };
                for (sum, component) in accumulator[site.index()].iter_mut().zip(components) {
                    let term = component.weighted(slope).ok_or(failure)?;
                    sum.add(term).ok_or(failure)?;
                }
            }
        }

        let mut components = Vec::with_capacity(accumulator.len());
        for (i, [x, y]) in accumulator.into_iter().enumerate() {
            components.push(match (x.finish(), y.finish()) {
                (Some(x), Some(y)) => (x, y),
                _ => {
                    return Err(CoordinateSensitivityError::Unrepresentable {
                        site: arena.site(i).expect("site-table index"),
                    });
                }
            });
        }
        Ok(CoordinateGradient { arena, components })
    }
}

fn cmp_points(a: Point, b: Point) -> std::cmp::Ordering {
    a.coordinates()
        .partial_cmp(&b.coordinates())
        .expect("finite coordinates")
}

#[derive(Clone, Copy)]
enum Component {
    Rounded(f64),
    Logarithmic { sign: f64, log_abs: f64 },
}

impl Component {
    fn log_parts(self) -> Option<(f64, f64)> {
        match self {
            Self::Rounded(x) => (x != 0.).then(|| (x.signum(), x.abs().log2())),
            Self::Logarithmic { sign, log_abs } => Some((sign, log_abs)),
        }
    }

    fn half_sum(self, other: Self) -> Self {
        if let (Self::Rounded(a), Self::Rounded(b)) = (self, other) {
            let sum = a + b;
            if sum == 0. || sum.abs() >= 2. * f64::MIN_POSITIVE {
                return Self::Rounded(sum * 0.5);
            }
            return Self::Logarithmic {
                sign: sum.signum(),
                log_abs: sum.abs().log2() - 1.,
            };
        }
        let (left, right) = (self.log_parts(), other.log_parts());
        let (Some(a), Some(b)) = (left, right) else {
            return if let Some((sign, log_abs)) = left.or(right) {
                Self::Logarithmic {
                    sign,
                    log_abs: log_abs - 1.,
                }
            } else {
                Self::Rounded(0.)
            };
        };
        let ((sign, hi), (other_sign, lo)) = if a.1 >= b.1 { (a, b) } else { (b, a) };
        let delta = lo - hi;
        // Work relative to the larger magnitude; exp_m1 retains an
        // opposing-sign difference even when the ratio is close to one.
        let correction = if sign == other_sign {
            delta.exp2().ln_1p() * std::f64::consts::LOG2_E
        } else if delta == 0. {
            return Self::Rounded(0.);
        } else {
            (-(delta * std::f64::consts::LN_2).exp_m1()).log2()
        };
        Self::Logarithmic {
            sign,
            log_abs: hi + (correction - 1.),
        }
    }

    fn weighted(self, slope: LogMagnitude) -> Option<f64> {
        let value = match self {
            Self::Rounded(x) => {
                if x == 0. {
                    return Some(0.);
                }
                if let Some(slope) = slope.estimate() {
                    x * slope
                } else {
                    // A nonrepresentable total scale coefficient can still
                    // give a representable Cartesian component.
                    (slope.log2() + x.abs().log2()).exp2().copysign(x)
                }
            }
            Self::Logarithmic { sign, log_abs } => (slope.log2() + log_abs).exp2().copysign(sign),
        };
        value.is_finite().then_some(value)
    }
}

fn direction(a: Point, b: Point) -> Option<[Component; 2]> {
    let (a, b) = (a.coordinates(), b.coordinates());
    let (dx, dy) = (a.0 - b.0, a.1 - b.1);
    let scale = dx.abs().max(dy.abs());
    if !scale.is_finite() || scale == 0. {
        return None;
    }
    // Normalize before hypot: the edge itself can be subnormal. If a
    // particular normalized component is tiny, retain its sign and
    // exponent until the hull average and scalar adjoint are applied.
    let (x, y) = (dx / scale, dy / scale);
    let length = x.hypot(y);
    let component = |delta: f64, scaled: f64| {
        let unit = scaled / length;
        if delta != 0. && unit.abs() < f64::MIN_POSITIVE {
            Component::Logarithmic {
                sign: delta.signum(),
                log_abs: delta.abs().log2() - scale.log2() - length.log2(),
            }
        } else {
            Component::Rounded(unit)
        }
    };
    Some([component(dx, x), component(dy, y)])
}

#[derive(Clone, Copy, Default)]
struct Sum {
    total: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, value: f64) -> Option<()> {
        let next = self.total + value;
        if !next.is_finite() {
            return None;
        }
        self.correction += if self.total.abs() >= value.abs() {
            (self.total - next) + value
        } else {
            (value - next) + self.total
        };
        self.total = next;
        Some(())
    }

    fn finish(self) -> Option<f64> {
        let out = self.total + self.correction;
        out.is_finite().then_some(out)
    }
}
