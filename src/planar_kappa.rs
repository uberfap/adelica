//! Certified fixed-placement planar Crofton comparison factors.
//!
//! Exact predicates accept only integer point pairs. This independent backend
//! prioritizes auditability, not scale; the worst-case pair-scan work is
//! `O(n^5)`, with repeated cut minima cached. [planar_kappa_mst] reuses
//! exact lexicographic tree witnesses and advances the projection order
//! through angular events, returning the same enclosure and cut table.
//!
//! ```
//! use tensor_geometry::planar_kappa::{KAPPA_INTERVAL_DENOMINATOR, planar_kappa_reference};
//! let r = planar_kappa_reference(&[(0, 0), (3, 0), (0, 4)], Default::default()).unwrap();
//! let q = KAPPA_INTERVAL_DENOMINATOR;
//! assert!(4 * r.kappa.lower_units <= 7 * q);
//! assert!(7 * q <= 4 * r.kappa.upper_units);
//! ```
use std::{collections::BTreeMap, fmt};

mod mst;

/// Fixed-point denominator used for every reported numeric interval.
pub const KAPPA_INTERVAL_DENOMINATOR: u128 = 1 << 31;
/// Hard site cap of the deliberately small all-pairs reference.
pub const MAX_KAPPA_REFERENCE_SITES: usize = 32;
/// Hard site cap of the MST-backed analyzer, bounded by the cut mask width.
pub const MAX_KAPPA_MST_SITES: usize = u64::BITS as usize;

/// A nonnegative closed interval; divide each endpoint by
/// [KAPPA_INTERVAL_DENOMINATOR]. These are exact rational encodings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KappaInterval {
    pub lower_units: u128,
    pub upper_units: u128,
}

/// Limits on the size and logical operations of a reference query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KappaReferenceLimits {
    pub max_sites: usize,
    /// Number of open angular cells after exact event deduplication.
    pub max_cells: usize,
    /// Logical operation budget, including sorting and separated-pair checks.
    pub max_work: usize,
}

impl Default for KappaReferenceLimits {
    fn default() -> Self {
        Self {
            max_sites: 12,
            max_cells: 128,
            max_work: 250_000,
        }
    }
}

/// Limits for an MST-backed query. These are independent of reference limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KappaMstLimits {
    pub max_sites: usize,
    /// Number of open angular cells after exact event deduplication.
    pub max_cells: usize,
    /// Logical operation budget, including tree construction and traversals.
    pub max_work: usize,
}

impl Default for KappaMstLimits {
    fn default() -> Self {
        Self {
            max_sites: MAX_KAPPA_MST_SITES,
            max_cells: 2048,
            max_work: 32_000_000,
        }
    }
}

/// A complete Crofton cut, aggregated across all its angular cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KappaReferenceCut {
    /// Bit i denotes whether input site i belongs to the side containing site 0.
    pub side_mask: u64,
    pub measure: KappaInterval,
    pub minimum_distance_squared: u128,
    pub minimum_distance: KappaInterval,
    /// Lexicographically first minimizing pair, with indices in increasing order.
    pub crossing_pair: (usize, usize),
    pub contribution: KappaInterval,
}

/// Complete result under the line measure dθ dt / 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KappaReferenceAnalysis {
    pub kappa: KappaInterval,
    pub angular_cells: usize,
    /// Cuts sorted by their canonical side mask.
    pub cuts: Vec<KappaReferenceCut>,
}

/// Failure to obtain a complete planar κ result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KappaReferenceError {
    TooFewSites,
    DuplicateSites { first: usize, second: usize },
    BudgetExhausted { stage: &'static str },
}

impl fmt::Display for KappaReferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooFewSites => f.write_str("planar kappa requires at least two sites"),
            Self::DuplicateSites { first, second } => {
                write!(f, "planar kappa sites {first} and {second} coincide")
            }
            Self::BudgetExhausted { stage } => {
                write!(f, "planar kappa budget exhausted at {stage}")
            }
        }
    }
}

impl std::error::Error for KappaReferenceError {}

type Vector = (i128, i128);
type SignedInterval = (i128, i128);

const Q: u128 = KAPPA_INTERVAL_DENOMINATOR;
const Q_I: i128 = Q as i128;

fn spend(
    remaining: &mut usize,
    amount: usize,
    stage: &'static str,
) -> Result<(), KappaReferenceError> {
    *remaining = remaining
        .checked_sub(amount)
        .ok_or(KappaReferenceError::BudgetExhausted { stage })?;
    Ok(())
}

fn dot(x: Vector, y: Vector) -> i128 {
    x.0 * y.0 + x.1 * y.1
}

fn cross(x: Vector, y: Vector) -> i128 {
    x.0 * y.1 - x.1 * y.0
}

fn delta(a: Vector, b: Vector) -> Vector {
    (a.0 - b.0, a.1 - b.1)
}

// The largest squared difference norm for i32 coordinates is below 2^65.
// Scaling by Q^2 stays below 2^127. All event determinants, dot products,
// accumulation over at most 2017 cells, and scaled quotient numerators
// are also strictly within their respective 128-bit types.
fn square_root_interval(squared: u128) -> KappaInterval {
    let radicand = squared * Q * Q;
    let lo = radicand.isqrt();
    KappaInterval {
        lower_units: lo,
        upper_units: lo + u128::from(lo * lo != radicand),
    }
}

fn unit_component(component: i128, norm: KappaInterval) -> SignedInterval {
    let numerator = (component * Q_I * Q_I).unsigned_abs();
    let lo = (numerator / norm.upper_units) as i128;
    let hi = numerator.div_ceil(norm.lower_units) as i128;
    if component < 0 { (-hi, -lo) } else { (lo, hi) }
}

// A(theta) = (sin(theta), -cos(theta)), the antiderivative of the normal.
fn primitive(event: Vector) -> (SignedInterval, SignedInterval) {
    let norm = square_root_interval(dot(event, event) as u128);
    (
        unit_component(event.1, norm),
        unit_component(-event.0, norm),
    )
}

fn subtract(a: SignedInterval, b: SignedInterval) -> SignedInterval {
    (a.0 - b.1, a.1 - b.0)
}

fn multiply(v: i128, x: SignedInterval) -> SignedInterval {
    if v < 0 {
        (v * x.1, v * x.0)
    } else {
        (v * x.0, v * x.1)
    }
}

#[derive(Clone, Copy)]
struct CutAccum {
    measure: KappaInterval,
    minimum: (u128, usize, usize),
}

/// Compute a rigorous enclosure of planar κ for small distinct i32 placements.
///
/// Enumerates exact angular cells, sorts projections anew in each one, and
/// scans every separated pair for each gap. This is a reference implementation,
/// not an MST or incremental sweep. Only closed rational enclosures are returned
/// for irrational quantities. Limits never return partial results.
///
/// # Errors
///
/// Returns an error for fewer than two sites, duplicate coordinates, or a
/// site, angular-cell or work budget that is exceeded.
pub fn planar_kappa_reference(
    sites: &[(i32, i32)],
    limits: KappaReferenceLimits,
) -> Result<KappaReferenceAnalysis, KappaReferenceError> {
    analyze(
        sites,
        limits.max_sites.min(MAX_KAPPA_REFERENCE_SITES),
        limits.max_cells,
        limits.max_work,
        false,
    )
}

/// Compute a rigorous enclosure of planar κ using a deterministic MST sweep.
///
/// Input is distinct i32 points, interpreted exactly. First enumerate exact
/// angular events and sort the projections once in the initial open cell.
/// At each next event, reverse its tied groups to obtain the subsequent
/// projection order. Use the first crossing edge of a lexicographically
/// selected Euclidean spanning tree for each distinct cut. This preserves
/// the reference analyzer's complete cut table and fixed-point endpoints.
///
/// # Errors
///
/// Returns an error for fewer than two sites, duplicate coordinates, or a
/// site, angular-cell or work budget that is exceeded. No partial result is
/// returned. At most [MAX_KAPPA_MST_SITES] sites are supported.
pub fn planar_kappa_mst(
    sites: &[(i32, i32)],
    limits: KappaMstLimits,
) -> Result<KappaReferenceAnalysis, KappaReferenceError> {
    analyze(
        sites,
        limits.max_sites.min(MAX_KAPPA_MST_SITES),
        limits.max_cells,
        limits.max_work,
        true,
    )
}

fn analyze(
    sites: &[(i32, i32)],
    max_sites: usize,
    max_cells: usize,
    mut remaining: usize,
    use_mst: bool,
) -> Result<KappaReferenceAnalysis, KappaReferenceError> {
    let n = sites.len();
    if n < 2 {
        return Err(KappaReferenceError::TooFewSites);
    }
    if n > max_sites {
        return Err(KappaReferenceError::BudgetExhausted { stage: "sites" });
    }
    spend(&mut remaining, n, "coordinates")?;
    let points: Vec<_> = sites
        .iter()
        .map(|&(x, y)| (i128::from(x), i128::from(y)))
        .collect();
    let mut events = Vec::with_capacity(n * (n - 1) / 2 + 2);
    events.push((1, 0));
    for (i, &a) in points.iter().enumerate() {
        for (j, &b) in points.iter().enumerate().skip(i + 1) {
            spend(&mut remaining, 1, "events")?;
            let (dx, dy) = delta(b, a);
            if dx == 0 && dy == 0 {
                return Err(KappaReferenceError::DuplicateSites {
                    first: i,
                    second: j,
                });
            }
            let mut u = (-dy, dx);
            if u.1 < 0 || (u.1 == 0 && u.0 < 0) {
                u = (-u.0, -u.1);
            }
            events.push(u);
        }
    }
    spend(
        &mut remaining,
        events.len() * (2 * events.len().ilog2() as usize + 8),
        "event sorting",
    )?;
    // The rays are all in [0, pi), where the cross product gives a total
    // order on ray classes. Append the opposite seam only after deduplication.
    events.sort_unstable_by(|&a, &b| 0.cmp(&cross(a, b)));
    events.dedup_by(|a, b| cross(*a, *b) == 0);
    events.push((-1, 0));
    let angular_cells = events.len() - 1;
    if angular_cells > max_cells {
        return Err(KappaReferenceError::BudgetExhausted {
            stage: "angular cells",
        });
    }
    let tree = if use_mst {
        Some(mst::tree(&points, &mut remaining)?)
    } else {
        None
    };
    let full = u64::MAX >> (u64::BITS as usize - n);
    let mut table = BTreeMap::<u64, CutAccum>::new();
    let mut order = vec![(0_i128, 0_usize); n];
    let mut left = primitive(events[0]);
    for (cell, w) in events.windows(2).enumerate() {
        if use_mst && cell != 0 {
            spend(&mut remaining, 2 * n, "projection sweep")?;
            mst::advance_order(&points, &mut order, w[0]);
        } else {
            spend(
                &mut remaining,
                n * (2 * n.ilog2() as usize + 8),
                "projection sorting",
            )?;
            let mid = (w[0].0 + w[1].0, w[0].1 + w[1].1);
            // Only a whole half-turn has antipodal endpoints.
            let mid = if mid == (0, 0) { (0, 1) } else { mid };
            for (i, (&point, item)) in points.iter().zip(&mut order).enumerate() {
                *item = (dot(point, mid), i);
            }
            order.sort_unstable();
        }
        let right = primitive(w[1]);
        let dx = subtract(right.0, left.0);
        let dy = subtract(right.1, left.1);
        left = right;
        let mut prefix = 0;
        for split in 1..n {
            prefix |= 1_u64 << order[split - 1].1;
            let key = if prefix & 1 == 0 {
                full ^ prefix
            } else {
                prefix
            };
            spend(
                &mut remaining,
                1 + 16 * (table.len() + 1).ilog2() as usize,
                "cut table",
            )?;
            let gap = delta(points[order[split].1], points[order[split - 1].1]);
            let tx = multiply(gap.0, dx);
            let ty = multiply(gap.1, dy);
            let low = (tx.0 + ty.0).max(0) as u128 / 2;
            let high = ((tx.1 + ty.1).max(0) as u128).div_ceil(2);
            let entry = if let Some(entry) = table.get_mut(&key) {
                entry
            } else {
                let minimum = if let Some(tree) = &tree {
                    mst::first_crossing(tree, key, &mut remaining)?
                } else {
                    spend(&mut remaining, split * (n - split), "separated pairs")?;
                    let mut minimum = (u128::MAX, usize::MAX, usize::MAX);
                    for &(_, i) in &order[..split] {
                        for &(_, j) in &order[split..] {
                            let d = delta(points[i], points[j]);
                            minimum = minimum.min((dot(d, d) as u128, i.min(j), i.max(j)));
                        }
                    }
                    minimum
                };
                table.entry(key).or_insert(CutAccum {
                    measure: KappaInterval::default(),
                    minimum,
                })
            };
            entry.measure.lower_units += low;
            entry.measure.upper_units += high;
        }
    }
    spend(&mut remaining, table.len(), "report")?;
    let mut cuts = Vec::with_capacity(table.len());
    let mut kappa = KappaInterval::default();
    for (side_mask, entry) in table {
        let minimum_distance = square_root_interval(entry.minimum.0);
        let contribution = KappaInterval {
            lower_units: entry.measure.lower_units * Q / minimum_distance.upper_units,
            upper_units: (entry.measure.upper_units * Q).div_ceil(minimum_distance.lower_units),
        };
        kappa.lower_units += contribution.lower_units;
        kappa.upper_units += contribution.upper_units;
        cuts.push(KappaReferenceCut {
            side_mask,
            measure: entry.measure,
            minimum_distance_squared: entry.minimum.0,
            minimum_distance,
            crossing_pair: (entry.minimum.1, entry.minimum.2),
            contribution,
        });
    }
    Ok(KappaReferenceAnalysis {
        kappa,
        angular_cells,
        cuts,
    })
}
