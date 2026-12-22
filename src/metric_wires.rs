//! Exact costs and cut witnesses for products of two-site wires on finite metrics.
//!
//! A wire with b bits means an independent shared index of dimension 2ᵇ.
//! Its cost is b times the distance between its two sites. A network adds
//! these costs; for a specified cut, its flattening rank is 2 raised to the
//! sum of the bits on crossing wires, over any coefficient field. Neither
//! calculation needs coordinates or tensor materialization. This module
//! does not define higher-arity, planar Crofton, or arbitrary spectral costs.

use std::{error::Error, fmt};

/// Input limits for validating a distance table or a wire list.
///
/// The borrowed inputs need no new allocation. Limits bound matrix size,
/// triangle-validation work and the number of wire terms per analysis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricWireLimits {
    /// Maximum number of sites. Also bounds the size of a cut table scan.
    pub max_sites: usize,
    /// Maximum number of input wires (parallel wires count separately).
    pub max_wires: usize,
    /// Maximum number of distinct unordered site triples to validate.
    pub max_triangle_checks: usize,
}

impl Default for MetricWireLimits {
    fn default() -> Self {
        Self {
            max_sites: 128,
            max_wires: 100_000,
            max_triangle_checks: 400_000,
        }
    }
}

/// A limit exceeded before constructor validation began.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetricWireResource {
    Sites,
    Wires,
    TriangleChecks,
}

/// Typed validation and representation failures. No partial result is returned.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetricWireError {
    BudgetExceeded(MetricWireResource),
    /// A table shape, total cost, or cut exponent does not fit its integer type.
    Overflow,
    WrongDistanceCount {
        expected: usize,
        actual: usize,
    },
    NonzeroDiagonal {
        site: usize,
    },
    ZeroDistance {
        pair: [usize; 2],
    },
    AsymmetricDistance {
        pair: [usize; 2],
    },
    /// The three labels are sorted; at least one triangle inequality fails.
    TriangleViolation {
        triple: [usize; 3],
    },
    WireSiteOutOfRange {
        wire: usize,
        site: usize,
    },
    SelfWire {
        wire: usize,
    },
    ZeroBitWire {
        wire: usize,
    },
    /// A passed metric or cut has the wrong number of sites for the network.
    WrongSiteCount {
        expected: usize,
        actual: usize,
    },
    /// A cut must contain at least one site on each side.
    TrivialCut,
}

impl fmt::Display for MetricWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded(what) => write!(f, "metric wire budget exceeded: {what:?}"),
            Self::Overflow => f.write_str("metric wire arithmetic overflow"),
            Self::WrongDistanceCount { expected, actual } => {
                write!(f, "expected {expected} distance entries, got {actual}")
            }
            Self::NonzeroDiagonal { site } => write!(f, "nonzero diagonal at site {site}"),
            Self::ZeroDistance { pair } => {
                write!(f, "zero distance between distinct sites {pair:?}")
            }
            Self::AsymmetricDistance { pair } => write!(f, "asymmetric distance at sites {pair:?}"),
            Self::TriangleViolation { triple } => {
                write!(f, "triangle inequality violated at sites {triple:?}")
            }
            Self::WireSiteOutOfRange { wire, site } => {
                write!(f, "wire {wire} references out-of-range site {site}")
            }
            Self::SelfWire { wire } => write!(f, "wire {wire} has the same site at both ends"),
            Self::ZeroBitWire { wire } => write!(f, "wire {wire} has zero bits; omit it instead"),
            Self::WrongSiteCount { expected, actual } => {
                write!(f, "expected {expected} sites, got {actual}")
            }
            Self::TrivialCut => f.write_str("a cut requires a site on each side"),
        }
    }
}

impl Error for MetricWireError {}

fn check_limit(
    actual: usize,
    limit: usize,
    resource: MetricWireResource,
) -> Result<(), MetricWireError> {
    if actual > limit {
        return Err(MetricWireError::BudgetExceeded(resource));
    }
    Ok(())
}

fn check_site_count(expected: usize, actual: usize) -> Result<(), MetricWireError> {
    if expected != actual {
        return Err(MetricWireError::WrongSiteCount { expected, actual });
    }
    Ok(())
}

/// A checked, borrowed finite metric on sites numbered from zero.
///
/// Distances are nonnegative integer ticks in a common unit. If all input
/// distances are rational multiples of one unit, callers can choose that
/// unit as the tick and interpret costs in bit-ticks. Rounding unrelated real
/// distances to integer ticks does not certify the unreduced input.
#[derive(Clone, Copy, Debug)]
pub struct FiniteMetric<'a> {
    site_count: usize,
    distances: &'a [u64],
}

impl<'a> FiniteMetric<'a> {
    /// Check a square row-major table, including the triangle inequality.
    ///
    /// Diagonal entries must be zero; every off-diagonal entry must be
    /// positive and agree with its transpose. Every unordered triple is
    /// checked by comparing its longest side with the sum of the other two.
    /// Empty and one-site metrics are accepted. Complexity is O(n³) and
    /// additional space is O(1). Checked size and work limits are applied
    /// before the entries are inspected.
    pub fn from_row_major(
        site_count: usize,
        distances: &'a [u64],
        limits: MetricWireLimits,
    ) -> Result<Self, MetricWireError> {
        check_limit(site_count, limits.max_sites, MetricWireResource::Sites)?;
        let expected = site_count
            .checked_mul(site_count)
            .ok_or(MetricWireError::Overflow)?;
        if distances.len() != expected {
            return Err(MetricWireError::WrongDistanceCount {
                expected,
                actual: distances.len(),
            });
        }
        // A representable square on supported targets guarantees that its
        // cube fits u128; saturating subtraction handles n below three.
        let n = site_count as u128;
        let triples = n * n.saturating_sub(1) * n.saturating_sub(2) / 6;
        if triples > limits.max_triangle_checks as u128 {
            return Err(MetricWireError::BudgetExceeded(
                MetricWireResource::TriangleChecks,
            ));
        }

        let metric = Self {
            site_count,
            distances,
        };
        for i in 0..site_count {
            if metric.at(i, i) != 0 {
                return Err(MetricWireError::NonzeroDiagonal { site: i });
            }
            for j in i + 1..site_count {
                let d = metric.at(i, j);
                if d != metric.at(j, i) {
                    return Err(MetricWireError::AsymmetricDistance { pair: [i, j] });
                }
                if d == 0 {
                    return Err(MetricWireError::ZeroDistance { pair: [i, j] });
                }
            }
        }
        for i in 0..site_count {
            for j in i + 1..site_count {
                let a = u128::from(metric.at(i, j));
                for k in j + 1..site_count {
                    let b = u128::from(metric.at(i, k));
                    let c = u128::from(metric.at(j, k));
                    if 2 * a.max(b).max(c) > a + b + c {
                        return Err(MetricWireError::TriangleViolation { triple: [i, j, k] });
                    }
                }
            }
        }
        Ok(metric)
    }

    /// The number of sites.
    pub fn site_count(&self) -> usize {
        self.site_count
    }

    /// Distance in ticks, or None for a site outside the metric.
    pub fn distance(&self, from: usize, to: usize) -> Option<u64> {
        (from < self.site_count && to < self.site_count).then(|| self.at(from, to))
    }

    fn at(&self, from: usize, to: usize) -> u64 {
        // Private callers supply validated site indices. The constructor
        // checked n², so the offset cannot overflow or exceed the slice.
        self.distances[from * self.site_count + to]
    }
}

/// One independent shared index with a power-of-two dimension.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricWire {
    /// Distinct endpoint labels; order does not change the result.
    pub sites: [usize; 2],
    /// Positive logarithm to base two of the index dimension.
    pub bits: u64,
}

/// Exact cost of one input wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricWireCost {
    /// Index in the original wire list.
    pub wire_index: usize,
    pub wire: MetricWire,
    pub distance_ticks: u64,
    pub cost_bit_ticks: u128,
}

/// Total and dominant term of the exact fixed-metric calculation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricWireAnalysis {
    pub total_bit_ticks: u128,
    /// First input wire among largest contributors, or None for no wires.
    pub largest_wire: Option<MetricWireCost>,
}

/// Nearest pair of sites lying on opposite sides of a specified cut.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricCutDistance {
    /// Sorted labels. Ties in distance choose the lexicographically first pair.
    pub sites: [usize; 2],
    pub distance_ticks: u64,
}

/// Exact rank in power-of-two form and a distance witness for a supplied cut.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricWireCut {
    /// The flattening rank of this wire product is 2 to this exponent.
    pub rank_bits: u128,
    /// May be a pair not connected by a wire.
    pub nearest_pair: MetricCutDistance,
}

impl MetricWireCut {
    /// Lower bound on the total cost: every crossing wire is at least this
    /// far and all other costs are nonnegative. None means the product of
    /// the two exact witness factors does not fit u128.
    pub fn cost_lower_bound_bit_ticks(&self) -> Option<u128> {
        self.rank_bits
            .checked_mul(u128::from(self.nearest_pair.distance_ticks))
    }

    /// Numeric rank when representable, otherwise use rank_bits.
    pub fn checked_rank(&self) -> Option<u128> {
        1u128.checked_shl(u32::try_from(self.rank_bits).ok()?)
    }
}

/// Exact per-direction changes of a network evaluated in two aligned metrics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MetricWireComparison {
    pub before_bit_ticks: u128,
    pub after_bit_ticks: u128,
    /// Sum of the positive cost changes, without netting out decreases.
    pub increases_bit_ticks: u128,
    /// Sum of the magnitudes of negative changes, without netting out increases.
    pub decreases_bit_ticks: u128,
}

/// A checked, borrowed list of independent pairwise wires on fixed labels.
///
/// Multiple wires with the same pair (including reversed entries) are
/// independent factors and count separately. Isolated sites are supported.
#[derive(Clone, Copy, Debug)]
pub struct MetricWireNetwork<'a> {
    site_count: usize,
    wires: &'a [MetricWire],
}

impl<'a> MetricWireNetwork<'a> {
    /// Validate the labels and weights without allocating or merging wires.
    pub fn new(
        site_count: usize,
        wires: &'a [MetricWire],
        limits: MetricWireLimits,
    ) -> Result<Self, MetricWireError> {
        check_limit(site_count, limits.max_sites, MetricWireResource::Sites)?;
        check_limit(wires.len(), limits.max_wires, MetricWireResource::Wires)?;
        for (wire, value) in wires.iter().enumerate() {
            for site in value.sites {
                if site >= site_count {
                    return Err(MetricWireError::WireSiteOutOfRange { wire, site });
                }
            }
            if value.sites[0] == value.sites[1] {
                return Err(MetricWireError::SelfWire { wire });
            }
            if value.bits == 0 {
                return Err(MetricWireError::ZeroBitWire { wire });
            }
        }
        Ok(Self { site_count, wires })
    }

    /// Exact cost and first largest individual term, in O(wires) time.
    pub fn analyze(
        &self,
        metric: &FiniteMetric<'_>,
    ) -> Result<MetricWireAnalysis, MetricWireError> {
        let mut total_bit_ticks = 0u128;
        let mut largest_wire = None::<MetricWireCost>;
        for term in self.wire_costs(metric)? {
            total_bit_ticks = total_bit_ticks
                .checked_add(term.cost_bit_ticks)
                .ok_or(MetricWireError::Overflow)?;
            if largest_wire.is_none_or(|old| term.cost_bit_ticks > old.cost_bit_ticks) {
                largest_wire = Some(term);
            }
        }
        Ok(MetricWireAnalysis {
            total_bit_ticks,
            largest_wire,
        })
    }

    /// Exact wire costs in input order. Each u64-by-u64 product fits u128;
    /// their sum can still overflow. Use analyze for a checked total.
    pub fn wire_costs<'b>(
        &'b self,
        metric: &'b FiniteMetric<'_>,
    ) -> Result<impl ExactSizeIterator<Item = MetricWireCost> + 'b, MetricWireError> {
        check_site_count(self.site_count, metric.site_count)?;
        Ok(self
            .wires
            .iter()
            .copied()
            .enumerate()
            .map(move |(wire_index, wire)| {
                let [from, to] = wire.sites;
                let distance_ticks = metric.at(from, to);
                MetricWireCost {
                    wire_index,
                    wire,
                    distance_ticks,
                    cost_bit_ticks: u128::from(wire.bits) * u128::from(distance_ticks),
                }
            }))
    }

    /// Compare exact costs when labels and tick units agree in the two tables.
    /// The caller supplies that alignment. O(wires) time and O(1) extra space.
    ///
    /// Separating increases from decreases avoids signed narrowing, and the
    /// two totals may be representable even when the sum of absolute changes
    /// is not. The result still gives the exact net change.
    pub fn compare(
        &self,
        before: &FiniteMetric<'_>,
        after: &FiniteMetric<'_>,
    ) -> Result<MetricWireComparison, MetricWireError> {
        let mut out = MetricWireComparison {
            before_bit_ticks: 0,
            after_bit_ticks: 0,
            increases_bit_ticks: 0,
            decreases_bit_ticks: 0,
        };
        for (old, new) in self.wire_costs(before)?.zip(self.wire_costs(after)?) {
            let b = old.cost_bit_ticks;
            let a = new.cost_bit_ticks;
            out.before_bit_ticks = out
                .before_bit_ticks
                .checked_add(b)
                .ok_or(MetricWireError::Overflow)?;
            out.after_bit_ticks = out
                .after_bit_ticks
                .checked_add(a)
                .ok_or(MetricWireError::Overflow)?;
            // Each accumulated change is bounded by the corresponding total.
            out.increases_bit_ticks += a.saturating_sub(b);
            out.decreases_bit_ticks += b.saturating_sub(a);
        }
        Ok(out)
    }

    /// Evaluate a nontrivial cut with one Boolean per site.
    ///
    /// The rank of the independent wire product is determined by the wires
    /// crossing the cut, not by the distances. The nearest cross-cut pair
    /// supplies a separate distance witness. Complexity is O(n² + wires)
    /// with O(1) additional space. Swapping the two sides gives the same result.
    pub fn cut(
        &self,
        metric: &FiniteMetric<'_>,
        side: &[bool],
    ) -> Result<MetricWireCut, MetricWireError> {
        check_site_count(self.site_count, metric.site_count)?;
        check_site_count(self.site_count, side.len())?;
        let mut nearest = None::<MetricCutDistance>;
        for (i, &first) in side.iter().enumerate() {
            for (j, &second) in side.iter().enumerate().skip(i + 1) {
                if first != second {
                    let d = metric.at(i, j);
                    if nearest.is_none_or(|old| d < old.distance_ticks) {
                        nearest = Some(MetricCutDistance {
                            sites: [i, j],
                            distance_ticks: d,
                        });
                    }
                }
            }
        }
        let nearest_pair = nearest.ok_or(MetricWireError::TrivialCut)?;
        let mut rank_bits = 0u128;
        for wire in self.wires {
            let [from, to] = wire.sites;
            if side[from] != side[to] {
                rank_bits = rank_bits
                    .checked_add(u128::from(wire.bits))
                    .ok_or(MetricWireError::Overflow)?;
            }
        }
        Ok(MetricWireCut {
            rank_bits,
            nearest_pair,
        })
    }
}
