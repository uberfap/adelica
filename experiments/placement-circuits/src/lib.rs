//! Experimental planar spectral evaluator. See the accompanying research
//! note for the hypotheses and corollary; this package is not production API.

#![forbid(unsafe_code)]

pub mod arena;

use adelica::{Point, semiperimeter};
use std::fmt;
use std::num::NonZeroU64;
use std::slice;

/// A nonzero tensor construction. Children are indexes into the node list,
/// strictly earlier than the current node. Every repeated reference denotes
/// a separate copy of the input tensor in this construction.
#[derive(Clone, Copy, Debug)]
pub enum Op<'a> {
    /// Nonzero simple tensor with one-dimensional local factors.
    Unit,
    /// Copy one independent label to every site of the declared placement.
    Diagonal { cardinality: u32 },
    /// Add trivial one-dimensional factors at the extra sites.
    Lift { child: usize },
    /// Pad each child to the declared placement and take their tensor product
    /// at each site. A product with no children is the unit.
    Product { children: &'a [usize] },
    /// Fully separate blocks at every site of the declared placement.
    /// Each child has precisely the declared placement, including trivial sites.
    BlockSum { children: &'a [usize] },
    /// Group copies of the child at each of its sites. The child has precisely
    /// the declared placement. Use the unit to represent zero copies.
    Power { child: usize, copies: NonZeroU64 },
}

impl Op<'_> {
    fn children(&self) -> &[usize] {
        match self {
            Self::Unit | Self::Diagonal { .. } => &[],
            Self::Lift { child } | Self::Power { child, .. } => slice::from_ref(child),
            Self::Product { children } | Self::BlockSum { children } => children,
        }
    }
}

/// One construction at an explicitly declared placement.
#[derive(Clone, Copy, Debug)]
pub struct Node<'a> {
    /// Index into the placement table, not a site index.
    pub placement: usize,
    /// Construction at this placement.
    pub op: Op<'a>,
}

/// Invalid shape, unsupported tensor operation, or binary64 overflow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CircuitError {
    /// No final node.
    NoNodes,
    /// Distinct global site indexes name the same geometric point.
    CoincidentSites,
    /// Empty, unsorted, repeated, or unknown site indexes.
    InvalidPlacement { placement: usize },
    /// The node's placement index is out of bounds.
    UnknownPlacement { node: usize, placement: usize },
    /// A child is not strictly earlier than the node referring to it.
    NotEarlierChild { node: usize, child: usize },
    /// The child placement violates the operator's equality or inclusion rule.
    IncompatiblePlacement { node: usize, child: usize },
    /// A diagonal of cardinality zero is the zero tensor.
    ZeroCardinality { node: usize },
    /// A block sum with no summands is the zero tensor.
    EmptyBlockSum { node: usize },
    /// A required scale or cost did not have a finite binary64 estimate.
    Unrepresentable { node: usize },
}

impl fmt::Display for CircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoNodes => f.write_str("the circuit needs a final node"),
            Self::CoincidentSites => f.write_str("global sites must be geometrically distinct"),
            Self::InvalidPlacement { placement } => {
                write!(f, "invalid sorted site set for placement {placement}")
            }
            Self::UnknownPlacement { node, placement } => {
                write!(f, "node {node} refers to unknown placement {placement}")
            }
            Self::NotEarlierChild { node, child } => {
                write!(f, "child {child} of node {node} must be earlier")
            }
            Self::IncompatiblePlacement { node, child } => {
                write!(f, "child {child} has incompatible placement at node {node}")
            }
            Self::ZeroCardinality { node } => write!(f, "zero-cardinality diagonal at node {node}"),
            Self::EmptyBlockSum { node } => write!(f, "empty block sum at node {node}"),
            Self::Unrepresentable { node } => write!(f, "non-finite estimate at node {node}"),
        }
    }
}

impl std::error::Error for CircuitError {}

fn subset(needle: &[usize], haystack: &[usize]) -> bool {
    needle.iter().all(|i| haystack.binary_search(i).is_ok())
}

fn validate(
    points: &[Point],
    placements: &[&[usize]],
    nodes: &[Node<'_>],
) -> Result<(), CircuitError> {
    if nodes.is_empty() {
        return Err(CircuitError::NoNodes);
    }
    let mut sorted = points.to_vec();
    sorted.sort_unstable_by(|a, b| {
        a.coordinates()
            .partial_cmp(&b.coordinates())
            .expect("Point coordinates are finite")
    });
    if sorted.windows(2).any(|s| s[0] == s[1]) {
        return Err(CircuitError::CoincidentSites);
    }
    for (placement, sites) in placements.iter().enumerate() {
        if sites.is_empty()
            || sites.last().is_some_and(|&last| last >= points.len())
            || sites.windows(2).any(|s| s[0] >= s[1])
        {
            return Err(CircuitError::InvalidPlacement { placement });
        }
    }
    for (node, instruction) in nodes.iter().enumerate() {
        let placement = instruction.placement;
        let sites = *placements
            .get(placement)
            .ok_or(CircuitError::UnknownPlacement { node, placement })?;
        match instruction.op {
            Op::Diagonal { cardinality: 0 } => return Err(CircuitError::ZeroCardinality { node }),
            Op::BlockSum { children: [] } => return Err(CircuitError::EmptyBlockSum { node }),
            _ => {}
        }
        for &child in instruction.op.children() {
            if child >= node {
                return Err(CircuitError::NotEarlierChild { node, child });
            }
            // All earlier nodes have already had their placement indexes checked.
            let child_sites = placements[nodes[child].placement];
            let valid = match instruction.op {
                Op::BlockSum { .. } | Op::Power { .. } => child_sites == sites,
                _ => subset(child_sites, sites),
            };
            if !valid {
                return Err(CircuitError::IncompatiblePlacement { node, child });
            }
        }
    }
    Ok(())
}

fn geometry_scale(
    points: &[Point],
    placements: &[&[usize]],
    scales: &mut [Option<f64>],
    p: usize,
) -> Option<f64> {
    if let Some(scale) = scales[p] {
        return Some(scale);
    }
    let sites: Vec<_> = placements[p].iter().map(|&id| points[id]).collect();
    let scale = semiperimeter(&sites)?;
    scales[p] = Some(scale);
    Some(scale)
}

// Neumaier summation, for nonnegative finite inputs. A failure is an
// unrepresentable estimate, not saturation to the largest finite value.
fn finite_sum(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for value in values {
        let next = sum + value;
        if !next.is_finite() {
            return None;
        }
        correction += if sum >= value {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    let total = sum + correction;
    total.is_finite().then_some(total)
}

fn logged_sum(scale: f64, children: &[usize], estimates: &[f64]) -> Option<f64> {
    if scale == 0.0 {
        return Some(0.0);
    }
    let peak_index = children
        .iter()
        .enumerate()
        .max_by(|&(_, a), &(_, b)| estimates[*a].total_cmp(&estimates[*b]))?
        .0;
    let peak = estimates[children[peak_index]];
    let tail = finite_sum(
        children
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != peak_index)
            .map(|(_, &id)| ((estimates[id] - peak) / scale).exp2()),
    )?;
    let value = peak + scale * (tail.ln_1p() * std::f64::consts::LOG2_E);
    value.is_finite().then_some(value)
}

/// Evaluate the final instruction of a finite acyclic placement circuit.
///
/// Points must be geometrically distinct. Every placement is a nonempty
/// list of strictly increasing site indexes, and each node may refer only
/// to earlier nodes. Structural validation covers the whole description;
/// evaluation only visits ancestors of the final node. Placement tables may
/// repeat the same set. A block sum is always fully blocked on its own
/// placement, not implicitly padded to the whole collection.
///
/// Values are binary64 estimates of identities that hold in exact real
/// arithmetic; this includes rounding a power's integer count above 2^53.
/// No dense tensor, individual factor dimension, or absolute unlogged
/// spectral value is materialized. This does not evaluate arbitrary tensors,
/// contractions, partially blocked sums, or the zero tensor.
///
/// # Errors
/// Returns a structural error or an error identifying the first required
/// node at which a finite numeric estimate could not be computed.
pub fn evaluate_circuit(
    points: &[Point],
    placements: &[&[usize]],
    nodes: &[Node<'_>],
) -> Result<f64, CircuitError> {
    validate(points, placements, nodes)?;
    let mut needed = vec![false; nodes.len()];
    needed[nodes.len() - 1] = true;
    for (i, instruction) in nodes.iter().enumerate().rev() {
        if needed[i] {
            for &child in instruction.op.children() {
                needed[child] = true;
            }
        }
    }

    let mut estimates = vec![0.0; nodes.len()];
    let mut scales = vec![None; placements.len()];
    for (node, instruction) in nodes.iter().enumerate() {
        if !needed[node] {
            continue;
        }
        let mut scale = || geometry_scale(points, placements, &mut scales, instruction.placement);
        let value = match instruction.op {
            Op::Unit | Op::Diagonal { cardinality: 1 } => Some(0.0),
            Op::Diagonal { cardinality } => scale().map(|s| s * f64::from(cardinality).log2()),
            Op::Lift { child } => Some(estimates[child]),
            Op::Product { children } => finite_sum(children.iter().map(|&i| estimates[i])),
            Op::BlockSum { children: [only] } => Some(estimates[*only]),
            Op::BlockSum { children } => scale().and_then(|s| logged_sum(s, children, &estimates)),
            Op::Power { child, copies } => Some(estimates[child] * (copies.get() as f64)),
        };
        estimates[node] = value
            .filter(|x| x.is_finite())
            .ok_or(CircuitError::Unrepresentable { node })?;
    }
    Ok(estimates[nodes.len() - 1])
}
