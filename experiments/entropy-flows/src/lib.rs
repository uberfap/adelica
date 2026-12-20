#![forbid(unsafe_code)]

//! Isolated binary64 entropy and sensitivity experiment for explicit full-block
//! planar shared-index circuits. The numerical snapshot is immutable and
//! structurally checked; this is not a general tensor evaluator or a certificate.

use std::{fmt, num::NonZeroU128};

const LN_2: f64 = std::f64::consts::LN_2;
const LOG2_E: f64 = std::f64::consts::LOG2_E;
const ZERO_LOG: f64 = f64::NEG_INFINITY;

/// A prior node and its positive occurrence count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Edge {
    pub child: usize,
    pub copies: NonZeroU128,
}

/// Leaf-first expression node. Each edge must reference an earlier slot.
#[derive(Clone, Copy, Debug)]
pub enum Node<'a> {
    /// Nonnegative input height (unit or shared-diagonal height for geometry).
    Terminal,
    /// Sum of child heights weighted by occurrence count (lift, product or power).
    Linear(&'a [Edge]),
    /// Fully separate blocks at the same explicit placement.
    Block(&'a [Edge]),
}

impl<'a> Node<'a> {
    fn edges(self) -> &'a [Edge] {
        match self {
            Self::Terminal => &[],
            Self::Linear(e) | Self::Block(e) => e,
        }
    }
}

/// Structural, numeric and sensitivity-domain failures are separate.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    UnknownRoot,
    NonPriorChild { node: usize, child: usize },
    EmptyBlock { node: usize },
    InputLength,
    InvalidHeight { node: usize },
    InvalidScale { node: usize },
    Unrepresentable { node: usize },
    IncompatibleTopology,
    ZeroScaleSensitivity { node: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnknownRoot => f.write_str("the root slot is outside the topology"),
            Self::NonPriorChild { node, child } => {
                write!(f, "node {node} refers to non-prior child {child}")
            }
            Self::EmptyBlock { node } => write!(f, "block node {node} has no groups"),
            Self::InputLength => f.write_str("numeric arrays must match the topology length"),
            Self::InvalidHeight { node } => write!(f, "invalid terminal height at node {node}"),
            Self::InvalidScale { node } => write!(f, "invalid block scale at node {node}"),
            Self::Unrepresentable { node } => write!(f, "unrepresentable estimate at node {node}"),
            Self::IncompatibleTopology => f.write_str("evaluations use different topologies"),
            Self::ZeroScaleSensitivity { node } => {
                write!(
                    f,
                    "ordinary two-sided sensitivity is not provided at zero-scale block {node}"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

/// Nonnegative estimate retained as a binary logarithm, including exact zero.
/// Retaining logs can avoid premature underflow along a deep path and allows
/// separate inspection of weights above the binary64 value range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogMagnitude(f64);

impl LogMagnitude {
    pub fn log2(self) -> f64 {
        self.0
    }

    /// Convert to a binary64 value. None means positive range loss; zero is Some(0).
    pub fn checked_value(self) -> Option<f64> {
        if self.0 == ZERO_LOG {
            return Some(0.);
        }
        let x = self.0.exp2();
        (x.is_finite() && x > 0.).then_some(x)
    }
}

/// Validated, borrowed topology for one root. The same instance is reused
/// for distinct reference and target numeric snapshots.
pub struct Topology<'a> {
    nodes: &'a [Node<'a>],
    root: usize,
    reachable: Vec<bool>,
}

impl<'a> Topology<'a> {
    /// Checks prior-child order and nonempty blocks across the entire slice.
    pub fn new(nodes: &'a [Node<'a>], root: usize) -> Result<Self, Error> {
        if root >= nodes.len() {
            return Err(Error::UnknownRoot);
        }
        for (i, &node) in nodes.iter().enumerate() {
            if matches!(node, Node::Block([])) {
                return Err(Error::EmptyBlock { node: i });
            }
            if let Some(edge) = node.edges().iter().find(|e| e.child >= i) {
                return Err(Error::NonPriorChild {
                    node: i,
                    child: edge.child,
                });
            }
        }
        let mut reachable = vec![false; nodes.len()];
        reachable[root] = true;
        for i in (0..=root).rev() {
            if reachable[i] {
                for edge in nodes[i].edges() {
                    reachable[edge.child] = true;
                }
            }
        }
        Ok(Self {
            nodes,
            root,
            reachable,
        })
    }

    /// Only reachable terminals read heights and reachable blocks read scales.
    /// Both arrays use topology slot order. Inputs are finite and nonnegative.
    /// At zero scale the abstract scalar extension uses the maximum value and
    /// chooses the maximum-entropy policy on tied top copies.
    pub fn evaluate(
        &self,
        terminal_heights: &[f64],
        block_scales: &[f64],
    ) -> Result<Evaluation<'_, 'a>, Error> {
        if terminal_heights.len() != self.nodes.len() || block_scales.len() != self.nodes.len() {
            return Err(Error::InputLength);
        }
        let mut heights = vec![0.; self.nodes.len()];
        let mut blocks: Vec<Option<Block>> = (0..self.nodes.len()).map(|_| None).collect();
        for (i, node) in self.nodes.iter().enumerate() {
            if !self.reachable[i] {
                continue;
            }
            let value = match node {
                Node::Terminal => {
                    let h = terminal_heights[i];
                    if !h.is_finite() || h < 0. {
                        return Err(Error::InvalidHeight { node: i });
                    }
                    h
                }
                Node::Linear(edges) => finite_sum(
                    edges
                        .iter()
                        .map(|e| heights[e.child] * e.copies.get() as f64),
                )
                .ok_or(Error::Unrepresentable { node: i })?,
                Node::Block(edges) => {
                    let t = block_scales[i];
                    if !t.is_finite() || t < 0. {
                        return Err(Error::InvalidScale { node: i });
                    }
                    let (h, b) = block_value(edges, &heights, t);
                    blocks[i] = Some(b);
                    h
                }
            };
            if !value.is_finite() {
                return Err(Error::Unrepresentable { node: i });
            }
            heights[i] = value;
        }
        Ok(Evaluation {
            topology: self,
            heights,
            blocks,
        })
    }
}

/// One snapshot of the exact-model recurrence, estimated in binary64.
pub struct Evaluation<'t, 'a> {
    topology: &'t Topology<'a>,
    heights: Vec<f64>,
    blocks: Vec<Option<Block>>,
}

struct Block {
    scale: f64,
    peak: f64,
    shifted_log_z: f64,
    log_probabilities: Vec<f64>,
    entropy_log: f64,
}

/// Scalar adjoints only. Placement differentiation additionally needs checked
/// active hulls, with unique labels at exposed vertices; this object does not
/// assess that property or return geometric forces.
pub struct ScalarAdjoints {
    terminal: Vec<Option<LogMagnitude>>,
    scales: Vec<Option<LogMagnitude>>,
}

impl ScalarAdjoints {
    pub fn terminal_height(&self, node: usize) -> Option<LogMagnitude> {
        self.terminal.get(node).copied().flatten()
    }

    pub fn block_scale(&self, node: usize) -> Option<LogMagnitude> {
        self.scales.get(node).copied().flatten()
    }
}

/// Reference-policy evaluation at a target numeric snapshot. Regret and local
/// slacks use nonnegative KL terms, not subtraction of two rounded heights.
pub struct Retargeted {
    pub frozen_height: LogMagnitude,
    pub regret: LogMagnitude,
    reach: Vec<Option<LogMagnitude>>,
    local_slack: Vec<Option<LogMagnitude>>,
}

impl Retargeted {
    pub fn reach(&self, node: usize) -> Option<LogMagnitude> {
        self.reach.get(node).copied().flatten()
    }

    /// Local scale-weighted conditional loss, before multiplying by reach.
    pub fn local_slack(&self, node: usize) -> Option<LogMagnitude> {
        self.local_slack.get(node).copied().flatten()
    }
}

impl Evaluation<'_, '_> {
    pub fn root_height(&self) -> f64 {
        self.heights[self.topology.root]
    }

    pub fn height(&self, node: usize) -> Option<f64> {
        self.topology.reachable.get(node).copied().filter(|&b| b)?;
        Some(self.heights[node])
    }

    /// One normalized log-probability per listed group, not per copy.
    /// A finite log can be informative when its probability rounds to zero.
    pub fn group_log_probabilities(&self, node: usize) -> Option<&[f64]> {
        self.blocks
            .get(node)?
            .as_ref()
            .map(|b| b.log_probabilities.as_slice())
    }

    pub fn block_entropy(&self, node: usize) -> Option<LogMagnitude> {
        Some(LogMagnitude(self.blocks.get(node)?.as_ref()?.entropy_log))
    }

    fn reach_logs(&self) -> Vec<f64> {
        let mut reach = vec![ZERO_LOG; self.topology.nodes.len()];
        reach[self.topology.root] = 0.;
        for i in (0..=self.topology.root).rev() {
            if reach[i] == ZERO_LOG {
                continue;
            }
            let node = self.topology.nodes[i];
            for (j, edge) in node.edges().iter().enumerate() {
                let w = match &self.blocks[i] {
                    Some(b) => b.log_probabilities[j],
                    None => (edge.copies.get() as f64).log2(),
                };
                reach[edge.child] = log_add(reach[edge.child], reach[i] + w);
            }
        }
        reach
    }

    /// Scalar derivatives at positive block scales. A zero-scale block with
    /// exactly one copy is the identity and contributes a zero scale derivative.
    /// Other zero-scale blocks are conservatively rejected, even when a
    /// particular one-sided derivative exists. No geometric derivative is implied.
    pub fn scalar_adjoints(&self) -> Result<ScalarAdjoints, Error> {
        let reach = self.reach_logs();
        let mut terminal = vec![None; reach.len()];
        let mut scales = vec![None; reach.len()];
        for (i, &w) in reach.iter().enumerate() {
            if !self.topology.reachable[i] {
                continue;
            }
            match self.topology.nodes[i] {
                Node::Terminal => terminal[i] = Some(LogMagnitude(w)),
                Node::Linear(_) => {}
                Node::Block(edges) => {
                    let b = self.blocks[i].as_ref().expect("reachable block");
                    let identity = edges.len() == 1 && edges[0].copies == NonZeroU128::MIN;
                    if b.scale == 0. && !identity {
                        return Err(Error::ZeroScaleSensitivity { node: i });
                    }
                    scales[i] = Some(LogMagnitude(w + b.entropy_log));
                }
            }
        }
        Ok(ScalarAdjoints { terminal, scales })
    }

    /// Retarget this snapshot's optimal grouped policy to another evaluation
    /// from the same immutable topology. Local target gaps use true target
    /// child values, not the prematurely frozen child values.
    pub fn retarget(&self, target: &Self) -> Result<Retargeted, Error> {
        if !std::ptr::eq(self.topology, target.topology) {
            return Err(Error::IncompatibleTopology);
        }
        let reach = self.reach_logs();
        let mut frozen = ZERO_LOG;
        let mut regret = ZERO_LOG;
        let mut reported_reach = vec![None; reach.len()];
        let mut local_slack = vec![None; reach.len()];
        for (i, &w) in reach.iter().enumerate() {
            if !self.topology.reachable[i] {
                continue;
            }
            reported_reach[i] = Some(LogMagnitude(w));
            match self.topology.nodes[i] {
                Node::Terminal => frozen = log_add(frozen, w + target.heights[i].log2()),
                Node::Linear(_) => {}
                Node::Block(edges) => {
                    let source = self.blocks[i].as_ref().expect("reachable block");
                    let dest = target.blocks[i].as_ref().expect("same topology");
                    frozen = log_add(frozen, w + source.entropy_log + dest.scale.log2());
                    let local = relative_slack(source, dest, edges, &target.heights)
                        .ok_or(Error::Unrepresentable { node: i })?;
                    local_slack[i] = Some(LogMagnitude(local));
                    regret = log_add(regret, w + local);
                }
            }
        }
        if frozen == f64::INFINITY || regret == f64::INFINITY {
            return Err(Error::Unrepresentable {
                node: self.topology.root,
            });
        }
        Ok(Retargeted {
            frozen_height: LogMagnitude(frozen),
            regret: LogMagnitude(regret),
            reach: reported_reach,
            local_slack,
        })
    }
}

fn finite_sum(iter: impl Iterator<Item = f64>) -> Option<f64> {
    let (mut sum, mut correction) = (0., 0.);
    for x in iter {
        let next = sum + x;
        if !next.is_finite() {
            return None;
        }
        correction += if sum >= x {
            (sum - next) + x
        } else {
            (x - next) + sum
        };
        sum = next;
    }
    let out = sum + correction;
    out.is_finite().then_some(out)
}

fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = (a.max(b), a.min(b));
    if lo == ZERO_LOG {
        return hi;
    }
    hi + (lo - hi).exp2().ln_1p() * LOG2_E
}

fn block_value(edges: &[Edge], heights: &[f64], scale: f64) -> (f64, Block) {
    let peak = edges.iter().map(|e| heights[e.child]).fold(0., f64::max);
    let mut scores: Vec<_> = edges
        .iter()
        .map(|e| {
            let count = (e.copies.get() as f64).log2();
            let delta = heights[e.child] - peak;
            if scale == 0. {
                if delta == 0. { count } else { ZERO_LOG }
            } else {
                count + delta / scale
            }
        })
        .collect();
    let shifted_log_z = scores.iter().copied().fold(ZERO_LOG, log_add);
    let mut entropy = ZERO_LOG;
    for (score, e) in scores.iter_mut().zip(edges) {
        *score -= shifted_log_z;
        if *score != ZERO_LOG {
            let surprise = (e.copies.get() as f64).log2() - *score;
            entropy = log_add(entropy, *score + surprise.log2());
        }
    }
    (
        peak + scale * shifted_log_z,
        Block {
            scale,
            peak,
            shifted_log_z,
            log_probabilities: scores,
            entropy_log: entropy,
        },
    )
}

fn relative_slack(source: &Block, target: &Block, edges: &[Edge], heights: &[f64]) -> Option<f64> {
    let mut result = ZERO_LOG;
    for ((&q, &p), e) in source
        .log_probabilities
        .iter()
        .zip(&target.log_probabilities)
        .zip(edges)
    {
        let delta = target.peak - heights[e.child];
        let term = if target.scale == 0. {
            q + delta.log2()
        } else if q == ZERO_LOG {
            target.scale.log2() + p - LN_2.log2()
        } else if p == ZERO_LOG {
            // The score division can overflow even though the scaled loss
            // stays finite. Recover t*(log2(q/p)-log2(e)) before weighting.
            let offset = q - (e.copies.get() as f64).log2() + target.shifted_log_z - LOG2_E;
            let scaled = target.scale.mul_add(offset, delta);
            if !scaled.is_finite() || scaled < 0. {
                return None;
            }
            q + scaled.log2()
        } else {
            relative_component_log(q, p, target.scale)
        };
        result = log_add(result, term);
    }
    Some(result)
}

// Log2 of t*q*(exp(x)-1-x)/ln(2), x=ln(p/q). All terms are nonnegative
// and their sum is t*D2(q||p); the p-q correction cancels in real arithmetic.
// Using log weights also retains losses when q, p, or the unscaled term
// underflows before multiplication by t or by a large reach coefficient.
fn relative_component_log(q: f64, p: f64, t: f64) -> f64 {
    let bits = p - q;
    if bits == 0. {
        return ZERO_LOG;
    }
    let x = bits * LN_2;
    let scale = t.log2() - LN_2.log2();
    if x > 0.5 {
        let corr = if x > 50. {
            0.
        } else {
            (-(1. + x) * (-x).exp()).ln_1p() * LOG2_E
        };
        scale + p + corr
    } else if x < -0.5 {
        scale + q + (x.exp_m1() - x).log2()
    } else {
        // exp(x)-1-x = x² * sum_{k>=0} x^k/(k+2)!.
        // On this interval 16 extra terms suffice at binary64 accuracy.
        let (mut term, mut sum) = (0.5, 0.5);
        for k in 3..=18 {
            term *= x / f64::from(k);
            sum += term;
        }
        scale + q + 2. * (bits.abs().log2() + LN_2.log2()) + sum.log2()
    }
}
