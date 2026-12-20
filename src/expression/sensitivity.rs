//! Scalar placement sensitivity and checked frozen policy transfer.
use super::block_policy::{BlockPolicy, ZERO_LOG, block_policy, log_add, relative_slack};
use super::{BlockTerm, CircuitError, ExpressionPlan, NodeId, Op, PlacementId};
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
/// Failure to estimate or compare a checked expression's scalar sensitivity.
pub enum SensitivityError {
    /// Ordinary arena or expression evaluation error.
    Circuit(CircuitError),
    /// The chosen node is not reachable in that snapshot (including foreign IDs).
    OutsidePlan(NodeId),
    /// The two rooted expressions are not label- and order-preserving
    /// isomorphic DAGs. Coordinate values are deliberately not compared.
    IncompatibleTopology,
    /// Two-sided scalar sensitivity was requested at a nonidentity block
    /// sum with scale zero.
    ZeroScaleBlock(NodeId),
    /// A finite binary64 logarithmic estimate was not available.
    Unrepresentable(NodeId),
}

impl From<CircuitError> for SensitivityError {
    fn from(error: CircuitError) -> Self {
        Self::Circuit(error)
    }
}

impl fmt::Display for SensitivityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Circuit(error) => error.fmt(f),
            Self::OutsidePlan(id) => write!(f, "node {id:?} is outside this sensitivity plan"),
            Self::IncompatibleTopology => f.write_str("the rooted labeled expression DAGs differ"),
            Self::ZeroScaleBlock(id) => write!(
                f,
                "two-sided scalar sensitivity is unsupported at zero-scale block {id:?}"
            ),
            Self::Unrepresentable(id) => write!(
                f,
                "no finite logarithmic sensitivity estimate at node {id:?}"
            ),
        }
    }
}

impl std::error::Error for SensitivityError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Circuit(error) = self {
            Some(error)
        } else {
            None
        }
    }
}

/// A nonnegative magnitude estimated in base-two logarithmic form.
///
/// Negative infinity means zero at this precision, including values whose
/// logarithm is too negative to represent. A finite logarithm can be useful
/// when materializing the magnitude would underflow or overflow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogMagnitude(f64);

impl LogMagnitude {
    /// The magnitude's base-two logarithm; negative infinity represents zero.
    pub fn log2(self) -> f64 {
        self.0
    }

    /// Convert to a binary64 magnitude; returns `None` on overflow and
    /// may round a positive magnitude down to zero.
    pub fn estimate(self) -> Option<f64> {
        let value = self.0.exp2();
        value.is_finite().then_some(value)
    }
}

/// Two-sided derivatives in the scalar recurrence for one selected root.
///
/// These are derivatives with respect to the named scalar inputs, **not**
/// derivatives with respect to site coordinates. In particular they do not
/// differentiate a hull at a collinear triple or a hull topology change.
#[derive(Debug)]
pub struct ScalarAdjoints {
    heights: HashMap<NodeId, LogMagnitude>,
    block_scales: HashMap<NodeId, LogMagnitude>,
    placement_scales: HashMap<PlacementId, LogMagnitude>,
}

impl ScalarAdjoints {
    /// Derivative with respect to an additive perturbation at this node's
    /// output, counted once through every reachable use. The root has unit
    /// derivative. Returns `None` for foreign or unrelated nodes.
    pub fn height(&self, node: NodeId) -> Option<LogMagnitude> {
        self.heights.get(&node).copied()
    }

    /// Derivative with respect to a block node's own scale, before combining
    /// contributions from other nodes using that placement.
    pub fn block_scale(&self, node: NodeId) -> Option<LogMagnitude> {
        self.block_scales.get(&node).copied()
    }

    /// Derivative with respect to the common scalar scale of this placement.
    /// Accumulates both nontrivial diagonal and block contributions.
    /// Returns `None` for a placement not used as a scale input.
    pub fn placement_scale(&self, placement: PlacementId) -> Option<LogMagnitude> {
        self.placement_scales.get(&placement).copied()
    }
}

/// A reference policy evaluated at the target placement.
///
/// In exact arithmetic, target height equals frozen height plus regret.
/// Estimates are rounded independently; neither a zero regret estimate nor
/// an apparent ordering of estimates certifies a real equality or inequality.
#[derive(Debug)]
pub struct FrozenPolicyTransfer {
    /// Estimated optimum at the checked target root.
    pub target_height: f64,
    /// Estimated score of the frozen reference policy at the target.
    pub frozen_height: LogMagnitude,
    /// Estimated sum of nonnegative target local slacks weighted by frozen reach.
    pub regret: LogMagnitude,
    reach: HashMap<NodeId, LogMagnitude>,
    local_slack: HashMap<NodeId, LogMagnitude>,
}

impl FrozenPolicyTransfer {
    /// Reference-policy reach of a source node (possibly greater than one).
    pub fn reach(&self, source_node: NodeId) -> Option<LogMagnitude> {
        self.reach.get(&source_node).copied()
    }

    /// Scale-weighted loss of one source block at its corresponding target
    /// block, before multiplying by reach. Uses the true target child heights.
    pub fn local_slack(&self, source_node: NodeId) -> Option<LogMagnitude> {
        self.local_slack.get(&source_node).copied()
    }
}

/// A reusable sensitivity snapshot of a checked expression plan.
///
/// Heights, grouped log-probabilities and sensitivities are binary64
/// estimates for the exact-real expression model of this module. Neither
/// scalar adjoints nor coordinate gradients are numerical certificates.
pub struct ExpressionSensitivity<'p, 'a> {
    plan: &'p ExpressionPlan<'a>,
    heights: Vec<f64>,
    blocks: Vec<Option<BlockPolicy>>,
}

impl ExpressionPlan<'_> {
    /// Evaluate only this plan's reachable nodes and keep each block's grouped
    /// optimal policy. Counts are compressed, including at the largest u128.
    ///
    /// The snapshot accepts one-site blocks and does not ask for geometric
    /// derivatives. [ExpressionSensitivity::scalar_adjoints] has a stricter
    /// domain than [ExpressionSensitivity::retarget].
    ///
    /// # Errors
    ///
    /// Rejects unrepresentable scalar values or required scales, as in
    /// [Self::evaluate]. No partial snapshot is returned.
    pub fn sensitivity(&self) -> Result<ExpressionSensitivity<'_, '_>, SensitivityError> {
        let heights = self.evaluate_all()?;
        let mut blocks = Vec::with_capacity(self.node_ids().len());
        let mut scales = HashMap::new();
        for &id in self.node_ids() {
            let view = self.arena().node(id)?;
            let Op::BlockSum { terms } = view.op else {
                blocks.push(None);
                continue;
            };
            let scale = if is_identity(terms) {
                0.
            } else if let Some(&known) = scales.get(&view.placement) {
                known
            } else {
                let value = self
                    .arena()
                    .placement_scale(view.placement)?
                    .ok_or(SensitivityError::Unrepresentable(id))?;
                scales.insert(view.placement, value);
                value
            };
            let inputs = block_inputs(self, terms, &heights);
            let block =
                block_policy(&inputs, scale).ok_or(SensitivityError::Unrepresentable(id))?;
            // Ordinary plan evaluation remains the source of node heights.
            // Centered policy arithmetic can round the same optimum differently.
            debug_assert!(block.height.is_finite());
            blocks.push(Some(block));
        }
        Ok(ExpressionSensitivity {
            plan: self,
            heights,
            blocks,
        })
    }
}

fn is_identity(terms: &[BlockTerm]) -> bool {
    terms.len() == 1 && terms[0].copies == NonZeroU128::MIN
}

fn block_inputs(
    plan: &ExpressionPlan<'_>,
    terms: &[BlockTerm],
    heights: &[f64],
) -> Vec<(f64, NonZeroU128)> {
    terms
        .iter()
        .map(|term| {
            (
                heights[plan.slot(term.child).expect("reachable child")],
                term.copies,
            )
        })
        .collect()
}

fn merge_log<K: Eq + std::hash::Hash>(entries: &mut HashMap<K, LogMagnitude>, key: K, log: f64) {
    entries
        .entry(key)
        .and_modify(|x| x.0 = log_add(x.0, log))
        .or_insert(LogMagnitude(log));
}

impl ExpressionSensitivity<'_, '_> {
    /// Estimated optimal height of any node in this snapshot.
    pub fn height(&self, node: NodeId) -> Option<f64> {
        self.plan.slot(node).map(|i| self.heights[i])
    }

    /// One normalized log2 probability per listed block term, in declaration
    /// order, not one per copy. At zero scale the canonical policy distributes
    /// mass among tied maximizers in proportion to their copy counts.
    pub fn group_log_probabilities(&self, block: NodeId) -> Option<&[f64]> {
        self.blocks[self.plan.slot(block)?]
            .as_ref()
            .map(|b| b.log_probabilities.as_slice())
    }

    /// Logarithmic estimate of entropy in bits of the per-copy policy, with
    /// each listed term's mass uniformly split across its copies.
    pub fn block_entropy(&self, block: NodeId) -> Option<LogMagnitude> {
        Some(LogMagnitude(
            self.blocks[self.plan.slot(block)?].as_ref()?.entropy_log,
        ))
    }

    fn reach(&self, root: NodeId) -> Result<Vec<Option<f64>>, SensitivityError> {
        let root_slot = self
            .plan
            .slot(root)
            .ok_or(SensitivityError::OutsidePlan(root))?;
        let mut logs = vec![None; self.heights.len()];
        logs[root_slot] = Some(0.);
        for i in (0..=root_slot).rev() {
            let Some(reach) = logs[i] else { continue };
            let view = self.plan.arena().node(self.plan.node_ids()[i])?;
            for (j, child) in view.op.children().enumerate() {
                let weight = match view.op {
                    Op::BlockSum { .. } => {
                        self.blocks[i]
                            .as_ref()
                            .expect("block policy")
                            .log_probabilities[j]
                    }
                    Op::Power { copies, .. } => (copies.get() as f64).log2(),
                    _ => 0.,
                };
                let k = self.plan.slot(child).expect("reachable child");
                logs[k] = Some(log_add(logs[k].unwrap_or(ZERO_LOG), reach + weight));
            }
        }
        Ok(logs)
    }

    /// Two-sided adjoints of the scalar recurrence for any node in this plan.
    /// Repeated edges and shared descendants are not unrolled.
    ///
    /// # Errors
    ///
    /// Rejects a root outside the plan and all its reachable nonidentity
    /// blocks at zero scale, even if a particular one-sided derivative exists.
    /// A one-copy block is the identity and has zero scale derivative.
    pub fn scalar_adjoints(&self, root: NodeId) -> Result<ScalarAdjoints, SensitivityError> {
        self.adjoints(root, false)
    }

    fn adjoints(
        &self,
        root: NodeId,
        fixed_singleton_scales: bool,
    ) -> Result<ScalarAdjoints, SensitivityError> {
        let reach = self.reach(root)?;
        let mut heights = HashMap::new();
        let mut block_scales = HashMap::new();
        let mut placement_scales = HashMap::new();
        for (i, &id) in self.plan.node_ids().iter().enumerate() {
            let Some(w) = reach[i] else { continue };
            heights.insert(id, LogMagnitude(w));
            let view = self.plan.arena().node(id)?;
            match view.op {
                Op::Diagonal { cardinality } if cardinality.get() > 1 => {
                    let slope = f64::from(cardinality.get()).log2();
                    merge_log(&mut placement_scales, view.placement, w + slope.log2());
                }
                Op::BlockSum { terms } => {
                    let block = self.blocks[i].as_ref().expect("block policy");
                    if block.scale == 0. && !is_identity(terms) {
                        if fixed_singleton_scales
                            && self.plan.arena().placement_sites(view.placement)?.len() == 1
                        {
                            // Every child is also a singleton with height
                            // identically zero under coordinate movement.
                            continue;
                        }
                        return Err(SensitivityError::ZeroScaleBlock(id));
                    }
                    let derivative = w + block.entropy_log;
                    block_scales.insert(id, LogMagnitude(derivative));
                    if !is_identity(terms) {
                        merge_log(&mut placement_scales, view.placement, derivative);
                    }
                }
                _ => {}
            }
        }
        Ok(ScalarAdjoints {
            heights,
            block_scales,
            placement_scales,
        })
    }

    /// Evaluate the selected source node's optimal policy at a corresponding
    /// node in a target snapshot. Supported on zero-scale blocks with the
    /// canonical count-weighted policy; this does not imply differentiability.
    ///
    /// Matching checks a bijection of the two rooted DAGs, not raw arena IDs
    /// or insertion order. Children and block terms must correspond in
    /// declaration order, with the same operation, counts, graph sharing and
    /// sets of stable site ordinals. The caller must preserve the identity of
    /// each site ordinal under movement; numeric coordinates are not compared.
    /// Unreachable nodes and placements do not participate.
    ///
    /// # Errors
    ///
    /// Rejects roots outside either plan, different rooted topologies, and
    /// unrepresentable logarithmic loss.
    pub fn retarget(
        &self,
        source_root: NodeId,
        target: &ExpressionSensitivity<'_, '_>,
        target_root: NodeId,
    ) -> Result<FrozenPolicyTransfer, SensitivityError> {
        let correspondence =
            matching::match_nodes(self.plan, source_root, target.plan, target_root)?;
        let reaches = self.reach(source_root)?;
        let (mut frozen, mut regret) = (ZERO_LOG, ZERO_LOG);
        let mut reach = HashMap::new();
        let mut local_slack = HashMap::new();
        for (i, &id) in self.plan.node_ids().iter().enumerate() {
            let Some(w) = reaches[i] else { continue };
            let j = correspondence[i].expect("checked rooted correspondence");
            let dest_id = target.plan.node_ids()[j];
            reach.insert(id, LogMagnitude(w));
            match target.plan.arena().node(dest_id)?.op {
                Op::Unit | Op::Diagonal { .. } => {
                    frozen = log_add(frozen, w + target.heights[j].log2());
                }
                Op::BlockSum { terms } => {
                    let source = self.blocks[i].as_ref().expect("source policy");
                    let dest = target.blocks[j].as_ref().expect("target policy");
                    frozen = log_add(frozen, w + source.entropy_log + dest.scale.log2());
                    let inputs = block_inputs(target.plan, terms, &target.heights);
                    let local = relative_slack(source, dest, &inputs)
                        .ok_or(SensitivityError::Unrepresentable(dest_id))?;
                    local_slack.insert(id, LogMagnitude(local));
                    regret = log_add(regret, w + local);
                }
                _ => {}
            }
        }
        if frozen == f64::INFINITY || regret == f64::INFINITY {
            return Err(SensitivityError::Unrepresentable(target_root));
        }
        Ok(FrozenPolicyTransfer {
            target_height: target.height(target_root).expect("checked root"),
            frozen_height: LogMagnitude(frozen),
            regret: LogMagnitude(regret),
            reach,
            local_slack,
        })
    }
}

#[path = "sensitivity/matching.rs"]
mod matching;

#[path = "sensitivity/coordinates.rs"]
mod coordinates;
pub use coordinates::{CoordinateGradient, CoordinateSensitivityError};
