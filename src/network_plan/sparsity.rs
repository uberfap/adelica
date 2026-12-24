//! Optional symbolic support-guided order for sparse integer networks.

use std::{
    cmp::Ordering,
    fmt,
    ops::Bound::{Excluded, Unbounded},
};

use crate::{
    explicit::{Error as TensorError, ExecutionBudget, Limits, Resource, SparseTensor},
    network_execute::LabeledSparseTensor,
};

use super::{
    Network, NetworkCost, NetworkIndex, NetworkPair, NetworkPlan, NetworkPlanError,
    NetworkPlanLimits, NetworkStep, NetworkWorkStage, Work,
};

/// Admission limits for a shape plan and its optional support analysis.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SparsityAwarePlanningLimits {
    /// Existing symbolic topology, operand count, label count and work caps.
    pub topology: NetworkPlanLimits,
    /// Separate support-analysis limits for order, projected entry buffers,
    /// cumulative requested allocation bytes and logical work. Shape
    /// bookkeeping in the underlying planner is governed by the topology caps.
    pub support: Limits,
}

/// A candidate count of matching stored coefficient products.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseJoinProductEstimate {
    /// Exactly counted from two original inputs' stored supports.
    ExactInputCount(u128),
    /// A conservative upper bound for a join with an unevaluated intermediate.
    UpperBound(u128),
}

impl SparseJoinProductEstimate {
    /// The count when exact, otherwise the conservative upper bound.
    pub fn upper_bound(self) -> u128 {
        match self {
            Self::ExactInputCount(value) | Self::UpperBound(value) => value,
        }
    }
}

/// Support-model diagnostics for the corresponding checked schedule step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparsePlanStepEstimate {
    /// Counts products before any coefficient summation or cancellation.
    pub joined_products: SparseJoinProductEstimate,
    /// A potentially loose upper bound, not an actual stored output count.
    pub output_support_upper_bound: u128,
}

/// An executor-compatible checked plan and a separate support model.
///
/// The schedule's built-in costs are still dense shape estimates. Exact
/// sparse execution statistics come from the sparse executor, not this plan.
#[derive(Debug, Eq, PartialEq)]
pub struct SparsityAwareNetworkPlan {
    pub plan: NetworkPlan,
    /// One estimate per plan step in the same order.
    pub support_estimates: Vec<SparsePlanStepEstimate>,
    /// Logical credits charged for support analysis, not elapsed time.
    pub support_work: usize,
    /// Cumulative requested support-analysis bytes, not resident memory.
    pub support_requested_bytes: usize,
}

/// Failure to validate or complete a support-guided plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SparsityAwarePlanningError {
    Topology(NetworkPlanError),
    Storage(TensorError),
    AxisCountMismatch {
        tensor: usize,
        labels: usize,
        axes: usize,
    },
    AxisExtentMismatch {
        tensor: usize,
        axis: usize,
        label: usize,
        expected: u64,
        actual: usize,
    },
    /// No selectable candidate avoids an unrepresentable sparse output shape.
    AmbientShapeOverflow {
        step: usize,
        pair: NetworkPair,
        entries: u128,
    },
    SupportCountOverflow,
    /// An original input already exceeds the caller's ambient shape cap.
    InputShapeCap {
        tensor: usize,
        entries: u128,
        limit: u128,
    },
    /// A greedy step had no admissible representable pair within the cap.
    /// This does not prove that no complete schedule can fit the cap.
    ShapeCapExhausted {
        step: usize,
        limit: u128,
    },
}

impl From<NetworkPlanError> for SparsityAwarePlanningError {
    fn from(error: NetworkPlanError) -> Self {
        Self::Topology(error)
    }
}

impl From<TensorError> for SparsityAwarePlanningError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}

impl fmt::Display for SparsityAwarePlanningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Topology(error) => write!(f, "sparsity-aware topology: {error}"),
            Self::Storage(error) => write!(f, "sparsity-aware support: {error}"),
            _ => write!(f, "sparsity-aware network planning: {self:?}"),
        }
    }
}

impl std::error::Error for SparsityAwarePlanningError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Topology(error) => Some(error),
            Self::Storage(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct PhysicalAxis {
    label: usize,
    extent: usize,
    stride: usize,
}

struct SupportSearch {
    original_axes: Vec<Vec<PhysicalAxis>>,
    original_pair_counts: Vec<Option<u128>>,
    support_bounds: Vec<u128>,
}

impl SupportSearch {
    fn new(
        inputs: &[LabeledSparseTensor<'_>],
        network: &Network,
        budget: &mut ExecutionBudget,
    ) -> Result<Self, SparsityAwarePlanningError> {
        let count = inputs.len();
        let slots = count
            .checked_add(count - 1)
            .ok_or(NetworkPlanError::TensorIdOverflow)?;
        let mut support_bounds = budget.reserve(slots)?;
        budget.work(slots)?;
        let mut original_axes = budget.reserve(count)?;
        for (tensor, input) in inputs.iter().enumerate() {
            let extents = input.tensor.shape().extents();
            budget.loop_work(extents.len(), 2)?;
            budget.sort_work(extents.len())?;
            let mut axes = budget.reserve(extents.len())?;
            let mut stride = 1;
            for (axis, (&label, &actual)) in input.labels.iter().zip(extents).enumerate().rev() {
                let expected = network.dimensions[&label];
                if u64::try_from(actual).ok() != Some(expected) {
                    return Err(SparsityAwarePlanningError::AxisExtentMismatch {
                        tensor,
                        axis,
                        label,
                        expected,
                        actual,
                    });
                }
                axes.push(PhysicalAxis {
                    label,
                    extent: actual,
                    stride,
                });
                // A suffix product of a checked SparseTensor shape fits usize.
                stride *= actual;
            }
            axes.sort_unstable_by_key(|axis| axis.label);
            original_axes.push(axes);
            support_bounds.push(input.tensor.entries().len() as u128);
        }
        let cache_cells = count
            .checked_mul(count)
            .ok_or(TensorError::LimitExceeded(Resource::Bytes))?;
        budget.work(cache_cells)?;
        let mut original_pair_counts = budget.reserve(cache_cells)?;
        original_pair_counts.resize(cache_cells, None);
        Ok(Self {
            original_axes,
            original_pair_counts,
            support_bounds,
        })
    }

    fn join_estimate(
        &mut self,
        inputs: &[LabeledSparseTensor<'_>],
        pair: NetworkPair,
        shares_label: bool,
        private_axis_volumes: Option<(u128, u128)>,
        budget: &mut ExecutionBudget,
    ) -> Result<SparseJoinProductEstimate, SparsityAwarePlanningError> {
        let left_count = self.support_bounds[pair.left];
        let right_count = self.support_bounds[pair.right];
        let upper = || {
            left_count
                .checked_mul(right_count)
                .ok_or(SparsityAwarePlanningError::SupportCountOverflow)
        };
        let original_count = inputs.len();
        if pair.left >= original_count || pair.right >= original_count {
            let count = if let Some((left_private, right_private)) = private_axis_volumes {
                // For a stored entry, fixing its shared coordinates leaves
                // only the other operand's private coordinates to vary.
                // The true count fits the admitted dense multiplication
                // count. A saturated L*R is still an upper bound; both
                // private-axis products fit that dense count (see choose).
                left_count
                    .saturating_mul(right_count)
                    .min(left_count.saturating_mul(right_private))
                    .min(right_count.saturating_mul(left_private))
            } else {
                upper()?
            };
            return Ok(SparseJoinProductEstimate::UpperBound(count));
        }
        if !shares_label || left_count == 0 || right_count == 0 {
            return Ok(SparseJoinProductEstimate::ExactInputCount(upper()?));
        }
        // Every original pair uses a consistent orientation and unchanged
        // physical supports. Never repeat an exact projection/sort for it.
        let cache_index = pair.left * original_count + pair.right;
        if let Some(count) = self.original_pair_counts[cache_index] {
            return Ok(SparseJoinProductEstimate::ExactInputCount(count));
        }
        let count = exact_join_count(
            inputs[pair.left].tensor,
            inputs[pair.right].tensor,
            &self.original_axes[pair.left],
            &self.original_axes[pair.right],
            budget,
        )?;
        self.original_pair_counts[cache_index] = Some(count);
        Ok(SparseJoinProductEstimate::ExactInputCount(count))
    }
}

fn projected_keys(
    tensor: &SparseTensor,
    axes: &[PhysicalAxis],
    budget: &mut ExecutionBudget,
) -> Result<Vec<usize>, TensorError> {
    let count = tensor.entries().len();
    budget.entries(count)?;
    budget.loop_work(count, axes.len().saturating_add(1))?;
    budget.sort_work(count)?;
    let mut keys = budget.reserve(count)?;
    for &(offset, _) in tensor.entries() {
        let key = axes.iter().fold(0, |key, axis| {
            // The product of shared extents divides the validated input
            // volume. This mixed-radix encoding cannot overflow usize.
            key * axis.extent + offset / axis.stride % axis.extent
        });
        keys.push(key);
    }
    keys.sort_unstable();
    Ok(keys)
}

fn exact_join_count(
    left: &SparseTensor,
    right: &SparseTensor,
    mut left_axes: &[PhysicalAxis],
    mut right_axes: &[PhysicalAxis],
    budget: &mut ExecutionBudget,
) -> Result<u128, SparsityAwarePlanningError> {
    budget.work(left_axes.len())?;
    budget.work(right_axes.len())?;
    let rank = left_axes.len().min(right_axes.len());
    let mut left_projection = budget.reserve(rank)?;
    let mut right_projection = budget.reserve(rank)?;
    while let (Some((&a, after_a)), Some((&b, after_b))) =
        (left_axes.split_first(), right_axes.split_first())
    {
        match a.label.cmp(&b.label) {
            Ordering::Less => left_axes = after_a,
            Ordering::Greater => right_axes = after_b,
            Ordering::Equal => {
                left_projection.push(a);
                right_projection.push(b);
                left_axes = after_a;
                right_axes = after_b;
            }
        }
    }
    let left_keys = projected_keys(left, &left_projection, budget)?;
    let right_keys = projected_keys(right, &right_projection, budget)?;
    budget.loop_work(left_keys.len(), 2)?;
    budget.loop_work(right_keys.len(), 2)?;
    let mut left = left_keys.as_slice();
    let mut right = right_keys.as_slice();
    let mut count = 0u128;
    while let (Some((&a, after_a)), Some((&b, after_b))) = (left.split_first(), right.split_first())
    {
        match a.cmp(&b) {
            Ordering::Less => left = after_a,
            Ordering::Greater => right = after_b,
            Ordering::Equal => {
                let left_group = 1 + after_a.iter().take_while(|&&key| key == a).count();
                let right_group = 1 + after_b.iter().take_while(|&&key| key == b).count();
                count = (left_group as u128)
                    .checked_mul(right_group as u128)
                    .and_then(|products| count.checked_add(products))
                    .ok_or(SparsityAwarePlanningError::SupportCountOverflow)?;
                left = &left[left_group..];
                right = &right[right_group..];
            }
        }
    }
    Ok(count)
}

struct Candidate {
    step: NetworkStep,
    cost: NetworkCost,
    support: SparsePlanStepEstimate,
    shares_label: bool,
}

impl Candidate {
    fn score(&self) -> (bool, u128, u128, u128, usize, usize) {
        (
            !self.shares_label,
            self.support.joined_products.upper_bound(),
            self.support.output_support_upper_bound,
            self.step.output_entries,
            self.step.pair.left,
            self.step.pair.right,
        )
    }
}

fn choose(
    network: &Network,
    search: &mut SupportSearch,
    inputs: &[LabeledSparseTensor<'_>],
    step: usize,
    shape_cap: Option<u128>,
    topology_work: &mut Work,
    budget: &mut ExecutionBudget,
) -> Result<Candidate, SparsityAwarePlanningError> {
    let result_id = inputs.len() + step;
    let mut best: Option<Candidate> = None;
    let mut unavailable = None;
    let mut capped = false;
    for (&left, a) in &network.live {
        for (&right, b) in network.live.range((Excluded(left), Unbounded)) {
            topology_work.pair(a, b, NetworkWorkStage::ProbeCandidates)?;
            budget.work(1)?;
            let pair = NetworkPair { left, right };
            let (shares_label, summed_entries) = network.summed_size(a, b);
            let Some((next, cost)) = network.estimate(a, b, pair, result_id, summed_entries) else {
                unavailable
                    .get_or_insert(NetworkPlanError::ContractionOverflow { step, pair }.into());
                continue;
            };
            if usize::try_from(next.output_entries).is_err() {
                unavailable.get_or_insert(SparsityAwarePlanningError::AmbientShapeOverflow {
                    step,
                    pair,
                    entries: next.output_entries,
                });
                continue;
            }
            if shape_cap.is_some_and(|limit| next.output_entries > limit) {
                capped = true;
                continue;
            }
            let private_axis_volumes =
                shape_cap.map(|_| (a.entries / summed_entries, b.entries / summed_entries));
            let joined_products =
                search.join_estimate(inputs, pair, shares_label, private_axis_volumes, budget)?;
            let output_support_upper_bound = joined_products.upper_bound().min(next.output_entries);
            let candidate = Candidate {
                step: next,
                cost,
                shares_label,
                support: SparsePlanStepEstimate {
                    joined_products,
                    output_support_upper_bound,
                },
            };
            if best
                .as_ref()
                .is_none_or(|old| candidate.score() < old.score())
            {
                best = Some(candidate);
            }
        }
    }
    if let Some(best) = best {
        return Ok(best);
    }
    if capped {
        return Err(SparsityAwarePlanningError::ShapeCapExhausted {
            step,
            limit: shape_cap.expect("a cap rejected a candidate"),
        });
    }
    Err(unavailable.expect("at least one live pair"))
}

/// Propose a checked contraction order guided by sparse input supports.
///
/// Between original inputs it counts matching shared-index coordinates by
/// sorting projected keys and multiplying group sizes. It never enumerates
/// matching products. For an unevaluated intermediate it uses the bound
/// min(join products, ambient output volume) on its next support size.
/// Intermediate join counts are upper bounds given by the product of the
/// two support bounds; the planner does not guess cancellation or overlap.
///
/// Among representable choices, prefer a pair sharing a label to an outer
/// product, then minimize the join count or bound, support bound, ambient
/// output size, and finally the input IDs. This is not a global optimizer.
/// It can do worse than the dimension-only planner, especially when
/// coefficients cancel. No values are multiplied and nothing is densified.
///
/// # Errors
/// Returns typed topology, binding, budget, overflow, or allocation errors.
/// No partial plan or substitute schedule is returned.
pub fn plan_sparsity_aware_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseTensor<'_>],
    limits: SparsityAwarePlanningLimits,
) -> Result<SparsityAwareNetworkPlan, SparsityAwarePlanningError> {
    run(indices, inputs, limits, None)
}

/// Propose a sparse support-guided order with an explicit cap on the ambient
/// Cartesian volume of every input, intermediate and output tensor.
///
/// This alternative keeps exact counts for joins of original inputs. For an
/// intermediate join, with support bounds `L, R` and private-axis volumes
/// `a, b` (excluding every shared axis), it uses
/// `min(L*R, L*b, R*a)`. Each stored entry has at most one matching entry per
/// choice of the other operand's private coordinates. This is a safe upper
/// bound even when coefficients cancel. It is also no larger than the dense
/// multiplication count because support bounds are at most ambient volumes.
/// The result support is bounded by the join count and output volume.
///
/// The greedy score otherwise matches [plan_sparsity_aware_network].
/// Unrepresentable shapes and candidates above the cap are skipped. The
/// algorithm does not backtrack: reaching the cap can fail even when a
/// different full schedule exists. Pass `u128::MAX` to use the tighter
/// estimates alone without an additional ambient cap. No silent fallback is performed.
/// A cap is not a bound on resident memory, joined products or execution
/// work; a planned schedule still needs ordinary execution admission.
///
/// # Errors
/// Returns typed topology, binding, shape-cap, resource or overflow errors.
/// No partial plan is returned.
pub fn plan_sparsity_aware_network_with_shape_cap(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseTensor<'_>],
    max_peak_tensor_entries: u128,
    limits: SparsityAwarePlanningLimits,
) -> Result<SparsityAwareNetworkPlan, SparsityAwarePlanningError> {
    run(indices, inputs, limits, Some(max_peak_tensor_entries))
}

fn run(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseTensor<'_>],
    limits: SparsityAwarePlanningLimits,
    shape_cap: Option<u128>,
) -> Result<SparsityAwareNetworkPlan, SparsityAwarePlanningError> {
    let count = inputs.len();
    if count > limits.topology.max_tensors {
        return Err(NetworkPlanError::TooManyTensors {
            count,
            limit: limits.topology.max_tensors,
        }
        .into());
    }
    let mut budget = ExecutionBudget::new(limits.support);
    budget.work(count)?;
    let mut labels = budget.reserve(count)?;
    for (tensor, input) in inputs.iter().enumerate() {
        let rank = input.tensor.shape().extents().len();
        if input.labels.len() != rank {
            return Err(SparsityAwarePlanningError::AxisCountMismatch {
                tensor,
                labels: input.labels.len(),
                axes: rank,
            });
        }
        budget.order(rank)?;
        budget.entries(input.tensor.entries().len())?;
        labels.push(input.labels);
    }
    let mut topology_work = Work {
        remaining: limits.topology.max_work,
    };
    let mut network = Network::prepare(indices, &labels, limits.topology, &mut topology_work)?;
    let mut search = SupportSearch::new(inputs, &network, &mut budget)?;
    if let Some(limit) = shape_cap {
        budget.work(count)?;
        for (&tensor, shape) in &network.live {
            if shape.entries > limit {
                return Err(SparsityAwarePlanningError::InputShapeCap {
                    tensor,
                    entries: shape.entries,
                    limit,
                });
            }
        }
    }
    let mut steps = budget.reserve(count - 1)?;
    let mut support_estimates = budget.reserve(count - 1)?;
    for step in 0..count - 1 {
        let next = choose(
            &network,
            &mut search,
            inputs,
            step,
            shape_cap,
            &mut topology_work,
            &mut budget,
        )?;
        network.update(next.step, next.cost, &mut topology_work)?;
        steps.push(next.step);
        support_estimates.push(next.support);
        search
            .support_bounds
            .push(next.support.output_support_upper_bound);
    }
    let (_, output) = network.live.pop_first().expect("checked nonempty network");
    let (support_requested_bytes, support_work) = budget.usage();
    Ok(SparsityAwareNetworkPlan {
        plan: NetworkPlan {
            steps,
            output_labels: output.labels,
            output_entries: output.entries,
            cost: network.cost,
            work_used: limits.topology.max_work - topology_work.remaining,
        },
        support_estimates,
        support_work,
        support_requested_bytes,
    })
}
