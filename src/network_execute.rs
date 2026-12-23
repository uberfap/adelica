//! Execute checked networks of labeled dense or sparse integral tensors.
//!
//! Both entry points use the pairwise label conventions of
//! [`crate::network_plan`] and reuse the exact contraction kernel for
//! their storage. Every materialized intermediate coefficient must fit
//! `i64`, even when another order would give a representable result.

mod big_rational;
mod prime;
mod rational;
mod sparse;

pub use big_rational::{
    BigRationalNetworkError, BigRationalNetworkExecution, LabeledBigRationalTensor,
    execute_big_rational_dense_network, execute_big_rational_sparse_network,
};

pub use prime::{
    LabeledPrimeTensor, PrimeNetworkError, PrimeNetworkExecution, execute_prime_dense_network,
    execute_prime_sparse_network,
};

pub use rational::{
    LabeledRationalTensor, RationalNetworkError, RationalNetworkExecution,
    execute_rational_dense_network, execute_rational_sparse_network,
};

pub use sparse::{
    LabeledSparseTensor, SparseNetworkError, SparseNetworkExecution, SparseNetworkLimits,
    SparseNetworkOrder, execute_sparse_network,
};

use std::{borrow::Cow, fmt};

use crate::{
    explicit::{
        ContractionError, DenseTensor, Error as TensorError, ExecutionBudget, Limits, Resource,
    },
    network_plan::{
        NetworkIndex, NetworkPair, NetworkPlan, NetworkPlanError, NetworkPlanLimits,
        plan_tensor_network, replay_tensor_network,
    },
};

/// A borrowed tensor whose labels are listed in physical axis order.
#[derive(Clone, Copy, Debug)]
pub struct LabeledDenseTensor<'a> {
    pub labels: &'a [usize],
    pub tensor: &'a DenseTensor,
}

/// How to choose the pairwise schedule.
#[derive(Clone, Copy, Debug)]
pub enum DenseNetworkOrder<'a> {
    /// Use the deterministic, non-optimal greedy planner.
    Greedy,
    /// Replay these pairs. Inputs are IDs `0..n`; step `i` creates ID `n+i`.
    Schedule(&'a [NetworkPair]),
    /// Replay a saved plan and verify its steps, counts and output labels.
    ///
    /// The original planner's `work_used` is diagnostic only; the new report
    /// records replay work instead. No supplied metric is trusted.
    Plan(&'a NetworkPlan),
}

/// Separate admission bounds for shape planning and actual computation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseNetworkLimits {
    pub planning: NetworkPlanLimits,
    /// Cumulative explicit logical work and requested element bytes across
    /// executor bookkeeping, all contractions and final reordering. The
    /// order and entry limits are bounds on individual tensor shapes;
    /// borrowed input buffers are not charged as allocations. Planner
    /// allocations are governed separately by `planning`.
    pub execution: Limits,
    /// Preflight limit for the sum of dense scalar multiplications and
    /// additions in the full verified schedule. This is not a timing or
    /// resident-memory limit.
    pub max_scalar_operations: u128,
}

impl Default for DenseNetworkLimits {
    fn default() -> Self {
        Self {
            planning: NetworkPlanLimits::default(),
            execution: Limits::default(),
            max_scalar_operations: 20_000_000,
        }
    }
}

/// A complete tensor with axes in ascending order of `plan.output_labels`.
#[derive(Debug, Eq, PartialEq)]
pub struct DenseNetworkExecution {
    pub tensor: DenseTensor,
    pub plan: NetworkPlan,
    /// Logical credits charged by the shared execution budget.
    pub execution_work: usize,
    /// Cumulative requested element bytes, not peak resident memory.
    pub requested_bytes: usize,
}

/// Failure to bind, plan or execute the entire network. No output is returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseNetworkError {
    Planning(NetworkPlanError),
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
    /// A replayed report differs from the submitted plan.
    PlanMismatch,
    ScalarOperationLimit {
        limit: u128,
        /// None means even the operation total does not fit `u128`.
        required: Option<u128>,
    },
    Storage(TensorError),
    Contraction {
        step: usize,
        error: ContractionError,
    },
}

impl From<NetworkPlanError> for DenseNetworkError {
    fn from(error: NetworkPlanError) -> Self {
        Self::Planning(error)
    }
}

impl From<TensorError> for DenseNetworkError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}

impl fmt::Display for DenseNetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Planning(error) => write!(f, "network planning: {error}"),
            Self::Storage(error) => write!(f, "network execution: {error}"),
            Self::Contraction { step, error } => write!(f, "network contraction {step}: {error}"),
            _ => write!(f, "invalid dense network execution: {self:?}"),
        }
    }
}

impl std::error::Error for DenseNetworkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Planning(error) => Some(error),
            Self::Storage(error) => Some(error),
            Self::Contraction { error, .. } => Some(error),
            _ => None,
        }
    }
}

enum TensorValue<'a> {
    Borrowed(&'a DenseTensor),
    Owned(DenseTensor),
}

impl TensorValue<'_> {
    fn get(&self) -> &DenseTensor {
        match self {
            Self::Borrowed(tensor) => tensor,
            Self::Owned(tensor) => tensor,
        }
    }
}

struct Operand<'a> {
    labels: Cow<'a, [usize]>,
    tensor: TensorValue<'a>,
}

/// Plan or replay, validate every binding, and then execute the dense network.
///
/// Every shared label is summed exactly once. Disconnected components use
/// outer products; scalars have no axes. The output axes are in ascending
/// label order, independent of the order of the input axes or operands.
/// Shape, schedule and total scalar-operation checks precede any contraction.
/// Each dense kernel checks the remaining cumulative budget before entering
/// its coefficient loop. A later failure never returns a partial result.
pub fn execute_dense_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledDenseTensor<'_>],
    order: DenseNetworkOrder<'_>,
    limits: DenseNetworkLimits,
) -> Result<DenseNetworkExecution, DenseNetworkError> {
    let n = inputs.len();
    if n > limits.planning.max_tensors {
        return Err(NetworkPlanError::TooManyTensors {
            count: n,
            limit: limits.planning.max_tensors,
        }
        .into());
    }
    let mut budget = ExecutionBudget::new(limits.execution);
    let mut labels = budget.reserve(n)?;
    budget.work(n)?;
    for (tensor, input) in inputs.iter().enumerate() {
        let rank = input.tensor.shape().extents().len();
        if input.labels.len() != rank {
            return Err(DenseNetworkError::AxisCountMismatch {
                tensor,
                labels: input.labels.len(),
                axes: rank,
            });
        }
        budget.order(rank)?;
        labels.push(input.labels);
    }
    let plan = checked_plan(
        indices,
        &labels,
        order,
        limits.planning,
        &mut budget,
        DenseNetworkError::PlanMismatch,
    )?;
    bind_extents(
        indices,
        inputs
            .iter()
            .map(|i| (i.labels, i.tensor.shape().extents())),
        &mut budget,
        DenseNetworkError::PlanMismatch,
        |tensor, axis, label, expected, actual| DenseNetworkError::AxisExtentMismatch {
            tensor,
            axis,
            label,
            expected,
            actual,
        },
    )?;

    let scalar_ops = plan.cost.multiplications.checked_add(plan.cost.additions);
    if !scalar_ops.is_some_and(|count| count <= limits.max_scalar_operations) {
        return Err(DenseNetworkError::ScalarOperationLimit {
            limit: limits.max_scalar_operations,
            required: scalar_ops,
        });
    }
    let peak = usize::try_from(plan.cost.peak_tensor_entries)
        .map_err(|_| TensorError::LimitExceeded(Resource::Entries))?;
    budget.entries(peak)?;

    let slots = n
        .checked_add(plan.steps.len())
        .ok_or(TensorError::LimitExceeded(Resource::Bytes))?;
    let mut live = budget.reserve(slots)?;
    budget.work(slots)?;
    live.extend(inputs.iter().map(|input| {
        Some(Operand {
            labels: Cow::Borrowed(input.labels),
            tensor: TensorValue::Borrowed(input.tensor),
        })
    }));
    for (i, step) in plan.steps.iter().enumerate() {
        let left = live[step.pair.left]
            .take()
            .ok_or(DenseNetworkError::PlanMismatch)?;
        let right = live[step.pair.right]
            .take()
            .ok_or(DenseNetworkError::PlanMismatch)?;
        let (pairs, output_labels) = paired_axes(&left.labels, &right.labels, &mut budget)?;
        let tensor = left
            .tensor
            .get()
            .contract_budgeted(right.tensor.get(), &pairs, &mut budget)
            .map_err(|error| DenseNetworkError::Contraction { step: i, error })?;
        if tensor.shape().volume() as u128 != step.output_entries {
            return Err(DenseNetworkError::PlanMismatch);
        }
        live.push(Some(Operand {
            labels: Cow::Owned(output_labels),
            tensor: TensorValue::Owned(tensor),
        }));
    }

    let result = live
        .pop()
        .flatten()
        .ok_or(DenseNetworkError::PlanMismatch)?;
    budget.work(result.labels.len())?;
    let tensor = match result.tensor {
        TensorValue::Owned(tensor) if result.labels.as_ref() == plan.output_labels => tensor,
        tensor => reorder(
            tensor.get(),
            &result.labels,
            &plan.output_labels,
            &mut budget,
        )?,
    };
    let (requested_bytes, execution_work) = budget.usage();
    Ok(DenseNetworkExecution {
        tensor,
        plan,
        execution_work,
        requested_bytes,
    })
}

fn checked_plan<E: From<NetworkPlanError> + From<TensorError>>(
    indices: &[NetworkIndex],
    labels: &[&[usize]],
    order: DenseNetworkOrder<'_>,
    limits: NetworkPlanLimits,
    budget: &mut ExecutionBudget,
    mismatch: E,
) -> Result<NetworkPlan, E> {
    match order {
        DenseNetworkOrder::Greedy => Ok(plan_tensor_network(indices, labels, limits)?),
        DenseNetworkOrder::Schedule(pairs) => {
            Ok(replay_tensor_network(indices, labels, pairs, limits)?)
        }
        DenseNetworkOrder::Plan(original) => {
            if labels.is_empty() {
                return Err(NetworkPlanError::EmptyNetwork.into());
            }
            let expected = labels.len() - 1;
            if original.steps.len() != expected {
                return Err(NetworkPlanError::IncorrectStepCount {
                    count: original.steps.len(),
                    expected,
                }
                .into());
            }
            let mut pairs = budget.reserve(expected)?;
            budget.work(expected)?;
            pairs.extend(original.steps.iter().map(|step| step.pair));
            let checked = replay_tensor_network(indices, labels, &pairs, limits)?;
            if checked.steps != original.steps
                || checked.output_labels != original.output_labels
                || checked.output_entries != original.output_entries
                || checked.cost != original.cost
            {
                return Err(mismatch);
            }
            Ok(checked)
        }
    }
}

fn bind_extents<'a, E: From<TensorError> + Copy>(
    indices: &[NetworkIndex],
    inputs: impl Iterator<Item = (&'a [usize], &'a [usize])>,
    budget: &mut ExecutionBudget,
    mismatch: E,
    wrong_extent: impl Fn(usize, usize, usize, u64, usize) -> E,
) -> Result<(), E> {
    budget.sort_work(indices.len())?;
    let mut sorted = budget.copy(indices)?;
    sorted.sort_unstable_by_key(|i| i.label);
    let lookup = (usize::BITS - sorted.len().leading_zeros()) as usize + 1;
    for (tensor, (labels, extents)) in inputs.enumerate() {
        budget.loop_work(labels.len(), lookup)?;
        for (axis, (&label, &actual)) in labels.iter().zip(extents).enumerate() {
            // The planner has already validated declarations and topology.
            let i = sorted
                .binary_search_by_key(&label, |index| index.label)
                .map_err(|_| mismatch)?;
            let expected = sorted[i].cardinality;
            if u64::try_from(actual).ok() != Some(expected) {
                return Err(wrong_extent(tensor, axis, label, expected, actual));
            }
        }
    }
    Ok(())
}

type AxisPairs = Vec<(usize, usize)>;

fn paired_axes(
    left: &[usize],
    right: &[usize],
    budget: &mut ExecutionBudget,
) -> Result<(AxisPairs, Vec<usize>), TensorError> {
    budget.loop_work(left.len(), right.len().saturating_add(1))?;
    let mut pairs = budget.reserve(left.len().min(right.len()))?;
    for (i, &label) in left.iter().enumerate() {
        if let Some(j) = right.iter().position(|&r| r == label) {
            pairs.push((i, j));
        }
    }
    let left_free = left.len() - pairs.len();
    let right_free = right.len() - pairs.len();
    let order = left_free
        .checked_add(right_free)
        .ok_or(TensorError::LimitExceeded(Resource::Order))?;
    budget.order(order)?;
    let checked = left
        .len()
        .checked_add(right.len())
        .ok_or(TensorError::LimitExceeded(Resource::Work))?;
    budget.loop_work(checked, pairs.len().saturating_add(1))?;

    // The explicit kernel outputs left free axes first, then right free axes.
    let mut labels = budget.reserve(order)?;
    labels.extend(
        left.iter()
            .copied()
            .enumerate()
            .filter_map(|(i, label)| (!pairs.iter().any(|&(p, _)| p == i)).then_some(label)),
    );
    labels.extend(
        right
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(j, label)| (!pairs.iter().any(|&(_, p)| p == j)).then_some(label)),
    );
    Ok((pairs, labels))
}

fn canonical_permutation<E: From<TensorError> + Copy>(
    current: &[usize],
    sorted: &[usize],
    budget: &mut ExecutionBudget,
    mismatch: E,
) -> Result<Vec<usize>, E> {
    budget.loop_work(sorted.len(), current.len().saturating_add(1))?;
    let mut permutation = budget.reserve(sorted.len())?;
    for label in sorted {
        let axis = current
            .iter()
            .position(|other| other == label)
            .ok_or(mismatch)?;
        permutation.push(axis);
    }
    Ok(permutation)
}

fn reorder(
    tensor: &DenseTensor,
    current: &[usize],
    sorted: &[usize],
    budget: &mut ExecutionBudget,
) -> Result<DenseTensor, DenseNetworkError> {
    let permutation =
        canonical_permutation(current, sorted, budget, DenseNetworkError::PlanMismatch)?;
    Ok(tensor.permute_axes_budgeted(&permutation, budget)?)
}
