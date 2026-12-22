//! Execute a labeled tensor network without densifying its operands.
use std::{borrow::Cow, fmt};

use crate::{
    explicit::{
        ContractionError, Error as TensorError, ExecutionBudget, Limits, Resource, SparseTensor,
    },
    network_plan::{NetworkIndex, NetworkPlan, NetworkPlanError, NetworkPlanLimits},
};

use super::{bind_extents, canonical_permutation, checked_plan, paired_axes};

/// A borrowed canonical COO tensor whose labels are in physical axis order.
#[derive(Clone, Copy, Debug)]
pub struct LabeledSparseTensor<'a> {
    pub labels: &'a [usize],
    pub tensor: &'a SparseTensor,
}

/// Sparse execution uses the same schedule representation as dense execution.
/// Greedy selection uses shapes, not sparse support, and is not an optimizer
/// for sparse work or storage.
pub use super::DenseNetworkOrder as SparseNetworkOrder;

/// Separate limits for symbolic planning and actual sparse execution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SparseNetworkLimits {
    pub planning: NetworkPlanLimits,
    /// Order and stored entry/join-buffer limits per shape or buffer.
    /// Requested bytes and logical work are cumulative over binding,
    /// every sparse join, and the final sparse permutation. Ambient dense
    /// counts do not consume this budget. Borrowed input data is not charged
    /// as allocated bytes; planner metadata has its own planning limits.
    pub execution: Limits,
}

/// A complete canonical COO result with axes in `plan.output_labels` order.
#[derive(Debug, Eq, PartialEq)]
pub struct SparseNetworkExecution {
    pub tensor: SparseTensor,
    /// Verified schedule and its *dense-model* estimates, not sparse counts.
    pub plan: NetworkPlan,
    /// Actual matched pairs of stored coefficients emitted by all joins,
    /// including products that subsequently cancel.
    pub joined_products: usize,
    /// Cumulative logical execution credits, not elapsed time.
    pub execution_work: usize,
    /// Cumulative requested execution element bytes, not resident memory.
    pub requested_bytes: usize,
}

/// Failure to bind, plan or execute the entire sparse network.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseNetworkError {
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
    PlanMismatch,
    /// The COO shape cannot encode an ambient linear offset in `usize`.
    ShapeOverflow {
        step: usize,
        ambient_entries: u128,
    },
    Storage(TensorError),
    Contraction {
        step: usize,
        error: ContractionError,
    },
}

impl From<NetworkPlanError> for SparseNetworkError {
    fn from(error: NetworkPlanError) -> Self {
        Self::Planning(error)
    }
}

impl From<TensorError> for SparseNetworkError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}

impl fmt::Display for SparseNetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Planning(error) => write!(f, "sparse network planning: {error}"),
            Self::Storage(error) => write!(f, "sparse network execution: {error}"),
            Self::Contraction { step, error } => {
                write!(f, "sparse network contraction {step}: {error}")
            }
            _ => write!(f, "invalid sparse network execution: {self:?}"),
        }
    }
}

impl std::error::Error for SparseNetworkError {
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
    Borrowed(&'a SparseTensor),
    Owned(SparseTensor),
}

impl TensorValue<'_> {
    fn get(&self) -> &SparseTensor {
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

/// Plan or replay, validate every binding, and execute the sparse network.
///
/// Every shared label is summed once. Disconnected components use sparse
/// outer products; scalars carry no labels. The final open axes are sorted
/// by label, and explicit zeros are omitted. Only matched nonzero entries
/// are joined, but their Cartesian join can still exceed the budget. Every
/// materialized intermediate coefficient must fit `i64`. No error returns
/// partial results.
///
/// The symbolic planner may reject unrepresentable dense-model estimates.
/// A successful estimate does not enforce a dense cost limit on execution:
/// only actual COO shapes, budgets and joins determine admission.
pub fn execute_sparse_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledSparseTensor<'_>],
    order: SparseNetworkOrder<'_>,
    limits: SparseNetworkLimits,
) -> Result<SparseNetworkExecution, SparseNetworkError> {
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
            return Err(SparseNetworkError::AxisCountMismatch {
                tensor,
                labels: input.labels.len(),
                axes: rank,
            });
        }
        budget.order(rank)?;
        budget.entries(input.tensor.entries().len())?;
        labels.push(input.labels);
    }
    let plan = checked_plan(
        indices,
        &labels,
        order,
        limits.planning,
        &mut budget,
        SparseNetworkError::PlanMismatch,
    )?;
    bind_extents(
        indices,
        inputs
            .iter()
            .map(|i| (i.labels, i.tensor.shape().extents())),
        &mut budget,
        SparseNetworkError::PlanMismatch,
        |tensor, axis, label, expected, actual| SparseNetworkError::AxisExtentMismatch {
            tensor,
            axis,
            label,
            expected,
            actual,
        },
    )?;
    budget.work(plan.steps.len())?;
    for (step, report) in plan.steps.iter().enumerate() {
        if usize::try_from(report.output_entries).is_err() {
            return Err(SparseNetworkError::ShapeOverflow {
                step,
                ambient_entries: report.output_entries,
            });
        }
    }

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
    let mut joined_products = 0usize;
    for (i, step) in plan.steps.iter().enumerate() {
        let left = live[step.pair.left]
            .take()
            .ok_or(SparseNetworkError::PlanMismatch)?;
        let right = live[step.pair.right]
            .take()
            .ok_or(SparseNetworkError::PlanMismatch)?;
        let (pairs, output_labels) = paired_axes(&left.labels, &right.labels, &mut budget)?;
        let (tensor, count) = left
            .tensor
            .get()
            .contract_budgeted(right.tensor.get(), &pairs, &mut budget)
            .map_err(|error| SparseNetworkError::Contraction { step: i, error })?;
        if tensor.shape().volume() as u128 != step.output_entries {
            return Err(SparseNetworkError::PlanMismatch);
        }
        // Every counted product has already consumed cumulative work credits.
        joined_products = joined_products
            .checked_add(count)
            .ok_or(TensorError::LimitExceeded(Resource::Work))?;
        live.push(Some(Operand {
            labels: Cow::Owned(output_labels),
            tensor: TensorValue::Owned(tensor),
        }));
    }

    let result = live
        .pop()
        .flatten()
        .ok_or(SparseNetworkError::PlanMismatch)?;
    budget.work(result.labels.len())?;
    let tensor = match result.tensor {
        TensorValue::Owned(tensor) if result.labels.as_ref() == plan.output_labels => tensor,
        tensor => {
            let permutation = canonical_permutation(
                &result.labels,
                &plan.output_labels,
                &mut budget,
                SparseNetworkError::PlanMismatch,
            )?;
            tensor
                .get()
                .permute_axes_budgeted(&permutation, &mut budget)?
        }
    };
    let (requested_bytes, execution_work) = budget.usage();
    Ok(SparseNetworkExecution {
        tensor,
        plan,
        joined_products,
        execution_work,
        requested_bytes,
    })
}
