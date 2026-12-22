//! Exact opt-in network execution on canonical prime-field residues.

use std::{borrow::Cow, error, fmt};

use super::{
    DenseNetworkLimits, DenseNetworkOrder, SparseNetworkLimits, SparseNetworkOrder, bind_extents,
    canonical_permutation, checked_plan, paired_axes,
};
use crate::{
    explicit::{
        Error as TensorError, ExecutionBudget, PrimeField, Resource, Shape,
        prime_tensor::{PrimeDenseTensor, PrimeSparseTensor, PrimeTensorError},
    },
    network_plan::{NetworkIndex, NetworkPlan, NetworkPlanError, NetworkPlanLimits},
};

/// A borrowed prime-field tensor with labels in physical axis order.
#[derive(Debug)]
pub struct LabeledPrimeTensor<'a, T> {
    /// One index label per tensor axis.
    pub labels: &'a [usize],
    /// Checked input storage, dense or sparse.
    pub tensor: &'a T,
}

/// A completed exact prime-field network, with output axes in plan label order.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeNetworkExecution<T> {
    /// The output over the same field as all inputs.
    pub tensor: T,
    /// Verified schedule, with dense-model cost estimates even for sparse inputs.
    pub plan: NetworkPlan,
    /// Actual number of coefficient products. Sparse counts include cancellations.
    pub multiplied_pairs: u128,
    /// Cumulative logical execution credits, not elapsed time.
    pub execution_work: usize,
    /// Cumulative requested buffer bytes, not peak resident memory.
    pub requested_bytes: usize,
}

/// Failure to complete a prime-field tensor network; no partial output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PrimeNetworkError {
    /// A declaration, topology, or schedule was invalid or over budget.
    Planning(NetworkPlanError),
    /// The operand's physical rank differs from its number of labels.
    AxisCountMismatch {
        tensor: usize,
        labels: usize,
        axes: usize,
    },
    /// A physical extent differs from the checked declaration.
    AxisExtentMismatch {
        tensor: usize,
        axis: usize,
        label: usize,
        expected: u64,
        actual: usize,
    },
    /// The named input does not use the first input's field.
    FieldMismatch {
        tensor: usize,
        expected: PrimeField,
        actual: PrimeField,
    },
    /// The saved plan failed exact replay of its claims.
    PlanMismatch,
    /// An ambient COO shape does not fit a machine-sized linear offset.
    ShapeOverflow { step: usize, ambient_entries: u128 },
    /// Dense schedule operations exceed the preflight cap.
    ScalarOperationLimit { limit: u128, required: Option<u128> },
    /// Storage/indexing or cumulative budget error.
    Storage(TensorError),
    /// A paired contraction failed in the verified schedule.
    Contraction {
        step: usize,
        error: PrimeTensorError,
    },
}

impl From<NetworkPlanError> for PrimeNetworkError {
    fn from(error: NetworkPlanError) -> Self {
        Self::Planning(error)
    }
}
impl From<TensorError> for PrimeNetworkError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}
impl fmt::Display for PrimeNetworkError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Planning(error) => write!(out, "prime network planning: {error}"),
            Self::Storage(error) => write!(out, "prime network storage: {error}"),
            Self::Contraction { step, error } => {
                write!(out, "prime network contraction {step}: {error}")
            }
            _ => write!(out, "prime network execution: {self:?}"),
        }
    }
}
impl error::Error for PrimeNetworkError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Planning(error) => Some(error),
            Self::Storage(error) => Some(error),
            Self::Contraction { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Plan or replay, then execute a network of dense tensors in one prime field.
///
/// Output axes are in ascending label order. An empty axis list denotes a
/// scalar. The verified dense schedule obeys the scalar operation cap, and
/// cumulative work and requested bytes include all materialized intermediates.
pub fn execute_prime_dense_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledPrimeTensor<'_, PrimeDenseTensor>],
    order: DenseNetworkOrder<'_>,
    limits: DenseNetworkLimits,
) -> Result<PrimeNetworkExecution<PrimeDenseTensor>, PrimeNetworkError> {
    execute(
        indices,
        inputs,
        order,
        limits.planning,
        limits.execution,
        Some(limits.max_scalar_operations),
    )
}

/// Plan or replay and exactly contract a sparse prime-field network.
///
/// Numeric execution never densifies. The planner still uses dense shape
/// estimates; each ambient result shape must fit row-major `usize` offsets.
/// Cumulative work and requested bytes cover every join and final permutation,
/// and the entry limit includes temporary matched-product buffers.
pub fn execute_prime_sparse_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledPrimeTensor<'_, PrimeSparseTensor>],
    order: SparseNetworkOrder<'_>,
    limits: SparseNetworkLimits,
) -> Result<PrimeNetworkExecution<PrimeSparseTensor>, PrimeNetworkError> {
    execute(
        indices,
        inputs,
        order,
        limits.planning,
        limits.execution,
        None,
    )
}

trait Tensor: Sized {
    fn shape(&self) -> &Shape;
    fn field(&self) -> PrimeField;
    fn stored_count(&self) -> usize;
    fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        b: &mut ExecutionBudget,
    ) -> Result<(Self, usize), PrimeTensorError>;
    fn permute(&self, order: &[usize], b: &mut ExecutionBudget) -> Result<Self, TensorError>;
}

impl Tensor for PrimeDenseTensor {
    fn shape(&self) -> &Shape {
        self.shape()
    }
    fn field(&self) -> PrimeField {
        self.field()
    }
    fn stored_count(&self) -> usize {
        self.entries().len()
    }
    fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        b: &mut ExecutionBudget,
    ) -> Result<(Self, usize), PrimeTensorError> {
        self.contract_budgeted(right, pairs, b).map(|p| (p, 0))
    }
    fn permute(&self, order: &[usize], b: &mut ExecutionBudget) -> Result<Self, TensorError> {
        self.permute_axes_budgeted(order, b)
    }
}
impl Tensor for PrimeSparseTensor {
    fn shape(&self) -> &Shape {
        self.shape()
    }
    fn field(&self) -> PrimeField {
        self.field()
    }
    fn stored_count(&self) -> usize {
        self.entries().len()
    }
    fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        b: &mut ExecutionBudget,
    ) -> Result<(Self, usize), PrimeTensorError> {
        self.contract_budgeted(right, pairs, b)
    }
    fn permute(&self, order: &[usize], b: &mut ExecutionBudget) -> Result<Self, TensorError> {
        self.permute_axes_budgeted(order, b)
    }
}

enum Value<'a, T> {
    Borrowed(&'a T),
    Owned(T),
}
impl<T> Value<'_, T> {
    fn get(&self) -> &T {
        match self {
            Self::Borrowed(tensor) => tensor,
            Self::Owned(tensor) => tensor,
        }
    }
}

struct Operand<'a, T> {
    labels: Cow<'a, [usize]>,
    tensor: Value<'a, T>,
}

fn execute<T: Tensor>(
    indices: &[NetworkIndex],
    inputs: &[LabeledPrimeTensor<'_, T>],
    order: DenseNetworkOrder<'_>,
    planning: NetworkPlanLimits,
    execution: crate::explicit::Limits,
    dense_max_scalar_operations: Option<u128>,
) -> Result<PrimeNetworkExecution<T>, PrimeNetworkError> {
    let count = inputs.len();
    let first = inputs.first().ok_or(NetworkPlanError::EmptyNetwork)?;
    if count > planning.max_tensors {
        return Err(NetworkPlanError::TooManyTensors {
            count,
            limit: planning.max_tensors,
        }
        .into());
    }
    let field = first.tensor.field();
    let mut budget = ExecutionBudget::new(execution);
    budget.work(count)?;
    let mut labels = budget.reserve(count)?;
    for (tensor, input) in inputs.iter().enumerate() {
        let rank = input.tensor.shape().extents().len();
        if input.labels.len() != rank {
            return Err(PrimeNetworkError::AxisCountMismatch {
                tensor,
                labels: input.labels.len(),
                axes: rank,
            });
        }
        let actual = input.tensor.field();
        if field != actual {
            return Err(PrimeNetworkError::FieldMismatch {
                tensor,
                expected: field,
                actual,
            });
        }
        budget.order(rank)?;
        budget.entries(input.tensor.stored_count())?;
        labels.push(input.labels);
    }
    let plan = checked_plan(
        indices,
        &labels,
        order,
        planning,
        &mut budget,
        PrimeNetworkError::PlanMismatch,
    )?;
    bind_extents(
        indices,
        inputs
            .iter()
            .map(|x| (x.labels, x.tensor.shape().extents())),
        &mut budget,
        PrimeNetworkError::PlanMismatch,
        |tensor, axis, label, expected, actual| PrimeNetworkError::AxisExtentMismatch {
            tensor,
            axis,
            label,
            expected,
            actual,
        },
    )?;
    let mut multiplied_pairs = 0;
    if let Some(limit) = dense_max_scalar_operations {
        let required = plan.cost.multiplications.checked_add(plan.cost.additions);
        if !required.is_some_and(|count| count <= limit) {
            return Err(PrimeNetworkError::ScalarOperationLimit { limit, required });
        }
        let peak = usize::try_from(plan.cost.peak_tensor_entries)
            .map_err(|_| TensorError::LimitExceeded(Resource::Entries))?;
        budget.entries(peak)?;
        multiplied_pairs = plan.cost.multiplications;
    } else {
        budget.work(plan.steps.len())?;
        for (step, report) in plan.steps.iter().enumerate() {
            if usize::try_from(report.output_entries).is_err() {
                return Err(PrimeNetworkError::ShapeOverflow {
                    step,
                    ambient_entries: report.output_entries,
                });
            }
        }
    }
    let slots = count
        .checked_add(plan.steps.len())
        .ok_or(TensorError::LimitExceeded(Resource::Bytes))?;
    budget.work(slots)?;
    let mut live = budget.reserve(slots)?;
    live.extend(inputs.iter().map(|input| {
        Some(Operand {
            labels: Cow::Borrowed(input.labels),
            tensor: Value::Borrowed(input.tensor),
        })
    }));
    for (step, report) in plan.steps.iter().enumerate() {
        let left = live[report.pair.left]
            .take()
            .ok_or(PrimeNetworkError::PlanMismatch)?;
        let right = live[report.pair.right]
            .take()
            .ok_or(PrimeNetworkError::PlanMismatch)?;
        let (pairs, output_labels) = paired_axes(&left.labels, &right.labels, &mut budget)?;
        let (tensor, joined) = left
            .tensor
            .get()
            .contract(right.tensor.get(), &pairs, &mut budget)
            .map_err(|error| PrimeNetworkError::Contraction { step, error })?;
        if tensor.shape().volume() as u128 != report.output_entries {
            return Err(PrimeNetworkError::PlanMismatch);
        }
        multiplied_pairs = multiplied_pairs
            .checked_add(joined as u128)
            .ok_or(TensorError::LimitExceeded(Resource::Work))?;
        live.push(Some(Operand {
            labels: Cow::Owned(output_labels),
            tensor: Value::Owned(tensor),
        }));
    }
    let out = live
        .pop()
        .flatten()
        .ok_or(PrimeNetworkError::PlanMismatch)?;
    budget.work(out.labels.len())?;
    let tensor = match out.tensor {
        Value::Owned(value) if out.labels.as_ref() == plan.output_labels => value,
        value => {
            let permutation = canonical_permutation(
                &out.labels,
                &plan.output_labels,
                &mut budget,
                PrimeNetworkError::PlanMismatch,
            )?;
            value.get().permute(&permutation, &mut budget)?
        }
    };
    let (requested_bytes, execution_work) = budget.usage();
    Ok(PrimeNetworkExecution {
        tensor,
        plan,
        multiplied_pairs,
        execution_work,
        requested_bytes,
    })
}
