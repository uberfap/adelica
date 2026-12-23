//! Exact opt-in network execution on bounded arbitrary-precision rational coefficients.

use std::{borrow::Cow, error, fmt};

use super::{
    DenseNetworkLimits, DenseNetworkOrder, SparseNetworkLimits, SparseNetworkOrder, bind_extents,
    canonical_permutation, checked_plan, paired_axes,
};
use crate::{
    bigint::BigIntBudget,
    explicit::{
        Error as TensorError, ExecutionBudget, Resource, Shape,
        big_rational_tensor::{
            BigRationalDenseTensor, BigRationalSparseTensor, BigRationalTensorError,
        },
    },
    network_plan::{NetworkIndex, NetworkPlan, NetworkPlanError, NetworkPlanLimits},
};

/// A borrowed rational tensor with labels in physical axis order.
#[derive(Debug)]
pub struct LabeledBigRationalTensor<'a, T> {
    /// One index label per tensor axis.
    pub labels: &'a [usize],
    /// Checked input storage, dense or sparse.
    pub tensor: &'a T,
}

/// A completed exact rational network, with output axes in plan label order.
#[derive(Debug, Eq, PartialEq)]
pub struct BigRationalNetworkExecution<T> {
    /// The reduced rational output.
    pub tensor: T,
    /// Verified schedule, with dense-model cost estimates even for sparse inputs.
    pub plan: NetworkPlan,
    /// Actual number of coefficient products. Sparse counts include cancellations.
    pub multiplied_pairs: u128,
    /// Cumulative logical execution credits, not elapsed time.
    pub execution_work: usize,
    /// Cumulative requested buffer bytes, not peak resident memory.
    pub requested_bytes: usize,
    /// Integer logical work consumed by this call, excluding prior budget use.
    pub arithmetic_work: u64,
    /// Integer allocation bytes charged by this call, excluding prior use.
    pub arithmetic_requested_bytes: usize,
}

/// Failure to complete a rational tensor network; no partial output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BigRationalNetworkError {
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
        error: BigRationalTensorError,
    },
    /// A borrowed input failed admission in the current arithmetic/metadata budget.
    InputAdmission {
        tensor: usize,
        error: BigRationalTensorError,
    },
    /// Final axis ordering or a single-input copy failed.
    Reorder(BigRationalTensorError),
}

impl From<NetworkPlanError> for BigRationalNetworkError {
    fn from(error: NetworkPlanError) -> Self {
        Self::Planning(error)
    }
}
impl From<TensorError> for BigRationalNetworkError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}
impl fmt::Display for BigRationalNetworkError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Planning(error) => write!(out, "arbitrary-precision network planning: {error}"),
            Self::Storage(error) => write!(out, "arbitrary-precision network storage: {error}"),
            Self::Contraction { step, error } => {
                write!(
                    out,
                    "arbitrary-precision network contraction {step}: {error}"
                )
            }
            Self::InputAdmission { tensor, error } => {
                write!(out, "arbitrary-precision network input {tensor}: {error}")
            }
            Self::Reorder(error) => write!(out, "arbitrary-precision network output: {error}"),
            _ => write!(out, "arbitrary-precision network execution: {self:?}"),
        }
    }
}
impl error::Error for BigRationalNetworkError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Planning(error) => Some(error),
            Self::Storage(error) => Some(error),
            Self::Contraction { error, .. }
            | Self::InputAdmission { error, .. }
            | Self::Reorder(error) => Some(error),
            _ => None,
        }
    }
}

/// Plan or replay, then execute dense arbitrary-precision rational tensors.
///
/// Output axes are in the verified plan's output-label order. An empty axis list denotes a
/// scalar. The verified dense schedule obeys the scalar operation cap, and
/// cumulative tensor work and requested header bytes include all materialized
/// intermediates. The caller-owned arithmetic budget accounts for every
/// limb allocation and scalar operation throughout the same execution.
pub fn execute_big_rational_dense_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledBigRationalTensor<'_, BigRationalDenseTensor>],
    order: DenseNetworkOrder<'_>,
    limits: DenseNetworkLimits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalNetworkExecution<BigRationalDenseTensor>, BigRationalNetworkError> {
    execute(
        indices,
        inputs,
        order,
        limits.planning,
        limits.execution,
        Some(limits.max_scalar_operations),
        arithmetic,
    )
}

/// Plan or replay and exactly contract sparse arbitrary-precision rationals.
///
/// Numeric execution never densifies. The planner still uses dense shape
/// estimates; each ambient result shape must fit row-major `usize` offsets.
/// Cumulative work and requested bytes cover every join and final permutation,
/// and the entry limit includes temporary matched-product buffers. All stored
/// input limbs are admitted, even for an unmatched entry. Integer work and
/// bytes are charged to the same caller-owned budget across every step.
pub fn execute_big_rational_sparse_network(
    indices: &[NetworkIndex],
    inputs: &[LabeledBigRationalTensor<'_, BigRationalSparseTensor>],
    order: SparseNetworkOrder<'_>,
    limits: SparseNetworkLimits,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalNetworkExecution<BigRationalSparseTensor>, BigRationalNetworkError> {
    execute(
        indices,
        inputs,
        order,
        limits.planning,
        limits.execution,
        None,
        arithmetic,
    )
}

trait Tensor: Sized {
    fn shape(&self) -> &Shape;
    fn stored_count(&self) -> usize;
    fn admit(
        &self,
        b: &mut ExecutionBudget,
        arithmetic: &BigIntBudget,
    ) -> Result<(), BigRationalTensorError>;
    fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        b: &mut ExecutionBudget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<(Self, usize), BigRationalTensorError>;
    fn permute(
        &self,
        order: &[usize],
        b: &mut ExecutionBudget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError>;
}

impl Tensor for BigRationalDenseTensor {
    fn shape(&self) -> &Shape {
        self.shape()
    }
    fn stored_count(&self) -> usize {
        self.entries().len()
    }
    fn admit(
        &self,
        b: &mut ExecutionBudget,
        arithmetic: &BigIntBudget,
    ) -> Result<(), BigRationalTensorError> {
        self.admit_limbs_budgeted(b, arithmetic)
    }
    fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        b: &mut ExecutionBudget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<(Self, usize), BigRationalTensorError> {
        self.contract_budgeted(right, pairs, b, arithmetic)
            .map(|p| (p, 0))
    }
    fn permute(
        &self,
        order: &[usize],
        b: &mut ExecutionBudget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        self.permute_axes_budgeted(order, b, arithmetic)
    }
}
impl Tensor for BigRationalSparseTensor {
    fn shape(&self) -> &Shape {
        self.shape()
    }
    fn stored_count(&self) -> usize {
        self.entries().len()
    }
    fn admit(
        &self,
        b: &mut ExecutionBudget,
        arithmetic: &BigIntBudget,
    ) -> Result<(), BigRationalTensorError> {
        self.admit_limbs_budgeted(b, arithmetic)
    }
    fn contract(
        &self,
        right: &Self,
        pairs: &[(usize, usize)],
        b: &mut ExecutionBudget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<(Self, usize), BigRationalTensorError> {
        self.contract_budgeted(right, pairs, b, arithmetic)
    }
    fn permute(
        &self,
        order: &[usize],
        b: &mut ExecutionBudget,
        arithmetic: &mut BigIntBudget,
    ) -> Result<Self, BigRationalTensorError> {
        self.permute_axes_budgeted(order, b, arithmetic)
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
    inputs: &[LabeledBigRationalTensor<'_, T>],
    order: DenseNetworkOrder<'_>,
    planning: NetworkPlanLimits,
    execution: crate::explicit::Limits,
    dense_max_scalar_operations: Option<u128>,
    arithmetic: &mut BigIntBudget,
) -> Result<BigRationalNetworkExecution<T>, BigRationalNetworkError> {
    let work_before = arithmetic.work_used();
    let bytes_before = arithmetic.bytes_used();
    let count = inputs.len();
    if inputs.is_empty() {
        return Err(NetworkPlanError::EmptyNetwork.into());
    }
    if count > planning.max_tensors {
        return Err(NetworkPlanError::TooManyTensors {
            count,
            limit: planning.max_tensors,
        }
        .into());
    }
    let mut budget = ExecutionBudget::new(execution);
    budget.work(count)?;
    let mut labels = budget.reserve(count)?;
    for (tensor, input) in inputs.iter().enumerate() {
        let rank = input.tensor.shape().extents().len();
        if input.labels.len() != rank {
            return Err(BigRationalNetworkError::AxisCountMismatch {
                tensor,
                labels: input.labels.len(),
                axes: rank,
            });
        }
        budget.order(rank)?;
        budget.entries(input.tensor.stored_count())?;
        input
            .tensor
            .admit(&mut budget, arithmetic)
            .map_err(|error| BigRationalNetworkError::InputAdmission { tensor, error })?;
        labels.push(input.labels);
    }
    let plan = checked_plan(
        indices,
        &labels,
        order,
        planning,
        &mut budget,
        BigRationalNetworkError::PlanMismatch,
    )?;
    bind_extents(
        indices,
        inputs
            .iter()
            .map(|x| (x.labels, x.tensor.shape().extents())),
        &mut budget,
        BigRationalNetworkError::PlanMismatch,
        |tensor, axis, label, expected, actual| BigRationalNetworkError::AxisExtentMismatch {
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
        if required.is_none_or(|count| count > limit) {
            return Err(BigRationalNetworkError::ScalarOperationLimit { limit, required });
        }
        let peak = usize::try_from(plan.cost.peak_tensor_entries)
            .map_err(|_| TensorError::LimitExceeded(Resource::Entries))?;
        budget.entries(peak)?;
        multiplied_pairs = plan.cost.multiplications;
    } else {
        budget.work(plan.steps.len())?;
        for (step, report) in plan.steps.iter().enumerate() {
            if usize::try_from(report.output_entries).is_err() {
                return Err(BigRationalNetworkError::ShapeOverflow {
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
            .ok_or(BigRationalNetworkError::PlanMismatch)?;
        let right = live[report.pair.right]
            .take()
            .ok_or(BigRationalNetworkError::PlanMismatch)?;
        let (pairs, output_labels) = paired_axes(&left.labels, &right.labels, &mut budget)?;
        let (tensor, joined) = left
            .tensor
            .get()
            .contract(right.tensor.get(), &pairs, &mut budget, arithmetic)
            .map_err(|error| BigRationalNetworkError::Contraction { step, error })?;
        if tensor.shape().volume() as u128 != report.output_entries {
            return Err(BigRationalNetworkError::PlanMismatch);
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
        .ok_or(BigRationalNetworkError::PlanMismatch)?;
    budget.work(out.labels.len())?;
    let tensor = match out.tensor {
        Value::Owned(value) if out.labels.as_ref() == plan.output_labels => value,
        value => {
            let permutation = canonical_permutation(
                &out.labels,
                &plan.output_labels,
                &mut budget,
                BigRationalNetworkError::PlanMismatch,
            )?;
            value
                .get()
                .permute(&permutation, &mut budget, arithmetic)
                .map_err(BigRationalNetworkError::Reorder)?
        }
    };
    let (requested_bytes, execution_work) = budget.usage();
    Ok(BigRationalNetworkExecution {
        tensor,
        plan,
        multiplied_pairs,
        execution_work,
        requested_bytes,
        arithmetic_work: arithmetic.work_used() - work_before,
        arithmetic_requested_bytes: arithmetic.bytes_used() - bytes_before,
    })
}
