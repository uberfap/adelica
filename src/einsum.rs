//! Parse explicit pairwise einsum notation for the checked tensor-network APIs.
//!
//! Labels are single case-sensitive ASCII letters. An empty operand denotes
//! a scalar. The output must follow an explicit arrow, list every open label
//! exactly once, and contain no summed labels.

mod big_rational;
mod prime;
mod rational;

use std::{fmt, mem::size_of};

use crate::{
    explicit::{DenseTensor, Error as TensorError, ExecutionBudget, Resource, SparseTensor},
    network_execute::{
        BigRationalNetworkError, DenseNetworkError, DenseNetworkExecution, DenseNetworkLimits,
        DenseNetworkOrder, LabeledDenseTensor, LabeledSparseTensor, PrimeNetworkError,
        RationalNetworkError, SparseNetworkError, SparseNetworkExecution, SparseNetworkLimits,
        SparseNetworkOrder, execute_dense_network, execute_sparse_network,
    },
    network_plan::{
        NetworkIndex, NetworkPlan, NetworkPlanError, NetworkPlanLimits, NetworkWorkStage,
        plan_tensor_network,
    },
};

const ALPHABET: &[u8; 52] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const NO_ID: usize = usize::MAX;

/// Bounds on parsing and binding shapes, separate from planning and execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EinsumParseLimits {
    /// Maximum text bytes, including whitespace.
    pub max_text_bytes: usize,
    /// Maximum operand terms, including scalar terms.
    pub max_operands: usize,
    /// Maximum distinct labels; the grammar itself admits at most 52.
    pub max_labels: usize,
    /// Logical parse credits: six per text byte, two per shape and 52 fixed.
    pub max_work: usize,
}

impl Default for EinsumParseLimits {
    fn default() -> Self {
        Self {
            max_text_bytes: 4096,
            max_operands: 128,
            max_labels: ALPHABET.len(),
            max_work: 32_768,
        }
    }
}

/// A failed einsum parse, shape binding, planning, or execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EinsumError {
    TextLimit {
        bytes: usize,
        limit: usize,
    },
    OperandLimit {
        count: usize,
        limit: usize,
    },
    LabelLimit {
        limit: usize,
    },
    ParseWorkLimit,
    MissingArrow,
    MultipleArrows,
    UnsupportedEllipsis {
        offset: usize,
    },
    /// Unexpected byte at the given zero-based UTF-8 byte offset.
    UnexpectedByte {
        byte: u8,
        offset: usize,
    },
    /// Number of shape or tensor arguments did not match the notation.
    ArityMismatch {
        expected: usize,
        actual: usize,
    },
    RankMismatch {
        operand: usize,
        labels: usize,
        axes: usize,
    },
    ZeroExtent {
        operand: usize,
        axis: usize,
    },
    ShapeOverflow {
        operand: usize,
    },
    RepeatedOperandLabel {
        operand: usize,
        label: char,
    },
    Hyperedge {
        label: char,
    },
    SharedExtentMismatch {
        label: char,
        expected: u64,
        actual: u64,
    },
    DuplicateOutputLabel {
        label: char,
    },
    UnknownOutputLabel {
        label: char,
    },
    SummedOutputLabel {
        label: char,
    },
    MissingOutputLabel {
        label: char,
    },
    Storage(TensorError),
    Planning(NetworkPlanError),
    Execution(DenseNetworkError),
    SparseExecution(SparseNetworkError),
    PrimeExecution(PrimeNetworkError),
    RationalExecution(RationalNetworkError),
    BigRationalExecution(BigRationalNetworkError),
}

impl From<TensorError> for EinsumError {
    fn from(error: TensorError) -> Self {
        Self::Storage(error)
    }
}

impl From<NetworkPlanError> for EinsumError {
    fn from(error: NetworkPlanError) -> Self {
        Self::Planning(error)
    }
}

impl From<DenseNetworkError> for EinsumError {
    fn from(error: DenseNetworkError) -> Self {
        Self::Execution(error)
    }
}

impl From<SparseNetworkError> for EinsumError {
    fn from(error: SparseNetworkError) -> Self {
        Self::SparseExecution(error)
    }
}

impl From<PrimeNetworkError> for EinsumError {
    fn from(error: PrimeNetworkError) -> Self {
        Self::PrimeExecution(error)
    }
}

impl From<RationalNetworkError> for EinsumError {
    fn from(error: RationalNetworkError) -> Self {
        Self::RationalExecution(error)
    }
}

impl From<BigRationalNetworkError> for EinsumError {
    fn from(error: BigRationalNetworkError) -> Self {
        Self::BigRationalExecution(error)
    }
}

impl fmt::Display for EinsumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "einsum storage: {error}"),
            Self::Planning(error) => write!(f, "einsum planning: {error}"),
            Self::Execution(error) => write!(f, "einsum execution: {error}"),
            Self::SparseExecution(error) => write!(f, "einsum sparse execution: {error}"),
            Self::PrimeExecution(error) => write!(f, "einsum prime-field execution: {error}"),
            Self::RationalExecution(error) => write!(f, "einsum rational execution: {error}"),
            Self::BigRationalExecution(error) => {
                write!(f, "einsum arbitrary-precision rational execution: {error}")
            }
            _ => write!(f, "einsum: {self:?}"),
        }
    }
}

impl std::error::Error for EinsumError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Planning(error) => Some(error),
            Self::Execution(error) => Some(error),
            Self::SparseExecution(error) => Some(error),
            Self::PrimeExecution(error) => Some(error),
            Self::RationalExecution(error) => Some(error),
            Self::BigRationalExecution(error) => Some(error),
            _ => None,
        }
    }
}

fn reserve<T>(count: usize) -> Result<Vec<T>, EinsumError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| TensorError::AllocationFailed)?;
    Ok(result)
}

fn labels(term: &str, start: usize) -> impl Iterator<Item = Result<usize, EinsumError>> + '_ {
    term.bytes()
        .enumerate()
        .filter(|&(_, byte)| !byte.is_ascii_whitespace())
        .map(move |(offset, byte)| match byte {
            b'A'..=b'Z' => Ok(usize::from(byte - b'A')),
            b'a'..=b'z' => Ok(26 + usize::from(byte - b'a')),
            _ => Err(EinsumError::UnexpectedByte {
                byte,
                offset: start + offset,
            }),
        })
}

/// A reusable pairwise network definition bound to operand shapes.
///
/// The private representation assigns numeric IDs to open labels in their
/// requested output order, then assigns IDs to summed labels. The planner and
/// executor sort numeric output IDs, so their output axes follow the notation
/// without an extra adapter-level permutation. IDs belong to this definition.
#[derive(Debug, Eq, PartialEq)]
pub struct EinsumNetwork {
    operands: Vec<Vec<usize>>,
    indices: Vec<NetworkIndex>,
    names: Vec<u8>,
    output_len: usize,
}

impl EinsumNetwork {
    /// Parse notation and check it against operand extents in physical axis order.
    ///
    /// For example, with 2-by-3 and 3-by-4 shapes, ij,jk->ki requests matrix
    /// multiplication with the result laid out as 4 by 2. ASCII whitespace
    /// is permitted, except inside the arrow. Use an empty term for each
    /// scalar operand and an empty output for a scalar result.
    ///
    /// # Errors
    /// Rejects invalid or unsupported notation, shape mismatches, and parse
    /// limit or allocation failures. No tensor entries are read or allocated.
    pub fn parse(
        notation: &str,
        shapes: &[&[usize]],
        limits: EinsumParseLimits,
    ) -> Result<Self, EinsumError> {
        if notation.len() > limits.max_text_bytes {
            return Err(EinsumError::TextLimit {
                bytes: notation.len(),
                limit: limits.max_text_bytes,
            });
        }
        let work = notation
            .len()
            .checked_mul(6)
            .and_then(|n| shapes.len().checked_mul(2).and_then(|m| n.checked_add(m)))
            .and_then(|n| n.checked_add(ALPHABET.len()));
        if !work.is_some_and(|n| n <= limits.max_work) {
            return Err(EinsumError::ParseWorkLimit);
        }
        if let Some(offset) = notation.find("...") {
            return Err(EinsumError::UnsupportedEllipsis { offset });
        }
        let (lhs, rhs) = notation.split_once("->").ok_or(EinsumError::MissingArrow)?;
        if rhs.contains("->") {
            return Err(EinsumError::MultipleArrows);
        }
        let count = lhs.bytes().filter(|&byte| byte == b',').count() + 1;
        if count > limits.max_operands {
            return Err(EinsumError::OperandLimit {
                count,
                limit: limits.max_operands,
            });
        }
        if count != shapes.len() {
            return Err(EinsumError::ArityMismatch {
                expected: count,
                actual: shapes.len(),
            });
        }

        let mut occurrences = [0_u8; ALPHABET.len()];
        let mut dimensions = [0_u64; ALPHABET.len()];
        let mut distinct = 0;
        let mut operands = reserve(count)?;
        let mut offset = 0;
        for (operand, (term, shape)) in lhs.split(',').zip(shapes).enumerate() {
            let mut slots = [0; ALPHABET.len()];
            let mut rank = 0;
            let mut seen = 0_u64;
            for slot in labels(term, offset) {
                let slot = slot?;
                let bit = 1_u64 << slot;
                if seen & bit != 0 {
                    return Err(EinsumError::RepeatedOperandLabel {
                        operand,
                        label: char::from(ALPHABET[slot]),
                    });
                }
                seen |= bit;
                slots[rank] = slot;
                rank += 1;
            }
            offset += term.len() + 1;
            if rank != shape.len() {
                return Err(EinsumError::RankMismatch {
                    operand,
                    labels: rank,
                    axes: shape.len(),
                });
            }
            let mut volume = 1_usize;
            for (axis, (&slot, &extent)) in slots[..rank].iter().zip(*shape).enumerate() {
                if extent == 0 {
                    return Err(EinsumError::ZeroExtent { operand, axis });
                }
                volume = volume
                    .checked_mul(extent)
                    .ok_or(EinsumError::ShapeOverflow { operand })?;
                let extent =
                    u64::try_from(extent).map_err(|_| EinsumError::ShapeOverflow { operand })?;
                let label = char::from(ALPHABET[slot]);
                match occurrences[slot] {
                    0 => {
                        if distinct == limits.max_labels {
                            return Err(EinsumError::LabelLimit {
                                limit: limits.max_labels,
                            });
                        }
                        distinct += 1;
                        dimensions[slot] = extent;
                    }
                    1 if dimensions[slot] != extent => {
                        return Err(EinsumError::SharedExtentMismatch {
                            label,
                            expected: dimensions[slot],
                            actual: extent,
                        });
                    }
                    1 => {}
                    _ => return Err(EinsumError::Hyperedge { label }),
                }
                occurrences[slot] += 1;
            }
            let mut indices = reserve(rank)?;
            indices.extend_from_slice(&slots[..rank]);
            operands.push(indices);
        }

        let mut ids = [NO_ID; ALPHABET.len()];
        let mut ordered_slots = [0; ALPHABET.len()];
        let mut output_len = 0;
        for slot in labels(rhs, lhs.len() + 2) {
            let slot = slot?;
            let label = char::from(ALPHABET[slot]);
            if ids[slot] != NO_ID {
                return Err(EinsumError::DuplicateOutputLabel { label });
            }
            match occurrences[slot] {
                0 => return Err(EinsumError::UnknownOutputLabel { label }),
                2 => return Err(EinsumError::SummedOutputLabel { label }),
                _ => {}
            }
            ids[slot] = output_len;
            ordered_slots[output_len] = slot;
            output_len += 1;
        }
        let mut next = output_len;
        for (slot, &count) in occurrences.iter().enumerate() {
            match count {
                1 if ids[slot] == NO_ID => {
                    return Err(EinsumError::MissingOutputLabel {
                        label: char::from(ALPHABET[slot]),
                    });
                }
                2 => {
                    ids[slot] = next;
                    ordered_slots[next] = slot;
                    next += 1;
                }
                _ => {}
            }
        }
        for operand in &mut operands {
            for id in operand {
                *id = ids[*id];
            }
        }
        let mut indices = reserve(distinct)?;
        let mut names = reserve(distinct)?;
        for (label, &slot) in ordered_slots[..distinct].iter().enumerate() {
            indices.push(NetworkIndex {
                label,
                cardinality: dimensions[slot],
            });
            names.push(ALPHABET[slot]);
        }
        Ok(Self {
            operands,
            indices,
            names,
            output_len,
        })
    }

    /// The planner's declarations, ordered by this definition's numeric IDs.
    pub fn indices(&self) -> &[NetworkIndex] {
        &self.indices
    }

    /// Each operand's numeric IDs in that operand's physical axis order.
    pub fn operand_ids(&self) -> impl ExactSizeIterator<Item = &[usize]> + '_ {
        self.operands.iter().map(Vec::as_slice)
    }

    /// Recover a notation letter from an ID in a plan for this definition.
    pub fn label_name(&self, id: usize) -> Option<char> {
        self.names.get(id).copied().map(char::from)
    }

    /// Output labels in the order written, also the physical result axis order.
    pub fn output_labels(&self) -> impl ExactSizeIterator<Item = char> + '_ {
        self.names[..self.output_len]
            .iter()
            .copied()
            .map(char::from)
    }

    fn check_plan_limits(&self, limits: NetworkPlanLimits) -> Result<(), NetworkPlanError> {
        let n = self.operands.len();
        if n > limits.max_tensors {
            return Err(NetworkPlanError::TooManyTensors {
                count: n,
                limit: limits.max_tensors,
            });
        }
        let m = self.indices.len();
        if m > limits.max_indices {
            return Err(NetworkPlanError::TooManyIndices {
                count: m,
                limit: limits.max_indices,
            });
        }
        Ok(())
    }

    /// Plan without tensor data, using the existing deterministic greedy planner.
    ///
    /// The operand-view construction costs one planning work credit per
    /// operand; the returned work diagnostic includes these credits. Greedy
    /// is not a proof of minimum work or peak size.
    ///
    /// # Errors
    /// Forwards allocation, plan-work, size or arithmetic errors.
    pub fn plan(&self, mut limits: NetworkPlanLimits) -> Result<NetworkPlan, EinsumError> {
        self.check_plan_limits(limits)?;
        let n = self.operands.len();
        limits.max_work = limits
            .max_work
            .checked_sub(n)
            .ok_or(NetworkPlanError::WorkLimit {
                stage: NetworkWorkStage::ValidateInputs,
            })?;
        let mut labels = reserve(n)?;
        labels.extend(self.operand_ids());
        let mut plan = plan_tensor_network(&self.indices, &labels, limits)?;
        plan.work_used += n;
        Ok(plan)
    }

    /// Execute on borrowed dense integer tensors of the original shapes.
    ///
    /// The result's axes follow the written output even after schedule or
    /// saved-plan replay. Adapter bindings share the executor's work and
    /// byte limits and are included in its diagnostics. No partial result is
    /// returned. Use [Self::output_labels] to recover notation letters.
    ///
    /// # Errors
    /// Rejects an incorrect arity or bindings, invalid schedule, exhausted
    /// budget, or coefficient overflow. No numerical fallback is used.
    pub fn execute(
        &self,
        inputs: &[&DenseTensor],
        order: DenseNetworkOrder<'_>,
        mut limits: DenseNetworkLimits,
    ) -> Result<DenseNetworkExecution, EinsumError> {
        let n = self.operands.len();
        if inputs.len() != n {
            return Err(EinsumError::ArityMismatch {
                expected: n,
                actual: inputs.len(),
            });
        }
        self.check_plan_limits(limits.planning)?;
        let binding_bytes = n
            .checked_mul(size_of::<LabeledDenseTensor<'_>>())
            .ok_or(TensorError::LimitExceeded(Resource::Bytes))?;
        limits.execution.max_bytes = limits
            .execution
            .max_bytes
            .checked_sub(binding_bytes)
            .ok_or(TensorError::LimitExceeded(Resource::Bytes))?;
        limits.execution.max_work = limits
            .execution
            .max_work
            .checked_sub(n)
            .ok_or(TensorError::LimitExceeded(Resource::Work))?;
        let mut bindings = reserve(n)?;
        bindings.extend(
            self.operand_ids()
                .zip(inputs)
                .map(|(labels, &tensor)| LabeledDenseTensor { labels, tensor }),
        );
        let mut result = execute_dense_network(&self.indices, &bindings, order, limits)?;
        result.requested_bytes += binding_bytes;
        result.execution_work += n;
        Ok(result)
    }

    /// Execute on borrowed sparse integer tensors without densifying them.
    ///
    /// The result is a canonical sparse tensor in the written output axis
    /// order, including for a saved plan or an explicit sequence. Adapter
    /// bindings share the cumulative sparse execution work and byte limits.
    /// The returned plan's costs describe dense shapes; actual matched stored
    /// coefficient products are reported separately in the execution result.
    ///
    /// # Errors
    /// Rejects incorrect arity or bindings, invalid schedules, exhausted
    /// budgets, unsupported ambient sizes, or intermediate coefficient
    /// overflow. A failure returns no partial tensor or executed count.
    pub fn execute_sparse(
        &self,
        inputs: &[&SparseTensor],
        order: SparseNetworkOrder<'_>,
        mut limits: SparseNetworkLimits,
    ) -> Result<SparseNetworkExecution, EinsumError> {
        let count = self.operands.len();
        if inputs.len() != count {
            return Err(EinsumError::ArityMismatch {
                expected: count,
                actual: inputs.len(),
            });
        }
        self.check_plan_limits(limits.planning)?;

        let mut budget = ExecutionBudget::new(limits.execution);
        budget.work(count)?;
        let mut bindings = budget.reserve(count)?;
        bindings.extend(
            self.operand_ids()
                .zip(inputs)
                .map(|(labels, &tensor)| LabeledSparseTensor { labels, tensor }),
        );
        let (binding_bytes, binding_work) = budget.usage();
        // Both admitted phases share the caller's original limits, including
        // their combined diagnostics, even while the bindings stay borrowed.
        limits.execution.max_bytes -= binding_bytes;
        limits.execution.max_work -= binding_work;
        let mut result = execute_sparse_network(&self.indices, &bindings, order, limits)?;
        result.requested_bytes += binding_bytes;
        result.execution_work += binding_work;
        Ok(result)
    }
}
