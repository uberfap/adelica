//! Arbitrary-precision rational adapters for the existing restricted einsum grammar.

use crate::{
    bigint::BigIntBudget,
    explicit::{
        ExecutionBudget, Limits,
        big_rational_tensor::{BigRationalDenseTensor, BigRationalSparseTensor},
    },
    network_execute::{
        BigRationalNetworkExecution, DenseNetworkLimits, DenseNetworkOrder,
        LabeledBigRationalTensor, SparseNetworkLimits, SparseNetworkOrder,
        execute_big_rational_dense_network, execute_big_rational_sparse_network,
    },
};

use super::{EinsumError, EinsumNetwork};

type BigRationalBindings<'a, T> = (Vec<LabeledBigRationalTensor<'a, T>>, (usize, usize));

impl EinsumNetwork {
    /// Execute on borrowed dense arbitrary-precision rational tensors.
    ///
    /// The output follows the written axis order. The binding adapter
    /// shares cumulative execution work and bytes with the numeric kernel.
    /// The caller-owned bigint budget records all coefficient operations.
    pub fn execute_big_rational_dense(
        &self,
        inputs: &[&BigRationalDenseTensor],
        order: DenseNetworkOrder<'_>,
        mut limits: DenseNetworkLimits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<BigRationalNetworkExecution<BigRationalDenseTensor>, EinsumError> {
        self.check_plan_limits(limits.planning)?;
        let (bindings, (bytes, work)) =
            self.big_rational_bindings(inputs, &mut limits.execution)?;
        let mut result = execute_big_rational_dense_network(
            &self.indices,
            &bindings,
            order,
            limits,
            arithmetic,
        )?;
        result.requested_bytes += bytes;
        result.execution_work += work;
        Ok(result)
    }

    /// Execute borrowed sparse arbitrary-precision tensors without densifying.
    ///
    /// Output axes follow the written order. Stored coefficients that
    /// cancel to zero are omitted, and the planner's cost model stays
    /// separate from the actual matched-product count in the result.
    pub fn execute_big_rational_sparse(
        &self,
        inputs: &[&BigRationalSparseTensor],
        order: SparseNetworkOrder<'_>,
        mut limits: SparseNetworkLimits,
        arithmetic: &mut BigIntBudget,
    ) -> Result<BigRationalNetworkExecution<BigRationalSparseTensor>, EinsumError> {
        self.check_plan_limits(limits.planning)?;
        let (bindings, (bytes, work)) =
            self.big_rational_bindings(inputs, &mut limits.execution)?;
        let mut result = execute_big_rational_sparse_network(
            &self.indices,
            &bindings,
            order,
            limits,
            arithmetic,
        )?;
        result.requested_bytes += bytes;
        result.execution_work += work;
        Ok(result)
    }

    fn big_rational_bindings<'a, T>(
        &'a self,
        inputs: &[&'a T],
        limits: &mut Limits,
    ) -> Result<BigRationalBindings<'a, T>, EinsumError> {
        let count = self.operands.len();
        if inputs.len() != count {
            return Err(EinsumError::ArityMismatch {
                expected: count,
                actual: inputs.len(),
            });
        }
        let mut budget = ExecutionBudget::new(*limits);
        budget.work(count)?;
        let mut bindings = budget.reserve(count)?;
        bindings.extend(
            self.operand_ids()
                .zip(inputs)
                .map(|(labels, &tensor)| LabeledBigRationalTensor { labels, tensor }),
        );
        let (bytes, work) = budget.usage();
        limits.max_bytes -= bytes;
        limits.max_work -= work;
        Ok((bindings, (bytes, work)))
    }
}
