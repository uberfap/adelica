//! Prime-field adapters for the existing restricted einsum grammar.

use crate::{
    explicit::{
        ExecutionBudget, Limits,
        prime_tensor::{PrimeDenseTensor, PrimeSparseTensor},
    },
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, LabeledPrimeTensor, PrimeNetworkExecution,
        SparseNetworkLimits, SparseNetworkOrder, execute_prime_dense_network,
        execute_prime_sparse_network,
    },
};

use super::{EinsumError, EinsumNetwork};

type PrimeBindings<'a, T> = (Vec<LabeledPrimeTensor<'a, T>>, (usize, usize));

impl EinsumNetwork {
    /// Execute on borrowed dense tensors in one validated prime field.
    ///
    /// The output follows the written axis order. The binding adapter
    /// shares cumulative execution work and bytes with the numeric kernel.
    pub fn execute_prime_dense(
        &self,
        inputs: &[&PrimeDenseTensor],
        order: DenseNetworkOrder<'_>,
        mut limits: DenseNetworkLimits,
    ) -> Result<PrimeNetworkExecution<PrimeDenseTensor>, EinsumError> {
        self.check_plan_limits(limits.planning)?;
        let (bindings, (bytes, work)) = self.prime_bindings(inputs, &mut limits.execution)?;
        let mut result = execute_prime_dense_network(&self.indices, &bindings, order, limits)?;
        result.requested_bytes += bytes;
        result.execution_work += work;
        Ok(result)
    }

    /// Execute on borrowed sparse tensors without densifying.
    ///
    /// Output axes follow the written order. Stored coefficients that
    /// cancel in the field are omitted, and the planner's cost model stays
    /// separate from the actual matched-product count in the result.
    pub fn execute_prime_sparse(
        &self,
        inputs: &[&PrimeSparseTensor],
        order: SparseNetworkOrder<'_>,
        mut limits: SparseNetworkLimits,
    ) -> Result<PrimeNetworkExecution<PrimeSparseTensor>, EinsumError> {
        self.check_plan_limits(limits.planning)?;
        let (bindings, (bytes, work)) = self.prime_bindings(inputs, &mut limits.execution)?;
        let mut result = execute_prime_sparse_network(&self.indices, &bindings, order, limits)?;
        result.requested_bytes += bytes;
        result.execution_work += work;
        Ok(result)
    }

    fn prime_bindings<'a, T>(
        &'a self,
        inputs: &[&'a T],
        limits: &mut Limits,
    ) -> Result<PrimeBindings<'a, T>, EinsumError> {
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
                .map(|(labels, &tensor)| LabeledPrimeTensor { labels, tensor }),
        );
        let (bytes, work) = budget.usage();
        limits.max_bytes -= bytes;
        limits.max_work -= work;
        Ok((bindings, (bytes, work)))
    }
}
