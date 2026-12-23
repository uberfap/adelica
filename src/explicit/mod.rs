//! Bounded explicit dense and sparse tensors and exact flattening ranks.
//!
//! The storage order and coefficient field are independent. Structured
//! materialization is opt-in. This module does not define spectral costs for
//! general explicit tensors.

pub mod big_rational_linear;
pub mod big_rational_tensor;
pub mod congruent_rank;
pub mod exterior;
pub mod linear_algebra_certificate;
pub mod linear_codes;
pub mod fraction_free;
mod linear_solve;
mod materialization;
mod matrix_invariants;
mod matrix_market;
mod prime_field;
pub mod prime_tensor;
pub mod prime_tensor_train;
mod rank;
pub mod rank_certificate;
mod rank_profile;
pub mod rational_tensor;
mod smith_normal_form;
mod storage;

pub(crate) use storage::Budget as ExecutionBudget;

pub use linear_solve::{LinearSolution, LinearSystem, LinearValue};
pub use materialization::{BridgeError, BridgeLimits, Materialized, materialize};
pub use matrix_invariants::{MatrixInvariantError, MatrixInverse};
pub use matrix_market::{
    MatrixMarketError, MatrixMarketFeature, MatrixMarketLimits, read_matrix_market,
    read_matrix_market_tensor, write_matrix_market, write_matrix_market_tensor,
};
pub use prime_field::{
    PrimeField, PrimeFieldError, PrimeLinearSolution, PrimeLinearSystem, PrimeMatrixInverse,
};
pub use rank::Field;
pub use rank_profile::{
    BipartitionRank, RankProfile, RankProfileError, RankProfileExtrema, RankProfileLimits,
};
pub use smith_normal_form::{
    SmithNormalForm, SmithNormalFormError, SmithNormalFormLimits, SmithNormalFormResource,
    SmithOperation, SmithOperationAxis,
};
pub use storage::algebra::AlgebraError;
pub use storage::contraction::{ContractionError, ContractionSide};
pub use storage::{
    AxisSelection, CubicPivot, CubicPivotCandidate, CubicPivotError, DenseMatrix, DenseTensor,
    Error, IndexingError, Limits, Resource, Shape, SparseMatrix, SparseTensor, choose_cubic_pivot,
    cubic_pivot,
};
