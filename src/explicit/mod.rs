//! Bounded explicit dense and sparse tensors and exact flattening ranks.
//!
//! The storage order and coefficient field are independent. Structured
//! materialization is opt-in. This module does not define spectral costs for
//! general explicit tensors.

mod linear_solve;
mod materialization;
mod matrix_invariants;
mod rank;
mod rank_profile;
mod storage;

pub use linear_solve::{LinearSolution, LinearSystem, LinearValue};
pub use materialization::{BridgeError, BridgeLimits, Materialized, materialize};
pub use matrix_invariants::{MatrixInvariantError, MatrixInverse};
pub use rank::Field;
pub use rank_profile::{
    BipartitionRank, RankProfile, RankProfileError, RankProfileExtrema, RankProfileLimits,
};
pub use storage::contraction::{ContractionError, ContractionSide};
pub use storage::{
    AxisSelection, CubicPivot, CubicPivotCandidate, CubicPivotError, DenseMatrix, DenseTensor,
    Error, IndexingError, Limits, Resource, Shape, SparseMatrix, SparseTensor, choose_cubic_pivot,
    cubic_pivot,
};
