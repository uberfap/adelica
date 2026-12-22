//! Bounded explicit dense and sparse tensors and exact flattening ranks.
//!
//! The storage order and coefficient field are independent. Structured
//! materialization is opt-in. This module does not define spectral costs for
//! general explicit tensors.

mod materialization;
mod rank;
mod rank_profile;
mod storage;

pub use materialization::{BridgeError, BridgeLimits, Materialized, materialize};
pub use rank::Field;
pub use rank_profile::{
    BipartitionRank, RankProfile, RankProfileError, RankProfileExtrema, RankProfileLimits,
};
pub use storage::{
    CubicPivot, CubicPivotCandidate, CubicPivotError, DenseMatrix, DenseTensor, Error, Limits,
    Resource, Shape, SparseMatrix, SparseTensor, choose_cubic_pivot, cubic_pivot,
};
