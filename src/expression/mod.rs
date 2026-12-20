//! Placement-aware spectral expressions for nonzero structured planar tensors.
//!
//! See the structured circuit experiment in PR #63 for the derivation.

mod arena;
mod evaluation;

pub use arena::{Arena, BlockTerm, CircuitError, NodeId, NodeView, Op, PlacementId, SiteId};

mod exact;
pub use exact::{
    ExactInvariant, ExpressionInvariants, InvariantError, InvariantLimits, expression_cut_rank,
    expression_invariants, expression_support_count,
};
