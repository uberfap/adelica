//! Checked placement-aware spectral expressions for a nonzero structured
//! tensor class. An isolated experiment, not part of the production crate.
//! See the research note for the hypotheses and exact real-arithmetic laws.

#![forbid(unsafe_code)]

pub mod arena;
mod evaluation;

pub use arena::{Arena, BlockTerm, CircuitError, NodeId, NodeView, Op, PlacementId, SiteId};

mod expression_invariants;
pub use expression_invariants::{
    ExactInvariant, ExpressionInvariants, InvariantError, InvariantLimits, expression_cut_rank,
    expression_invariants,
};
