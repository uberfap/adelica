//! Placement-aware spectral expressions for nonzero structured planar tensors.
//!
//! See the structured circuit experiment in PR #63 for the derivation.

mod arena;
mod evaluation;

pub use arena::{Arena, BlockTerm, CircuitError, NodeId, NodeView, Op, PlacementId, SiteId};
