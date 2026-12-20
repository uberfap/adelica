use super::{Arena, CircuitError, NodeId};
use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// Upper bounds checked while constructing a reachable expression plan.
///
/// Roots include repeated requests, nodes count each reachable ID once, and
/// edges count each listed child reference, including repeats. A counted
/// term or power contributes one edge, never its expanded multiplicity.
/// These are graph counts, not time or allocation limits for geometry or
/// arithmetic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpressionLimits {
    /// Maximum number of requested roots, including repeated requests.
    pub max_roots: usize,
    /// Maximum number of distinct reachable nodes.
    pub max_nodes: usize,
    /// Maximum number of listed child references from reachable nodes.
    pub max_edges: usize,
}

impl ExpressionLimits {
    /// Impose no additional graph limits beyond those of the in-memory arena.
    pub const UNBOUNDED: Self = Self {
        max_roots: usize::MAX,
        max_nodes: usize::MAX,
        max_edges: usize::MAX,
    };
}

/// Which graph resource exceeded a caller's expression-plan limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlanResource {
    Roots,
    Nodes,
    Edges,
}

impl fmt::Display for PlanResource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Roots => "root requests",
            Self::Nodes => "reachable nodes",
            Self::Edges => "reachable child edges",
        })
    }
}

/// A reusable, read-only topological plan for one or more requested roots.
///
/// A plan borrows its arena; append new nodes after the plan is no longer
/// needed. Its graph and slot storage are proportional to the requested
/// roots and reachable nodes, not the number of earlier unrelated nodes.
/// Occurrences of the same root are preserved in output order, but any
/// reachable node is evaluated at most once per pass.
pub struct ExpressionPlan<'a> {
    arena: &'a Arena,
    roots: Vec<NodeId>,
    order: Vec<NodeId>,
    slots: HashMap<NodeId, usize>,
}

impl fmt::Debug for ExpressionPlan<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpressionPlan")
            .field("roots", &self.roots)
            .field("reachable_nodes", &self.order.len())
            .finish_non_exhaustive()
    }
}

impl<'a> ExpressionPlan<'a> {
    /// The arena from which this plan was built.
    pub fn arena(&self) -> &'a Arena {
        self.arena
    }

    /// The requested roots in caller order, including repeated roots.
    pub fn roots(&self) -> &[NodeId] {
        &self.roots
    }

    /// The distinct reachable nodes, with each child before its parents.
    pub fn node_ids(&self) -> &[NodeId] {
        &self.order
    }

    pub(super) fn slot(&self, id: NodeId) -> Option<usize> {
        self.slots.get(&id).copied()
    }
}

fn visit(
    id: NodeId,
    reached: &mut BTreeSet<NodeId>,
    pending: &mut Vec<NodeId>,
    max_nodes: usize,
) -> Result<(), CircuitError> {
    if !reached.contains(&id) {
        if reached.len() == max_nodes {
            return Err(CircuitError::PlanLimitExceeded {
                resource: PlanResource::Nodes,
                limit: max_nodes,
            });
        }
        reached.insert(id);
        pending.push(id);
    }
    Ok(())
}

impl Arena {
    /// Plan evaluation of the union of the reachable subgraphs, without
    /// adding graph limits. Empty root lists are accepted.
    ///
    /// # Errors
    ///
    /// A root must be a node from this arena.
    pub fn plan(&self, roots: &[NodeId]) -> Result<ExpressionPlan<'_>, CircuitError> {
        self.plan_with_limits(roots, ExpressionLimits::UNBOUNDED)
    }

    /// Like [Self::plan], with independent bounds on the number of requested
    /// roots, distinct reachable nodes, and listed edges. An exactly met
    /// limit is allowed. No tensor, repeated block, or power is expanded.
    ///
    /// For Q root requests, R reachable nodes, and E reachable child
    /// references, building the plan takes O((Q+R+E) log(R+2)) time and
    /// O(Q+R) space, excluding the existing arena.
    ///
    /// # Errors
    ///
    /// Rejects foreign roots or a graph that exceeds a limit.
    pub fn plan_with_limits(
        &self,
        roots: &[NodeId],
        limits: ExpressionLimits,
    ) -> Result<ExpressionPlan<'_>, CircuitError> {
        if roots.len() > limits.max_roots {
            return Err(CircuitError::PlanLimitExceeded {
                resource: PlanResource::Roots,
                limit: limits.max_roots,
            });
        }
        let mut reached = BTreeSet::new();
        let mut pending = Vec::new();
        let mut remaining_edges = limits.max_edges;
        for &root in roots {
            self.node(root)?;
            visit(root, &mut reached, &mut pending, limits.max_nodes)?;
        }
        while let Some(id) = pending.pop() {
            for child in self.node(id)?.op.children() {
                remaining_edges =
                    remaining_edges
                        .checked_sub(1)
                        .ok_or(CircuitError::PlanLimitExceeded {
                            resource: PlanResource::Edges,
                            limit: limits.max_edges,
                        })?;
                visit(child, &mut reached, &mut pending, limits.max_nodes)?;
            }
        }
        // Increasing scoped IDs are topological: pushes accept only earlier children.
        let order: Vec<_> = reached.into_iter().collect();
        let slots = order
            .iter()
            .copied()
            .enumerate()
            .map(|(slot, id)| (id, slot))
            .collect();
        Ok(ExpressionPlan {
            arena: self,
            roots: roots.to_vec(),
            order,
            slots,
        })
    }
}
