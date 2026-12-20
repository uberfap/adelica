use super::PlanResource;
use crate::{Point, TensorProduct, semiperimeter};
use std::collections::HashMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_ARENA: AtomicUsize = AtomicUsize::new(0);

macro_rules! scoped_id {
    ($name:ident, $description:literal) => {
        #[doc = $description]
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name {
            arena: NonZeroUsize,
            index: usize,
        }

        impl $name {
            /// Position within the originating arena. This index does not
            /// identify an object in a different arena.
            pub fn index(self) -> usize {
                self.index
            }
        }
    };
}

scoped_id!(SiteId, "A named site within its originating arena.");
scoped_id!(
    PlacementId,
    "The canonical ID of a nonempty site set within its originating arena."
);
scoped_id!(
    NodeId,
    "A topologically ordered, immutable node ID scoped to its arena."
);

/// One counted term of a full-block sum. The copy count is not a
/// tensor coefficient or permission to identify two local blocks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BlockTerm {
    pub child: NodeId,
    pub copies: NonZeroU128,
}

/// Building blocks of the nonzero structured-tensor expression domain.
/// Every child is an earlier node from the same arena.
#[derive(Clone, Debug)]
pub enum Op {
    /// A nonzero simple tensor with one-dimensional local factors.
    Unit,
    /// Copy an independent label to all sites of the declared placement.
    Diagonal { cardinality: NonZeroU32 },
    /// Add trivial one-dimensional factors at the extra sites.
    Lift { child: NodeId },
    /// Pad children to the declared placement and take their independent
    /// tensor product at all sites. Repeated children are independent copies.
    /// The output placement is explicit. Sites absent from all children
    /// have a trivial one-dimensional factor. The empty product is a unit.
    Product { children: Vec<NodeId> },
    /// Use separate local blocks at every site of the declared placement,
    /// including sites where a summand has a trivial factor.
    BlockSum { terms: Vec<BlockTerm> },
    /// Repeat a tensor at exactly the child's placement, with sitewise
    /// tensor-product grouping. Use the unit to represent zero powers.
    Power { child: NodeId, copies: NonZeroU128 },
}

impl Op {
    /// Visit the direct child nodes in declared order. For a counted operation
    /// this visits each term's child once, without expanding multiplicities.
    pub fn children(&self) -> impl Iterator<Item = NodeId> + '_ {
        let (single, product, sum): (_, &[NodeId], &[BlockTerm]) = match self {
            Self::Unit | Self::Diagonal { .. } => (None, &[], &[]),
            Self::Lift { child } | Self::Power { child, .. } => (Some(*child), &[], &[]),
            Self::Product { children } => (None, children, &[]),
            Self::BlockSum { terms } => (None, &[], terms),
        };
        single
            .into_iter()
            .chain(product.iter().copied())
            .chain(sum.iter().map(|t| t.child))
    }
}

/// Read-only access to the placement and declared construction of a node.
/// The placement identifies named sites, not local vector-space dimensions.
#[derive(Clone, Copy, Debug)]
pub struct NodeView<'a> {
    pub placement: PlacementId,
    pub op: &'a Op,
}

#[derive(Debug)]
struct Node {
    placement: PlacementId,
    op: NodeKind,
}

// A checked node stores the declared kind unchanged, behind the read-only view.
pub(super) type NodeKind = Op;

/// A structural validation, graph limit, or numerical estimation failure.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CircuitError {
    EmptySites,
    CoincidentSites {
        first: usize,
        second: usize,
    },
    ArenaIdExhausted,
    UnknownSite {
        index: usize,
    },
    UnknownPlacement {
        index: usize,
    },
    UnknownNode {
        index: usize,
    },
    ForeignSite,
    ForeignPlacement,
    ForeignNode,
    EmptyPlacement,
    DuplicateSite {
        index: usize,
    },
    IncompatiblePlacement {
        child: usize,
    },
    EmptyBlockSum,
    PlanLimitExceeded {
        resource: PlanResource,
        limit: usize,
    },
    Unrepresentable {
        node: usize,
    },
}

impl fmt::Display for CircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySites => f.write_str("the arena needs at least one site"),
            Self::CoincidentSites { first, second } => {
                write!(f, "sites {first} and {second} are coincident")
            }
            Self::ArenaIdExhausted => f.write_str("the process has no unused arena IDs"),
            Self::UnknownSite { index } => write!(f, "unknown site {index}"),
            Self::UnknownPlacement { index } => write!(f, "unknown placement {index}"),
            Self::UnknownNode { index } => write!(f, "unknown or not-yet-built node {index}"),
            Self::ForeignSite => f.write_str("the site belongs to a different arena"),
            Self::ForeignPlacement => f.write_str("the placement belongs to a different arena"),
            Self::ForeignNode => f.write_str("the node belongs to a different arena"),
            Self::EmptyPlacement => f.write_str("every placement needs at least one site"),
            Self::DuplicateSite { index } => write!(f, "duplicate site {index} in the placement"),
            Self::IncompatiblePlacement { child } => {
                write!(f, "node {child} has an incompatible placement")
            }
            Self::EmptyBlockSum => f.write_str("an empty block sum is the zero tensor"),
            Self::PlanLimitExceeded { resource, limit } => {
                write!(
                    f,
                    "the expression plan exceeds its limit of {limit} {resource}"
                )
            }
            Self::Unrepresentable { node } => {
                write!(f, "no finite binary64 estimate at node {node}")
            }
        }
    }
}

impl std::error::Error for CircuitError {}

/// Checked, append-only DAG at an explicit collection of named planar sites.
/// Structural validation is performed during construction, not inferred from
/// coordinates, geometric scale, or an estimated cost. Separate arenas have
/// separate identities even if their input coordinates are identical.
#[derive(Debug)]
pub struct Arena {
    id: NonZeroUsize,
    points: Vec<Point>,
    placements: Vec<Arc<[SiteId]>>,
    placement_keys: HashMap<Arc<[SiteId]>, PlacementId>,
    nodes: Vec<Node>,
}

impl Arena {
    /// Number sites by their positions in the input vector. Require at least
    /// one site and reject equal coordinates, including signed-zero aliases.
    /// This domain does not quotient independent site IDs or assert how
    /// to preserve their local bases under a collision.
    pub fn new(points: Vec<Point>) -> Result<Self, CircuitError> {
        if points.is_empty() {
            return Err(CircuitError::EmptySites);
        }
        let mut order: Vec<_> = (0..points.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            points[a]
                .coordinates()
                .partial_cmp(&points[b].coordinates())
                .expect("Point coordinates are finite")
                .then_with(|| a.cmp(&b))
        });
        if let Some(pair) = order.windows(2).find(|p| points[p[0]] == points[p[1]]) {
            return Err(CircuitError::CoincidentSites {
                first: pair[0],
                second: pair[1],
            });
        }
        // Never reuse a stamp, including after dropping an arena. Wraparound
        // would invalidate the cross-arena check, so exhaustion is explicit.
        let mut previous = NEXT_ARENA.load(Ordering::Relaxed);
        let id = loop {
            let next = previous
                .checked_add(1)
                .and_then(NonZeroUsize::new)
                .ok_or(CircuitError::ArenaIdExhausted)?;
            match NEXT_ARENA.compare_exchange_weak(
                previous,
                next.get(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break next,
                Err(observed) => previous = observed,
            }
        };
        Ok(Self {
            id,
            points,
            placements: Vec::new(),
            placement_keys: HashMap::new(),
            nodes: Vec::new(),
        })
    }

    /// Convert a product of independent copy tensors while preserving its
    /// site order, local factor groupings, and isolated sites.
    ///
    /// Each index gets its own diagonal on the index support, even when
    /// another index has an identical support. The returned root uses the
    /// full site placement. For a product with no indices it is a unit.
    ///
    /// # Errors
    ///
    /// The expression domain rejects an empty site list or coincident
    /// coordinates. The original product remains usable in either case.
    pub fn from_tensor_product(product: &TensorProduct) -> Result<(Self, NodeId), CircuitError> {
        let mut arena = Self::new(product.points().to_vec())?;
        let sites = (0..product.site_count())
            .map(|index| arena.site(index))
            .collect::<Result<Vec<_>, _>>()?;
        let full = arena.placement(&sites)?;
        let mut children = Vec::new();
        let mut support = Vec::new();
        for (indices, values) in product.supports() {
            support.clear();
            support.extend(indices.iter().map(|&index| sites[index]));
            let placement = arena.placement(&support)?;
            // TensorProduct only stores validated positive cardinalities.
            let cardinality = NonZeroU32::new(values).expect("validated index cardinality");
            children.push(arena.push(placement, Op::Diagonal { cardinality })?);
        }
        let root = if children.is_empty() {
            arena.push(full, Op::Unit)?
        } else {
            arena.push(full, Op::Product { children })?
        };
        Ok((arena, root))
    }

    /// The original site table, in the order used by `SiteId::index()`.
    pub fn points(&self) -> &[Point] {
        &self.points
    }

    /// The scoped identity of one site, without any coordinate comparison.
    pub fn site(&self, index: usize) -> Result<SiteId, CircuitError> {
        if index >= self.points.len() {
            return Err(CircuitError::UnknownSite { index });
        }
        Ok(SiteId {
            arena: self.id,
            index,
        })
    }

    /// Intern a site set. Input order is not meaningful; repeated or foreign
    /// sites are rejected rather than silently removed. Equal site sets in
    /// the same arena always receive the same placement ID.
    pub fn placement(&mut self, sites: &[SiteId]) -> Result<PlacementId, CircuitError> {
        if sites.is_empty() {
            return Err(CircuitError::EmptyPlacement);
        }
        for site in sites {
            if site.arena != self.id {
                return Err(CircuitError::ForeignSite);
            }
            if site.index >= self.points.len() {
                return Err(CircuitError::UnknownSite { index: site.index });
            }
        }
        let mut key = sites.to_vec();
        key.sort_unstable();
        if let Some(pair) = key.windows(2).find(|p| p[0] == p[1]) {
            return Err(CircuitError::DuplicateSite {
                index: pair[0].index,
            });
        }
        if let Some(&known) = self.placement_keys.get(key.as_slice()) {
            return Ok(known);
        }
        let id = PlacementId {
            arena: self.id,
            index: self.placements.len(),
        };
        let key = Arc::from(key);
        self.placements.push(Arc::clone(&key));
        self.placement_keys.insert(key, id);
        Ok(id)
    }

    /// Read the canonical, sorted site IDs for a placement in this arena.
    pub fn placement_sites(&self, id: PlacementId) -> Result<&[SiteId], CircuitError> {
        if id.arena != self.id {
            return Err(CircuitError::ForeignPlacement);
        }
        self.placements
            .get(id.index)
            .map(Arc::as_ref)
            .ok_or(CircuitError::UnknownPlacement { index: id.index })
    }

    pub(super) fn placement_scale(&self, id: PlacementId) -> Result<Option<f64>, CircuitError> {
        let points: Vec<_> = self
            .placement_sites(id)?
            .iter()
            .map(|site| self.points[site.index()])
            .collect();
        Ok(semiperimeter(&points))
    }

    /// Validate and add a node without changing previously minted IDs.
    /// Children must already exist in this arena. Products and lifts may
    /// widen placement; powers and every term of a full block sum require the
    /// exact canonical placement. A rejected operation adds no node.
    pub fn push(&mut self, placement: PlacementId, op: Op) -> Result<NodeId, CircuitError> {
        let sites = self.placement_sites(placement)?;
        if matches!(&op, Op::BlockSum { terms } if terms.is_empty()) {
            return Err(CircuitError::EmptyBlockSum);
        }
        for child in op.children() {
            let from = self.node(child)?.placement;
            let valid = match op {
                Op::BlockSum { .. } | Op::Power { .. } => from == placement,
                _ => self
                    .placement_sites(from)?
                    .iter()
                    .all(|id| sites.binary_search(id).is_ok()),
            };
            if !valid {
                return Err(CircuitError::IncompatiblePlacement { child: child.index });
            }
        }
        let id = NodeId {
            arena: self.id,
            index: self.nodes.len(),
        };
        self.nodes.push(Node { placement, op });
        Ok(id)
    }

    /// Inspect a scoped node without mutating its construction or placement.
    pub fn node(&self, id: NodeId) -> Result<NodeView<'_>, CircuitError> {
        if id.arena != self.id {
            return Err(CircuitError::ForeignNode);
        }
        self.nodes
            .get(id.index)
            .map(|n| NodeView {
                placement: n.placement,
                op: &n.op,
            })
            .ok_or(CircuitError::UnknownNode { index: id.index })
    }

    /// Visit all valid IDs in insertion/topological order.
    pub fn node_ids(&self) -> impl DoubleEndedIterator<Item = NodeId> + ExactSizeIterator + '_ {
        (0..self.nodes.len()).map(|index| NodeId {
            arena: self.id,
            index,
        })
    }
}
