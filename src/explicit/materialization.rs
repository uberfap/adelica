use super::storage::{Budget, Error, Limits, Resource, Shape, SparseTensor};
use crate::expression::{Arena, BlockTerm, CircuitError, NodeId, Op, PlanResource, SiteId};
use std::collections::BinaryHeap;
use std::fmt;

/// Admission limits for a single structured expansion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BridgeLimits {
    /// The shared budget for reachable-graph traversal, intermediate tensor
    /// buffers, and construction of the returned sparse tensor.
    pub materialization: Limits,
    /// Maximum distinct reachable expression nodes (including the root).
    pub max_nodes: usize,
    /// Maximum listed child references from reachable nodes, including repeats.
    /// A counted sum term or power contributes one reference, not its expansion.
    pub max_edges: usize,
}

impl Default for BridgeLimits {
    fn default() -> Self {
        Self {
            materialization: Limits::default(),
            max_nodes: 1024,
            max_edges: 4096,
        }
    }
}

/// An invalid expression or a limit, allocation, or checked-shape failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BridgeError {
    /// The root is invalid for this arena, or a graph-specific limit was reached.
    Circuit(CircuitError),
    /// An explicit shape, storage, allocation or materialization budget error.
    Explicit(Error),
    /// A required canonical placement relation was absent.
    IncompatiblePlacement,
}

impl From<CircuitError> for BridgeError {
    fn from(value: CircuitError) -> Self {
        Self::Circuit(value)
    }
}

impl From<Error> for BridgeError {
    fn from(value: Error) -> Self {
        Self::Explicit(value)
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Circuit(error) => write!(f, "cannot plan structured materialization: {error}"),
            Self::Explicit(error) => write!(f, "cannot build explicit tensor: {error}"),
            Self::IncompatiblePlacement => f.write_str("incompatible canonical placement"),
        }
    }
}

impl std::error::Error for BridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Circuit(error) => Some(error),
            Self::Explicit(error) => Some(error),
            Self::IncompatiblePlacement => None,
        }
    }
}

/// An explicit sparse tensor and the arena sites corresponding to its axes.
#[derive(Debug)]
pub struct Materialized {
    /// Arena site IDs by their original global numeric index, in axis order.
    pub sites: Vec<usize>,
    /// Checked canonical sparse storage with only nonzero entries of value one.
    pub tensor: SparseTensor,
}

type Result<T> = std::result::Result<T, BridgeError>;

/// Materialize a checked expression in its explicit sparse 0/1 basis.
///
/// Axes run in increasing arena site order. A product merges local digits
/// in declared child order (the first digit is most significant). A
/// full-block sum allocates disjoint local intervals at every axis, in
/// declared term then copy order; it does not multiply amplitudes.
/// Lifts insert one-dimensional factors without changing flat offsets.
/// Coordinate magnitudes and all other arena nodes are irrelevant.
///
/// A reachable node is evaluated once per call, even if it is referenced
/// repeatedly; repeated references still represent independent factors
/// or separate blocks. No dense ambient buffer is created. The entry
/// limit applies to each intermediate and output entry buffer, and the
/// byte and logical-work limits are cumulative across the call; they are
/// not wall-clock or allocator/profiling guarantees. A reachable expression
/// with extents or ambient volume beyond `usize` is not materializable.
///
/// # Errors
///
/// Returns a typed error for an invalid root, graph or explicit budget
/// exhaustion, allocation failure, or an unrepresentable result shape.
/// This operation does not evaluate arbitrary-tensor spectra.
pub fn materialize(arena: &Arena, root: NodeId, limits: BridgeLimits) -> Result<Materialized> {
    let mut budget = Budget::new(limits.materialization);
    let ids = graph_order(arena, root, limits, &mut budget)?;
    let mut built = budget.reserve::<Built<'_>>(ids.len())?;
    for &id in &ids {
        budget.work(1)?;
        let view = arena.node(id)?;
        let sites = arena.placement_sites(view.placement)?;
        budget.order(sites.len())?;
        let child = |id: NodeId, budget: &mut Budget| lookup(&ids, &built, id, budget);
        let tensor = match view.op {
            Op::Unit => unit(sites.len(), &mut budget)?,
            Op::Diagonal { cardinality } => diagonal(sites.len(), cardinality.get(), &mut budget)?,
            Op::Lift { child: id } => lift(sites, child(*id, &mut budget)?, &mut budget)?,
            Op::Product { children } => {
                if let Some((&first, rest)) = children.split_first() {
                    let mut out = lift(sites, child(first, &mut budget)?, &mut budget)?;
                    for &id in rest {
                        out = product(sites, &out, child(id, &mut budget)?, &mut budget)?;
                    }
                    out
                } else {
                    unit(sites.len(), &mut budget)?
                }
            }
            Op::BlockSum { terms } => block_sum(sites, terms, child, &mut budget)?,
            Op::Power { child: id, copies } => {
                let x = child(*id, &mut budget)?;
                if sites != x.sites {
                    return Err(BridgeError::IncompatiblePlacement);
                }
                power(sites, &x.tensor, copies.get(), &mut budget)?
            }
        };
        built.push(Built { sites, tensor });
    }
    // Every reachable edge points to an earlier node, so the root is last.
    let Built { sites, tensor } = built.pop().ok_or(BridgeError::IncompatiblePlacement)?;
    budget.work(sites.len())?;
    let mut global = budget.reserve(sites.len())?;
    global.extend(sites.iter().map(|s| s.index()));
    Ok(Materialized {
        sites: global,
        tensor,
    })
}

fn log_work(size: usize) -> usize {
    (usize::BITS - size.leading_zeros()) as usize + 1
}

fn next_buffer<T>(capacity: &mut usize, b: &mut Budget) -> Result<Vec<T>> {
    let n = capacity
        .checked_mul(2)
        .ok_or(Error::LimitExceeded(Resource::Bytes))?
        .max(1);
    let next = b.reserve(n)?;
    *capacity = n;
    Ok(next)
}

/// A descending heap visits every reachable node after all its parents.
/// Duplicates are adjacent in the popped order and never expand children.
/// Reversing the distinct IDs gives the topological materialization order.
fn graph_order(
    arena: &Arena,
    root: NodeId,
    limits: BridgeLimits,
    b: &mut Budget,
) -> Result<Vec<NodeId>> {
    arena.node(root)?;
    if limits.max_nodes == 0 {
        return Err(CircuitError::PlanLimitExceeded {
            resource: PlanResource::Nodes,
            limit: 0,
        }
        .into());
    }
    let mut pending_limit = 1;
    let mut pending = BinaryHeap::from(b.reserve::<NodeId>(pending_limit)?);
    let mut ids_limit = 0;
    let mut ids = Vec::new();
    let mut remaining_edges = limits.max_edges;
    pending.push(root);
    while !pending.is_empty() {
        b.work(log_work(pending.len()))?;
        let id = pending.pop().ok_or(BridgeError::IncompatiblePlacement)?;
        if ids.last() == Some(&id) {
            continue;
        }
        if ids.len() == limits.max_nodes {
            return Err(CircuitError::PlanLimitExceeded {
                resource: PlanResource::Nodes,
                limit: limits.max_nodes,
            }
            .into());
        }
        if ids.len() == ids_limit {
            b.work(ids.len())?;
            let mut next = next_buffer(&mut ids_limit, b)?;
            next.append(&mut ids);
            ids = next;
        }
        ids.push(id);
        for child in arena.node(id)?.op.children() {
            remaining_edges =
                remaining_edges
                    .checked_sub(1)
                    .ok_or(CircuitError::PlanLimitExceeded {
                        resource: PlanResource::Edges,
                        limit: limits.max_edges,
                    })?;
            b.work(log_work(pending.len().saturating_add(1)))?;
            if pending.len() == pending_limit {
                b.loop_work(pending.len(), 3)?;
                let mut next = next_buffer(&mut pending_limit, b)?;
                next.extend(std::mem::take(&mut pending).into_vec());
                pending = BinaryHeap::from(next);
            }
            pending.push(child);
        }
    }
    b.work(ids.len())?;
    ids.reverse();
    Ok(ids)
}

struct Built<'a> {
    sites: &'a [SiteId],
    tensor: SparseTensor,
}

fn lookup<'a, 'b>(
    ids: &[NodeId],
    built: &'a [Built<'b>],
    id: NodeId,
    b: &mut Budget,
) -> Result<&'a Built<'b>> {
    b.work(log_work(ids.len()))?;
    let at = ids
        .binary_search_by_key(&id.index(), |x| x.index())
        .map_err(|_| BridgeError::IncompatiblePlacement)?;
    built.get(at).ok_or(BridgeError::IncompatiblePlacement)
}

fn unit(axes: usize, b: &mut Budget) -> Result<SparseTensor> {
    b.work(axes)?;
    let mut dims = b.reserve(axes)?;
    dims.resize(axes, 1);
    let shape = Shape::checked(&dims, b)?;
    b.entries(1)?;
    let mut entries = b.reserve(1)?;
    entries.push((0, 1));
    Ok(SparseTensor::from_sorted_entries(shape, entries, b)?)
}

fn diagonal(axes: usize, d: u32, b: &mut Budget) -> Result<SparseTensor> {
    let d = usize::try_from(d).map_err(|_| Error::ShapeOverflow)?;
    b.work(axes)?;
    let mut dims = b.reserve(axes)?;
    dims.resize(axes, d);
    let shape = Shape::checked(&dims, b)?;
    b.entries(d)?;
    b.loop_work(d, axes + 1)?;
    let mut entries = b.reserve(d)?;
    for v in 0..d {
        let mut i = 0;
        for _ in 0..axes {
            i = i * d + v;
        }
        entries.push((i, 1));
    }
    Ok(SparseTensor::from_sorted_entries(shape, entries, b)?)
}

fn parent_map(parent: &[SiteId], child: &[SiteId], b: &mut Budget) -> Result<Vec<Option<usize>>> {
    b.work(parent.len())?;
    let mut out = b.reserve(parent.len())?;
    let mut pos = 0;
    for id in parent {
        if child.get(pos) == Some(id) {
            out.push(Some(pos));
            pos += 1;
        } else {
            out.push(None);
        }
    }
    if pos != child.len() {
        return Err(BridgeError::IncompatiblePlacement);
    }
    Ok(out)
}

fn lift(parent: &[SiteId], child: &Built<'_>, b: &mut Budget) -> Result<SparseTensor> {
    let map = parent_map(parent, child.sites, b)?;
    b.work(parent.len())?;
    let mut dims = b.reserve(parent.len())?;
    dims.extend(
        map.iter()
            .map(|&p| p.map_or(1, |a| child.tensor.shape().extents()[a])),
    );
    let shape = Shape::checked(&dims, b)?;
    b.entries(child.tensor.entries().len())?;
    b.work(child.tensor.entries().len())?;
    // Inserting radix-one axes into an order-preserving basis leaves flat indices unchanged.
    let entries = b.copy(child.tensor.entries())?;
    Ok(SparseTensor::from_sorted_entries(shape, entries, b)?)
}

fn product(
    parent: &[SiteId],
    left: &SparseTensor,
    right: &Built<'_>,
    b: &mut Budget,
) -> Result<SparseTensor> {
    let map = parent_map(parent, right.sites, b)?;
    product_mapped(left, &right.tensor, &map, b)
}

fn product_mapped(
    left: &SparseTensor,
    right: &SparseTensor,
    map: &[Option<usize>],
    b: &mut Budget,
) -> Result<SparseTensor> {
    b.work(map.len())?;
    let mut dims = b.reserve(map.len())?;
    for (&d, &p) in left.shape().extents().iter().zip(map) {
        dims.push(
            d.checked_mul(p.map_or(1, |a| right.shape().extents()[a]))
                .ok_or(Error::ShapeOverflow)?,
        );
    }
    let shape = Shape::checked(&dims, b)?;
    let n = left
        .entries()
        .len()
        .checked_mul(right.entries().len())
        .ok_or(Error::LimitExceeded(Resource::Entries))?;
    b.entries(n)?;
    b.loop_work(n, map.len().saturating_mul(3).saturating_add(1))?;
    b.sort_work(n)?;
    let mut ldigits = b.zeros(map.len())?;
    let mut rdigits = b.zeros(right.shape().extents().len())?;
    let mut entries = b.reserve(n)?;
    for &(l, _) in left.entries() {
        decode(l, left.shape().extents(), &mut ldigits);
        for &(r, _) in right.entries() {
            decode(r, right.shape().extents(), &mut rdigits);
            let mut i = 0;
            for (a, &p) in map.iter().enumerate() {
                let v = p.map_or(ldigits[a], |j| {
                    ldigits[a] * right.shape().extents()[j] + rdigits[j]
                });
                i = i * shape.extents()[a] + v;
            }
            entries.push((i, 1));
        }
    }
    entries.sort_unstable_by_key(|x| x.0);
    Ok(SparseTensor::from_sorted_entries(shape, entries, b)?)
}

// The caller only passes offsets previously validated by sparse storage.
fn decode(mut offset: usize, extents: &[usize], digits: &mut [usize]) {
    for (&extent, digit) in extents.iter().zip(digits).rev() {
        *digit = offset % extent;
        offset /= extent;
    }
}

fn power(
    sites: &[SiteId],
    input: &SparseTensor,
    mut copies: u128,
    b: &mut Budget,
) -> Result<SparseTensor> {
    if input.shape().volume() == 1 {
        return unit(sites.len(), b);
    }
    if copies == 1 {
        let shape = Shape::checked(input.shape().extents(), b)?;
        b.entries(input.entries().len())?;
        b.work(input.entries().len())?;
        let entries = b.copy(input.entries())?;
        return Ok(SparseTensor::from_sorted_entries(shape, entries, b)?);
    }
    b.work(sites.len())?;
    let mut map = b.reserve(sites.len())?;
    map.extend((0..sites.len()).map(Some));
    let mut out = unit(sites.len(), b)?;
    let mut current = None;
    while copies != 0 {
        b.work(1)?;
        let phase = current.as_ref().unwrap_or(input);
        if copies & 1 != 0 {
            out = product_mapped(&out, phase, &map, b)?;
        }
        copies >>= 1;
        if copies != 0 {
            current = Some(product_mapped(phase, phase, &map, b)?);
        }
    }
    Ok(out)
}

fn block_sum<'a, 'b: 'a>(
    sites: &[SiteId],
    terms: &[BlockTerm],
    child: impl Fn(NodeId, &mut Budget) -> Result<&'a Built<'b>>,
    b: &mut Budget,
) -> Result<SparseTensor> {
    let mut dims = b.zeros::<usize>(sites.len())?;
    let mut n = 0_usize;
    b.loop_work(terms.len(), sites.len() + 1)?;
    for term in terms {
        let t = child(term.child, b)?;
        if sites != t.sites {
            return Err(BridgeError::IncompatiblePlacement);
        }
        let copies = usize::try_from(term.copies.get()).map_err(|_| Error::ShapeOverflow)?;
        for (total, &local) in dims.iter_mut().zip(t.tensor.shape().extents()) {
            *total = total
                .checked_add(local.checked_mul(copies).ok_or(Error::ShapeOverflow)?)
                .ok_or(Error::ShapeOverflow)?;
        }
        n = n
            .checked_add(
                t.tensor
                    .entries()
                    .len()
                    .checked_mul(copies)
                    .ok_or(Error::LimitExceeded(Resource::Entries))?,
            )
            .ok_or(Error::LimitExceeded(Resource::Entries))?;
    }
    let shape = Shape::checked(&dims, b)?;
    b.entries(n)?;
    b.loop_work(n, sites.len().saturating_mul(3).saturating_add(1))?;
    let mut entries = b.reserve(n)?;
    let mut digits = b.zeros(sites.len())?;
    let mut offsets = b.zeros::<usize>(sites.len())?;
    for term in terms {
        let t = child(term.child, b)?;
        let copies = usize::try_from(term.copies.get()).map_err(|_| Error::ShapeOverflow)?;
        for _ in 0..copies {
            for &(i, _) in t.tensor.entries() {
                decode(i, t.tensor.shape().extents(), &mut digits);
                let mut j = 0;
                for (a, (&digit, &offset)) in digits.iter().zip(&offsets).enumerate() {
                    j = j * shape.extents()[a] + digit + offset;
                }
                entries.push((j, 1));
            }
            for (offset, &width) in offsets.iter_mut().zip(t.tensor.shape().extents()) {
                *offset += width;
            }
        }
    }
    // Each embedding is lexicographically monotone. Successive copies
    // use strictly increasing disjoint intervals on the nonempty first axis,
    // so the combined COO buffer is already in canonical offset order.
    Ok(SparseTensor::from_sorted_entries(shape, entries, b)?)
}
