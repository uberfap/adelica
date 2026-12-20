use crate::{Budget, Error, Limits, Resource, Shape, SparseTensor};
use adelica::expression::{Arena, BlockTerm, CircuitError, ExpressionLimits, NodeId, Op, SiteId};
use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BridgeLimits {
    pub materialization: Limits,
    pub max_nodes: usize,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BridgeError {
    Circuit(CircuitError),
    Explicit(Error),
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
        write!(f, "structured materialization error: {self:?}")
    }
}

impl std::error::Error for BridgeError {}

#[derive(Debug)]
pub struct Materialized {
    /// Arena site IDs by their original global numeric index, in axis order.
    pub sites: Vec<usize>,
    pub tensor: SparseTensor,
}

type Result<T> = std::result::Result<T, BridgeError>;

/// Materialize the nonzero structured grammar in an explicit 0/1 basis.
/// Canonical sites retain order. Sitewise products use child-list order
/// (left factor is the more significant digit). Full-block sums use declared
/// term, then copy order at every site. This is not a spectral evaluator.
pub fn materialize(arena: &Arena, root: NodeId, limits: BridgeLimits) -> Result<Materialized> {
    let plan = arena.plan_with_limits(
        &[root],
        ExpressionLimits {
            max_roots: 1,
            max_nodes: limits.max_nodes,
            max_edges: limits.max_edges,
        },
    )?;
    let ids = plan.node_ids();
    let mut budget = Budget::new(limits.materialization);
    let mut built = budget.reserve::<Built<'_>>(ids.len())?;
    for &id in ids {
        budget.work(1)?;
        let view = arena.node(id)?;
        let sites = arena.placement_sites(view.placement)?;
        budget.order(sites.len())?;
        let child = |id: NodeId| lookup(ids, &built, id);
        let tensor = match view.op {
            Op::Unit => unit(sites.len(), &mut budget)?,
            Op::Diagonal { cardinality } => diagonal(sites.len(), cardinality.get(), &mut budget)?,
            Op::Lift { child: id } => lift(sites, child(*id)?, &mut budget)?,
            Op::Product { children } => {
                let mut out = unit(sites.len(), &mut budget)?;
                for &id in children {
                    budget.work(1)?;
                    out = product(sites, &out, child(id)?, &mut budget)?;
                }
                out
            }
            Op::BlockSum { terms } => block_sum(sites, terms, child, &mut budget)?,
            Op::Power { child: id, copies } => {
                let x = child(*id)?;
                if sites != x.sites {
                    return Err(BridgeError::IncompatiblePlacement);
                }
                power(sites, &x.tensor, copies.get(), &mut budget)?
            }
        };
        built.push(Built { sites, tensor });
    }
    let at = ids
        .binary_search_by_key(&root.index(), |id| id.index())
        .map_err(|_| BridgeError::IncompatiblePlacement)?;
    let Built { sites, tensor } = built.swap_remove(at);
    let mut global = budget.reserve(sites.len())?;
    global.extend(sites.iter().map(|s| s.index()));
    Ok(Materialized {
        sites: global,
        tensor,
    })
}

struct Built<'a> {
    sites: &'a [SiteId],
    tensor: SparseTensor,
}

fn lookup<'a, 'b>(ids: &[NodeId], built: &'a [Built<'b>], id: NodeId) -> Result<&'a Built<'b>> {
    let at = ids
        .binary_search_by_key(&id.index(), |x| x.index())
        .map_err(|_| BridgeError::IncompatiblePlacement)?;
    built.get(at).ok_or(BridgeError::IncompatiblePlacement)
}

fn unit(axes: usize, b: &mut Budget) -> Result<SparseTensor> {
    let mut dims = b.reserve(axes)?;
    dims.resize(axes, 1);
    let shape = Shape::checked(&dims, b)?;
    b.entries(1)?;
    let mut entries = b.reserve(1)?;
    entries.push((0, 1));
    Ok(SparseTensor { shape, entries })
}

fn diagonal(axes: usize, d: u32, b: &mut Budget) -> Result<SparseTensor> {
    let d = usize::try_from(d).map_err(|_| Error::ShapeOverflow)?;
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
    Ok(SparseTensor { shape, entries })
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
    let mut dims = b.reserve(parent.len())?;
    dims.extend(
        map.iter()
            .map(|&p| p.map_or(1, |a| child.tensor.shape.extents[a])),
    );
    let shape = Shape::checked(&dims, b)?;
    b.entries(child.tensor.entries.len())?;
    b.work(child.tensor.entries.len())?;
    // Inserting radix-one axes into an order-preserving basis leaves flat indices unchanged.
    Ok(SparseTensor {
        shape,
        entries: b.copy(&child.tensor.entries)?,
    })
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
    let mut dims = b.reserve(map.len())?;
    for (&d, &p) in left.shape.extents.iter().zip(map) {
        dims.push(
            d.checked_mul(p.map_or(1, |a| right.shape.extents[a]))
                .ok_or(Error::ShapeOverflow)?,
        );
    }
    let shape = Shape::checked(&dims, b)?;
    let n = left
        .entries
        .len()
        .checked_mul(right.entries.len())
        .ok_or(Error::LimitExceeded(Resource::Entries))?;
    b.entries(n)?;
    b.loop_work(n, map.len().saturating_mul(3).saturating_add(1))?;
    b.sort_work(n)?;
    let mut ldigits = b.zeros(map.len())?;
    let mut rdigits = b.zeros(right.shape.extents.len())?;
    let mut entries = b.reserve(n)?;
    for &(l, _) in &left.entries {
        left.shape.decode(l, &mut ldigits);
        for &(r, _) in &right.entries {
            right.shape.decode(r, &mut rdigits);
            let mut i = 0;
            for (a, &p) in map.iter().enumerate() {
                let v = p.map_or(ldigits[a], |j| {
                    ldigits[a] * right.shape.extents[j] + rdigits[j]
                });
                i = i * shape.extents[a] + v;
            }
            entries.push((i, 1));
        }
    }
    entries.sort_unstable_by_key(|x| x.0);
    Ok(SparseTensor { shape, entries })
}

fn power(
    sites: &[SiteId],
    input: &SparseTensor,
    mut copies: u128,
    b: &mut Budget,
) -> Result<SparseTensor> {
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
    mut child: impl FnMut(NodeId) -> Result<&'a Built<'b>>,
    b: &mut Budget,
) -> Result<SparseTensor> {
    let mut dims = b.zeros::<usize>(sites.len())?;
    let mut n = 0_usize;
    b.loop_work(terms.len(), sites.len() + 1)?;
    for term in terms {
        let t = child(term.child)?;
        if sites != t.sites {
            return Err(BridgeError::IncompatiblePlacement);
        }
        let copies = usize::try_from(term.copies.get()).map_err(|_| Error::ShapeOverflow)?;
        for (total, &local) in dims.iter_mut().zip(&t.tensor.shape.extents) {
            *total = total
                .checked_add(local.checked_mul(copies).ok_or(Error::ShapeOverflow)?)
                .ok_or(Error::ShapeOverflow)?;
        }
        n = n
            .checked_add(
                t.tensor
                    .entries
                    .len()
                    .checked_mul(copies)
                    .ok_or(Error::LimitExceeded(Resource::Entries))?,
            )
            .ok_or(Error::LimitExceeded(Resource::Entries))?;
    }
    let shape = Shape::checked(&dims, b)?;
    b.entries(n)?;
    b.loop_work(n, sites.len().saturating_mul(3).saturating_add(1))?;
    b.sort_work(n)?;
    let mut entries = b.reserve(n)?;
    let mut digits = b.zeros(sites.len())?;
    let mut offsets = b.zeros::<usize>(sites.len())?;
    for term in terms {
        let t = child(term.child)?;
        let copies = usize::try_from(term.copies.get()).map_err(|_| Error::ShapeOverflow)?;
        for _ in 0..copies {
            for &(i, _) in &t.tensor.entries {
                t.tensor.shape.decode(i, &mut digits);
                let mut j = 0;
                for (a, (&digit, &offset)) in digits.iter().zip(&offsets).enumerate() {
                    j = j * shape.extents[a] + digit + offset;
                }
                entries.push((j, 1));
            }
            for (offset, &width) in offsets.iter_mut().zip(&t.tensor.shape.extents) {
                *offset += width;
            }
        }
    }
    entries.sort_unstable_by_key(|x| x.0);
    Ok(SparseTensor { shape, entries })
}
