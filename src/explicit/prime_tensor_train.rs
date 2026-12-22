//! Exact finite-field amplitudes for a caller-ordered tensor train.
//!
//! Construction selects full-rank column factors by exact elimination.
//! Replay is a separate contraction of the returned cores; it does not
//! perform elimination. The branching-tree API only checks edge capacities.

use std::{error, fmt, num::NonZeroUsize};

use super::prime_field::{factor_residue_rows, rank_residue_rows};
use super::storage::Budget;
use super::{Error, Limits, PrimeField, Resource, Shape};

/// A malformed request or an exceeded exact tensor-network limit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrimeTensorTrainError {
    /// Explicit shape, input length, work, or allocation error.
    Explicit(Error),
    /// The replay is bound to the field used for construction.
    FieldMismatch {
        /// Modulus stored with the cores.
        expected: PrimeField,
        /// Modulus proposed for replay.
        actual: PrimeField,
    },
    /// The supplied extents do not match the stored original-axis shape.
    ShapeMismatch,
    /// A branching-tree request must have at least one vertex.
    EmptyTree,
    /// A tree on `vertices` axes must have exactly `vertices - 1` edges.
    TreeEdgeCount {
        /// Number of axes.
        vertices: usize,
        /// Number of supplied edges.
        edges: usize,
    },
    /// This edge closes a cycle, including a self-loop or repeated edge.
    TreeCycle(usize),
}

impl From<Error> for PrimeTensorTrainError {
    fn from(value: Error) -> Self {
        Self::Explicit(value)
    }
}

impl fmt::Display for PrimeTensorTrainError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Explicit(error) => fmt::Display::fmt(error, out),
            Self::FieldMismatch { expected, actual } => write!(
                out,
                "tensor train is over F_{}, not F_{}",
                expected.modulus(),
                actual.modulus()
            ),
            Self::ShapeMismatch => write!(out, "tensor train extents do not match the input"),
            Self::EmptyTree => write!(out, "tensor tree requires at least one axis"),
            Self::TreeEdgeCount { vertices, edges } => {
                write!(out, "a tree on {vertices} axes cannot have {edges} edges")
            }
            Self::TreeCycle(edge) => write!(out, "edge {edge} closes a tensor-tree cycle"),
        }
    }
}

impl error::Error for PrimeTensorTrainError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Explicit(error) => Some(error),
            _ => None,
        }
    }
}

/// One immutable field-valued core, in (left bond, physical, right bond) order.
///
/// Core entries are canonical unsigned residues in the owning train's field.
/// They are not an instance of the crate's signed integer tensor storage.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeTensorTrainCore {
    axis: usize,
    left: usize,
    physical: usize,
    right: usize,
    entries: Vec<u64>,
}

impl PrimeTensorTrainCore {
    /// Original zero-based axis represented by the physical index.
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Left bond size, physical extent, and right bond size.
    pub fn dimensions(&self) -> [usize; 3] {
        [self.left, self.physical, self.right]
    }

    /// Canonical residues with the right bond varying fastest.
    pub fn entries(&self) -> &[u64] {
        &self.entries
    }

    /// Get one entry, or return `None` if any index is out of bounds.
    pub fn get(&self, left: usize, physical: usize, right: usize) -> Option<u64> {
        (left < self.left && physical < self.physical && right < self.right)
            .then(|| self.entries[(left * self.physical + physical) * self.right + right])
    }
}

/// An exact tensor train in a caller-supplied path order over one prime field.
///
/// The path order can be read from `cores().iter().map(PrimeTensorTrainCore::axis)`.
/// The original shape is preserved for entry replay.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeTensorTrain {
    shape: Shape,
    field: PrimeField,
    cores: Vec<PrimeTensorTrainCore>,
    bonds: Vec<usize>,
    scalar: Option<u64>,
}

impl PrimeTensorTrain {
    /// Original input shape, in its original axis order.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The validated prime field carried by these cores.
    pub fn field(&self) -> PrimeField {
        self.field
    }

    /// Cores in the supplied path order.
    pub fn cores(&self) -> &[PrimeTensorTrainCore] {
        &self.cores
    }

    /// The internal bond sizes in path order, excluding the unit endpoints.
    pub fn bond_dimensions(&self) -> &[usize] {
        &self.bonds
    }

    /// The scalar residue for an empty shape; non-scalar trains return `None`.
    pub fn scalar(&self) -> Option<u64> {
        self.scalar
    }

    /// Independently contract all core slices into the original row-major order.
    ///
    /// The dense output and both frontier buffers count against `limits`.
    /// No partial output is returned on exhaustion.
    pub fn reconstruct(&self, limits: Limits) -> Result<Vec<u64>, PrimeTensorTrainError> {
        let mut budget = Budget::new(limits);
        let count = self.check_replay(&mut budget)?;
        let mut result = budget.reserve(count)?;
        self.replay(&mut budget, |_, value| {
            result.push(value);
            true
        })?;
        Ok(result)
    }

    /// Check the field, shape and every original-order entry modulo the field.
    ///
    /// Returns `Ok(false)` when a differing entry is witnessed. A successful
    /// equality check uses two frontier buffers but does not allocate a dense
    /// output. An exhausted check is an error, never a successful comparison.
    pub fn verify_against(
        &self,
        extents: &[usize],
        entries: &[u64],
        field: PrimeField,
        limits: Limits,
    ) -> Result<bool, PrimeTensorTrainError> {
        if self.field != field {
            return Err(PrimeTensorTrainError::FieldMismatch {
                expected: self.field,
                actual: field,
            });
        }
        let mut budget = Budget::new(limits);
        budget.order(extents.len())?;
        budget.work(extents.len())?;
        if extents != self.shape.extents() {
            return Err(PrimeTensorTrainError::ShapeMismatch);
        }
        check_entry_count(entries.len(), self.check_replay(&mut budget)?)?;
        Ok(self.replay(&mut budget, |offset, value| {
            value == field.reduce(entries[offset])
        })?)
    }

    fn check_replay(&self, budget: &mut Budget) -> Result<usize, Error> {
        budget.order(self.cores.len())?;
        budget.work(self.cores.len())?;
        for core in &self.cores {
            budget.entries(core.entries.len())?;
        }
        let count = self.shape.volume();
        budget.entries(count)?;
        Ok(count)
    }

    fn replay(
        &self,
        budget: &mut Budget,
        mut visit: impl FnMut(usize, u64) -> bool,
    ) -> Result<bool, Error> {
        if let Some(value) = self.scalar {
            budget.work(1)?;
            return Ok(visit(0, value));
        }

        let strides = row_major_strides(&self.shape, budget)?;
        budget.work(self.bonds.len())?;
        let width = self.bonds.iter().copied().max().unwrap_or(1);
        budget.entries(width)?;
        budget.loop_work(width, 2)?;
        let mut current = budget.zeros::<u64>(width)?;
        let mut next = budget.zeros::<u64>(width)?;
        for offset in 0..self.shape.volume() {
            budget.work(2)?;
            current[0] = 1;
            for core in &self.cores {
                budget.work(3)?;
                budget.loop_work(product(core.left, core.right)?, 2)?;
                let physical = (offset / strides[core.axis]) % core.physical;
                for (right, out) in next[..core.right].iter_mut().enumerate() {
                    let mut sum = 0;
                    for (left, &front) in current[..core.left].iter().enumerate() {
                        let entry =
                            core.entries[(left * core.physical + physical) * core.right + right];
                        sum = self.field.add(sum, self.field.multiply(front, entry));
                    }
                    *out = sum;
                }
                std::mem::swap(&mut current, &mut next);
            }
            if !visit(offset, current[0]) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Construct an exact tensor train for the supplied permutation of axes.
///
/// `entries` are dense, in original row-major axis order, and reduced modulo
/// `field`, including for moduli above `i64::MAX`. The bond dimensions for
/// a nonzero tensor equal its prefix-vs-suffix flattening ranks in `axis_order`.
/// The zero tensor has unit internal bonds. A scalar uses an empty path.
///
/// Successive rank factorizations preserve all entries. Each accumulated
/// prefix factor has full column rank, so its multiplication preserves the
/// rank at the next split; the dimensions are simultaneously minimal **for
/// this order**. This does not search for a smaller alternative axis order.
pub fn decompose_prime_tensor_train(
    extents: &[usize],
    entries: &[u64],
    axis_order: &[usize],
    field: PrimeField,
    limits: Limits,
) -> Result<PrimeTensorTrain, PrimeTensorTrainError> {
    let mut budget = Budget::new(limits);
    let shape = input_shape(extents, entries, &mut budget)?;
    validate_axes(axis_order, extents.len(), &mut budget)?;
    if extents.is_empty() {
        budget.work(1)?;
        return Ok(PrimeTensorTrain {
            shape,
            field,
            cores: Vec::new(),
            bonds: Vec::new(),
            scalar: Some(field.reduce(entries[0])),
        });
    }

    let strides = row_major_strides(&shape, &mut budget)?;
    let mut residual = permuted_entries(&shape, entries, axis_order, &strides, field, &mut budget)?;
    let mut cores = budget.reserve(axis_order.len())?;
    let mut bonds = budget.reserve(axis_order.len() - 1)?;
    let mut left = 1;
    let (&last, internal) = axis_order.split_last().expect("nonempty path");
    for &axis in internal {
        budget.work(2)?;
        let physical = extents[axis];
        let rows = product(left, physical)?;
        let columns = residual.len() / rows;
        let split = factor_residue_rows(rows, columns, &residual, field, &mut budget)?;
        let right = split.rank;
        cores.push(PrimeTensorTrainCore {
            axis,
            left,
            physical,
            right,
            entries: split.columns,
        });
        bonds.push(right);
        residual = split.coordinates;
        left = right;
    }
    budget.work(1)?;
    cores.push(PrimeTensorTrainCore {
        axis: last,
        left,
        physical: extents[last],
        right: 1,
        entries: residual,
    });
    Ok(PrimeTensorTrain {
        shape,
        field,
        cores,
        bonds,
        scalar: None,
    })
}

fn check_entry_count(actual: usize, expected: usize) -> Result<(), Error> {
    if actual != expected {
        return Err(Error::EntryCountMismatch { expected, actual });
    }
    Ok(())
}

fn input_shape(extents: &[usize], entries: &[u64], budget: &mut Budget) -> Result<Shape, Error> {
    let shape = Shape::checked(extents, budget)?;
    budget.entries(shape.volume())?;
    check_entry_count(entries.len(), shape.volume())?;
    Ok(shape)
}

fn check_axis(axis: usize, order: usize) -> Result<(), Error> {
    if axis >= order {
        return Err(Error::AxisOutOfRange { axis, order });
    }
    Ok(())
}

fn validate_axes(axes: &[usize], order: usize, budget: &mut Budget) -> Result<(), Error> {
    if axes.len() != order {
        return Err(Error::OrderMismatch {
            expected: order,
            actual: axes.len(),
        });
    }
    budget.loop_work(order, 2)?;
    let mut seen = budget.zeros::<bool>(order)?;
    for &axis in axes {
        check_axis(axis, order)?;
        if std::mem::replace(&mut seen[axis], true) {
            return Err(Error::DuplicateAxis(axis));
        }
    }
    Ok(())
}

fn row_major_strides(shape: &Shape, budget: &mut Budget) -> Result<Vec<usize>, Error> {
    let extents = shape.extents();
    budget.loop_work(extents.len(), 2)?;
    let mut strides = budget.zeros::<usize>(extents.len())?;
    let mut stride = 1;
    for (&extent, dest) in extents.iter().zip(&mut strides).rev() {
        *dest = stride;
        // Every partial product divides the already validated volume.
        stride *= extent;
    }
    Ok(strides)
}

fn permuted_entries(
    shape: &Shape,
    entries: &[u64],
    order: &[usize],
    strides: &[usize],
    field: PrimeField,
    budget: &mut Budget,
) -> Result<Vec<u64>, Error> {
    let mut values = budget.reserve(entries.len())?;
    budget.loop_work(entries.len(), 2)?;
    budget.loop_work(entries.len(), order.len())?;
    for mut id in 0..entries.len() {
        let mut offset = 0;
        for &axis in order.iter().rev() {
            let extent = shape.extents()[axis];
            offset += (id % extent) * strides[axis];
            id /= extent;
        }
        values.push(field.reduce(entries[offset]));
    }
    Ok(values)
}

fn product(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b)
        .ok_or(Error::LimitExceeded(Resource::Entries))
}

/// One positive proposed bond capacity between two input axes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimeTensorTreeEdge {
    /// The two zero-based input axes joined by this edge.
    pub axes: [usize; 2],
    /// Proposed bond dimension. A zero tensor also needs a positive bond.
    pub capacity: NonZeroUsize,
}

/// The exact split rank and proposed capacity for one supplied tree edge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimeTensorTreeEdgeRank {
    /// The input edge, kept in caller order and orientation.
    pub edge: PrimeTensorTreeEdge,
    /// Rank of the flattening across its two connected components.
    pub split_rank: usize,
}

impl PrimeTensorTreeEdgeRank {
    /// Lowest legal positive capacity for this edge.
    pub fn minimum_bond_dimension(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.split_rank).unwrap_or(NonZeroUsize::MIN)
    }

    /// Whether this edge can carry the exact tensor on the supplied tree.
    pub fn sufficient(&self) -> bool {
        self.edge.capacity >= self.minimum_bond_dimension()
    }
}

/// Exact feasibility of the supplied bond dimensions on a fixed tree.
///
/// The ranks are tied to the input tensor and its validated field. This
/// result gives edge-rank admission, not branching-tree cores or an
/// interchange certificate.
#[derive(Debug, Eq, PartialEq)]
pub struct PrimeTensorTreeAnalysis {
    field: PrimeField,
    edges: Vec<PrimeTensorTreeEdgeRank>,
    admitted: bool,
}

impl PrimeTensorTreeAnalysis {
    /// The field over which all split ranks were computed.
    pub fn field(&self) -> PrimeField {
        self.field
    }

    /// Exact per-edge ranks in caller order.
    pub fn edges(&self) -> &[PrimeTensorTreeEdgeRank] {
        &self.edges
    }

    /// Whether all supplied capacities admit an exact network on this tree.
    pub fn admitted(&self) -> bool {
        self.admitted
    }
}

#[derive(Clone, Copy)]
struct Arc {
    to: usize,
    next: Option<usize>,
}

fn root_of(vertex: usize, parents: &[usize], budget: &mut Budget) -> Result<usize, Error> {
    let mut root = vertex;
    while parents[root] != root {
        budget.work(1)?;
        root = parents[root];
    }
    Ok(root)
}

fn tree_adjacency(
    order: usize,
    edges: &[PrimeTensorTreeEdge],
    budget: &mut Budget,
) -> Result<(Vec<Option<usize>>, Vec<Arc>), PrimeTensorTrainError> {
    if order == 0 {
        return Err(PrimeTensorTrainError::EmptyTree);
    }
    if edges.len() != order - 1 {
        return Err(PrimeTensorTrainError::TreeEdgeCount {
            vertices: order,
            edges: edges.len(),
        });
    }

    budget.loop_work(order, 3)?;
    let mut heads = budget.zeros::<Option<usize>>(order)?;
    let mut parents = budget.reserve::<usize>(order)?;
    parents.extend(0..order);
    let mut sizes = budget.reserve::<usize>(order)?;
    sizes.resize(order, 1);
    let mut arcs = budget.reserve(product(edges.len(), 2)?)?;
    for (i, edge) in edges.iter().enumerate() {
        budget.work(4)?;
        let [a, b] = edge.axes;
        check_axis(a, order)?;
        check_axis(b, order)?;
        let mut ra = root_of(a, &parents, budget)?;
        let mut rb = root_of(b, &parents, budget)?;
        if ra == rb {
            return Err(PrimeTensorTrainError::TreeCycle(i));
        }
        if sizes[ra] < sizes[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        parents[rb] = ra;
        sizes[ra] += sizes[rb];
        for (from, to) in [(a, b), (b, a)] {
            let next = heads[from].replace(arcs.len());
            arcs.push(Arc { to, next });
        }
    }
    // n-1 accepted edges and no cycle imply connectivity.
    Ok((heads, arcs))
}

/// Test exact bond capacities on a caller-supplied tree on the tensor axes.
///
/// Each edge splits the tree into two components; its capacity must be at
/// least the corresponding flattening rank (and always positive).
/// These conditions are jointly necessary and sufficient on a tree. Cycles,
/// missing edges, duplicates and axes outside the shape are errors. Scalar
/// tensors have no vertices and are handled by the path API instead.
///
/// The implementation checks every edge using bounded dense field matrices.
/// It does not construct branching-tree cores, perform an order search, or
/// claim the same criterion for graphs with cycles.
pub fn analyze_prime_tensor_tree(
    extents: &[usize],
    entries: &[u64],
    edges: &[PrimeTensorTreeEdge],
    field: PrimeField,
    limits: Limits,
) -> Result<PrimeTensorTreeAnalysis, PrimeTensorTrainError> {
    let mut budget = Budget::new(limits);
    let shape = input_shape(extents, entries, &mut budget)?;
    let n = extents.len();
    let (heads, arcs) = tree_adjacency(n, edges, &mut budget)?;
    let strides = row_major_strides(&shape, &mut budget)?;
    budget.work(n)?;
    let mut component = budget.zeros::<bool>(n)?;
    let mut stack = budget.reserve::<usize>(n)?;
    let mut order = budget.reserve::<usize>(n)?;
    let mut ranks = budget.reserve(edges.len())?;
    let mut admitted = true;
    for (i, &edge) in edges.iter().enumerate() {
        budget.loop_work(n, 3)?;
        component.fill(false);
        order.clear();
        let start = edge.axes[0];
        component[start] = true;
        stack.push(start);
        while let Some(vertex) = stack.pop() {
            let mut cursor = heads[vertex];
            while let Some(at) = cursor {
                budget.work(1)?;
                let arc = arcs[at];
                if at / 2 != i && !component[arc.to] {
                    component[arc.to] = true;
                    stack.push(arc.to);
                }
                cursor = arc.next;
            }
        }
        let mut rows = 1;
        for (axis, &inside) in component.iter().enumerate() {
            if inside {
                rows *= extents[axis];
                order.push(axis);
            }
        }
        order.extend((0..n).filter(|&axis| !component[axis]));
        let values = permuted_entries(&shape, entries, &order, &strides, field, &mut budget)?;
        let columns = shape.volume() / rows;
        let split_rank = rank_residue_rows(rows, columns, values, field, &mut budget)?;
        let rank = PrimeTensorTreeEdgeRank { edge, split_rank };
        admitted &= rank.sufficient();
        ranks.push(rank);
    }
    Ok(PrimeTensorTreeAnalysis {
        field,
        edges: ranks,
        admitted,
    })
}
