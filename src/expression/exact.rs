//! Exact invariants of the validated unweighted placement-expression DAG.
//!
//! Every valid node is nonzero and has entries in {0, 1}. Overlap products
//! group independent basis labels at common sites. Counted block sums put
//! every copy on its own local basis block at every site; they do not scale
//! its coefficients. These conventions are essential to the recurrences.

use super::{Arena, CircuitError, ExpressionPlan, NodeId, Op, SiteId};
use std::{cmp::Ordering, collections::BTreeMap, fmt, num::NonZeroUsize};

/// Logical resource limits for one exact expression query.
///
/// These limits do not bound elapsed time, the already-built arena, or
/// allocator and container overhead. Exact queries charge only reachable
/// nodes and never expand counted copies. They return no partial results.
#[derive(Clone, Copy, Debug)]
pub struct InvariantLimits {
    /// Maximum base-2^32 limbs of any computed exact value.
    /// Arithmetic scratch may hold one extra carry limb.
    pub max_limbs: NonZeroUsize,
    /// Credits for graph visits, edges, local dimension/cut scans, and
    /// exact-number work such as limb copies, additions and products.
    /// Exact comparisons are never replaced with floating-point estimates.
    pub max_work: usize,
}

impl Default for InvariantLimits {
    fn default() -> Self {
        Self {
            max_limbs: NonZeroUsize::new(128).expect("positive"),
            max_work: 1_000_000,
        }
    }
}

/// A checked exact-invariant query failure.
#[derive(Debug)]
pub enum InvariantError {
    /// Error from the underlying checked expression view.
    Circuit(CircuitError),
    /// The cut needs one flag per site of the root placement.
    CutLength { expected: usize, actual: usize },
    /// A needed exact quantity exceeds the limb cap.
    LimbLimit,
    /// Evaluation would exceed the requested work budget.
    WorkLimit,
    /// A child placement could not be embedded in the parent placement.
    PlacementMismatch,
}

impl fmt::Display for InvariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Circuit(error) => write!(f, "invalid expression: {error:?}"),
            Self::CutLength { expected, actual } => {
                write!(f, "cut needs {expected} flags, received {actual}")
            }
            Self::LimbLimit => f.write_str("exact value exceeds the invariant limb limit"),
            Self::WorkLimit => f.write_str("exact query exceeds the invariant work budget"),
            Self::PlacementMismatch => f.write_str("child placement does not embed in its parent"),
        }
    }
}

impl std::error::Error for InvariantError {}

impl From<CircuitError> for InvariantError {
    fn from(error: CircuitError) -> Self {
        Self::Circuit(error)
    }
}

/// An exact nonnegative expression invariant, stored in base 2^32.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExactInvariant(Vec<u32>);

impl ExactInvariant {
    /// Least-significant-first limbs; an empty slice is exactly zero.
    pub fn limbs_le(&self) -> &[u32] {
        &self.0
    }

    /// Whether this exact value is zero.
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Converts the exact value to u128 if representable.
    pub fn checked_value(&self) -> Option<u128> {
        (self.0.len() <= 4).then(|| {
            self.0
                .iter()
                .rev()
                .fold(0, |value, &digit| (value << 32) | u128::from(digit))
        })
    }

    /// Binary logarithm estimate, or `None` if the value is zero.
    pub fn log2(&self) -> Option<f64> {
        if self.0.is_empty() {
            return None;
        }
        let offset = self.0.len().saturating_sub(3);
        let leading = self.0[offset..]
            .iter()
            .rev()
            .fold(0u128, |value, &digit| (value << 32) | u128::from(digit));
        Some((leading as f64).log2() + 32. * offset as f64)
    }

    fn from_u128(mut value: u128) -> Self {
        let mut limbs = Vec::new();
        while value != 0 {
            limbs.push(value as u32);
            value >>= 32;
        }
        Self(limbs)
    }
}

impl Ord for ExactInvariant {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}

impl PartialOrd for ExactInvariant {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact dimensions and entry counts for an expression node.
#[derive(Clone, Debug)]
pub struct ExpressionInvariants {
    /// Dimensions in the root's canonical site order.
    local_dimensions: Vec<ExactInvariant>,
    /// Product of local dimensions, counting zero entries too.
    ambient_entry_count: ExactInvariant,
    /// Nonzero entries, also the exact squared Frobenius norm.
    nonzero_entry_count: ExactInvariant,
}

impl ExpressionInvariants {
    /// The dimensions in the root node's canonical site order.
    pub fn local_dimensions(&self) -> &[ExactInvariant] {
        &self.local_dimensions
    }

    /// All scalar entries of the ambient tensor format, including zeros.
    pub fn ambient_entry_count(&self) -> &ExactInvariant {
        &self.ambient_entry_count
    }

    /// Only the entries equal to one, not the ambient entry count.
    pub fn nonzero_entry_count(&self) -> &ExactInvariant {
        &self.nonzero_entry_count
    }

    /// Exact squared Frobenius norm in the unweighted 0/1 basis.
    pub fn squared_frobenius_norm(&self) -> &ExactInvariant {
        &self.nonzero_entry_count
    }

    /// Binary logarithm estimate of the Frobenius norm.
    pub fn log2_frobenius_norm(&self) -> Option<f64> {
        self.nonzero_entry_count.log2().map(|value| value / 2.)
    }
}

pub(super) struct Work {
    max_limbs: usize,
    remaining: usize,
}

impl Work {
    pub(super) fn new(limits: InvariantLimits) -> Self {
        Self {
            max_limbs: limits.max_limbs.get(),
            remaining: limits.max_work,
        }
    }

    pub(super) fn charge(&mut self, amount: usize) -> Result<(), InvariantError> {
        self.remaining = self
            .remaining
            .checked_sub(amount)
            .ok_or(InvariantError::WorkLimit)?;
        Ok(())
    }

    fn check(&self, value: ExactInvariant) -> Query<ExactInvariant> {
        if value.0.len() > self.max_limbs {
            return Err(InvariantError::LimbLimit);
        }
        Ok(value)
    }

    pub(super) fn clone_value(&mut self, value: &ExactInvariant) -> Query<ExactInvariant> {
        self.charge(value.0.len())?;
        Ok(value.clone())
    }

    pub(super) fn number(&mut self, value: u128) -> Query<ExactInvariant> {
        let len = (u128::BITS - value.leading_zeros()).div_ceil(32) as usize;
        if len > self.max_limbs {
            return Err(InvariantError::LimbLimit);
        }
        self.charge(len)?;
        Ok(ExactInvariant::from_u128(value))
    }

    pub(super) fn add(&mut self, a: &ExactInvariant, b: &ExactInvariant) -> Query<ExactInvariant> {
        let len = a.0.len().max(b.0.len());
        self.charge(len)?;
        let mut digits = Vec::with_capacity(len + 1);
        let mut carry = 0u64;
        for i in 0..len {
            let digit = u64::from(a.0.get(i).copied().unwrap_or_default())
                + u64::from(b.0.get(i).copied().unwrap_or_default())
                + carry;
            digits.push(digit as u32);
            carry = digit >> 32;
        }
        if carry != 0 {
            digits.push(carry as u32);
        }
        self.check(ExactInvariant(digits))
    }

    pub(super) fn mul(&mut self, a: &ExactInvariant, b: &ExactInvariant) -> Query<ExactInvariant> {
        if a.0.is_empty() || b.0.is_empty() {
            return Ok(ExactInvariant::default());
        }
        if a.0 == [1] {
            return self.clone_value(b);
        }
        if b.0 == [1] {
            return self.clone_value(a);
        }
        let len =
            a.0.len()
                .checked_add(b.0.len())
                .ok_or(InvariantError::LimbLimit)?;
        if len - 1 > self.max_limbs {
            return Err(InvariantError::LimbLimit);
        }
        let steps =
            a.0.len()
                .checked_mul(b.0.len())
                .ok_or(InvariantError::WorkLimit)?;
        self.charge(steps)?;
        self.charge(len)?;
        let mut digits = vec![0u32; len];
        for (i, &left) in a.0.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &right) in b.0.iter().enumerate() {
                // In base B = 2^32 this is at most (B-1)^2 + 2(B-1).
                let digit = u64::from(left) * u64::from(right) + u64::from(digits[i + j]) + carry;
                digits[i + j] = digit as u32;
                carry = digit >> 32;
            }
            digits[i + b.0.len()] = carry as u32;
        }
        if digits.last() == Some(&0) {
            digits.pop();
        }
        self.check(ExactInvariant(digits))
    }

    pub(super) fn pow(
        &mut self,
        base: &ExactInvariant,
        mut exponent: u128,
    ) -> Query<ExactInvariant> {
        if base.0 == [1] {
            return self.number(1);
        }
        let mut product = self.number(1)?;
        let mut factor = self.clone_value(base)?;
        while exponent != 0 {
            self.charge(1)?;
            if exponent & 1 != 0 {
                product = self.mul(&product, &factor)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                factor = self.mul(&factor, &factor)?;
            }
        }
        Ok(product)
    }
}

type Query<T> = Result<T, InvariantError>;

fn walk(
    arena: &Arena,
    root: NodeId,
    work: &mut Work,
    mut need_children: impl FnMut(&[SiteId], &mut Work) -> Query<bool>,
) -> Query<BTreeMap<usize, (NodeId, bool)>> {
    // Reject a foreign or unknown root before allocating the traversal.
    arena.node(root)?;
    let mut pending = vec![root];
    let mut nodes = BTreeMap::new();
    while let Some(id) = pending.pop() {
        work.charge(1)?;
        if nodes.contains_key(&id.index()) {
            continue;
        }
        let view = arena.node(id)?;
        let sites = arena.placement_sites(view.placement)?;
        let descend = need_children(sites, work)?;
        nodes.insert(id.index(), (id, descend));
        if !descend {
            continue;
        }
        match view.op {
            Op::Unit | Op::Diagonal { .. } => {}
            Op::Lift { child } | Op::Power { child, .. } => {
                work.charge(1)?;
                pending.push(*child);
            }
            Op::Product { children } => {
                work.charge(children.len())?;
                pending.extend(children);
            }
            Op::BlockSum { terms } => {
                work.charge(terms.len())?;
                pending.extend(terms.iter().map(|term| term.child));
            }
        }
    }
    Ok(nodes)
}

struct Stats {
    dims: Vec<ExactInvariant>,
    support: ExactInvariant,
}

fn combine_embedded(
    arena: &Arena,
    parent_sites: &[SiteId],
    parent: &mut Stats,
    child_id: NodeId,
    child: &Stats,
    work: &mut Work,
) -> Query<()> {
    let local_sites = arena.placement_sites(arena.node(child_id)?.placement)?;
    work.charge(local_sites.len())?;
    for (site, dimension) in local_sites.iter().zip(&child.dims) {
        let i = parent_sites
            .binary_search(site)
            .map_err(|_| InvariantError::PlacementMismatch)?;
        parent.dims[i] = work.mul(&parent.dims[i], dimension)?;
    }
    parent.support = work.mul(&parent.support, &child.support)?;
    Ok(())
}

/// Computes local dimensions, ambient entry count, and nonzero support.
/// Only reachable nodes are visited, once each, in topological order.
///
/// Products group independent basis labels even at overlapping sites.
/// Padded sites contribute dimension one. In a fully disjoint block sum,
/// local dimensions add before computing the ambient product; supports add
/// because entries in different blocks are disjoint.
pub fn expression_invariants(
    arena: &Arena,
    root: NodeId,
    limits: InvariantLimits,
) -> Result<ExpressionInvariants, InvariantError> {
    let mut work = Work::new(limits);
    let order = walk(arena, root, &mut work, |_, _| Ok(true))?;
    let mut stats = BTreeMap::<usize, Stats>::new();
    for (id, _) in order.into_values() {
        let view = arena.node(id)?;
        let sites = arena.placement_sites(view.placement)?;
        work.charge(sites.len())?;
        let initial = match view.op {
            Op::Unit | Op::Lift { .. } | Op::Product { .. } => work.number(1)?,
            Op::Diagonal { cardinality } => work.number(u128::from(cardinality.get()))?,
            Op::BlockSum { .. } | Op::Power { .. } => ExactInvariant::default(),
        };
        let mut result = Stats {
            dims: (0..sites.len())
                .map(|_| work.clone_value(&initial))
                .collect::<Query<_>>()?,
            support: initial,
        };
        match view.op {
            Op::Unit | Op::Diagonal { .. } => {}
            Op::Lift { child } => {
                combine_embedded(
                    arena,
                    sites,
                    &mut result,
                    *child,
                    &stats[&child.index()],
                    &mut work,
                )?;
            }
            Op::Product { children } => {
                for &child in children {
                    combine_embedded(
                        arena,
                        sites,
                        &mut result,
                        child,
                        &stats[&child.index()],
                        &mut work,
                    )?;
                }
            }
            Op::BlockSum { terms } => {
                for term in terms {
                    let child = &stats[&term.child.index()];
                    let copies = work.number(term.copies.get())?;
                    let scaled = work.mul(&child.support, &copies)?;
                    result.support = work.add(&result.support, &scaled)?;
                    for (dimension, child_dimension) in result.dims.iter_mut().zip(&child.dims) {
                        let scaled = work.mul(child_dimension, &copies)?;
                        *dimension = work.add(dimension, &scaled)?;
                    }
                }
            }
            Op::Power { child, copies } => {
                let child = &stats[&child.index()];
                result.support = work.pow(&child.support, copies.get())?;
                for (dimension, child_dimension) in result.dims.iter_mut().zip(&child.dims) {
                    *dimension = work.pow(child_dimension, copies.get())?;
                }
            }
        }
        stats.insert(id.index(), result);
    }
    let Stats { dims, support } = stats.remove(&root.index()).expect("validated root");
    let mut ambient = work.number(1)?;
    for dimension in &dims {
        ambient = work.mul(&ambient, dimension)?;
    }
    Ok(ExpressionInvariants {
        local_dimensions: dims,
        ambient_entry_count: ambient,
        nonzero_entry_count: support,
    })
}

fn proper_cut(sites: &[SiteId], root: &[SiteId], side: &[bool], work: &mut Work) -> Query<bool> {
    work.charge(sites.len())?;
    let Some((first, rest)) = sites.split_first() else {
        return Ok(false);
    };
    let flag = |site: &SiteId| -> Query<bool> {
        let i = root
            .binary_search(site)
            .map_err(|_| InvariantError::PlacementMismatch)?;
        Ok(side[i])
    };
    let first = flag(first)?;
    for site in rest {
        if flag(site)? != first {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Computes matrix rank exactly for a cut indexed by canonical root sites.
///
/// All node-local trivial cuts have rank one, including block sums. A proper
/// cut of a full-placement block sum can distinguish the copy label on each
/// side (each side has at least one site); only then is the matrix block
/// diagonal and its rank the sum of child ranks weighted by their copy counts.
/// Products and padding induce child-local cuts. Trivial children need no
/// descendants evaluated, so an overflow of unrelated dimensions does not
/// prevent a small answer.
pub fn expression_cut_rank(
    arena: &Arena,
    root: NodeId,
    side: &[bool],
    limits: InvariantLimits,
) -> Result<ExactInvariant, InvariantError> {
    let root_sites = arena.placement_sites(arena.node(root)?.placement)?;
    if side.len() != root_sites.len() {
        return Err(InvariantError::CutLength {
            expected: root_sites.len(),
            actual: side.len(),
        });
    }
    scalar_invariant(arena, root, limits, |sites, work| {
        proper_cut(sites, root_sites, side, work)
    })
}

/// Compute only the exact count of nonzero entries.
///
/// This does not compute local dimensions or ambient entry count. It can
/// therefore succeed under a limb cap which rejects the larger ambient
/// tensor. The count equals the squared Frobenius norm in the unweighted
/// 0/1 basis.
pub fn expression_support_count(
    arena: &Arena,
    root: NodeId,
    limits: InvariantLimits,
) -> Result<ExactInvariant, InvariantError> {
    scalar_invariant(arena, root, limits, |_, _| Ok(true))
}

// The nonzero support and the rank of proper cuts obey the same scalar
// recurrences. The rank query additionally replaces node-local trivial cuts
// by one before traversing their children.
fn scalar_invariant(
    arena: &Arena,
    root: NodeId,
    limits: InvariantLimits,
    descend: impl FnMut(&[SiteId], &mut Work) -> Query<bool>,
) -> Query<ExactInvariant> {
    let mut work = Work::new(limits);
    let order = walk(arena, root, &mut work, descend)?;
    let mut values = BTreeMap::<usize, ExactInvariant>::new();
    for (id, proper) in order.into_values() {
        let value = if proper {
            scalar_op(arena.node(id)?.op, &mut work, |child| {
                &values[&child.index()]
            })?
        } else {
            work.number(1)?
        };
        values.insert(id.index(), value);
    }
    Ok(values.remove(&root.index()).expect("validated root"))
}

// Share exactly the released scalar recurrence with the batched DAG analysis.
pub(super) fn scalar_op<'a>(
    op: &Op,
    work: &mut Work,
    child_rank: impl Fn(NodeId) -> &'a ExactInvariant,
) -> Query<ExactInvariant> {
    match op {
        Op::Unit => work.number(1),
        Op::Diagonal { cardinality } => work.number(u128::from(cardinality.get())),
        Op::Lift { child } => work.clone_value(child_rank(*child)),
        Op::Product { children } => {
            let mut rank = work.number(1)?;
            for &child in children {
                rank = work.mul(&rank, child_rank(child))?;
            }
            Ok(rank)
        }
        Op::BlockSum { terms } => {
            let mut rank = ExactInvariant::default();
            for term in terms {
                let copies = work.number(term.copies.get())?;
                let scaled = work.mul(child_rank(term.child), &copies)?;
                rank = work.add(&rank, &scaled)?;
            }
            Ok(rank)
        }
        Op::Power { child, copies } => work.pow(child_rank(*child), copies.get()),
    }
}

pub(super) struct ExactCutProfile {
    pub(super) active: Vec<bool>,
    pub(super) ranks: Vec<ExactInvariant>,
}

/// One root, one cut, one value per node in the existing plan. The caller
/// preflights its node / cut table size and shares Work across calls.
pub(super) fn cut_profile(
    plan: &ExpressionPlan<'_>,
    root_sites: &[SiteId],
    side: &[bool],
    work: &mut Work,
) -> Query<ExactCutProfile> {
    if side.len() != root_sites.len() {
        return Err(InvariantError::CutLength {
            expected: root_sites.len(),
            actual: side.len(),
        });
    }
    work.charge(plan.node_ids().len())?;
    let mut active = Vec::with_capacity(plan.node_ids().len());
    let mut ranks = Vec::with_capacity(plan.node_ids().len());
    let arena = plan.arena();
    for &id in plan.node_ids() {
        let view = arena.node(id)?;
        let split = proper_cut(
            arena.placement_sites(view.placement)?,
            root_sites,
            side,
            work,
        )?;
        let rank = if split {
            work.charge(view.op.children().count())?;
            scalar_op(view.op, work, |child| {
                &ranks[plan.slot(child).expect("plan has child")]
            })?
        } else {
            // The induced trivial cut has rank one, independently of the
            // operation. A descendant cannot be active on this cut.
            work.number(1)?
        };
        active.push(split);
        ranks.push(rank);
    }
    Ok(ExactCutProfile { active, ranks })
}

/// Positive anchored ratios. Both cross-products share the query's limb
/// and work limits; equality is never inferred from logarithms.
pub(super) fn ranks_proportional(
    work: &mut Work,
    first: &ExactInvariant,
    first_anchor: &ExactInvariant,
    second: &ExactInvariant,
    second_anchor: &ExactInvariant,
) -> Query<bool> {
    work.charge(first.0.len().saturating_add(first_anchor.0.len()))?;
    work.charge(second.0.len().saturating_add(second_anchor.0.len()))?;
    if (first == second && first_anchor == second_anchor)
        || (first == first_anchor && second == second_anchor)
    {
        return Ok(true);
    }
    let lhs = work.mul(first, second_anchor)?;
    let rhs = work.mul(second, first_anchor)?;
    work.charge(lhs.0.len().min(rhs.0.len()))?;
    Ok(lhs == rhs)
}
