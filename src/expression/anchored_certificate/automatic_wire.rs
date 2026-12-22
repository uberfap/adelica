//! Exact two-anchor reduction of wire-product placement to integral max flow.

use super::*;
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Independent budgets for proposal generation and exact certificate replay.
#[derive(Clone, Copy, Debug)]
pub struct WireLowerWitnessLimits {
    /// Structural, rational-verifier and exact-log limits for the result.
    pub certificate: AnchoredCertificateLimits,
    /// Abstract synthesis work: nodes, edges, residual scans, augmentations,
    /// and witness records. This does not account for wall time or memory bytes.
    pub max_work: usize,
}

impl Default for WireLowerWitnessLimits {
    fn default() -> Self {
        Self {
            certificate: AnchoredCertificateLimits::default(),
            max_work: 1_000_000,
        }
    }
}

/// Independently replayable lower witness and an optimal relaxed placement.
#[derive(Clone, Debug)]
pub struct AutomaticWireLowerWitness {
    /// Pass these components unchanged to the anchored certificate verifier.
    pub components: Vec<AnchoredWitnessComponent>,
    /// Lower bound already replayed by the existing verifier.
    pub lower: Q,
    /// Exact integer capacity of the terminal cut.
    pub cut_capacity: u128,
    /// A min-cut placement assigning free labels to the two anchor points.
    /// This is for collision-relaxed replay only unless independently
    /// checked for distinct-site feasibility.
    pub relaxed_free_sites: Vec<RationalFreeSite>,
}

/// Why an exact automatic wire witness could not be produced.
#[derive(Debug)]
#[non_exhaustive]
pub enum WireLowerWitnessError {
    /// The problem does not have exactly two distinct rational anchors.
    TwoAnchorsRequired,
    /// The nonzero anchor distance is not a rational square root.
    IrrationalAnchorDistance,
    /// The indicated node is outside the supported wire-product grammar.
    UnsupportedNode(NodeId),
    /// The integral reach or an edge capacity exceeds the supported range.
    CapacityLimit,
    /// Synthesis work exceeded its configured limit.
    WorkLimit,
    /// Arena, arithmetic, allocation or independent lower replay failed.
    Certificate(AnchoredCertificateError),
    /// The replayed witness and the independently computed cut disagree.
    Inconsistent,
}

impl fmt::Display for WireLowerWitnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TwoAnchorsRequired => f.write_str("exactly two distinct anchors are required"),
            Self::IrrationalAnchorDistance => f.write_str("anchor distance is not rational"),
            Self::UnsupportedNode(node) => {
                write!(f, "node {} is not a supported wire operation", node.index())
            }
            Self::CapacityLimit => f.write_str("wire reach or capacity limit exceeded"),
            Self::WorkLimit => f.write_str("wire witness synthesis work limit exceeded"),
            Self::Certificate(error) => error.fmt(f),
            Self::Inconsistent => f.write_str("wire cut and replayed certificate disagree"),
        }
    }
}

impl std::error::Error for WireLowerWitnessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Certificate(error) => Some(error),
            _ => None,
        }
    }
}

impl From<AnchoredCertificateError> for WireLowerWitnessError {
    fn from(error: AnchoredCertificateError) -> Self {
        Self::Certificate(error)
    }
}

impl From<CircuitError> for WireLowerWitnessError {
    fn from(error: CircuitError) -> Self {
        Self::Certificate(error.into())
    }
}

type Synthesis<T> = Result<T, WireLowerWitnessError>;
use WireLowerWitnessError as Error;

struct Budget(usize);

impl Budget {
    fn charge(&mut self, work: usize) -> Synthesis<()> {
        self.0 = self.0.checked_sub(work).ok_or(Error::WorkLimit)?;
        Ok(())
    }
}

fn unit_direction(anchors: &[RationalAnchor; 2]) -> Synthesis<([Q; 2], Q)> {
    let [a, b] = anchors;
    let dx = b.point[0].sub(a.point[0])?;
    let dy = b.point[1].sub(a.point[1])?;
    if dx == Q::ZERO && dy == Q::ZERO {
        return Err(Error::TwoAnchorsRequired);
    }
    if dx == Q::ZERO || dy == Q::ZERO {
        // Avoid squaring a potentially large, exactly known axis distance.
        let nonzero = if dx == Q::ZERO { dy } else { dx };
        let sign = Q::integer(nonzero.numerator().signum());
        let length = nonzero.mul(sign)?;
        let direction = if dx == Q::ZERO {
            [Q::ZERO, sign]
        } else {
            [sign, Q::ZERO]
        };
        return Ok((direction, length));
    }
    let squared = dx.mul(dx)?.add(dy.mul(dy)?)?;
    let n2 = squared.numerator() as u128;
    let d2 = squared.denominator() as u128;
    let (n, d) = (n2.isqrt(), d2.isqrt());
    if n * n != n2 || d * d != d2 {
        return Err(Error::IrrationalAnchorDistance);
    }
    let reciprocal = Q::new(d as i128, n as i128)?;
    Ok((
        [dx.mul(reciprocal)?, dy.mul(reciprocal)?],
        Q::new(n as i128, d as i128)?,
    ))
}

#[derive(Clone, Copy)]
struct Wire {
    /// Slots in the root placement and edge index in the residual network.
    first: usize,
    second: usize,
    edge: usize,
    capacity: u64,
    log2: u32,
}

#[derive(Clone, Copy)]
struct ResidualEdge {
    to: usize,
    left: u64,
}

struct Flow {
    neighbors: Vec<Vec<usize>>,
    edges: Vec<ResidualEdge>,
}

impl Flow {
    fn add(&mut self, a: usize, b: usize, c: u64) -> usize {
        let i = self.edges.len();
        self.edges.push(ResidualEdge { to: b, left: c });
        self.edges.push(ResidualEdge { to: a, left: c });
        self.neighbors[a].push(i);
        self.neighbors[b].push(i + 1);
        i
    }

    fn max_flow(
        &mut self,
        source: usize,
        sink: usize,
        budget: &mut Budget,
    ) -> Synthesis<(u128, Vec<Option<usize>>)> {
        let sites = self.neighbors.len();
        let mut parent = scratch(sites, None)?;
        let mut queue = VecDeque::new();
        queue
            .try_reserve(sites)
            .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
        let mut value = 0u128;
        loop {
            budget.charge(sites)?;
            parent.fill(None);
            parent[source] = Some(usize::MAX);
            queue.clear();
            queue.push_back(source);
            'search: while let Some(a) = queue.pop_front() {
                budget.charge(self.neighbors[a].len())?;
                for &edge in &self.neighbors[a] {
                    let step = self.edges[edge];
                    if step.left != 0 && parent[step.to].is_none() {
                        parent[step.to] = Some(edge);
                        if step.to == sink {
                            break 'search;
                        }
                        queue.push_back(step.to);
                    }
                }
            }
            if parent[sink].is_none() {
                return Ok((value, parent));
            }
            let mut add = u64::MAX;
            let mut v = sink;
            while v != source {
                budget.charge(1)?;
                let edge = parent[v].ok_or(Error::Inconsistent)?;
                add = add.min(self.edges[edge].left);
                v = self.edges[edge ^ 1].to;
            }
            value = value
                .checked_add(u128::from(add))
                .ok_or(Error::CapacityLimit)?;
            v = sink;
            while v != source {
                budget.charge(1)?;
                let edge = parent[v].ok_or(Error::Inconsistent)?;
                self.edges[edge].left -= add;
                // The two residuals sum to twice the original capacity,
                // bounded by u64::MAX when constructing the network.
                self.edges[edge ^ 1].left += add;
                v = self.edges[edge ^ 1].to;
            }
        }
    }
}

fn propagate(
    plan: &super::super::ExpressionPlan<'_>,
    reach: &mut [u128],
    child: NodeId,
    count: u128,
) -> Synthesis<()> {
    let slot = plan.slot(child).ok_or(Error::Inconsistent)?;
    reach[slot] = reach[slot].checked_add(count).ok_or(Error::CapacityLimit)?;
    Ok(())
}

fn collect_wires(
    arena: &Arena,
    root: NodeId,
    sites: &[SiteId],
    plan: &super::super::ExpressionPlan<'_>,
    budget: &mut Budget,
) -> Synthesis<(Flow, Vec<Option<Wire>>)> {
    let ids = plan.node_ids();
    budget.charge(ids.len())?;
    budget.charge(sites.len())?;
    let mut reach = scratch(ids.len(), 0u128)?;
    reach[plan.slot(root).ok_or(Error::Inconsistent)?] = 1;
    let mut wires = scratch(ids.len(), None)?;
    let mut flow = Flow {
        neighbors: scratch(sites.len(), Vec::new())?,
        edges: Vec::new(),
    };
    flow.edges
        .try_reserve(ids.len().saturating_mul(2))
        .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
    for (i, &id) in ids.iter().enumerate().rev() {
        let view = arena.node(id)?;
        let count = reach[i];
        match view.op {
            Op::Unit => {}
            Op::Lift { child } => {
                budget.charge(1)?;
                propagate(plan, &mut reach, *child, count)?;
            }
            Op::Power { child, copies } => {
                budget.charge(1)?;
                let c = count
                    .checked_mul(copies.get())
                    .ok_or(Error::CapacityLimit)?;
                propagate(plan, &mut reach, *child, c)?;
            }
            Op::Product { children } => {
                budget.charge(children.len())?;
                for &child in children {
                    propagate(plan, &mut reach, child, count)?;
                }
            }
            Op::Diagonal { cardinality } => {
                let cardinality = cardinality.get();
                let support = arena.placement_sites(view.placement)?;
                if cardinality == 1 || support.len() <= 1 {
                    continue; // exactly zero cost
                }
                let [a, b] = support else {
                    return Err(Error::UnsupportedNode(id));
                };
                if !cardinality.is_power_of_two() {
                    return Err(Error::UnsupportedNode(id));
                }
                let log2 = cardinality.trailing_zeros();
                let capacity = count
                    .checked_mul(u128::from(log2))
                    .and_then(|c| u64::try_from(c).ok())
                    .filter(|&c| c != 0 && c <= u64::MAX / 2)
                    .ok_or(Error::CapacityLimit)?;
                let first = sites.binary_search(a).map_err(|_| Error::Inconsistent)?;
                let second = sites.binary_search(b).map_err(|_| Error::Inconsistent)?;
                for e in [first, second] {
                    flow.neighbors[e]
                        .try_reserve(1)
                        .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
                }
                let edge = flow.add(first, second, capacity);
                wires[i] = Some(Wire {
                    first,
                    second,
                    edge,
                    capacity,
                    log2,
                });
            }
            Op::BlockSum { .. } => return Err(Error::UnsupportedNode(id)),
        }
    }
    Ok((flow, wires))
}

fn arcs_for_direction(
    mut positive: SiteId,
    mut negative: SiteId,
    [mut x, mut y]: [Q; 2],
) -> Synthesis<Vec<CertificateArc>> {
    if x.numerator() < 0 {
        x = Q::ZERO.sub(x)?;
        y = Q::ZERO.sub(y)?;
        std::mem::swap(&mut positive, &mut negative);
    }
    // The two widths with successive opposite endpoints on the upper
    // semicircle yield exactly (sin theta,-cos theta) = (x,y).
    let mid = [Q::ZERO.sub(y)?, x];
    let start = [Q::ONE, Q::ZERO];
    let end = [Q::integer(-1), Q::ZERO];
    let mut arcs = scratch(
        2,
        CertificateArc {
            end,
            positive,
            negative,
        },
    )?;
    arcs.clear();
    if mid != start {
        arcs.push(CertificateArc {
            end: mid,
            positive,
            negative,
        });
    }
    if mid != end {
        arcs.push(CertificateArc {
            end,
            positive: negative,
            negative: positive,
        });
    }
    Ok(arcs)
}

fn probability_cmp(a: Q, b: Q) -> Ordering {
    // All mix thresholds have numerators and denominators bounded by
    // the integral wire capacity (at most u64::MAX / 2).
    (a.numerator() as u128 * b.denominator() as u128)
        .cmp(&(b.numerator() as u128 * a.denominator() as u128))
}

fn make_components(
    plan: &super::super::ExpressionPlan<'_>,
    sites: &[SiteId],
    wires: &[Option<Wire>],
    flow: &Flow,
    direction: [Q; 2],
    budget: &mut Budget,
    max_components: usize,
) -> Synthesis<Vec<AnchoredWitnessComponent>> {
    let ids = plan.node_ids();
    let mut thresholds = scratch(ids.len().saturating_add(1), Q::ONE)?;
    let mut factors = scratch(ids.len(), (Q::ZERO, true))?;
    let mut n_thresholds = 0;
    for (i, wire) in wires.iter().enumerate() {
        if let Some(w) = wire {
            let remaining = flow.edges[w.edge].left;
            let p = Q::new(
                i128::from(w.capacity.abs_diff(remaining)),
                i128::from(w.capacity),
            )?;
            factors[i] = (p, remaining <= w.capacity);
            if p != Q::ZERO {
                thresholds[n_thresholds] = p;
                n_thresholds += 1;
            }
        }
    }
    thresholds.truncate(n_thresholds + 1); // keep the final threshold 1
    let n = thresholds.len();
    let sort_work = n
        .checked_mul(usize::BITS as usize - n.leading_zeros() as usize)
        .ok_or(Error::WorkLimit)?;
    budget.charge(sort_work)?;
    thresholds.sort_unstable_by(|&a, &b| probability_cmp(a, b));
    thresholds.dedup();
    if thresholds.len() > max_components {
        return Err(AnchoredCertificateError::ComponentLimit.into());
    }
    budget.charge(
        ids.len()
            .checked_mul(thresholds.len())
            .ok_or(Error::WorkLimit)?,
    )?;
    let mut components = Vec::new();
    components
        .try_reserve_exact(thresholds.len())
        .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
    let mut previous = Q::ZERO;
    for t in thresholds {
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(ids.len())
            .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
        for (i, &node) in ids.iter().enumerate() {
            if let Some(w) = wires[i] {
                let mut arcs = Vec::new();
                let (p, forward) = factors[i];
                if probability_cmp(t, p).is_le() {
                    let (a, b) = (sites[w.first], sites[w.second]);
                    let (positive, negative) = if forward { (b, a) } else { (a, b) };
                    arcs = arcs_for_direction(positive, negative, direction)?;
                }
                nodes.push(AnchoredNodeWitness::Diagonal {
                    node,
                    arcs,
                    log2_lower: Q::integer(i128::from(w.log2)),
                });
            } else if matches!(plan.arena().node(node)?.op, Op::Diagonal { .. }) {
                nodes.push(AnchoredNodeWitness::Diagonal {
                    node,
                    arcs: Vec::new(),
                    log2_lower: Q::ZERO,
                });
            } else {
                nodes.push(AnchoredNodeWitness::Deterministic(node));
            }
        }
        components.push(AnchoredWitnessComponent {
            weight: t.sub(previous)?,
            nodes,
        });
        previous = t;
    }
    Ok(components)
}

/// Synthesize an optimal lower witness for an expression of two-site wires
/// with power-of-two cardinalities, exactly two rational anchors, and a
/// rational anchor distance.
///
/// Units, zero-cost diagonals, lifts, independent products (including repeated
/// children), and powers are supported. Nontrivial multi-site diagonals and
/// counted sums are not. A two-terminal flow sends forces preserving exact
/// free-site balance. The unmodified lower verifier checks the result before
/// it is returned. The accompanying cut placement proves the optimum of the
/// collision-relaxed problem; it need not be a distinct-site placement.
///
/// # Errors
/// Invalid or unsupported instances, work/capacity limits, allocation or
/// arithmetic failures and verifier rejection return no partial witness.
/// An individual wire capacity must fit in half of a u64, and the final
/// mixture must fit the supplied verifier's rational and resource limits.
pub fn synthesize_two_anchor_wire_lower_witness(
    arena: &Arena,
    root: NodeId,
    anchors: &[RationalAnchor],
    limits: WireLowerWitnessLimits,
) -> Synthesis<AutomaticWireLowerWitness> {
    let anchors: &[RationalAnchor; 2] =
        anchors.try_into().map_err(|_| Error::TwoAnchorsRequired)?;
    let [source_anchor, sink_anchor] = anchors;
    if source_anchor.site == sink_anchor.site {
        return Err(Error::TwoAnchorsRequired);
    }
    let sites = arena.placement_sites(arena.node(root)?.placement)?;
    if sites.len() > limits.certificate.max_sites {
        return Err(AnchoredCertificateError::SiteLimit.into());
    }
    let source = sites
        .binary_search(&source_anchor.site)
        .map_err(|_| AnchoredCertificateError::Anchors)?;
    let sink = sites
        .binary_search(&sink_anchor.site)
        .map_err(|_| AnchoredCertificateError::Anchors)?;
    let (direction, length) = unit_direction(anchors)?;
    let plan = arena.plan_with_limits(&[root], limits.certificate.plan)?;
    let mut budget = Budget(limits.max_work);
    let (mut flow, wires) = collect_wires(arena, root, sites, &plan, &mut budget)?;
    let (value, reachable) = flow.max_flow(source, sink, &mut budget)?;
    budget.charge(wires.len())?;
    let cut_capacity = wires
        .iter()
        .flatten()
        .filter(|w| reachable[w.first].is_some() != reachable[w.second].is_some())
        .try_fold(0u128, |sum, w| {
            sum.checked_add(u128::from(w.capacity))
                .ok_or(Error::CapacityLimit)
        })?;
    if cut_capacity != value {
        return Err(Error::Inconsistent);
    }
    let components = make_components(
        &plan,
        sites,
        &wires,
        &flow,
        direction,
        &mut budget,
        limits.certificate.max_components,
    )?;
    let lower = verify_anchored_lower_bound(arena, root, anchors, &components, limits.certificate)?;
    if lower != length.mul_count(cut_capacity)? {
        return Err(Error::Inconsistent);
    }
    budget.charge(sites.len())?;
    let mut relaxed_free_sites = Vec::new();
    relaxed_free_sites
        .try_reserve_exact(sites.len() - 2)
        .map_err(|_| AnchoredCertificateError::ScratchAllocation)?;
    for (i, &site) in sites.iter().enumerate() {
        if i != source && i != sink {
            let point = if reachable[i].is_some() {
                source_anchor.point
            } else {
                sink_anchor.point
            };
            relaxed_free_sites.push(RationalFreeSite { site, point });
        }
    }
    Ok(AutomaticWireLowerWitness {
        components,
        lower,
        cut_capacity,
        relaxed_free_sites,
    })
}
