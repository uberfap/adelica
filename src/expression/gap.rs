//! Cut information diagnostics for a single checked expression root.

use super::block_policy::{BlockPolicy, ZERO_LOG, block_policy, log_add, relative_slack};
use super::exact::{ExactCutProfile, Work, cut_profile, ranks_proportional};
use super::{
    Arena, BlockTerm, CircuitError, ExactInvariant, ExpressionLimits, ExpressionPlan,
    InvariantError, InvariantLimits, NodeId, Op,
};
use crate::cost::sum_costs;
use crate::planar_cuts::{PlanarCutBudget, PlanarCutError, planar_cuts};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU128;

/// Resource budgets for one diagnostic, without expanding powers or copies.
#[derive(Clone, Copy, Debug)]
pub struct SpectralGapLimits {
    /// Bounds for enumerating the positive-support planar cuts.
    pub geometry: PlanarCutBudget,
    /// Bounds for traversing the reachable expression DAG.
    pub plan: ExpressionLimits,
    /// A single shared exact-rank and cross-product budget for all cuts.
    pub exact: InvariantLimits,
    /// Maximum number of reachable nodes times positive-support cuts.
    pub max_node_cut_pairs: usize,
    /// Maximum number of nonempty cells of an optional cut observation.
    pub max_partition_cells: usize,
}

impl Default for SpectralGapLimits {
    fn default() -> Self {
        Self {
            geometry: PlanarCutBudget {
                max_pairs: 16_384,
                max_mask_entries: 65_536,
            },
            plan: ExpressionLimits {
                max_roots: 1,
                max_nodes: 16_384,
                max_edges: 65_536,
            },
            exact: InvariantLimits::default(),
            max_node_cut_pairs: 65_536,
            max_partition_cells: 256,
        }
    }
}

/// A structural failure or exhausted resource budget, never an approximate equality.
#[derive(Debug)]
pub enum SpectralGapError {
    /// Invalid expression or exceeded graph limits.
    Circuit(CircuitError),
    /// Could not enumerate exact positive support under the geometry budget.
    Geometry(PlanarCutError),
    /// Exact ranks or their proportionality checks exceeded exact limits.
    Exact(InvariantError),
    /// The number of node/cut pairs exceeded the limit.
    NodeCutBudget,
    /// A cut partition must supply one label per positive-support cut.
    PartitionLength {
        /// Number of positive-support cuts.
        expected: usize,
        /// Number of labels supplied.
        actual: usize,
    },
    /// The number of distinct partition cells exceeded the limit.
    PartitionBudget,
}

impl fmt::Display for SpectralGapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Circuit(e) => write!(f, "invalid expression plan: {e}"),
            Self::Geometry(e) => write!(f, "cannot enumerate planar cuts: {e}"),
            Self::Exact(e) => write!(f, "cannot compare exact cut ranks: {e}"),
            Self::NodeCutBudget => f.write_str("spectral gap node/cut budget exceeded"),
            Self::PartitionLength { expected, actual } => {
                write!(
                    f,
                    "partition needs {expected} cut labels, received {actual}"
                )
            }
            Self::PartitionBudget => f.write_str("spectral gap partition budget exceeded"),
        }
    }
}

impl std::error::Error for SpectralGapError {}

impl From<CircuitError> for SpectralGapError {
    fn from(value: CircuitError) -> Self {
        Self::Circuit(value)
    }
}

impl From<InvariantError> for SpectralGapError {
    fn from(value: InvariantError) -> Self {
        Self::Exact(value)
    }
}

/// An exact obstruction to proportional child-rank profiles at a counted sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RankProfileMismatch {
    /// Counted block-sum node whose children have different rank ratios.
    pub node: NodeId,
    /// Reference row in [SpectralGapDiagnostics::cuts].
    pub reference_cut: usize,
    /// Different active row in [SpectralGapDiagnostics::cuts].
    pub other_cut: usize,
    /// First term of the witnessed ratio (index in the node's term list).
    pub anchor_term: usize,
    /// Second term of the witnessed ratio.
    pub other_term: usize,
}

/// Equality of the mathematical values, not a threshold on numeric estimates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpectralGapEquality {
    /// All active rank profiles relevant to this observation are proportional.
    Equal,
    /// There is a strictly positive gap, with an exact mismatch witness.
    Strict(RankProfileMismatch),
}

/// One positive-support planar cut, even if its mass cannot be estimated.
#[derive(Clone, Debug)]
pub struct SpectralGapCut {
    /// Mask in canonical root site order, with the first site on the false side.
    pub side: Vec<bool>,
    /// Positive mass estimate, or unavailable. Never a zero-support marker.
    pub estimated_mass: Option<f64>,
    /// Exact flattening rank at the root on this cut.
    pub rank: ExactInvariant,
    /// Estimated mass times the binary logarithm of the rank.
    pub integrated_log_rank: Option<f64>,
}

/// One active counted sum's contribution on one cut (see the #69 proof).
#[derive(Clone, Debug)]
pub struct SpectralGapContribution {
    /// Counted block-sum node.
    pub node: NodeId,
    /// Index in [SpectralGapDiagnostics::cuts].
    pub cut: usize,
    /// Binary log of spectral-policy reach. Reach need not be a probability.
    /// Negative infinity means zero at the available precision.
    pub coarse_log2_reach: Option<f64>,
    /// Estimated reverse KL (in bits) from the frozen spectral policy to
    /// the cut-optimal policy. It is not weighted by mass or reach.
    pub reverse_kl_bits: Option<f64>,
    /// Estimated reach times cut mass times reverse KL.
    pub weighted_gap: Option<f64>,
}

/// Results for one cell of a requested partition, in increasing label order.
#[derive(Clone, Debug)]
pub struct SpectralGapCell {
    /// Caller-provided cell label.
    pub label: usize,
    /// Indices in [SpectralGapDiagnostics::cuts] assigned this label.
    pub cut_indices: Vec<usize>,
    /// Estimated conditional spectral recurrence using the cell's local masses.
    pub score: Option<f64>,
    /// Estimated contribution to refinement of the one-cell spectral policy.
    pub gain_from_coarse: Option<f64>,
    /// Whether this cell already attains its cut integral, checked exactly.
    pub equality_to_cut_integral: SpectralGapEquality,
}

/// Results for a requested cut observation/refinement.
#[derive(Clone, Debug)]
pub struct SpectralGapRefinement {
    /// Nonempty cells in increasing label order.
    pub cells: Vec<SpectralGapCell>,
    /// Estimated score summed over cells.
    pub score: Option<f64>,
    /// Estimated gain over no cut information, as nonnegative local regrets.
    pub gain_from_coarse: Option<f64>,
}

/// Spectral cost, integrated rank and a local explanation of their gap.
///
/// All numeric quantities are estimates, not intervals. A missing estimate
/// does not erase any exact cut, rank or mismatch. A reported floating-point
/// zero is not evidence for equality; use [Self::equality].
#[derive(Clone, Debug)]
pub struct SpectralGapDiagnostics {
    /// The existing geometric spectral-cost estimate at this root.
    pub spectral_cost: Option<f64>,
    /// Estimated integral of the base-two logarithm of flattening ranks.
    pub integrated_cut_cost: Option<f64>,
    /// Estimated gap computed from nonnegative local terms, not subtracting
    /// two rounded total costs.
    pub explained_gap: Option<f64>,
    /// Exact equality or strict inequality of spectral cost and cut integral.
    pub equality: SpectralGapEquality,
    /// Positive-support cuts in lexicographic canonical mask order.
    pub cuts: Vec<SpectralGapCut>,
    /// Active sum/cut terms, in plan order and then by cut index.
    pub contributions: Vec<SpectralGapContribution>,
    /// Optional analysis for the caller's cut partition.
    pub refinement: Option<SpectralGapRefinement>,
}

#[derive(Clone)]
struct CutInput {
    side: Vec<bool>,
    mass: Option<f64>,
}

type Terms = Vec<(f64, NonZeroU128)>;

/// Explain the difference between spectral cost and integrated cut log rank.
///
/// Only the explicitly supported expression grammar is analyzed. Supply an
/// optional label for each exact positive-support cut in lexicographic mask
/// order (false before true, first flag false). Equal labels form one cell.
/// The geometry query bounds support enumeration separately. All obtained
/// cuts remain in the result, even if an estimated mass is unavailable.
/// Exact equality is determined by comparisons of integer cross-products;
/// budgets also apply to those products. Errors return no partial results.
///
/// # Errors
///
/// Rejects an invalid root or partition, a failed exact query, or a budget
/// overrun. Unavailable floating-point estimates are instead returned as
/// `None` fields.
pub fn spectral_gap_diagnostics(
    arena: &Arena,
    root: NodeId,
    limits: SpectralGapLimits,
    partition_labels: Option<&[usize]>,
) -> Result<SpectralGapDiagnostics, SpectralGapError> {
    let plan = arena.plan_with_limits(&[root], limits.plan)?;
    let sites = arena.placement_sites(arena.node(root)?.placement)?;
    let points: Vec<_> = sites
        .iter()
        .map(|site| arena.points()[site.index()])
        .collect();
    let cuts = planar_cuts(&points, limits.geometry)
        .map_err(SpectralGapError::Geometry)?
        .into_iter()
        .map(|cut| CutInput {
            side: cut.side,
            mass: cut
                .measure
                .estimated_mass
                .filter(|m| m.is_finite() && *m > 0.),
        })
        .collect();
    analyze_cuts(&plan, root, cuts, limits, partition_labels)
}

fn analyze_cuts(
    plan: &ExpressionPlan<'_>,
    root: NodeId,
    cuts: Vec<CutInput>,
    limits: SpectralGapLimits,
    partition_labels: Option<&[usize]>,
) -> Result<SpectralGapDiagnostics, SpectralGapError> {
    let nodes = plan.node_ids();
    if nodes
        .len()
        .checked_mul(cuts.len())
        .is_none_or(|pairs| pairs > limits.max_node_cut_pairs)
    {
        return Err(SpectralGapError::NodeCutBudget);
    }
    let partition = group_partition(cuts.len(), partition_labels, limits.max_partition_cells)?;
    let sites = plan
        .arena()
        .placement_sites(plan.arena().node(root)?.placement)?;
    let views = nodes
        .iter()
        .map(|&id| plan.arena().node(id))
        .collect::<Result<Vec<_>, _>>()?;
    let ops: Vec<_> = views.iter().map(|view| view.op).collect();
    let root_slot = slot(plan, root);
    let indices: Vec<_> = (0..cuts.len()).collect();
    let mut work = Work::new(limits.exact);
    let profiles = cuts
        .iter()
        .map(|cut| cut_profile(plan, sites, &cut.side, &mut work))
        .collect::<Result<Vec<_>, _>>()?;
    let equality = exact_equality(plan, &ops, &profiles, &indices, &mut work)?;
    let coarse = plan.evaluate_all().ok();
    let policies = coarse
        .as_ref()
        .and_then(|values| coarse_policies(plan, &views, values, &profiles, &indices));
    let reach = policies
        .as_ref()
        .map(|p| coarse_reach(plan, &ops, p, root_slot));
    let (contributions, log_total) = explain_cuts(
        plan,
        &ops,
        &cuts,
        &profiles,
        policies.as_deref(),
        reach.as_deref(),
        equality,
    );
    let explained_gap = log_total.and_then(linear_from_log);
    let refinement = partition
        .map(|partition| {
            if partition.len() == 1 {
                // Relabeling every cut with one label reveals nothing.
                // Reuse the spectral evaluation even if a cut mass is
                // unavailable or rounded cell weights drift from the hull.
                let (label, cut_indices) = partition.into_iter().next().expect("one cell");
                let score = coarse.as_ref().map(|h| h[root_slot]);
                return Ok(SpectralGapRefinement {
                    cells: vec![SpectralGapCell {
                        label,
                        cut_indices,
                        score,
                        gain_from_coarse: Some(0.),
                        equality_to_cut_integral: equality,
                    }],
                    score,
                    gain_from_coarse: Some(0.),
                });
            }
            let mut cells = Vec::with_capacity(partition.len());
            let mut log_total = Some(ZERO_LOG);
            for (label, cut_indices) in partition {
                let cell_equality = if equality == SpectralGapEquality::Equal {
                    equality
                } else {
                    exact_equality(plan, &ops, &profiles, &cut_indices, &mut work)?
                };
                let solved = conditional_scores(plan, &ops, &profiles, &cuts, &cut_indices);
                let log_gain = if equality == SpectralGapEquality::Equal {
                    Some(ZERO_LOG)
                } else {
                    policies
                        .as_deref()
                        .zip(reach.as_deref())
                        .and_then(|(source, reach)| {
                            let (_, targets) = solved.as_ref()?;
                            cell_gain(&ops, source, reach, targets)
                        })
                };
                log_total = log_total.zip(log_gain).map(|(x, y)| log_add(x, y));
                cells.push(SpectralGapCell {
                    label,
                    cut_indices,
                    score: solved.map(|(h, _)| h[root_slot]),
                    gain_from_coarse: log_gain.and_then(linear_from_log),
                    equality_to_cut_integral: cell_equality,
                });
            }
            Ok::<_, SpectralGapError>(SpectralGapRefinement {
                score: sum_costs(cells.iter().map(|cell| cell.score)),
                gain_from_coarse: log_total.and_then(linear_from_log),
                cells,
            })
        })
        .transpose()?;
    let cuts: Vec<_> = cuts
        .into_iter()
        .zip(profiles)
        .map(|(cut, mut profile)| {
            let rank = profile.ranks.swap_remove(root_slot);
            let integrated_log_rank = weighted_log_rank(&rank, cut.mass);
            SpectralGapCut {
                side: cut.side,
                estimated_mass: cut.mass,
                rank,
                integrated_log_rank,
            }
        })
        .collect();
    let integrated_cut_cost = sum_costs(cuts.iter().map(|row| row.integrated_log_rank));
    Ok(SpectralGapDiagnostics {
        spectral_cost: coarse.map(|h| h[root_slot]),
        integrated_cut_cost,
        explained_gap,
        equality,
        cuts,
        contributions,
        refinement,
    })
}

fn slot(plan: &ExpressionPlan<'_>, id: NodeId) -> usize {
    plan.slot(id)
        .expect("a planned parent has all its children")
}

fn group_partition(
    cut_count: usize,
    partition_labels: Option<&[usize]>,
    max_cells: usize,
) -> Result<Option<BTreeMap<usize, Vec<usize>>>, SpectralGapError> {
    let Some(labels) = partition_labels else {
        return Ok(None);
    };
    if labels.len() != cut_count {
        return Err(SpectralGapError::PartitionLength {
            expected: cut_count,
            actual: labels.len(),
        });
    }
    let mut cells = BTreeMap::<_, Vec<_>>::new();
    for (cut, &label) in labels.iter().enumerate() {
        if cells.len() == max_cells && !cells.contains_key(&label) {
            return Err(SpectralGapError::PartitionBudget);
        }
        cells.entry(label).or_default().push(cut);
    }
    Ok(Some(cells))
}

fn exact_equality(
    plan: &ExpressionPlan<'_>,
    ops: &[&Op],
    profiles: &[ExactCutProfile],
    indices: &[usize],
    work: &mut Work,
) -> Result<SpectralGapEquality, InvariantError> {
    for (v, &op) in ops.iter().enumerate() {
        let Op::BlockSum { terms } = op else {
            continue;
        };
        let Some((first, rest)) = terms.split_first() else {
            unreachable!("nonempty block sum");
        };
        if rest.is_empty() || indices.len() < 2 {
            continue;
        }
        work.charge(indices.len())?;
        let mut active = indices.iter().copied().filter(|&c| profiles[c].active[v]);
        let Some(reference_cut) = active.next() else {
            continue;
        };
        let first = slot(plan, first.child);
        for other_cut in active {
            let reference = &profiles[reference_cut].ranks;
            let other = &profiles[other_cut].ranks;
            for (k, term) in rest.iter().enumerate() {
                let j = slot(plan, term.child);
                if !ranks_proportional(
                    work,
                    &reference[j],
                    &reference[first],
                    &other[j],
                    &other[first],
                )? {
                    return Ok(SpectralGapEquality::Strict(RankProfileMismatch {
                        node: plan.node_ids()[v],
                        reference_cut,
                        other_cut,
                        anchor_term: 0,
                        other_term: k + 1,
                    }));
                }
            }
        }
    }
    Ok(SpectralGapEquality::Equal)
}

fn finite(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

fn linear_from_log(value: f64) -> Option<f64> {
    finite(value.exp2())
}

fn weighted_log_rank(rank: &ExactInvariant, mass: Option<f64>) -> Option<f64> {
    if rank.limbs_le() == [1] {
        Some(0.)
    } else {
        finite(mass? * rank.log2()?)
    }
}

fn collect_terms(plan: &ExpressionPlan<'_>, terms: &[BlockTerm], heights: &[f64]) -> Terms {
    terms
        .iter()
        .map(|t| (heights[slot(plan, t.child)], t.copies))
        .collect()
}

fn coarse_policies(
    plan: &ExpressionPlan<'_>,
    views: &[super::NodeView<'_>],
    heights: &[f64],
    profiles: &[ExactCutProfile],
    indices: &[usize],
) -> Option<Vec<Option<BlockPolicy>>> {
    let mut output = Vec::with_capacity(heights.len());
    let mut scales = std::collections::HashMap::new();
    for (v, view) in views.iter().enumerate() {
        let Op::BlockSum { terms } = view.op else {
            output.push(None);
            continue;
        };
        // If no cut splits this node, no descendant can contribute either.
        if !indices.iter().any(|&c| profiles[c].active[v]) {
            output.push(None);
            continue;
        }
        let scale = *scales.entry(view.placement).or_insert_with(|| {
            plan.arena()
                .placement_scale(view.placement)
                .ok()
                .flatten()
                .filter(|s| *s > 0.)
        });
        output.push(Some(block_policy(
            &collect_terms(plan, terms, heights),
            scale?,
        )?));
    }
    Some(output)
}

fn coarse_reach(
    plan: &ExpressionPlan<'_>,
    ops: &[&Op],
    policies: &[Option<BlockPolicy>],
    root: usize,
) -> Vec<f64> {
    let mut reach = vec![ZERO_LOG; ops.len()];
    reach[root] = 0.;
    for (v, &op) in ops.iter().enumerate().rev() {
        let parent = reach[v];
        let mut add = |child, log_weight| {
            let index = slot(plan, child);
            reach[index] = log_add(reach[index], parent + log_weight);
        };
        match op {
            Op::BlockSum { terms } => {
                if let Some(policy) = &policies[v] {
                    for (t, &log_p) in terms.iter().zip(&policy.log_probabilities) {
                        add(t.child, log_p);
                    }
                }
            }
            Op::Power { child, copies } => add(*child, (copies.get() as f64).log2()),
            _ => {
                for child in op.children() {
                    add(child, 0.);
                }
            }
        }
    }
    reach
}

fn explain_cuts(
    plan: &ExpressionPlan<'_>,
    ops: &[&Op],
    cuts: &[CutInput],
    profiles: &[ExactCutProfile],
    policies: Option<&[Option<BlockPolicy>]>,
    reach: Option<&[f64]>,
    equality: SpectralGapEquality,
) -> (Vec<SpectralGapContribution>, Option<f64>) {
    let mut contributions = Vec::new();
    let mut log_total = Some(ZERO_LOG);
    for (v, &op) in ops.iter().enumerate() {
        let Op::BlockSum { terms } = op else {
            continue;
        };
        for (c, profile) in profiles.iter().enumerate() {
            if !profile.active[v] {
                continue;
            }
            let coarse_log2_reach = reach.map(|r| r[v]);
            let log_kl = if terms.len() == 1 || equality == SpectralGapEquality::Equal {
                Some(ZERO_LOG)
            } else {
                (|| {
                    let source = policies?[v].as_ref()?;
                    let target_terms = terms
                        .iter()
                        .map(|t| Some((profile.ranks[slot(plan, t.child)].log2()?, t.copies)))
                        .collect::<Option<Terms>>()?;
                    let target = block_policy(&target_terms, 1.)?;
                    relative_slack(source, &target, &target_terms)
                })()
            };
            let log_weighted_gap = if terms.len() == 1 || equality == SpectralGapEquality::Equal {
                Some(ZERO_LOG)
            } else {
                cuts[c]
                    .mass
                    .zip(coarse_log2_reach)
                    .zip(log_kl)
                    .map(|((mass, r), kl)| mass.log2() + r + kl)
            };
            log_total = log_total.zip(log_weighted_gap).map(|(x, y)| log_add(x, y));
            contributions.push(SpectralGapContribution {
                node: plan.node_ids()[v],
                cut: c,
                coarse_log2_reach,
                reverse_kl_bits: log_kl.and_then(linear_from_log),
                weighted_gap: log_weighted_gap.and_then(linear_from_log),
            });
        }
    }
    (contributions, log_total)
}

type ConditionalScores = (Vec<f64>, Vec<Option<(BlockPolicy, Terms)>>);

fn conditional_scores(
    plan: &ExpressionPlan<'_>,
    ops: &[&Op],
    profiles: &[ExactCutProfile],
    cuts: &[CutInput],
    indices: &[usize],
) -> Option<ConditionalScores> {
    let mut heights = Vec::with_capacity(ops.len());
    let mut policies = Vec::with_capacity(ops.len());
    for (v, &op) in ops.iter().enumerate() {
        let active = || indices.iter().copied().filter(|&c| profiles[c].active[v]);
        let mut policy = None;
        let h = match op {
            Op::Unit | Op::Diagonal { .. } => {
                sum_costs(active().map(|c| weighted_log_rank(&profiles[c].ranks[v], cuts[c].mass)))?
            }
            Op::Lift { child } => heights[slot(plan, *child)],
            Op::Product { children } => {
                sum_costs(children.iter().map(|&id| Some(heights[slot(plan, id)])))?
            }
            Op::Power { child, copies } => {
                finite(heights[slot(plan, *child)] * (copies.get() as f64))?
            }
            Op::BlockSum { terms } if terms.len() == 1 && terms[0].copies.get() == 1 => {
                if active().next().is_some() {
                    let target_terms = collect_terms(plan, terms, &heights);
                    // The single-group policy is deterministic at any scale.
                    policy = Some((block_policy(&target_terms, 1.)?, target_terms));
                }
                heights[slot(plan, terms[0].child)]
            }
            Op::BlockSum { terms } => {
                let scale = sum_costs(active().map(|c| cuts[c].mass))?;
                if scale == 0. {
                    0.
                } else {
                    let target_terms = collect_terms(plan, terms, &heights);
                    let target = block_policy(&target_terms, scale)?;
                    let height = target.height;
                    policy = Some((target, target_terms));
                    height
                }
            }
        };
        heights.push(h);
        policies.push(policy);
    }
    Some((heights, policies))
}

fn cell_gain(
    ops: &[&Op],
    source: &[Option<BlockPolicy>],
    reach: &[f64],
    target: &[Option<(BlockPolicy, Terms)>],
) -> Option<f64> {
    let mut log_gain = ZERO_LOG;
    for (v, entry) in target.iter().enumerate() {
        let Some((q, terms)) = entry else {
            continue;
        };
        if matches!(ops[v], Op::BlockSum { terms } if terms.len() == 1) {
            continue;
        }
        let log_kl = relative_slack(source[v].as_ref()?, q, terms)?;
        // The shared kernel's slack already includes target local cell mass.
        log_gain = log_add(log_gain, reach[v] + log_kl);
    }
    Some(log_gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Point;
    use std::num::NonZeroU32;

    const ONE: NonZeroU128 = NonZeroU128::MIN;

    fn point(x: f64, y: f64) -> Point {
        Point::new(x, y).unwrap()
    }

    fn diagonal(a: &mut Arena, sites: &[usize]) -> NodeId {
        let sites = sites
            .iter()
            .map(|&i| a.site(i).unwrap())
            .collect::<Vec<_>>();
        let p = a.placement(&sites).unwrap();
        a.push(
            p,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap()
    }

    fn full(a: &mut Arena) -> super::super::PlacementId {
        let ids = (0..a.points().len())
            .map(|i| a.site(i).unwrap())
            .collect::<Vec<_>>();
        a.placement(&ids).unwrap()
    }

    fn sum(a: &mut Arena, place: super::super::PlacementId, left: NodeId, right: NodeId) -> NodeId {
        let left = a.push(place, Op::Lift { child: left }).unwrap();
        let right = a.push(place, Op::Lift { child: right }).unwrap();
        a.push(
            place,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: left,
                        copies: ONE,
                    },
                    BlockTerm {
                        child: right,
                        copies: ONE,
                    },
                ],
            },
        )
        .unwrap()
    }

    fn triangle(equal: bool) -> (Arena, NodeId) {
        let mut a = Arena::new(vec![point(0., 0.), point(3., 0.), point(0., 4.)]).unwrap();
        let p = full(&mut a);
        let x = diagonal(&mut a, &[0, 1]);
        let y = if equal { x } else { diagonal(&mut a, &[0, 2]) };
        let root = sum(&mut a, p, x, y);
        (a, root)
    }

    fn close(estimate: Option<f64>, answer: f64) {
        let v = estimate.expect("estimated numeric answer");
        assert!(
            (v - answer).abs() <= 4e-13 * (1. + answer.abs()),
            "{v} vs {answer}"
        );
    }

    fn triangle_cuts(masses: [Option<f64>; 3]) -> Vec<CutInput> {
        [
            [false, false, true],
            [false, true, false],
            [false, true, true],
        ]
        .into_iter()
        .zip(masses)
        .map(|(side, mass)| CutInput {
            side: side.to_vec(),
            mass,
        })
        .collect()
    }

    #[test]
    fn exact_triangle_witness_and_numeric_regret() {
        let (a, root) = triangle(false);
        let report =
            spectral_gap_diagnostics(&a, root, SpectralGapLimits::default(), Some(&[23, 8, 41]))
                .unwrap();
        let h = 6. * (0.5_f64.exp2() + (2_f64 / 3.).exp2()).log2();
        let c = 5. * 3_f64.log2() + 2.;
        close(report.spectral_cost, h);
        close(report.integrated_cut_cost, c);
        close(report.explained_gap, c - h);
        assert!(matches!(report.equality, SpectralGapEquality::Strict(m) if m.node == root));
        assert_eq!(
            report
                .cuts
                .iter()
                .map(|cut| cut.rank.checked_value().unwrap())
                .collect::<Vec<_>>(),
            [3, 3, 4]
        );
        for (row, mass) in report.cuts.iter().zip([3., 2., 1.]) {
            close(row.estimated_mass, mass);
        }
        let source = 0.5_f64.exp2() / (0.5_f64.exp2() + (2_f64 / 3.).exp2());
        for (term, (q, m)) in
            report
                .contributions
                .iter()
                .zip([(1. / 3., 3.), (2. / 3., 2.), (0.5, 1.)])
        {
            let kl =
                source * (source / q).log2() + (1. - source) * ((1. - source) / (1. - q)).log2();
            close(term.reverse_kl_bits, kl);
            close(term.coarse_log2_reach, 0.);
            close(term.weighted_gap, m * kl);
        }
        let refined = report.refinement.unwrap();
        close(refined.score, c);
        close(refined.gain_from_coarse, c - h);
        assert_eq!(
            refined
                .cells
                .iter()
                .map(|cell| cell.label)
                .collect::<Vec<_>>(),
            [8, 23, 41]
        );
        assert!(
            refined
                .cells
                .iter()
                .all(|cell| cell.equality_to_cut_integral == SpectralGapEquality::Equal)
        );

        let (a, root) = triangle(true);
        let report =
            spectral_gap_diagnostics(&a, root, SpectralGapLimits::default(), None).unwrap();
        assert_eq!(report.equality, SpectralGapEquality::Equal);
        assert_eq!(report.explained_gap, Some(0.));
    }

    #[test]
    fn inherited_trivial_cut_and_shared_power_reach() {
        let mut a = Arena::new(vec![
            point(0., 0.),
            point(1., 0.),
            point(3., 0.),
            point(4., 0.),
        ])
        .unwrap();
        let p = full(&mut a);
        let small_ids = (0..3).map(|i| a.site(i).unwrap()).collect::<Vec<_>>();
        let small = a.placement(&small_ids).unwrap();
        let x = diagonal(&mut a, &[0, 1]);
        let y = diagonal(&mut a, &[1, 2]);
        let inner = sum(&mut a, small, x, y);
        let lift = a.push(p, Op::Lift { child: inner }).unwrap();
        let power = a
            .push(
                small,
                Op::Power {
                    child: inner,
                    copies: NonZeroU128::new(3).unwrap(),
                },
            )
            .unwrap();
        let root = a
            .push(
                p,
                Op::Product {
                    children: vec![lift, lift, power],
                },
            )
            .unwrap();
        let report =
            spectral_gap_diagnostics(&a, root, SpectralGapLimits::default(), Some(&[0, 0, 1]))
                .unwrap();
        assert_eq!(
            report
                .contributions
                .iter()
                .map(|t| (t.node, t.cut))
                .collect::<Vec<_>>(),
            [(inner, 1), (inner, 2)]
        );
        for t in &report.contributions {
            close(t.coarse_log2_reach, 5_f64.log2());
        }
        let h = 3. * ((1_f64 / 3.).exp2() + (2_f64 / 3.).exp2()).log2();
        let c = 3. * 3_f64.log2();
        close(report.spectral_cost, 5. * h);
        close(report.integrated_cut_cost, 5. * c);
        close(report.explained_gap, 5. * (c - h));
        let refined = report.refinement.unwrap();
        close(refined.score, 5. * c);
        assert!(
            refined
                .cells
                .iter()
                .all(|cell| cell.equality_to_cut_integral == SpectralGapEquality::Equal)
        );
        assert_eq!(report.cuts[0].rank.checked_value(), Some(1));

        let unit = a.push(p, Op::Unit).unwrap();
        let outer = sum(&mut a, p, root, unit);
        let report =
            spectral_gap_diagnostics(&a, outer, SpectralGapLimits::default(), None).unwrap();
        let gap = report.integrated_cut_cost.unwrap() - report.spectral_cost.unwrap();
        close(report.explained_gap, gap);
        let z = (5. * h / 4.).exp2();
        let reach = (5. * z / (1. + z)).log2();
        for t in report.contributions.iter().filter(|t| t.node == inner) {
            close(t.coarse_log2_reach, reach);
        }
    }

    #[test]
    fn missing_positive_mass_keeps_ranks_mismatch_and_other_values() {
        let (a, root) = triangle(false);
        let plan = a.plan(&[root]).unwrap();
        let report = analyze_cuts(
            &plan,
            root,
            triangle_cuts([None, Some(2.), Some(1.)]),
            SpectralGapLimits::default(),
            Some(&[0, 1, 1]),
        )
        .unwrap();
        assert!(report.spectral_cost.is_some());
        assert_eq!(report.integrated_cut_cost, None);
        assert_eq!(report.explained_gap, None);
        assert_eq!(report.cuts[0].rank.checked_value(), Some(3));
        assert_eq!(report.cuts[0].estimated_mass, None);
        assert!(matches!(report.equality, SpectralGapEquality::Strict(m) if m.reference_cut == 0));
        assert!(report.contributions[0].reverse_kl_bits.is_some());
        assert_eq!(report.contributions[0].weighted_gap, None);
        assert!(report.contributions[1].weighted_gap.is_some());
        let cells = report.refinement.unwrap().cells;
        assert_eq!(cells[0].score, None);
        assert!(cells[1].score.is_some());
    }

    #[test]
    fn one_label_reveals_no_cut_information_even_if_mass_is_missing() {
        let (a, root) = triangle(false);
        let plan = a.plan(&[root]).unwrap();
        let report = analyze_cuts(
            &plan,
            root,
            triangle_cuts([None, Some(2.), Some(1.)]),
            SpectralGapLimits::default(),
            Some(&[52; 3]),
        )
        .unwrap();
        let partition = report.refinement.unwrap();
        assert_eq!(partition.score, report.spectral_cost);
        assert_eq!(partition.gain_from_coarse, Some(0.));
        assert_eq!(partition.cells[0].equality_to_cut_integral, report.equality);
    }

    #[test]
    fn highly_unbalanced_group_keeps_the_small_positive_gap() {
        let (mut a, _) = triangle(false);
        let place = full(&mut a);
        let wire_x = diagonal(&mut a, &[0, 1]);
        let wire_y = diagonal(&mut a, &[0, 2]);
        let x = a.push(place, Op::Lift { child: wire_x }).unwrap();
        let y = a.push(place, Op::Lift { child: wire_y }).unwrap();
        let root = a
            .push(
                place,
                Op::BlockSum {
                    terms: vec![
                        BlockTerm {
                            child: x,
                            copies: NonZeroU128::MAX,
                        },
                        BlockTerm {
                            child: y,
                            copies: ONE,
                        },
                    ],
                },
            )
            .unwrap();
        let result =
            spectral_gap_diagnostics(&a, root, SpectralGapLimits::default(), None).unwrap();
        assert!(matches!(result.equality, SpectralGapEquality::Strict(_)));
        // Independent 130-digit Decimal computation from the two spectral
        // terms and three exact root ranks, without the local KL identity.
        let expected = 5.364_185_513_155_917e-39;
        let found = result.explained_gap.unwrap();
        assert!(
            (found / expected - 1.).abs() < 5e-13,
            "{found:e} vs {expected:e}"
        );
    }

    #[test]
    fn node_cut_work_and_partition_limits_are_distinct() {
        let (a, root) = triangle(false);
        let plan = a.plan(&[root]).unwrap();
        let analyze = |lim, labels| {
            analyze_cuts(
                &plan,
                root,
                triangle_cuts([Some(3.), Some(2.), Some(1.)]),
                lim,
                labels,
            )
        };
        let tiny_table = SpectralGapLimits {
            max_node_cut_pairs: 2,
            ..SpectralGapLimits::default()
        };
        assert!(matches!(
            analyze(tiny_table, None),
            Err(SpectralGapError::NodeCutBudget)
        ));
        let tiny_calc = SpectralGapLimits {
            exact: InvariantLimits {
                max_work: 2,
                ..InvariantLimits::default()
            },
            ..SpectralGapLimits::default()
        };
        assert!(matches!(
            analyze(tiny_calc, None),
            Err(SpectralGapError::Exact(InvariantError::WorkLimit))
        ));
        assert!(matches!(
            analyze(SpectralGapLimits::default(), Some(&[0, 1])),
            Err(SpectralGapError::PartitionLength {
                expected: 3,
                actual: 2
            })
        ));
        let one_cell = SpectralGapLimits {
            max_partition_cells: 1,
            ..SpectralGapLimits::default()
        };
        assert!(matches!(
            analyze(one_cell, Some(&[0, 1, 0])),
            Err(SpectralGapError::PartitionBudget)
        ));
    }

    #[test]
    fn exact_rank_mismatch_survives_identical_rounded_log_ranks() {
        let (mut a, _) = triangle(false);
        let place = full(&mut a);
        let diagonal_node = diagonal(&mut a, &[0, 1, 2]);
        let big = a
            .push(
                place,
                Op::Power {
                    child: diagonal_node,
                    copies: NonZeroU128::new(120).unwrap(),
                },
            )
            .unwrap();
        let wire = diagonal(&mut a, &[0, 1]);
        let root = sum(&mut a, place, big, wire);
        let report =
            spectral_gap_diagnostics(&a, root, SpectralGapLimits::default(), None).unwrap();
        assert_eq!(
            report
                .cuts
                .iter()
                .map(|c| c.rank.log2())
                .collect::<Vec<_>>(),
            [Some(120.); 3]
        );
        assert_eq!(
            report.cuts[0].rank.checked_value(),
            Some((1_u128 << 120) + 1)
        );
        assert_eq!(
            report.cuts[1].rank.checked_value(),
            Some((1_u128 << 120) + 2)
        );
        assert!(matches!(report.equality, SpectralGapEquality::Strict(m) if m.node == root));
    }

    #[test]
    fn singleton_has_no_cuts_and_no_additive_log_singleton() {
        let mut a = Arena::new(vec![point(0., 0.)]).unwrap();
        let place = full(&mut a);
        let bit = diagonal(&mut a, &[0]);
        let root = sum(&mut a, place, bit, bit);
        let report =
            spectral_gap_diagnostics(&a, root, SpectralGapLimits::default(), Some(&[])).unwrap();
        assert_eq!(report.spectral_cost, Some(0.));
        assert_eq!(report.integrated_cut_cost, Some(0.));
        assert_eq!(report.explained_gap, Some(0.));
        assert_eq!(report.equality, SpectralGapEquality::Equal);
        assert!(report.cuts.is_empty());
        assert!(report.contributions.is_empty());
        assert!(report.refinement.unwrap().cells.is_empty());
    }
}
