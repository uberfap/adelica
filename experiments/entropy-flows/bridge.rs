//! Probe against the pinned arena in PR #68. Included only as a test-only
//! module in a disposable copy by check_arena_adapter.sh.
use super::{CircuitError, ExpressionPlan, Op, PlacementId, entropy_core as core};
use std::collections::HashMap;
use std::num::NonZeroU128;

#[derive(Debug)]
enum BridgeError {
    Arena(CircuitError),
    Entropy(core::Error),
    NotSingleRoot,
    MissingSlot,
    MissingScale { slot: usize },
    IncompatibleLabelledTopology,
}

impl From<CircuitError> for BridgeError {
    fn from(error: CircuitError) -> Self {
        Self::Arena(error)
    }
}

impl From<core::Error> for BridgeError {
    fn from(error: core::Error) -> Self {
        Self::Entropy(error)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unit,
    Diagonal(u32),
    Lift,
    Product,
    Block,
    Power,
}

#[derive(PartialEq, Eq)]
struct Shape {
    kind: Kind,
    labels: Vec<usize>,
    edges: Vec<core::Edge>,
}

struct Snapshot {
    shapes: Vec<Shape>,
    heights: Vec<f64>,
    scales: Vec<f64>,
    root: usize,
    site_count: usize,
}

impl Snapshot {
    fn from_plan(plan: &ExpressionPlan<'_>) -> Result<Self, BridgeError> {
        let [root] = plan.roots() else {
            return Err(BridgeError::NotSingleRoot);
        };
        let root = plan.slot(*root).ok_or(BridgeError::MissingSlot)?;
        let arena = plan.arena();
        let heights = plan.evaluate_all()?;
        let mut shapes = Vec::with_capacity(plan.node_ids().len());
        let mut scales = Vec::with_capacity(plan.node_ids().len());
        let mut scale_cache = HashMap::<PlacementId, f64>::new();
        for (i, &id) in plan.node_ids().iter().enumerate() {
            let view = arena.node(id)?;
            let single = |child, copies| {
                Ok(core::Edge {
                    child: plan.slot(child).ok_or(BridgeError::MissingSlot)?,
                    copies,
                })
            };
            let (kind, edges) = match view.op {
                Op::Unit => (Kind::Unit, Vec::new()),
                Op::Diagonal { cardinality } => (Kind::Diagonal(cardinality.get()), Vec::new()),
                Op::Lift { child } => (Kind::Lift, vec![single(*child, NonZeroU128::MIN)?]),
                Op::Product { children } => (
                    Kind::Product,
                    children
                        .iter()
                        .map(|&child| single(child, NonZeroU128::MIN))
                        .collect::<Result<Vec<_>, BridgeError>>()?,
                ),
                Op::Power { child, copies } => (Kind::Power, vec![single(*child, *copies)?]),
                Op::BlockSum { terms } => (
                    Kind::Block,
                    terms
                        .iter()
                        .map(|term| single(term.child, term.copies))
                        .collect::<Result<Vec<_>, BridgeError>>()?,
                ),
            };
            // Same bypass as the engine for a block with only one copy.
            let identity = edges.len() == 1 && edges[0].copies == NonZeroU128::MIN;
            let scale = if kind == Kind::Block && !identity {
                if let Some(&v) = scale_cache.get(&view.placement) {
                    v
                } else {
                    let v = arena
                        .placement_scale(view.placement)?
                        .ok_or(BridgeError::MissingScale { slot: i })?;
                    scale_cache.insert(view.placement, v);
                    v
                }
            } else {
                0.
            };
            let labels = arena
                .placement_sites(view.placement)?
                .iter()
                .map(|s| s.index())
                .collect();
            shapes.push(Shape {
                kind,
                labels,
                edges,
            });
            scales.push(scale);
        }
        Ok(Self {
            shapes,
            heights,
            scales,
            root,
            site_count: arena.points().len(),
        })
    }

    fn scalar_nodes(&self) -> Vec<core::Node<'_>> {
        self.shapes
            .iter()
            .map(|s| match s.kind {
                Kind::Unit | Kind::Diagonal(_) => core::Node::Terminal,
                Kind::Block => core::Node::Block(&s.edges),
                _ => core::Node::Linear(&s.edges),
            })
            .collect()
    }
}

struct Comparison {
    reference_engine: f64,
    target_engine: f64,
    reference_snapshot: f64,
    target_snapshot: f64,
    diagnostic: core::Retargeted,
}

/// Caller establishes matching site identities by ordinal, not coordinate equality.
/// All reachable placements and ordered operation edges are checked after remapping
/// arena-owned opaque IDs to their respective plan slots.
fn compare(
    reference: &ExpressionPlan<'_>,
    target: &ExpressionPlan<'_>,
) -> Result<Comparison, BridgeError> {
    let a = Snapshot::from_plan(reference)?;
    let b = Snapshot::from_plan(target)?;
    if a.root != b.root || a.site_count != b.site_count || a.shapes != b.shapes {
        return Err(BridgeError::IncompatibleLabelledTopology);
    }
    let ops = a.scalar_nodes();
    let graph = core::Topology::new(&ops, a.root)?;
    let x = graph.evaluate(&a.heights, &a.scales)?;
    let y = graph.evaluate(&b.heights, &b.scales)?;
    Ok(Comparison {
        reference_engine: a.heights[a.root],
        target_engine: b.heights[b.root],
        reference_snapshot: x.root_height(),
        target_snapshot: y.root_height(),
        diagnostic: x.retarget(&y)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Point,
        expression::{Arena, BlockTerm, NodeId},
    };
    use std::num::NonZeroU32;

    fn circuit(a: f64, cardinality: u32, other_endpoint: usize, prefix: bool) -> (Arena, NodeId) {
        let mut arena =
            Arena::new([0., a, 1.].map(|x| Point::new(x, 0.).unwrap()).to_vec()).unwrap();
        let labels = [0, 1, 2].map(|i| arena.site(i).unwrap());
        let all = arena.placement(&labels).unwrap();
        if prefix {
            // Different opaque indices; dense root-reachable slots still match.
            arena.push(all, Op::Unit).unwrap();
        }
        let pair = arena
            .placement(&[labels[0], labels[other_endpoint]])
            .unwrap();
        let wire = arena
            .push(
                pair,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(cardinality).unwrap(),
                },
            )
            .unwrap();
        let lifted = arena.push(all, Op::Lift { child: wire }).unwrap();
        let unit = arena.push(all, Op::Unit).unwrap();
        let block = arena
            .push(
                all,
                Op::BlockSum {
                    terms: vec![
                        BlockTerm {
                            child: unit,
                            copies: NonZeroU128::MIN,
                        },
                        BlockTerm {
                            child: lifted,
                            copies: NonZeroU128::MIN,
                        },
                    ],
                },
            )
            .unwrap();
        let root = arena
            .push(
                all,
                Op::Power {
                    child: block,
                    copies: NonZeroU128::new(7).unwrap(),
                },
            )
            .unwrap();
        (arena, root)
    }

    #[test]
    fn compares_relocated_circuits_without_matching_raw_node_indices() {
        let (x, xr) = circuit(0.5, 16, 1, false);
        let (y, yr) = circuit(0.75, 16, 1, true);
        assert_ne!(xr.index(), yr.index());
        let a = x.plan(&[xr]).unwrap();
        let b = y.plan(&[yr]).unwrap();
        let r = compare(&a, &b).unwrap();
        assert!((r.reference_engine - r.reference_snapshot).abs() < 1e-12);
        assert!((r.target_engine - r.target_snapshot).abs() < 1e-12);
        assert!((r.reference_engine - 7. * 5_f64.log2()).abs() < 1e-12);
        assert!((r.target_engine - 7. * 9_f64.log2()).abs() < 1e-12);
        let expected = 7. * ((9_f64 / 5.).log2() - 4. / 5.);
        assert!((r.diagnostic.regret.checked_value().unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn respects_arena_coincidence_rejection_and_identity_scale_bypass() {
        let p = Point::new(0., 0.).unwrap();
        assert!(matches!(
            Arena::new(vec![p, p]),
            Err(CircuitError::CoincidentSites { .. })
        ));
        let mut a = Arena::new(vec![
            Point::new(-f64::MAX, 0.).unwrap(),
            Point::new(f64::MAX, 0.).unwrap(),
        ])
        .unwrap();
        let labels = [a.site(0).unwrap(), a.site(1).unwrap()];
        let placement = a.placement(&labels).unwrap();
        assert_eq!(a.placement_scale(placement).unwrap(), None);
        let unit = a.push(placement, Op::Unit).unwrap();
        let identity = a
            .push(
                placement,
                Op::BlockSum {
                    terms: vec![BlockTerm {
                        child: unit,
                        copies: NonZeroU128::MIN,
                    }],
                },
            )
            .unwrap();
        let p = a.plan(&[identity]).unwrap();
        let out = compare(&p, &p).unwrap();
        assert_eq!(out.target_snapshot, 0.);
        assert_eq!(out.diagnostic.regret.checked_value(), Some(0.));
    }

    #[test]
    fn rejects_different_supports_cardinalities_and_root_lists() {
        let (x, xr) = circuit(0.5, 16, 1, false);
        let (y, yr) = circuit(0.75, 16, 2, false);
        let (z, zr) = circuit(0.75, 8, 1, false);
        let a = x.plan(&[xr]).unwrap();
        let b = y.plan(&[yr]).unwrap();
        let c = z.plan(&[zr]).unwrap();
        assert!(matches!(
            compare(&a, &b),
            Err(BridgeError::IncompatibleLabelledTopology)
        ));
        assert!(matches!(
            compare(&a, &c),
            Err(BridgeError::IncompatibleLabelledTopology)
        ));
        let multiple = x.plan(&[xr, xr]).unwrap();
        assert!(matches!(
            compare(&a, &multiple),
            Err(BridgeError::NotSingleRoot)
        ));
    }
}
