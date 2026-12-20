use crate::{Arena, BlockTerm, CircuitError, NodeId, Op, PlacementId};
use adelica::semiperimeter;
use std::collections::{BTreeSet, HashMap};

// Neumaier summation for nonnegative finite inputs. Overflow is a failed
// estimate, never saturation to the largest finite output.
fn finite_sum(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for value in values {
        let next = sum + value;
        if !next.is_finite() {
            return None;
        }
        correction += if sum >= value {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    let total = sum + correction;
    total.is_finite().then_some(total)
}

fn counted_block_sum(scale: f64, terms: &[BlockTerm], costs: &HashMap<NodeId, f64>) -> Option<f64> {
    if scale == 0.0 {
        return Some(0.0);
    }
    // Subtract a maximum child cost *before* normalizing by scale; absolute
    // cost/scale may overflow even though the final logged cost is finite.
    let base = terms
        .iter()
        .map(|term| costs[&term.child])
        .fold(0.0_f64, f64::max);
    let shifted: Vec<_> = terms
        .iter()
        .map(|term| ((term.copies.get() as f64).log2()) + (costs[&term.child] - base) / scale)
        .collect();
    // At least one offset is finite and nonnegative. Subtract the largest
    // offset so the exponential terms are all in [0,1]. Integer counts are
    // never added in u128 or materialized as repeated blocks.
    let (peak, &offset) = shifted
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let tail = finite_sum(
        shifted
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != peak)
            .map(|(_, x)| (x - offset).exp2()),
    )?;
    let cost = base + scale * (offset + tail.ln_1p() * std::f64::consts::LOG2_E);
    cost.is_finite().then_some(cost)
}

impl Arena {
    fn reachable(&self, root: NodeId) -> Result<BTreeSet<NodeId>, CircuitError> {
        self.node(root)?;
        let mut reached = BTreeSet::from([root]);
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            for child in self.node(id)?.op.children() {
                if reached.insert(child) {
                    pending.push(child);
                }
            }
        }
        Ok(reached)
    }

    fn geometry_scale(
        &self,
        id: PlacementId,
        cache: &mut HashMap<PlacementId, f64>,
    ) -> Result<Option<f64>, CircuitError> {
        if let Some(&known) = cache.get(&id) {
            return Ok(Some(known));
        }
        let points: Vec<_> = self
            .placement_sites(id)?
            .iter()
            .map(|site| self.points()[site.index()])
            .collect();
        let scale = semiperimeter(&points);
        if let Some(scale) = scale {
            cache.insert(id, scale);
        }
        Ok(scale)
    }

    /// Estimate the planar spectral cost of a checked root.
    ///
    /// The recurrence is exact over the reals for the normalized compatible
    /// spectral systems in the research note; distances, logarithms, sums,
    /// and integer conversions above 2^53 are rounded to binary64. Same-site
    /// block labels are never identified, and counted sums keep independent
    /// blocks at every site. This is not a certified interval computation.
    ///
    /// Traversal is iterative and does not expand powers or counted sums.
    /// For R reachable nodes and E explicitly listed child edges, traversal
    /// takes O((R+E) log(R+1)) time and O(R) node storage, independent of the
    /// number of earlier unrelated nodes. This excludes geometry work and
    /// storage for visited placement scales and the largest explicit sum.
    /// A reusable node is evaluated once per call.
    ///
    /// # Errors
    /// Rejects a root from another arena, or identifies a required node
    /// whose cost or geometric scale has no finite estimate.
    pub fn evaluate(&self, root: NodeId) -> Result<f64, CircuitError> {
        let reachable = self.reachable(root)?;
        let mut values = HashMap::with_capacity(reachable.len());
        let mut scales = HashMap::new();
        // Within one arena, increasing node IDs are a topological ordering.
        for id in reachable {
            let node = id.index();
            let view = self.node(id)?;
            let mut scale = || self.geometry_scale(view.placement, &mut scales);
            let value = match view.op {
                Op::Unit => Some(0.0),
                Op::Diagonal { cardinality } if cardinality.get() == 1 => Some(0.0),
                Op::Diagonal { cardinality } => {
                    scale()?.map(|s| s * f64::from(cardinality.get()).log2())
                }
                Op::Lift { child } => Some(values[child]),
                Op::Product { children } => finite_sum(children.iter().map(|id| values[id])),
                Op::BlockSum { terms } if terms.len() == 1 && terms[0].copies.get() == 1 => {
                    Some(values[&terms[0].child])
                }
                Op::BlockSum { terms } => {
                    scale()?.and_then(|s| counted_block_sum(s, terms, &values))
                }
                Op::Power { child, copies } => Some(values[child] * (copies.get() as f64)),
            };
            let value = value
                .filter(|x| x.is_finite())
                .ok_or(CircuitError::Unrepresentable { node })?;
            values.insert(id, value);
        }
        Ok(values[&root])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use adelica::Point;
    use std::num::NonZeroU32;

    #[test]
    fn reachability_is_independent_of_prefix_length() {
        let mut arena = Arena::new(vec![
            Point::new(0., 0.).unwrap(),
            Point::new(1., 0.).unwrap(),
        ])
        .unwrap();
        let at = arena
            .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
            .unwrap();
        let bit = arena
            .push(
                at,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(2).unwrap(),
                },
            )
            .unwrap();
        for _ in 0..50_000 {
            arena.push(at, Op::Unit).unwrap();
        }
        let root = arena
            .push(
                at,
                Op::Product {
                    children: vec![bit, bit, bit],
                },
            )
            .unwrap();
        assert_eq!(root.index(), 50_001);
        assert_eq!(arena.reachable(root).unwrap(), BTreeSet::from([bit, root]));
        assert_eq!(arena.evaluate(root), Ok(3.));
    }
}
