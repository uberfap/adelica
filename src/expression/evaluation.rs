use super::{Arena, BlockTerm, CircuitError, ExpressionPlan, NodeId, Op, PlacementId};
use crate::cost::sum_costs;
use std::collections::HashMap;

fn counted_block_sum(scale: f64, terms: &[BlockTerm], cost: impl Fn(NodeId) -> f64) -> Option<f64> {
    if scale == 0.0 {
        return Some(0.0);
    }
    // Subtract a maximum child cost *before* normalizing by scale; absolute
    // cost/scale may overflow even though the final logged cost is finite.
    let base = terms
        .iter()
        .map(|term| cost(term.child))
        .fold(0.0_f64, f64::max);
    let shifted: Vec<_> = terms
        .iter()
        .map(|term| ((term.copies.get() as f64).log2()) + (cost(term.child) - base) / scale)
        .collect();
    // At least one offset is finite and nonnegative. Subtract the largest
    // offset so the exponential terms are all in [0,1]. Integer counts are
    // never added in u128 or materialized as repeated blocks.
    let (peak, &offset) = shifted
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let tail = sum_costs(
        shifted
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != peak)
            .map(|(_, x)| Some((x - offset).exp2())),
    )?;
    let cost = base + scale * (offset + tail.ln_1p() * std::f64::consts::LOG2_E);
    cost.is_finite().then_some(cost)
}

impl Arena {
    /// Estimate the planar spectral cost of one checked root.
    ///
    /// See [ExpressionPlan::evaluate] for the numeric contract.
    ///
    /// # Errors
    ///
    /// Rejects a foreign root or a required node with no finite estimate.
    pub fn evaluate(&self, root: NodeId) -> Result<f64, CircuitError> {
        let values = self.evaluate_roots(&[root])?;
        Ok(values[0])
    }

    /// Build a plan and estimate the requested roots in caller order.
    /// No reachable node is evaluated more than once.
    ///
    /// # Errors
    ///
    /// Rejects foreign roots or a required node with no finite estimate.
    pub fn evaluate_roots(&self, roots: &[NodeId]) -> Result<Vec<f64>, CircuitError> {
        self.plan(roots)?.evaluate()
    }
}

impl ExpressionPlan<'_> {
    /// Estimate the spectral costs in [Self::roots] order, including repeats.
    ///
    /// The recurrence is exact over the reals for the normalized compatible
    /// planar spectral systems described in the module documentation.
    /// Geometry, logarithms, sums, and large integer conversions are rounded
    /// to binary64; a finite answer is not a certified interval.
    ///
    /// The plan can be reused, but values and geometry are recomputed on each
    /// call. A pass uses O(R) node storage for R reachable nodes. It visits only
    /// listed edges, not expanded powers or blocks, and computes each required
    /// placement scale once. This excludes geometry work and storage for the
    /// scale cache, the largest explicit sum, and the requested output vector.
    ///
    /// # Errors
    ///
    /// The first required node in topological order without a finite
    /// estimate is identified. No partial result is returned.
    pub fn evaluate(&self) -> Result<Vec<f64>, CircuitError> {
        let values = self.evaluate_all()?;
        Ok(self
            .roots()
            .iter()
            .map(|&id| values[self.slot(id).expect("every root has a slot")])
            .collect())
    }

    pub(super) fn evaluate_all(&self) -> Result<Vec<f64>, CircuitError> {
        let mut values = Vec::with_capacity(self.node_ids().len());
        let mut scales = HashMap::<PlacementId, f64>::new();
        for &id in self.node_ids() {
            let view = self.arena().node(id)?;
            let previous = |child| values[self.slot(child).expect("every child has a slot")];
            let mut scale = || -> Result<Option<f64>, CircuitError> {
                if let Some(&known) = scales.get(&view.placement) {
                    return Ok(Some(known));
                }
                let estimate = self.arena().placement_scale(view.placement)?;
                if let Some(estimate) = estimate {
                    scales.insert(view.placement, estimate);
                }
                Ok(estimate)
            };
            let value = match view.op {
                Op::Unit => Some(0.0),
                Op::Diagonal { cardinality } if cardinality.get() == 1 => Some(0.0),
                Op::Diagonal { cardinality } => {
                    scale()?.map(|s| s * f64::from(cardinality.get()).log2())
                }
                Op::Lift { child } => Some(previous(*child)),
                Op::Product { children } => {
                    sum_costs(children.iter().copied().map(|child| Some(previous(child))))
                }
                Op::BlockSum { terms } if terms.len() == 1 && terms[0].copies.get() == 1 => {
                    Some(previous(terms[0].child))
                }
                Op::BlockSum { terms } => {
                    scale()?.and_then(|s| counted_block_sum(s, terms, previous))
                }
                Op::Power { child, copies } => Some(previous(*child) * (copies.get() as f64)),
            };
            let value = value
                .filter(|x| x.is_finite())
                .ok_or(CircuitError::Unrepresentable { node: id.index() })?;
            values.push(value);
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Point;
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
        assert_eq!(arena.plan(&[root]).unwrap().node_ids(), &[bit, root]);
        assert_eq!(arena.evaluate(root), Ok(3.));
    }
}
