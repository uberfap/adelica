use crate::{Arena, BlockTerm, CircuitError, NodeId, Op, PlacementId};
use adelica::semiperimeter;
use std::collections::HashMap;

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

fn counted_block_sum(scale: f64, terms: &[BlockTerm], costs: &[f64]) -> Option<f64> {
    if scale == 0.0 {
        return Some(0.0);
    }
    // Subtract a maximum child cost *before* normalizing by scale; absolute
    // cost/scale may overflow even though the final logged cost is finite.
    let base = terms
        .iter()
        .map(|term| costs[term.child.index()])
        .fold(0.0_f64, f64::max);
    let shifted: Vec<_> = terms
        .iter()
        .map(|term| {
            ((term.copies.get() as f64).log2()) + (costs[term.child.index()] - base) / scale
        })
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
    /// It uses O(k) node storage for the root's prefix of k instructions,
    /// plus storage for only the visited placement scales and the largest
    /// explicit sum. Unused earlier nodes are not evaluated. A reusable node
    /// is evaluated once per call, even if it occurs in several operators.
    ///
    /// # Errors
    /// Rejects a root from another arena, or identifies a required node
    /// whose cost or geometric scale has no finite estimate.
    pub fn evaluate(&self, root: NodeId) -> Result<f64, CircuitError> {
        self.node(root)?;
        let len = root.index() + 1;
        let mut needed = vec![false; len];
        needed[root.index()] = true;
        for id in self.node_ids().take(len).rev() {
            if needed[id.index()] {
                for child in self.node(id)?.op.children() {
                    needed[child.index()] = true;
                }
            }
        }

        let mut values = vec![0.0; len];
        let mut scales = HashMap::new();
        for id in self.node_ids().take(len) {
            let node = id.index();
            if !needed[node] {
                continue;
            }
            let view = self.node(id)?;
            let mut scale = || self.geometry_scale(view.placement, &mut scales);
            let value = match view.op {
                Op::Unit => Some(0.0),
                Op::Diagonal { cardinality } if cardinality.get() == 1 => Some(0.0),
                Op::Diagonal { cardinality } => {
                    scale()?.map(|s| s * f64::from(cardinality.get()).log2())
                }
                Op::Lift { child } => Some(values[child.index()]),
                Op::Product { children } => {
                    finite_sum(children.iter().map(|id| values[id.index()]))
                }
                Op::BlockSum { terms } if terms.len() == 1 && terms[0].copies.get() == 1 => {
                    Some(values[terms[0].child.index()])
                }
                Op::BlockSum { terms } => {
                    scale()?.and_then(|s| counted_block_sum(s, terms, &values))
                }
                Op::Power { child, copies } => Some(values[child.index()] * (copies.get() as f64)),
            };
            values[node] = value
                .filter(|x| x.is_finite())
                .ok_or(CircuitError::Unrepresentable { node })?;
        }
        Ok(values[root.index()])
    }
}
