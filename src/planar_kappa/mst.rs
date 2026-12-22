//! Exact MST cut witnesses and projection-order updates.
use super::{KappaReferenceError, Vector, delta, dot, spend};

type Edge = (u128, usize, usize);

/// Prim on the complete graph, without materializing its edges. The total
/// edge order is distance squared, then the pair indices; the usual cut
/// property therefore retains even the reference's first witness on a tie.
pub(super) fn tree(
    points: &[Vector],
    remaining: &mut usize,
) -> Result<Vec<Edge>, KappaReferenceError> {
    let n = points.len();
    let mut keys = vec![Some((u128::MAX, usize::MAX, usize::MAX)); n];
    keys[0] = Some((0, 0, 0));
    let mut edges = Vec::with_capacity(n - 1);
    for _ in 0..n {
        spend(remaining, 2 * n, "spanning tree")?;
        let (vertex, edge) = keys
            .iter()
            .enumerate()
            .filter_map(|(i, &weight)| weight.map(|edge| (i, edge)))
            .min_by_key(|&(_, edge)| edge)
            .expect("an unused vertex remains");
        if vertex != 0 {
            edges.push(edge);
        }
        keys[vertex] = None;
        for (i, key) in keys.iter_mut().enumerate() {
            if let Some(old) = key {
                let d = delta(points[i], points[vertex]);
                let candidate = (dot(d, d) as u128, i.min(vertex), i.max(vertex));
                *old = (*old).min(candidate);
            }
        }
    }
    spend(
        remaining,
        edges.len() * (2 * edges.len().ilog2() as usize + 8),
        "spanning tree sorting",
    )?;
    edges.sort_unstable();
    Ok(edges)
}

pub(super) fn first_crossing(
    tree: &[Edge],
    side: u64,
    remaining: &mut usize,
) -> Result<Edge, KappaReferenceError> {
    for &edge @ (_, i, j) in tree {
        spend(remaining, 1, "spanning tree crossings")?;
        if ((side >> i) ^ (side >> j)) & 1 == 1 {
            return Ok(edge);
        }
    }
    unreachable!("a spanning tree crosses every nontrivial cut");
}

/// Just before an interior event, equal-projection sites are contiguous.
/// Their order reverses across the ray: the projection difference for any
/// pair in a tie group has a simple zero there, while every other pair
/// keeps its sign. Reverse entire groups, not isolated pair swaps.
pub(super) fn advance_order(points: &[Vector], order: &mut [(i128, usize)], ray: Vector) {
    let mut start = 0;
    let mut projection = dot(points[order[0].1], ray);
    for next in 1..order.len() {
        let q = dot(points[order[next].1], ray);
        if q != projection {
            order[start..next].reverse();
            start = next;
            projection = q;
        }
    }
    order[start..].reverse();
}
