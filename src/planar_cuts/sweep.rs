use std::cmp::Ordering;
use std::collections::HashMap;

use super::{
    PlanarCutError, PlanarCutMeasure, PlanarCutSeparation, Scale, Vector, component, signed_sum,
    support_arc,
};
use crate::Point;
use crate::geometry::product;

/// Independent limits on pair work and retained cut-mask memory.
///
/// The work cap counts every unordered pair of distinct coordinate groups,
/// including vertical pairs (which are skipped at the sweep boundary). The
/// memory cap counts one Boolean entry per original site per distinct
/// output mask. Neither is a bound on elapsed time or process RSS.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanarCutBudget {
    pub max_pairs: usize,
    pub max_mask_entries: usize,
}

/// One positive-mass cut, expressed in input site order.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarCut {
    /// Site zero is always false. Coincident sites always agree.
    pub side: Vec<bool>,
    /// Always exactly `Strict`, even when `estimated_mass` is unavailable.
    pub measure: PlanarCutMeasure,
}

/// Enumerate all strict planar cuts up to complement, with mass estimates.
///
/// Returns masks in lexicographic order (`false < true`) in the original
/// site order, without duplicates. Coincident sites are never split. An
/// empty or single-coordinate input has no cuts; both budget fields may be
/// zero in this case. A budget or allocation error returns no partial list.
///
/// For `n` sites, `g` distinct coordinates, `p = g(g-1)/2`, `k`
/// output masks, and `r` candidate prefixes formed, the sweep uses
/// O(n + p + nk) extra space and expected
/// O(n log n + p log(p+1) + nr + nk log(k+1)) time. Here
/// `r <= g-1+p`; the expectation is for mask interning. Mass accumulation
/// uses only changed adjacencies, not all projections in every interval.
/// The bounds count fixed-precision stored-dyadic predicate operations.
pub fn planar_cuts(
    sites: &[Point],
    budget: PlanarCutBudget,
) -> Result<Vec<PlanarCut>, PlanarCutError> {
    let n = sites.len();
    let mut by_coordinate = reserved(n)?;
    by_coordinate.extend(0..n);
    by_coordinate.sort_unstable_by(|&i, &j| {
        sites[i]
            .coordinates()
            .partial_cmp(&sites[j].coordinates())
            .expect("points are finite")
            .then_with(|| i.cmp(&j))
    });

    let mut unique = reserved(n)?;
    let mut membership = reserved(n)?;
    membership.resize(n, 0);
    for i in by_coordinate {
        if unique.last() != Some(&sites[i]) {
            unique.push(sites[i]);
        }
        membership[i] = unique.len() - 1;
    }
    let g = unique.len();
    if g <= 1 {
        return Ok(Vec::new());
    }
    let pair_count = choose_two(g).ok_or(PlanarCutError::PairBudget)?;
    if pair_count > budget.max_pairs {
        return Err(PlanarCutError::PairBudget);
    }

    // The pair of groups for each projected tie strictly inside (0, pi).
    // For X-equal pairs the only tie directions are the two boundaries.
    let mut vertical_pairs = 0;
    for run in unique.chunk_by(same_x) {
        vertical_pairs += choose_two(run.len()).expect("the total pair count fits");
    }
    let mut events = reserved(pair_count - vertical_pairs)?;
    let mut first = 0;
    for run in unique.chunk_by(same_x) {
        let next = first + run.len();
        for left in first..next {
            events.extend((next..g).map(|right| Pair { left, right }));
        }
        first = next;
    }
    events.sort_unstable_by(|&a, &b| a.angle_cmp(b, &unique).then_with(|| a.cmp(&b)));

    let mut order = reserved(g)?;
    order.extend(0..g);
    let mut positions = reserved(g)?;
    positions.extend(0..g);

    let mut rows = CutRows::new(&membership, budget.max_mask_entries)?;
    let mut gaps = reserved(g - 1)?;
    for split in 1..g {
        let row = rows.intern(&positions, split)?;
        gaps.push(GapRun::open(&order, split, Direction::Start, row));
    }

    let mut joined = reserved(g - 1)?;
    let mut blocks = reserved(g / 2)?;
    let mut events = events.as_slice();
    while let Some((&angle, _)) = events.split_first() {
        let end = 1 + events[1..].partition_point(|&e| angle.angle_cmp(e, &unique).is_eq());
        let (ties, rest) = events.split_at(end);
        events = rest;
        joined.clear();
        // Just before crossing a tie direction, each equal-projection
        // class is contiguous. Its consecutive edges in the order are
        // precisely the adjacent pairs in this event batch.
        for pair in ties {
            let a = positions[pair.left];
            let b = positions[pair.right];
            if a.abs_diff(b) == 1 {
                joined.push(a.min(b));
            }
        }
        joined.sort_unstable();

        blocks.clear();
        let mut next = 0;
        while next < joined.len() {
            let lo = joined[next];
            let mut hi = lo + 1;
            next += 1;
            while joined.get(next) == Some(&hi) {
                hi += 1;
                next += 1;
            }
            order[lo..=hi].reverse();
            for (offset, &group) in order[lo..=hi].iter().enumerate() {
                positions[group] = lo + offset;
            }
            blocks.push((lo, hi));
        }

        let direction = Direction::Event(angle);
        let mut previous = 0;
        // Apply all reversals before opening the new runs, so a flank
        // shared by two different tied classes is handled once.
        for &(lo, hi) in &blocks {
            for split in lo.max(1)..=(hi + 1).min(g - 1) {
                if split == previous {
                    continue;
                }
                previous = split;
                let old = &mut gaps[split - 1];
                rows.close(*old, direction, &unique);
                let row = if lo < split && split <= hi {
                    rows.intern(&positions, split)?
                } else {
                    old.row
                };
                *old = GapRun::open(&order, split, direction, row);
            }
        }
    }

    for gap in gaps {
        rows.close(gap, Direction::End, &unique);
    }
    rows.finish()
}

fn reserved<T>(capacity: usize) -> Result<Vec<T>, PlanarCutError> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)
        .map_err(|_| PlanarCutError::Allocation)?;
    Ok(v)
}

fn choose_two(n: usize) -> Option<usize> {
    let m = n.saturating_sub(1);
    if n & 1 == 0 {
        (n / 2).checked_mul(m)
    } else {
        n.checked_mul(m / 2)
    }
}

fn same_x(a: &Point, b: &Point) -> bool {
    a.coordinates().0 == b.coordinates().0
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Pair {
    left: usize,
    right: usize,
}

impl Pair {
    fn normal(self, points: &[Point]) -> Vector {
        Vector::between(points[self.right], points[self.left]).counterclockwise()
    }

    fn angle_cmp(self, other: Self, points: &[Point]) -> Ordering {
        // Both normal Y-components are strictly positive. On that open
        // semicircle, the cross-product sign is exactly the reverse of
        // angle order; no atan2 or rounded coordinate difference is used.
        // Rotating both pair vectors by pi/2 preserves their cross
        // product. The specialized eight-term expansion skips absent
        // components during the O(p log p) event sort.
        let (ax, ay) = points[self.left].coordinates();
        let (bx, by) = points[self.right].coordinates();
        let (cx, cy) = points[other.left].coordinates();
        let (dx, dy) = points[other.right].coordinates();
        signed_sum([
            product(bx, dy),
            product(-bx, cy),
            product(-ax, dy),
            product(ax, cy),
            product(-by, dx),
            product(by, cx),
            product(ay, dx),
            product(-ay, cx),
        ])
        .sign
        .reverse()
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Start,
    Event(Pair),
    End,
}

impl Direction {
    fn vector(self, points: &[Point]) -> Vector {
        match self {
            Self::Start => Vector {
                x: [1.0, 0.0, 0.0, 0.0],
                y: [0.0; 4],
            },
            Self::Event(pair) => pair.normal(points),
            Self::End => Vector {
                x: [-1.0, 0.0, 0.0, 0.0],
                y: [0.0; 4],
            },
        }
    }
}

#[derive(Clone, Copy)]
struct GapRun {
    left: usize,
    right: usize,
    start: Direction,
    row: usize,
}

impl GapRun {
    fn open(order: &[usize], split: usize, start: Direction, row: usize) -> Self {
        Self {
            left: order[split - 1],
            right: order[split],
            start,
            row,
        }
    }

    fn mass(self, end: Direction, points: &[Point]) -> Option<Scale> {
        // Negative of the positive adjacent projection gap.
        let v = Vector::between(points[self.left], points[self.right]);
        if matches!((self.start, end), (Direction::Start, Direction::End)) {
            // An unchanged gap on the whole half-turn has equal x values.
            // Half the integral of dy sin(theta) is exactly dy. In this case
            // the two antipodal endpoints would make the tan formula singular.
            return component(v.x).sign.is_eq().then(|| component(v.y).abs);
        }
        support_arc(v, self.start.vector(points), end.vector(points)).map(Scale::half)
    }
}

struct CutRows<'a> {
    membership: &'a [usize],
    scratch: Vec<bool>,
    rows: HashMap<Vec<bool>, usize>,
    masses: Vec<Option<Scale>>,
    max_rows: usize,
}

impl<'a> CutRows<'a> {
    fn new(membership: &'a [usize], max_mask_entries: usize) -> Result<Self, PlanarCutError> {
        let scratch = reserved(membership.len())?;
        Ok(Self {
            membership,
            scratch,
            rows: HashMap::new(),
            masses: Vec::new(),
            max_rows: max_mask_entries / membership.len(),
        })
    }

    fn intern(&mut self, positions: &[usize], split: usize) -> Result<usize, PlanarCutError> {
        let zero = positions[self.membership[0]] < split;
        self.scratch.clear();
        self.scratch.extend(
            self.membership
                .iter()
                .map(|&g| (positions[g] < split) != zero),
        );
        if let Some(&row) = self.rows.get(self.scratch.as_slice()) {
            return Ok(row);
        }
        if self.masses.len() == self.max_rows {
            return Err(PlanarCutError::MaskBudget);
        }
        self.rows
            .try_reserve(1)
            .map_err(|_| PlanarCutError::Allocation)?;
        self.masses
            .try_reserve(1)
            .map_err(|_| PlanarCutError::Allocation)?;
        let mut owned = reserved(self.scratch.len())?;
        owned.extend_from_slice(&self.scratch);
        let row = self.masses.len();
        self.rows.insert(owned, row);
        self.masses.push(Some(Scale::ZERO));
        Ok(row)
    }

    fn close(&mut self, run: GapRun, end: Direction, points: &[Point]) {
        let total = &mut self.masses[run.row];
        *total = total.and_then(|total| run.mass(end, points).map(|mass| total.add(mass)));
    }

    fn finish(self) -> Result<Vec<PlanarCut>, PlanarCutError> {
        let mut output = reserved(self.rows.len())?;
        for (side, row) in self.rows {
            let estimated_mass = self.masses[row]
                .and_then(Scale::to_f64)
                .filter(|&m| m > 0.0);
            output.push(PlanarCut {
                side,
                measure: PlanarCutMeasure {
                    separation: PlanarCutSeparation::Strict,
                    estimated_mass,
                },
            });
        }
        output.sort_unstable_by(|a, b| a.side.cmp(&b.side));
        Ok(output)
    }
}
