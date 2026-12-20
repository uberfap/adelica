use crate::{
    CutRank, Point, TensorProduct,
    cost::sum_costs,
    geometry::{parts, product},
};
use std::{cmp::Ordering, collections::BTreeMap};

/// A finite nonzero vector. Lengths are measured along its unit direction.
/// The original components are retained to decide projection ties exactly.
#[derive(Clone, Copy, Debug)]
pub struct Direction {
    x: f64,
    y: f64,
    norm: f64,
    exponent: i32,
}

// Scale without forming an overflowing power or squaring subnormal inputs.
fn scale(mut value: f64, mut exponent: i32) -> f64 {
    while exponent > 1023 {
        value *= f64::from_bits(2046 << 52);
        exponent -= 1023;
    }
    while exponent < -1022 {
        value *= f64::MIN_POSITIVE;
        exponent += 1022;
    }
    value * f64::from_bits(((exponent + 1023) as u64) << 52)
}

impl Direction {
    /// Accepts any finite nonzero pair, including subnormal components.
    pub fn new(x: f64, y: f64) -> Option<Self> {
        let largest = x.abs().max(y.abs());
        if !x.is_finite() || !y.is_finite() || largest == 0. {
            return None;
        }
        let (_, exponent) = parts(largest);
        let norm = scale(x, -exponent).hypot(scale(y, -exponent));
        Some(Self {
            x,
            y,
            norm,
            exponent,
        })
    }

    // Compute (a-b) dot direction before normalization, retaining the
    // exponent separately. This avoids rounding away small gaps between
    // sites with a large shared offset. Products have at most 106 bits.
    fn delta(self, a: Point, b: Point) -> (f64, i32) {
        let (x, y) = a.coordinates();
        let (u, v) = b.coordinates();
        let mut terms = [
            product(x, self.x),
            product(y, self.y),
            product(-u, self.x),
            product(-v, self.y),
        ];
        terms.sort_unstable_by_key(|&(_, e)| std::cmp::Reverse(e));
        let (mut sum, mut exp) = terms[0];
        for i in 1..4 {
            let (m, e) = terms[i];
            let shift = exp - e;
            if sum != 0 {
                // In units of 2^e the remaining terms total less than
                // 3 * 2^106. At 2^110 the sign is therefore fixed.
                // Round only the magnitude once cancellation is bounded.
                if shift >= 110 || sum.abs() >= (1_i128 << (110 - shift)) {
                    let mut value = sum as f64;
                    for &(tail, power) in &terms[i..] {
                        value += scale(tail as f64, power - exp);
                    }
                    return (value, exp);
                }
                sum <<= shift;
            }
            sum += m;
            exp = e;
        }
        (sum as f64, exp)
    }

    fn compare(self, a: Point, b: Point) -> Ordering {
        self.delta(a, b)
            .0
            .partial_cmp(&0.)
            .expect("finite scaled dot product")
    }

    fn gap(self, low: Point, high: Point) -> Option<f64> {
        let (m, e) = self.delta(high, low);
        let length = scale(m / self.norm, e - self.exponent);
        (length.is_finite() && (m == 0. || length > 0.)).then_some(length)
    }
}

impl TensorProduct {
    /// Sum projected widths times log₂(cardinality), scanning each support.
    /// Returns None on overflow or if a positive active width rounds to zero.
    /// Orientation and ties use the stored input values. Costs are estimates.
    pub fn directional_cost(&self, direction: Direction) -> Option<f64> {
        let points = self.points();
        sum_costs(self.supports().map(|(sites, d)| {
            if d == 1 || sites.len() == 1 {
                return Some(0.);
            }
            let mut low = points[sites[0]];
            let mut high = low;
            for &id in &sites[1..] {
                let p = points[id];
                if direction.compare(p, low).is_lt() {
                    low = p;
                }
                if direction.compare(p, high).is_gt() {
                    high = p;
                }
            }
            crate::shared_index_cost(direction.gap(low, high)?, d)
        }))
    }
}

/// One open interval between consecutive distinct projected positions.
#[derive(Clone, Debug)]
pub struct ProjectionGap {
    /// Site IDs of the last site before and first site after this gap.
    /// Within a tied group, IDs are sorted in ascending order.
    pub endpoints: (usize, usize),
    /// Number of sites on the lower side after moving all ties together.
    pub left_count: usize,
    /// Normalized length, or None for overflow or underflow to zero.
    pub width: Option<f64>,
    /// Exact rank of the cut across the gap.
    pub rank: crate::CutRank,
}

impl ProjectionGap {
    /// Width times log₂(rank). A rank-one cut always contributes zero.
    pub fn contribution(&self) -> Option<f64> {
        let bits = self.rank.log2();
        if bits == 0. {
            return Some(0.);
        }
        let term = self.width? * bits;
        term.is_finite().then_some(term)
    }
}

// Keep setup off short and small sweeps. These thresholds select only an
// execution path; neither the set of gaps nor their rank depends on them.
const DIRECT_GAPS: usize = 8;
const MIN_REMAINING_SITES: usize = 32;
const MIN_SUPPORT_ENTRIES: usize = 256;
const MIN_INDEX_COUNT: usize = 8;

fn enough_future_groups(ids: &[usize], points: &[Point], direction: Direction) -> bool {
    // Probe a bounded sample of the sorted suffix. Each detected strict
    // increase proves a distinct later position; underestimated counts
    // simply leave the sweep on the direct path.
    const PROBES: usize = 16;
    const MIN_GROUPS: usize = 8;
    let stride = ids.len().div_ceil(PROBES);
    let mut samples = ids.iter().step_by(stride).copied();
    let mut previous = samples.next().expect("nonempty sorted suffix");
    let mut groups = 1;
    for id in samples {
        if direction.compare(points[previous], points[id]).is_lt() {
            groups += 1;
            if groups >= MIN_GROUPS {
                return true;
            }
        }
        previous = id;
    }
    false
}

fn has_enough_support_entries(tensor: &TensorProduct) -> bool {
    let mut remaining = MIN_SUPPORT_ENTRIES;
    for (sites, _) in tensor.supports() {
        if sites.len() >= 2 {
            remaining = remaining.saturating_sub(sites.len());
            if remaining == 0 {
                return true;
            }
        }
    }
    false
}

const NO_EVENT: usize = usize::MAX;

struct GapEvent {
    next: usize,
    index: usize,
    // A positive cardinality starts the interval; zero marks its end.
    cardinality: u32,
}

struct GapEvents {
    heads: Vec<usize>,
    events: Vec<GapEvent>,
    cursor: usize,
    active: BTreeMap<usize, u32>,
}

impl GapEvents {
    fn new(tensor: &TensorProduct, ids: &[usize]) -> Self {
        let mut positions = vec![0; ids.len()];
        for (position, &site) in ids.iter().enumerate() {
            positions[site] = position;
        }
        let mut heads = vec![NO_EVENT; ids.len()];
        let mut events = Vec::new();
        for (index, (sites, cardinality)) in tensor.supports().enumerate() {
            if sites.len() < 2 {
                continue;
            }

            let first = positions[sites[0]];
            let (mut low, mut high) = (first, first);
            for &site in &sites[1..] {
                let position = positions[site];
                low = low.min(position);
                high = high.max(position);
            }
            for (position, cardinality) in [(low, cardinality), (high, 0)] {
                let next = std::mem::replace(&mut heads[position], events.len());
                events.push(GapEvent {
                    next,
                    index,
                    cardinality,
                });
            }
        }
        Self {
            heads,
            events,
            cursor: 0,
            active: BTreeMap::new(),
        }
    }

    fn rank(&mut self, left_count: usize) -> CutRank {
        // [0, left_count) is the lower side. At an emitted gap this
        // includes every site from the preceding tied group. A support
        // crosses precisely when its start, but not its end, is here.
        for &head in &self.heads[self.cursor..left_count] {
            let mut slot = head;
            while slot != NO_EVENT {
                let event = &self.events[slot];
                if event.cardinality == 0 {
                    self.active.remove(&event.index);
                } else {
                    self.active.insert(event.index, event.cardinality);
                }
                slot = event.next;
            }
        }
        self.cursor = left_count;
        // IDs, not cardinalities, keep repeats and preserve insertion order.
        CutRank::from_factors(self.active.values().copied().collect())
    }
}

impl TensorProduct {
    /// Stream the gaps in increasing projection order. Equal projections
    /// cross together. Only the cuts encountered along the line are examined.
    ///
    /// For n sites, sorting costs O(n log n). Short and small sweeps scan
    /// supports for each gap. Longer sweeps may switch to index events:
    /// setup scans supports once and builds at most two events per index,
    /// each update takes logarithmic time in the active set size, and each
    /// yielded rank still needs space and time for its crossing factors.
    /// No event or rank is exposed inside a tied group.
    pub fn projection_gaps(
        &self,
        direction: Direction,
    ) -> impl Iterator<Item = ProjectionGap> + '_ {
        let points = self.points();
        let mut ids: Vec<_> = (0..points.len()).collect();
        ids.sort_by(|&a, &b| direction.compare(points[a], points[b]));
        let mut side = vec![false; points.len()];
        let mut scanned = 0;
        let mut events = None;
        (1..ids.len()).filter_map(move |i| {
            let (a, b) = (ids[i - 1], ids[i]);
            side[a] = true;
            if direction.compare(points[a], points[b]).is_eq() {
                return None;
            }
            if scanned == DIRECT_GAPS
                && ids.len() - i >= MIN_REMAINING_SITES
                && self.supports().size_hint().0 >= MIN_INDEX_COUNT
                && enough_future_groups(&ids[i..], points, direction)
                && has_enough_support_entries(self)
            {
                events = Some(GapEvents::new(self, &ids));
            }
            scanned += 1;
            let rank = if let Some(events) = &mut events {
                events.rank(i)
            } else {
                self.cut_rank(&side).expect("one flag per site")
            };
            Some(ProjectionGap {
                endpoints: (a, b),
                left_count: i,
                width: direction.gap(points[a], points[b]),
                rank,
            })
        })
    }

    /// Independently sum gap contributions. Each shared index crosses
    /// precisely the gaps between its first and last projected sites.
    /// Returns None if an active gap or total is unrepresentable.
    pub fn swept_cost(&self, direction: Direction) -> Option<f64> {
        sum_costs(self.projection_gaps(direction).map(|g| g.contribution()))
    }

    /// Estimate geometric cost as half the integral of directional cost
    /// over [0, π] using equally spaced midpoint samples.
    ///
    /// In exact arithmetic, error is at most π² times geometric cost
    /// divided by (8 × steps). Each width is Lipschitz with constant at
    /// most the support diameter, bounded by its semiperimeter. On each
    /// interval of length h the integrated midpoint error is at most
    /// diameter × h² / 4. Floating-point errors are additional.
    ///
    /// Returns None for zero steps or an unrepresentable sample or sum.
    pub fn midpoint_cost(&self, steps: usize) -> Option<f64> {
        if steps == 0 {
            return None;
        }
        let h = std::f64::consts::PI / steps as f64;
        sum_costs((0..steps).map(|i| {
            let (y, x) = ((i as f64 + 0.5) * h).sin_cos();
            let cost = self.directional_cost(Direction::new(x, y)?)?;
            let term = cost * (h / 2.);
            (cost == 0. || term > 0.).then_some(term)
        }))
    }
}
