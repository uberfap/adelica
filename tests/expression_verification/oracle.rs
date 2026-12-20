//! Independent 0/1 basis construction, exact small-matrix elimination and
//! angular integration. These intentionally bounded routines are test-only.

use std::{collections::BTreeMap, f64::consts::PI};

#[derive(Clone, Debug)]
pub(super) struct Dense {
    pub(super) dimensions: Vec<usize>,
    pub(super) support: Vec<Vec<usize>>,
}

impl Dense {
    pub(super) fn unit(sites: usize) -> Self {
        Self {
            dimensions: vec![1; sites],
            support: vec![vec![0; sites]],
        }
    }

    pub(super) fn diagonal(sites: usize, placement: &[usize], cardinality: usize) -> Self {
        let dimensions = (0..sites)
            .map(|site| {
                if placement.contains(&site) {
                    cardinality
                } else {
                    1
                }
            })
            .collect();
        let support = (0..cardinality)
            .map(|label| {
                (0..sites)
                    .map(|site| if placement.contains(&site) { label } else { 0 })
                    .collect()
            })
            .collect();
        Self {
            dimensions,
            support,
        }
    }

    pub(super) fn product(&self, other: &Self) -> Self {
        assert_eq!(self.dimensions.len(), other.dimensions.len());
        let dimensions = self
            .dimensions
            .iter()
            .zip(&other.dimensions)
            .map(|(a, b)| a * b)
            .collect();
        let support = self
            .support
            .iter()
            .flat_map(|x| {
                other.support.iter().map(move |y| {
                    x.iter()
                        .zip(y)
                        .zip(&other.dimensions)
                        .map(|((&a, &b), &dim)| a * dim + b)
                        .collect()
                })
            })
            .collect();
        Self {
            dimensions,
            support,
        }
    }

    /// Explicit local direct-sum offsets. Ambient padding is one-dimensional
    /// only outside the declared placement; it is not one inside each block.
    pub(super) fn blocks(sites: usize, placement: &[usize], terms: &[(&Self, usize)]) -> Self {
        let mut dimensions: Vec<_> = (0..sites)
            .map(|site| usize::from(!placement.contains(&site)))
            .collect();
        let mut support = Vec::new();
        for &(child, copies) in terms {
            assert_eq!(sites, child.dimensions.len());
            for _ in 0..copies {
                for basis in &child.support {
                    let mut coordinate = basis.clone();
                    for &site in placement {
                        coordinate[site] += dimensions[site];
                    }
                    support.push(coordinate);
                }
                for &site in placement {
                    dimensions[site] += child.dimensions[site];
                }
            }
        }
        Self {
            dimensions,
            support,
        }
    }

    pub(super) fn ambient(&self) -> usize {
        self.dimensions.iter().product()
    }

    pub(super) fn rank(&self, mask: usize) -> usize {
        let side = |i| usize::from((mask & (1_usize << i)) != 0);
        let mut shape = [1; 2];
        for (i, &dim) in self.dimensions.iter().enumerate() {
            shape[side(i)] *= dim;
        }
        let mut matrix = vec![vec![0; shape[1]]; shape[0]];
        for entry in &self.support {
            let mut offsets = [0; 2];
            for (i, (&coordinate, &dimension)) in entry.iter().zip(&self.dimensions).enumerate() {
                let s = side(i);
                offsets[s] = offsets[s] * dimension + coordinate;
            }
            matrix[offsets[0]][offsets[1]] += 1;
        }
        // This verifies our expansion did not accidentally identify blocks.
        assert!(matrix.iter().flatten().all(|&x| x == 0 || x == 1));
        exact_rank(matrix)
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Fraction-free primitive-row elimination over the rationals. No multiplication
/// of crossing supports, and no use of adelica's exact arithmetic.
fn exact_rank(mut matrix: Vec<Vec<i128>>) -> usize {
    let mut rank = 0;
    for c in 0..matrix[0].len() {
        let Some(p) = (rank..matrix.len()).find(|&r| matrix[r][c] != 0) else {
            continue;
        };
        matrix.swap(rank, p);
        let pivot = matrix[rank].clone();
        for row in matrix.iter_mut().skip(rank + 1) {
            let weight = row[c];
            if weight == 0 {
                continue;
            }
            for (j, value) in row.iter_mut().enumerate().skip(c) {
                *value = *value * pivot[c] - pivot[j] * weight;
            }
            let divisor = row.iter().fold(0, |common, &entry| gcd(common, entry));
            if divisor > 1 {
                for value in row {
                    *value /= divisor;
                }
            }
        }
        rank += 1;
    }
    rank
}

pub(super) fn canonical(mask: usize, site_count: usize) -> usize {
    if mask & 1 == 0 {
        mask
    } else {
        ((1_usize << site_count) - 1) ^ mask
    }
}

/// Independently integrate by exact antiderivatives between all projection
/// order changes. This does not derive cut masses from a difference hull or
/// call a production sweep, hull, or cut integration routine.
pub(super) fn angular_masses(points: &[(f64, f64)]) -> BTreeMap<usize, f64> {
    let mut boundaries = vec![0.0, PI];
    for (i, &(x, y)) in points.iter().enumerate() {
        for &(u, v) in &points[..i] {
            let dx = x - u;
            let dy = y - v;
            if dx != 0.0 || dy != 0.0 {
                boundaries.push(dx.atan2(-dy).rem_euclid(PI));
            }
        }
    }
    boundaries.sort_by(f64::total_cmp);
    let mut masses = BTreeMap::new();
    for pair in boundaries.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        if hi - lo <= 1e-14 {
            continue;
        }
        let (sin, cos) = ((lo + hi) / 2.0).sin_cos();
        let mut projected: Vec<_> = points
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| (x * cos + y * sin, i))
            .collect();
        projected.sort_by(|(x, i), (y, j)| x.total_cmp(y).then(i.cmp(j)));
        let mut prefix = 0;
        for pair in projected.windows(2) {
            let (left, right) = (pair[0].1, pair[1].1);
            prefix |= 1_usize << left;
            let (x, y) = points[left];
            let (u, v) = points[right];
            let mass = ((u - x) * (hi.sin() - lo.sin()) - (v - y) * (hi.cos() - lo.cos())) / 2.0;
            assert!(mass >= -1e-12, "invalid reference gap integral {mass}");
            if mass > 1e-14 {
                *masses.entry(canonical(prefix, points.len())).or_insert(0.0) += mass;
            }
        }
    }
    masses
}

pub(super) fn integrated_rank(dense: &Dense, masses: &BTreeMap<usize, f64>) -> f64 {
    masses
        .iter()
        .map(|(&mask, &weight)| weight * (dense.rank(mask) as f64).log2())
        .sum()
}

pub(super) fn close(observed: f64, expected: f64, context: &str) {
    assert!(
        (observed - expected).abs() <= 2e-13,
        "{context}: {observed:.17e} != {expected:.17e}",
    );
}
