use crate::{Point, cost::sum_costs, site_cost};
use std::fmt;

/// Invalid shared-index definition or flattening partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorError {
    /// Each shared index must occur at one or more sites.
    EmptySupport,
    /// An index must have at least one possible value.
    ZeroCardinality,
    /// A site ID is outside the product's site list.
    UnknownSite(usize),
    /// The same site ID occurred twice in one support.
    DuplicateSite(usize),
    /// A cut requires one side flag per site.
    PartitionLength {
        /// Number of sites.
        expected: usize,
        /// Number of supplied flags.
        actual: usize,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySupport => f.write_str("an index requires at least one site"),
            Self::ZeroCardinality => f.write_str("index cardinality must be positive"),
            Self::UnknownSite(i) => write!(f, "unknown site {i}"),
            Self::DuplicateSite(i) => write!(f, "site {i} occurs twice in one support"),
            Self::PartitionLength { expected, actual } => {
                write!(f, "expected {expected} side flags, received {actual}")
            }
        }
    }
}

impl std::error::Error for TensorError {}

#[derive(Debug, Clone)]
struct Index {
    sites: Vec<usize>,
    values: u32,
}

/// A product of independent shared indices (copy tensors).
///
/// Each index of cardinality d contributes a sum of d basis tensors with
/// the same basis label at every site in its support. The local basis at
/// each site records a separate label for each incident index.
#[derive(Debug, Clone)]
pub struct TensorProduct {
    points: Vec<Point>,
    indices: Vec<Index>,
}

impl TensorProduct {
    pub(crate) fn points(&self) -> &[Point] {
        &self.points
    }

    pub(crate) fn supports(&self) -> impl Iterator<Item = (&[usize], u32)> {
        self.indices
            .iter()
            .map(|index| (index.sites.as_slice(), index.values))
    }

    /// Number of sites, including isolated sites and coincident locations.
    pub fn site_count(&self) -> usize {
        self.points.len()
    }

    /// Site IDs are zero-based positions. Coincident sites retain distinct IDs.
    /// The product with no indices has cost zero and flattening rank one.
    pub fn new(points: impl Into<Vec<Point>>) -> Self {
        Self {
            points: points.into(),
            indices: Vec::new(),
        }
    }

    /// Append an independent index. Invalid input leaves the product unchanged.
    /// Multiple independent indices may have the same support.
    pub fn add_index(&mut self, sites: &[usize], values: u32) -> Result<(), TensorError> {
        if sites.is_empty() {
            return Err(TensorError::EmptySupport);
        }
        if values == 0 {
            return Err(TensorError::ZeroCardinality);
        }
        for &i in sites {
            if i >= self.points.len() {
                return Err(TensorError::UnknownSite(i));
            }
        }
        let mut sites = sites.to_vec();
        sites.sort_unstable();
        if let Some(pair) = sites.windows(2).find(|p| p[0] == p[1]) {
            return Err(TensorError::DuplicateSite(pair[0]));
        }
        self.indices.push(Index { sites, values });
        Ok(())
    }

    /// Add costs using the same compensated sum as [crate::product_cost].
    /// Returns None on overflow.
    pub fn geometric_cost(&self) -> Option<f64> {
        let mut support = Vec::new();
        sum_costs(self.indices.iter().map(|index| {
            support.clear();
            support.extend(index.sites.iter().map(|&i| self.points[i]));
            site_cost(&support, index.values)
        }))
    }

    /// Exact matrix rank after grouping sites by side, including trivial cuts.
    ///
    /// An index on both sides gives d independent matching labels and rank d.
    /// An index confined to one side gives a nonzero vector and rank one.
    /// After permuting rows and columns the matrix is a Kronecker product,
    /// so the ranks multiply. This argument requires independent copy tensors.
    pub fn cut_rank(&self, side: &[bool]) -> Result<CutRank, TensorError> {
        if side.len() != self.points.len() {
            return Err(TensorError::PartitionLength {
                expected: self.points.len(),
                actual: side.len(),
            });
        }
        let factors = self
            .indices
            .iter()
            .filter(|index| {
                let first = side[index.sites[0]];
                index.sites.iter().any(|&i| side[i] != first)
            })
            .map(|index| index.values)
            .collect();
        Ok(CutRank::from_factors(factors))
    }
}

/// Exact flattening rank stored as a product, with no dense matrix allocation.
#[derive(Clone, Debug)]
pub struct CutRank {
    factors: Vec<u32>,
}

impl CutRank {
    pub(crate) fn from_factors(factors: Vec<u32>) -> Self {
        Self { factors }
    }

    /// Cardinalities of crossing indices in insertion order. Empty means one.
    pub fn factors(&self) -> &[u32] {
        &self.factors
    }

    /// Returns None when the exact rank exceeds u128.
    pub fn checked_value(&self) -> Option<u128> {
        self.factors
            .iter()
            .try_fold(1u128, |acc, &v| acc.checked_mul(v.into()))
    }

    /// Approximate binary logarithm, available even if checked_value overflows.
    pub fn log2(&self) -> f64 {
        self.factors.iter().map(|&v| f64::from(v).log2()).sum()
    }
}
