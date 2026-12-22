//! Exhaustive exact bipartition ranks for checked integral tensor storage.

use std::fmt;

use super::storage::Budget;
use super::{DenseTensor, Error, Field, Limits, SparseTensor};

/// Admission limits for an explicit tensor bipartition query.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RankProfileLimits {
    /// Maximum number of nontrivial cuts, counting each complementary pair once.
    pub max_cuts: usize,
    /// One cumulative work and requested-element-byte budget for the entire query.
    /// The order and entry limits retain their usual per-shape/buffer meaning.
    pub tensor: Limits,
}

impl Default for RankProfileLimits {
    fn default() -> Self {
        Self {
            max_cuts: 4_095,
            tensor: Limits::default(),
        }
    }
}

/// No partial profile or extrema are returned on failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankProfileError {
    /// Exact enumeration is exponential and the number of cuts exceeds the cap.
    CutLimit {
        /// Number of axes.
        order: usize,
        /// Exact nontrivial cut count, or `None` if it does not fit `usize`.
        required: Option<usize>,
        /// The supplied cut count cap.
        limit: usize,
    },
    /// A shared resource limit, allocation, or checked rank arithmetic failed.
    Explicit(Error),
}

impl fmt::Display for RankProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CutLimit {
                order,
                required: Some(n),
                limit,
            } => write!(
                f,
                "the {order}-axis tensor requires {n} cuts, above the limit of {limit}"
            ),
            Self::CutLimit {
                order,
                required: None,
                limit,
            } => write!(
                f,
                "the {order}-axis cut count overflows usize and exceeds the limit of {limit}"
            ),
            Self::Explicit(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RankProfileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Explicit(error) => Some(error),
            Self::CutLimit { .. } => None,
        }
    }
}

impl From<Error> for RankProfileError {
    fn from(error: Error) -> Self {
        Self::Explicit(error)
    }
}

/// A nontrivial axis cut and its exact flattening rank in the chosen field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BipartitionRank {
    order: usize,
    mask: usize,
    /// Flattening shape (rows, columns), before any sparse compaction.
    pub dimensions: (usize, usize),
    /// Exact rank of the flattening.
    pub rank: usize,
}

impl BipartitionRank {
    /// Positive mask with axis 1 in the lowest bit; axis 0 is always a column axis.
    pub fn mask(self) -> usize {
        self.mask
    }

    /// One flag per axis in input order. True marks a row axis.
    pub fn row_axes(self) -> impl ExactSizeIterator<Item = bool> {
        (0..self.order).map(move |axis| axis > 0 && self.mask & (1usize << (axis - 1)) != 0)
    }
}

/// Canonical witnesses for the smallest and largest bipartition ranks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RankProfileExtrema {
    /// First cut attaining the minimum in increasing mask order.
    pub minimum: BipartitionRank,
    /// First cut attaining the maximum in increasing mask order.
    pub maximum: BipartitionRank,
}

/// A complete exact profile, in increasing cut-mask order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RankProfile {
    order: usize,
    field: Field,
    cuts: Vec<BipartitionRank>,
    extrema: Option<RankProfileExtrema>,
}

impl RankProfile {
    /// The tensor's number of axes, including axes of extent one.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The field over which every rank was computed.
    pub fn field(&self) -> Field {
        self.field
    }

    /// One record per nontrivial bipartition up to complement.
    pub fn cuts(&self) -> &[BipartitionRank] {
        &self.cuts
    }

    /// Exact witness pair, or `None` for scalar and vector tensors.
    pub fn extrema(&self) -> Option<RankProfileExtrema> {
        self.extrema
    }
}

impl DenseTensor {
    /// Enumerate exact ranks of all nontrivial axis cuts up to complement.
    ///
    /// Axis 0 stays on the column side; axis 1 is the lowest row-mask bit.
    /// The query is exponential in the order, tracks one shared budget
    /// across all cuts, and returns no partial result on failure. Ties use
    /// the first cut in increasing mask order. Scalars and vectors give
    /// an empty profile.
    pub fn bipartition_rank_profile(
        &self,
        field: Field,
        limits: RankProfileLimits,
    ) -> Result<RankProfile, RankProfileError> {
        analyze(TensorInput::Dense(self), field, limits, true)
    }

    /// Compute the same exact extrema without retaining the whole cut table.
    ///
    /// Cut enumeration/limits still apply; scalars and vectors give `None`.
    pub fn bipartition_rank_extrema(
        &self,
        field: Field,
        limits: RankProfileLimits,
    ) -> Result<Option<RankProfileExtrema>, RankProfileError> {
        Ok(analyze(TensorInput::Dense(self), field, limits, false)?.extrema())
    }
}

impl SparseTensor {
    /// Enumerate exact ranks of all nontrivial axis cuts up to complement.
    ///
    /// The conventions and shared budget match [DenseTensor::bipartition_rank_profile].
    /// Only stored nonzeros are rearranged. The existing bounded sparse rank
    /// kernel may use compact, field-dependent dense elimination scratch;
    /// the ambient dense tensor is never constructed.
    pub fn bipartition_rank_profile(
        &self,
        field: Field,
        limits: RankProfileLimits,
    ) -> Result<RankProfile, RankProfileError> {
        analyze(TensorInput::Sparse(self), field, limits, true)
    }

    /// Compute the same exact extrema without retaining the whole cut table.
    ///
    /// Cut enumeration/limits still apply; scalars and vectors give `None`.
    pub fn bipartition_rank_extrema(
        &self,
        field: Field,
        limits: RankProfileLimits,
    ) -> Result<Option<RankProfileExtrema>, RankProfileError> {
        Ok(analyze(TensorInput::Sparse(self), field, limits, false)?.extrema())
    }
}

#[derive(Clone, Copy)]
enum TensorInput<'a> {
    Dense(&'a DenseTensor),
    Sparse(&'a SparseTensor),
}

impl TensorInput<'_> {
    fn order(self) -> usize {
        let shape = match self {
            Self::Dense(tensor) => tensor.shape(),
            Self::Sparse(tensor) => tensor.shape(),
        };
        shape.extents().len()
    }

    fn rank(
        self,
        row_axes: &[bool],
        field: Field,
        budget: &mut Budget,
    ) -> Result<((usize, usize), usize), Error> {
        match self {
            Self::Dense(tensor) => {
                let flattened = tensor.flatten_budgeted(row_axes, budget)?;
                Ok((
                    flattened.dimensions(),
                    flattened.rank_budgeted(field, budget)?,
                ))
            }
            Self::Sparse(tensor) => {
                let flattened = tensor.flatten_budgeted(row_axes, budget)?;
                Ok((
                    flattened.dimensions(),
                    flattened.rank_budgeted(field, budget)?,
                ))
            }
        }
    }
}

fn cut_count(order: usize) -> Option<usize> {
    let bits = order.saturating_sub(1);
    let width = usize::BITS as usize;
    if bits < width {
        Some((1usize << bits) - 1)
    } else if bits == width {
        Some(usize::MAX)
    } else {
        None
    }
}

fn analyze(
    tensor: TensorInput<'_>,
    field: Field,
    limits: RankProfileLimits,
    keep_cuts: bool,
) -> Result<RankProfile, RankProfileError> {
    let order = tensor.order();
    let mut budget = Budget::new(limits.tensor);
    budget.order(order)?;
    let required = cut_count(order);
    let count = required
        .filter(|&n| n <= limits.max_cuts)
        .ok_or(RankProfileError::CutLimit {
            order,
            required,
            limit: limits.max_cuts,
        })?;
    // Precharge all mask bookkeeping before allocating the output table.
    budget.loop_work(count, order.saturating_add(1))?;
    let mut profile = RankProfile {
        order,
        field,
        cuts: Vec::new(),
        extrema: None,
    };
    if count == 0 {
        return Ok(profile);
    }
    if keep_cuts {
        budget.entries(count)?;
        profile.cuts = budget.reserve(count)?;
    }
    let mut row_axes = budget.zeros(order)?;
    for mask in 1..=count {
        for (bit, side) in row_axes.iter_mut().skip(1).enumerate() {
            *side = mask & (1usize << bit) != 0;
        }
        let (dimensions, rank) = tensor.rank(&row_axes, field, &mut budget)?;
        let cut = BipartitionRank {
            order,
            mask,
            dimensions,
            rank,
        };
        match &mut profile.extrema {
            Some(pair) => {
                if rank < pair.minimum.rank {
                    pair.minimum = cut;
                }
                if rank > pair.maximum.rank {
                    pair.maximum = cut;
                }
            }
            None => {
                profile.extrema = Some(RankProfileExtrema {
                    minimum: cut,
                    maximum: cut,
                });
            }
        }
        if keep_cuts {
            profile.cuts.push(cut);
        }
    }
    Ok(profile)
}
