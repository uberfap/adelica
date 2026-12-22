//! Opt-in successive sparse reductions with separate selector and fallback budgets.

use super::{
    Budget, Error, LimitsForAnalysis, Report, Strategy, Support, cycle, grouped_core, live, rank,
};
use crate::explicit::{
    CubicPivotError, Error as ExplicitError, Field, Limits, SparseMatrix, choose_cubic_pivot,
    cubic_pivot,
};
use std::fmt;

/// Admission limits for the opt-in automatic path.
#[derive(Clone, Copy, Debug)]
pub struct AutomaticLimits {
    /// Support size, cumulative reduction and fallback scratch, exact cycle
    /// arithmetic, and final exact backend limits.
    pub analysis: LimitsForAnalysis,
    /// Separate per-call limits for candidate selection and cubic replay.
    /// Each is called at most max_cubic_pivots times.
    pub cubic: Limits,
    /// Maximum cubic pivots. A zero limit still performs leaf and cycle
    /// reductions. Limit exhaustion is a stop reason, not a rank estimate.
    pub max_cubic_pivots: usize,
}

impl Default for AutomaticLimits {
    fn default() -> Self {
        Self {
            analysis: LimitsForAnalysis::default(),
            cubic: Limits::default(),
            max_cubic_pivots: 4,
        }
    }
}

/// Why the reduction phase left its current residual.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionStop {
    /// The field-live residual is empty.
    EmptyResidual,
    /// The cubic step limit has been reached. The residual may have a pivot.
    CubicLimit,
    /// A complete selector scan found no admitted representable cubic pivot.
    NoAdmissiblePivot,
}

/// Exact contributions and cumulative logical workload of the reduction phase.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReductionStats {
    /// Field-live coefficients in the original matrix.
    pub input_live_entries: usize,
    /// Fill-free degree-one pivots across all rounds.
    pub leaf_pivots: usize,
    /// Isolated degree-two components solved exactly.
    pub cycle_components: usize,
    /// Sum of the exact ranks of those cycle components.
    pub cycle_rank: usize,
    /// Exact cubic pivots completed under the caller's limit.
    pub cubic_pivots: usize,
    /// Cumulative logical cycle arithmetic across all rounds.
    pub cycle_work: usize,
    /// Peak rational comparison-product bit length.
    pub peak_product_bits: usize,
    /// Cumulative requested buffer bytes for support analysis and residual
    /// filtering, excluding the separately limited cubic operations.
    pub analysis_bytes: usize,
}

/// Failure in a particular automatic-pipeline stage. No partial rank is
/// returned on an arithmetic, allocation or admission failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AutomaticError {
    /// A support or exact-cycle reduction failed.
    Reduction(Error),
    /// The bounded cubic selector could not finish.
    Selection(ExplicitError),
    /// A selected cubic pivot could not be replayed under the given limits.
    Cubic(CubicPivotError),
    /// Exact rank of the residual exceeded a backend or admission limit.
    Fallback(Error),
}

impl fmt::Display for AutomaticError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reduction(err) => write!(out, "sparse rank reduction: {err}"),
            Self::Selection(err) => write!(out, "sparse rank cubic selection: {err}"),
            Self::Cubic(err) => write!(out, "sparse rank cubic replay: {err}"),
            Self::Fallback(err) => write!(out, "sparse rank residual backend: {err}"),
        }
    }
}

impl std::error::Error for AutomaticError {}

enum Residual<'a> {
    Borrowed(&'a SparseMatrix),
    Owned(SparseMatrix),
}

impl Residual<'_> {
    fn matrix(&self) -> &SparseMatrix {
        match self {
            Self::Borrowed(matrix) => matrix,
            Self::Owned(matrix) => matrix,
        }
    }
}

/// Same-shape sparse residual and an exact additive rank offset, all in the
/// selected field. No dense exact backend has run yet.
pub struct AutomaticReduction<'a> {
    residual: Residual<'a>,
    field: Field,
    stop: ReductionStop,
    stats: ReductionStats,
}

impl AutomaticReduction<'_> {
    /// The returned matrix has the original row and column dimensions.
    /// It is borrowed if the input did not need any modifications.
    pub fn residual(&self) -> &SparseMatrix {
        self.residual.matrix()
    }

    /// The field over which the rank identity holds.
    pub fn field(&self) -> Field {
        self.field
    }

    /// Exact rank already accounted for by elimination.
    pub fn rank_offset(&self) -> usize {
        self.stats.leaf_pivots + self.stats.cycle_rank + self.stats.cubic_pivots
    }

    /// Verified reductions and logical work of the reduction phase.
    pub fn stats(&self) -> ReductionStats {
        self.stats
    }

    /// The reason the reduction phase stopped.
    pub fn stop(&self) -> ReductionStop {
        self.stop
    }
}

impl fmt::Debug for AutomaticReduction<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("AutomaticReduction")
            .field("field", &self.field)
            .field("stop", &self.stop)
            .field("stats", &self.stats)
            .field("residual_dimensions", &self.residual().dimensions())
            .field("residual_entries", &self.residual().entries().len())
            .finish()
    }
}

/// Exact automatic rank report. The two phases' analysis bytes are
/// cumulative and obey the same analysis cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AutomaticRankReport {
    /// Exact original rank in the supplied field.
    pub rank: usize,
    /// Exact additive contribution from the reduction phase.
    pub rank_offset: usize,
    /// Why the reduction phase left this residual.
    pub stop: ReductionStop,
    /// Verified reduction and logical-work measures.
    pub reduction: ReductionStats,
    /// Exact rank and logical-work report of the residual backend.
    pub residual: Report,
}

fn peel_and_cycles(
    matrix: &SparseMatrix,
    field: Field,
    live_entries: usize,
    limits: LimitsForAnalysis,
    budget: &mut Budget,
    stats: &mut ReductionStats,
) -> Result<Option<SparseMatrix>, Error> {
    if live_entries == 0 {
        return if matrix.entries().is_empty() {
            Ok(None)
        } else {
            Ok(Some(matrix.with_filtered_entries(Vec::new())))
        };
    }

    let mut support = Support::new(matrix, field, live_entries, limits, budget)?;
    stats.leaf_pivots += support.peel(budget)?;

    let grouped = grouped_core(&support, budget)?;
    for group in grouped.chunk_by(|x, y| x.0 == y.0) {
        if group
            .iter()
            .all(|&(_, r, c, _)| support.degree[r] == 2 && support.degree[c] == 2)
        {
            // Different groups have disjoint support, so removing one
            // cannot change the degree or coefficients of a later group.
            let mut work = Report {
                cycle_work: stats.cycle_work,
                peak_product_bits: stats.peak_product_bits,
                ..Report::default()
            };
            let cycle = cycle::Cycle::new(&support, group[0].3, group.len() / 2);
            stats.cycle_rank += cycle::rank(cycle, field, limits, budget, &mut work)?;
            stats.cycle_components += 1;
            stats.cycle_work = work.cycle_work;
            stats.peak_product_bits = work.peak_product_bits;
            for &(_, row, column, _) in group {
                support.degree[row] = 0;
                support.degree[column] = 0;
            }
        }
    }
    let keep = support
        .edges
        .iter()
        .filter(|e| e.in_core(&support.degree))
        .count();
    if keep == matrix.entries().len() {
        return Ok(None);
    }

    let mut entries = budget.buffer(keep)?;
    // Support::new pushes one edge per field-live entry in original COO order.
    entries.extend(
        matrix
            .entries()
            .iter()
            .copied()
            .filter(|&(_, value)| live(value, field))
            .zip(&support.edges)
            .filter_map(|(entry, edge)| edge.in_core(&support.degree).then_some(entry)),
    );
    debug_assert_eq!(entries.len(), keep);
    Ok(Some(matrix.with_filtered_entries(entries)))
}

/// Repeatedly peel leaves and solve isolated cycles, optionally replaying
/// one admitted cubic pivot between rounds. The field-specific identity is
/// rank(input) = rank_offset + rank(residual). The returned residual keeps
/// the original shape and has no field-live leaves or isolated cycles.
///
/// Selection and replay budgets are per call, bounded by the cubic step
/// limit. Graph allocations and cycle work are cumulative across rounds.
/// Intentionally opt in: neither the default exact backend nor the
/// existing sparse rank strategies change their dispatch.
pub fn reduce_automatically(
    matrix: &SparseMatrix,
    field: Field,
    limits: AutomaticLimits,
) -> Result<AutomaticReduction<'_>, AutomaticError> {
    if matrix.entries().len() > limits.analysis.max_input_entries {
        return Err(AutomaticError::Reduction(Error::InputEntries));
    }
    let mut live_entries = matrix.entries().iter().filter(|e| live(e.1, field)).count();
    let mut stats = ReductionStats {
        input_live_entries: live_entries,
        ..ReductionStats::default()
    };
    let mut budget = Budget {
        bytes: 0,
        cap: limits.analysis.max_analysis_bytes,
    };
    let mut residual = Residual::Borrowed(matrix);
    let stop = loop {
        if let Some(filtered) = peel_and_cycles(
            residual.matrix(),
            field,
            live_entries,
            limits.analysis,
            &mut budget,
            &mut stats,
        )
        .map_err(AutomaticError::Reduction)?
        {
            residual = Residual::Owned(filtered);
        }
        if residual.matrix().entries().is_empty() {
            break ReductionStop::EmptyResidual;
        }
        if stats.cubic_pivots == limits.max_cubic_pivots {
            break ReductionStop::CubicLimit;
        }
        let Some(choice) = choose_cubic_pivot(residual.matrix(), field, limits.cubic)
            .map_err(AutomaticError::Selection)?
        else {
            break ReductionStop::NoAdmissiblePivot;
        };
        let pivot = cubic_pivot(residual.matrix(), choice.position, field, limits.cubic)
            .map_err(AutomaticError::Cubic)?;
        stats.cubic_pivots += 1;
        // The pivot returns only field-live entries. Subsequent support
        // rounds need not rescan the coefficient domain just to count them.
        live_entries = pivot.residual.entries().len();
        residual = Residual::Owned(pivot.residual);
    };
    stats.analysis_bytes = budget.bytes;
    Ok(AutomaticReduction {
        residual,
        field,
        stop,
        stats,
    })
}

/// Complete the automatic reduction with the existing bounded exact backend
/// on each unresolved component. A cubic step cap is a safe handoff point,
/// not a claim that the residual was solved. If the backend cannot finish,
/// the returned typed error does not include any partial rank.
pub fn rank_automatically(
    matrix: &SparseMatrix,
    field: Field,
    limits: AutomaticLimits,
) -> Result<AutomaticRankReport, AutomaticError> {
    let reduction = reduce_automatically(matrix, field, limits)?;
    let mut remaining = limits.analysis;
    remaining.max_analysis_bytes -= reduction.stats().analysis_bytes;
    // The reduction has already removed all leaves and isolated cycles.
    let residual = rank(reduction.residual(), field, Strategy::Components, remaining)
        .map_err(AutomaticError::Fallback)?;
    let rank_offset = reduction.rank_offset();
    Ok(AutomaticRankReport {
        rank: rank_offset + residual.rank,
        rank_offset,
        stop: reduction.stop(),
        reduction: reduction.stats(),
        residual,
    })
}
