//! Opt-in exact rank for explicit sparse integer matrices.
//!
//! This path reduces coefficients in the selected field, finds connected support
//! blocks and can peel degree-one vertices before evaluating each block.
//! It does not change [`SparseMatrix::rank`].

mod automatic;
mod cycle;

pub use automatic::{
    AutomaticError, AutomaticLimits, AutomaticRankReport, AutomaticReduction, ReductionStats,
    ReductionStop, rank_automatically, reduce_automatically,
};

use crate::explicit::{Error as ExplicitError, Field, Limits, SparseMatrix, SparseTensor};
use std::fmt;

const NONE: usize = usize::MAX;

/// Work and admission limits for opt-in sparse rank.
/// Backend limits apply separately to each residual block.
#[derive(Clone, Copy, Debug)]
pub struct LimitsForAnalysis {
    pub max_input_entries: usize,
    pub max_support_vertices: usize,
    /// Cumulative requested buffer bytes for graph analysis and block assembly.
    /// Not total RSS; backend buffers have their own per-block limit.
    pub max_analysis_bytes: usize,
    pub max_block_cells: usize,
    pub max_total_block_cells: usize,
    /// Exact arithmetic work across all cycle components.
    pub max_cycle_work: usize,
    /// Per-product bit bound on materialized Q comparison limbs.
    pub max_product_bits: usize,
    pub backend: Limits,
}

impl Default for LimitsForAnalysis {
    fn default() -> Self {
        Self {
            max_input_entries: 200_000,
            max_support_vertices: 200_000,
            max_analysis_bytes: 64 * 1024 * 1024,
            max_block_cells: 1_000_000,
            max_total_block_cells: 4_000_000,
            max_cycle_work: 10_000_000,
            max_product_bits: 16_384,
            backend: Limits::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Strategy {
    /// Decompose the support into connected blocks without peeling leaves.
    Components,
    /// Decompose after exact degree-one elimination.
    PeelAndComponents,
    /// Peel leaves, then use an exact cycle shortcut only when every
    /// live vertex of a component has degree two.
    PeelCyclesAndComponents,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InputEntries,
    SupportVertices,
    AnalysisBytes,
    BlockCells {
        rows: usize,
        columns: usize,
        limit: usize,
    },
    TotalBlockCells,
    CycleWork,
    ProductBits,
    AllocationFailed,
    Backend(ExplicitError),
}

impl fmt::Display for Error {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "sparse rank error: {self:?}")
    }
}

impl std::error::Error for Error {}

impl From<ExplicitError> for Error {
    fn from(value: ExplicitError) -> Self {
        Self::Backend(value)
    }
}

/// A successful exact rank, plus logical workload measures.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Report {
    pub rank: usize,
    pub live_entries: usize,
    pub support_vertices: usize,
    pub leaf_pivots: usize,
    pub residual_components: usize,
    pub peak_block_cells: usize,
    pub total_block_cells: usize,
    pub analysis_bytes: usize,
    pub cycle_components: usize,
    pub cycle_work: usize,
    pub peak_product_bits: usize,
}

struct Budget {
    bytes: usize,
    cap: usize,
}

impl Budget {
    fn buffer<T>(&mut self, n: usize) -> Result<Vec<T>, Error> {
        self.bytes = n
            .checked_mul(size_of::<T>())
            .and_then(|b| self.bytes.checked_add(b))
            .filter(|&b| b <= self.cap)
            .ok_or(Error::AnalysisBytes)?;
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| Error::AllocationFailed)?;
        Ok(v)
    }

    fn fill<T: Clone>(&mut self, n: usize, value: T) -> Result<Vec<T>, Error> {
        let mut out = self.buffer(n)?;
        out.resize(n, value);
        Ok(out)
    }
}

fn live(value: i64, field: Field) -> bool {
    match field {
        Field::Rational => value != 0,
        Field::F2 => value & 1 != 0,
        Field::F3 => value.rem_euclid(3) != 0,
    }
}

#[derive(Clone, Copy)]
struct Edge {
    row: usize,
    column: usize,
    value: i64,
    next_row: usize,
    next_column: usize,
}

impl Edge {
    fn other(self, v: usize) -> usize {
        if self.row == v { self.column } else { self.row }
    }

    fn next(self, v: usize) -> usize {
        if self.row == v {
            self.next_row
        } else {
            self.next_column
        }
    }

    fn in_core(self, degree: &[usize]) -> bool {
        degree[self.row] != 0 && degree[self.column] != 0
    }
}

struct Support {
    edges: Vec<Edge>,
    heads: Vec<usize>,
    degree: Vec<usize>,
}

impl Support {
    fn new(
        matrix: &SparseMatrix,
        field: Field,
        nz: usize,
        limits: LimitsForAnalysis,
        b: &mut Budget,
    ) -> Result<Self, Error> {
        let (_, columns) = matrix.dimensions();
        let mut row_ids = b.buffer(nz)?;
        let mut column_ids = b.buffer(nz)?;
        for &(offset, value) in matrix.entries() {
            if live(value, field) {
                row_ids.push(offset / columns);
                column_ids.push(offset % columns);
            }
        }
        // Sparse offsets are sorted, so row identifiers are nondecreasing.
        row_ids.dedup();
        column_ids.sort_unstable();
        column_ids.dedup();
        let vertices = row_ids
            .len()
            .checked_add(column_ids.len())
            .filter(|&n| n <= limits.max_support_vertices)
            .ok_or(Error::SupportVertices)?;
        let mut support = Self {
            edges: b.buffer(nz)?,
            heads: b.fill(vertices, NONE)?,
            degree: b.fill(vertices, 0_usize)?,
        };
        for &(offset, value) in matrix.entries() {
            if live(value, field) {
                let row = row_ids.binary_search(&(offset / columns)).unwrap();
                let column = row_ids.len() + column_ids.binary_search(&(offset % columns)).unwrap();
                support.push(row, column, value);
            }
        }
        Ok(support)
    }

    fn push(&mut self, row: usize, column: usize, value: i64) {
        let id = self.edges.len();
        self.edges.push(Edge {
            row,
            column,
            value,
            next_row: self.heads[row],
            next_column: self.heads[column],
        });
        self.heads[row] = id;
        self.heads[column] = id;
        self.degree[row] += 1;
        self.degree[column] += 1;
    }

    fn peel(&mut self, b: &mut Budget) -> Result<usize, Error> {
        // Degrees only decrease, so each vertex joins the queue at most once.
        let mut q = b.buffer(self.degree.len())?;
        for (v, &degree) in self.degree.iter().enumerate() {
            if degree == 1 {
                q.push(v);
            }
        }
        let mut i = 0;
        let mut peeled = 0;
        while i < q.len() {
            let v = q[i];
            i += 1;
            if self.degree[v] != 1 {
                continue;
            }

            // Deleting matched leaf v and its neighbor deletes precisely the
            // live edges incident to the neighbor. Dead vertices never revive.
            let mut k = self.heads[v];
            let pivot = loop {
                let edge = self.edges[k];
                if edge.in_core(&self.degree) {
                    break edge;
                }
                k = edge.next(v);
            };
            let neighbor = pivot.other(v);
            let mut k = self.heads[neighbor];
            while k != NONE {
                let edge = self.edges[k];
                k = edge.next(neighbor);
                if edge.in_core(&self.degree) {
                    for v in [edge.row, edge.column] {
                        self.degree[v] -= 1;
                        if self.degree[v] == 1 {
                            q.push(v);
                        }
                    }
                }
            }
            peeled += 1;
        }
        Ok(peeled)
    }
}

struct Disjoint {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl Disjoint {
    fn new(n: usize, b: &mut Budget) -> Result<Self, Error> {
        let mut parent = b.buffer(n)?;
        parent.extend(0..n);
        Ok(Self {
            parent,
            size: b.fill(n, 1_usize)?,
        })
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn join(&mut self, x: usize, y: usize) {
        let (mut x, mut y) = (self.find(x), self.find(y));
        if x == y {
            return;
        }
        if self.size[x] < self.size[y] {
            std::mem::swap(&mut x, &mut y);
        }
        self.parent[y] = x;
        self.size[x] += self.size[y];
    }
}

/// Apply field-specific support decomposition and optional fill-free leaf pivots.
///
/// Work before the backend is bounded by the list of supplied entries and the
/// compressed support graph, never by the ambient tensor volume.
/// Unrecognized residual blocks use the existing exact backend under the
/// supplied limits. Any limit failure returns an error, not a rank estimate.
pub fn rank(
    matrix: &SparseMatrix,
    field: Field,
    strategy: Strategy,
    limits: LimitsForAnalysis,
) -> Result<Report, Error> {
    let entries = matrix.entries();
    if entries.len() > limits.max_input_entries {
        return Err(Error::InputEntries);
    }
    let live_entries = entries.iter().filter(|e| live(e.1, field)).count();
    let mut report = Report {
        live_entries,
        ..Report::default()
    };
    if live_entries == 0 {
        return Ok(report);
    }
    let mut b = Budget {
        bytes: 0,
        cap: limits.max_analysis_bytes,
    };
    let mut support = Support::new(matrix, field, live_entries, limits, &mut b)?;
    report.support_vertices = support.heads.len();
    if strategy != Strategy::Components {
        report.leaf_pivots = support.peel(&mut b)?;
    }
    report.rank = report.leaf_pivots;

    let grouped = grouped_core(&support, &mut b)?;
    for group in grouped.chunk_by(|x, y| x.0 == y.0) {
        report.residual_components += 1;
        if strategy == Strategy::PeelCyclesAndComponents
            && group
                .iter()
                .all(|&(_, r, c, _)| support.degree[r] == 2 && support.degree[c] == 2)
        {
            report.cycle_components += 1;
            let c = cycle::Cycle::new(&support, group[0].3, group.len() / 2);
            report.rank += cycle::rank(c, field, limits, &mut b, &mut report)?;
        } else {
            report.rank += component_rank(group, &support, field, limits, &mut b, &mut report)?;
        }
    }
    report.analysis_bytes = b.bytes;
    Ok(report)
}

type GroupedEdge = (usize, usize, usize, usize);

fn grouped_core(support: &Support, b: &mut Budget) -> Result<Vec<GroupedEdge>, Error> {
    let core = support.edges.iter().filter(|e| e.in_core(&support.degree));
    let core_edges = core.clone().count();
    if core_edges == 0 {
        return Ok(Vec::new());
    }
    let mut sets = Disjoint::new(support.heads.len(), b)?;
    for e in core {
        sets.join(e.row, e.column);
    }
    let mut grouped = b.buffer(core_edges)?;
    for (id, e) in support.edges.iter().enumerate() {
        if e.in_core(&support.degree) {
            grouped.push((sets.find(e.row), e.row, e.column, id));
        }
    }
    grouped.sort_unstable_by_key(|e| (e.0, e.1, e.2));
    Ok(grouped)
}

fn component_rank(
    group: &[GroupedEdge],
    support: &Support,
    field: Field,
    limits: LimitsForAnalysis,
    b: &mut Budget,
    report: &mut Report,
) -> Result<usize, Error> {
    let mut rows = b.buffer(group.len())?;
    let mut columns = b.buffer(group.len())?;
    rows.extend(group.iter().map(|e| e.1));
    columns.extend(group.iter().map(|e| e.2));
    rows.dedup();
    columns.sort_unstable();
    columns.dedup();
    let block_cells = rows
        .len()
        .checked_mul(columns.len())
        .filter(|&n| n <= limits.max_block_cells)
        .ok_or(Error::BlockCells {
            rows: rows.len(),
            columns: columns.len(),
            limit: limits.max_block_cells,
        })?;
    report.peak_block_cells = report.peak_block_cells.max(block_cells);
    report.total_block_cells = report
        .total_block_cells
        .checked_add(block_cells)
        .filter(|&n| n <= limits.max_total_block_cells)
        .ok_or(Error::TotalBlockCells)?;
    let mut coo = b.buffer(group.len())?;
    for &(_, row, column, edge) in group {
        coo.push((
            [
                rows.binary_search(&row).unwrap(),
                columns.binary_search(&column).unwrap(),
            ],
            support.edges[edge].value,
        ));
    }
    let local = SparseTensor::new(&[rows.len(), columns.len()], &coo, limits.backend)?;
    Ok(local
        .flatten(&[true, false], limits.backend)?
        .rank(field, limits.backend)?)
}
