//! Exact homology and torsion of finite two-dimensional chain complexes.
//! Uses only the public tensor-geometry APIs, with no topology dependency.
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    io,
    time::{Duration, Instant},
};

use tensor_geometry::{
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField, SmithNormalFormLimits, SparseMatrix, SparseTensor},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const PRIMES: [u64; 4] = [2, 3, 5, 101];
const SMITH_LIMITS: SmithNormalFormLimits = SmithNormalFormLimits {
    max_rows: 192,
    max_columns: 192,
    max_entries: 36_864,
    max_operations: 16_384,
};
const INTEGER_LIMITS: BigIntLimits = BigIntLimits {
    max_limbs: 32,
    max_work: 100_000_000,
    max_bytes: 64 * 1024 * 1024,
};

#[derive(Debug)]
struct Accounting {
    elapsed: Duration,
    work: u64,
    bytes: usize,
}

impl Accounting {
    fn record(start: Instant, budget: &BigIntBudget) -> Self {
        Self {
            elapsed: start.elapsed(),
            work: budget.work_used(),
            bytes: budget.bytes_used(),
        }
    }
}

#[derive(Debug)]
struct BoundaryReport {
    rank: usize,
    torsion: Vec<String>,
    modular_ranks: [usize; PRIMES.len()],
    operations: usize,
    shape: (usize, usize),
    nonzeros: usize,
    reduction: Accounting,
    replay: Accounting,
}

fn audit_matrix(matrix: &SparseMatrix, limits: Limits) -> Result<BoundaryReport> {
    let mut budget = BigIntBudget::new(INTEGER_LIMITS);
    let start = Instant::now();
    let smith = matrix.smith_normal_form(SMITH_LIMITS, &mut budget)?;
    let reduction = Accounting::record(start, &budget);

    // Independent replay gets a fresh budget and the original trusted matrix.
    let mut budget = BigIntBudget::new(INTEGER_LIMITS);
    let start = Instant::now();
    matrix.verify_smith_normal_form(
        smith.invariant_factors(),
        smith.operations(),
        SMITH_LIMITS,
        &mut budget,
    )?;
    let replay = Accounting::record(start, &budget);

    let mut inspect = BigIntBudget::new(INTEGER_LIMITS);
    let mut torsion = Vec::new();
    for factor in smith.invariant_factors() {
        let decimal = factor.to_decimal(&mut inspect)?;
        if decimal != "1" {
            torsion.push(decimal);
        }
    }
    let mut modular_ranks = [0; PRIMES.len()];
    for (index, prime) in PRIMES.into_iter().enumerate() {
        let actual = matrix.rank_prime(PrimeField::new(prime)?, limits)?;
        let mut predicted = 0;
        for factor in smith.invariant_factors() {
            if factor.mod_u64(prime, &mut inspect)? != 0 {
                predicted += 1;
            }
        }
        // Unimodular integer transformations preserve rank modulo every prime.
        if actual != predicted {
            return Err(io::Error::other("prime rank disagrees with Smith factors").into());
        }
        modular_ranks[index] = actual;
    }

    Ok(BoundaryReport {
        rank: smith.rank(),
        torsion,
        modular_ranks,
        operations: smith.operations().len(),
        shape: matrix.dimensions(),
        nonzeros: matrix.entries().len(),
        reduction,
        replay,
    })
}

#[derive(Debug)]
struct HomologyReport {
    boundaries: [BoundaryReport; 2],
    free_ranks: [usize; 3],
    field_betti: [[usize; 3]; PRIMES.len()],
}

fn betti(cells: [usize; 3], ranks: [usize; 2]) -> Result<[usize; 3]> {
    let invalid = || io::Error::other("boundary ranks exceed the chain dimensions");
    Ok([
        cells[0].checked_sub(ranks[0]).ok_or_else(invalid)?,
        cells[1]
            .checked_sub(ranks[0])
            .and_then(|n| n.checked_sub(ranks[1]))
            .ok_or_else(invalid)?,
        cells[2].checked_sub(ranks[1]).ok_or_else(invalid)?,
    ])
}

fn checked_homology(
    d1: &SparseTensor,
    d2: &SparseTensor,
    limits: Limits,
) -> Result<HomologyReport> {
    let [vertices, edges] = d1.shape().extents() else {
        return Err(io::Error::other("first boundary must be a matrix").into());
    };
    let [edge_rows, faces] = d2.shape().extents() else {
        return Err(io::Error::other("second boundary must be a matrix").into());
    };
    if edges != edge_rows {
        return Err(io::Error::other("boundary shapes do not compose").into());
    }

    // Homology is not defined by the following quotient unless im(d2) is in
    // ker(d1). Check this over Z, not only modulo a prime or by asserted shape.
    if !d1.contract(d2, &[(1, 0)], limits)?.entries().is_empty() {
        return Err(io::Error::other("not a chain complex: d1*d2 != 0 over Z").into());
    }
    let a = audit_matrix(&d1.flatten(&[true, false], limits)?, limits)?;
    let b = audit_matrix(&d2.flatten(&[true, false], limits)?, limits)?;
    let cells = [*vertices, *edges, *faces];
    let free_ranks = betti(cells, [a.rank, b.rank])?;
    let mut field_betti = [[0; 3]; PRIMES.len()];
    for (index, value) in field_betti.iter_mut().enumerate() {
        *value = betti(cells, [a.modular_ranks[index], b.modular_ranks[index]])?;
    }
    Ok(HomologyReport {
        boundaries: [a, b],
        free_ranks,
        field_betti,
    })
}

// Compactly index the vertices and (increasingly oriented) edges of a list
// of unoriented triangle facets. Isolated vertices or maximal edges are not
// encoded by such a list; this generator is specifically for pure complexes.
fn simplicial_boundaries(
    mut triangles: Vec<[usize; 3]>,
    limits: Limits,
) -> Result<[SparseTensor; 2]> {
    for face in &mut triangles {
        face.sort_unstable();
        if face[0] == face[1] || face[1] == face[2] {
            return Err(io::Error::other("degenerate triangle").into());
        }
    }
    triangles.sort_unstable();
    if triangles.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(io::Error::other("duplicate triangle").into());
    }
    let vertices: BTreeMap<_, _> = triangles
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    let edges: BTreeMap<_, _> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [a, c], [b, c]])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    let mut d1 = Vec::with_capacity(2 * edges.len());
    for (&[a, b], &index) in &edges {
        d1.push(([vertices[&a], index], -1));
        d1.push(([vertices[&b], index], 1));
    }
    let mut d2 = Vec::with_capacity(3 * triangles.len());
    for (index, &[a, b, c]) in triangles.iter().enumerate() {
        d2.push(([edges[&[b, c]], index], 1));
        d2.push(([edges[&[a, c]], index], -1));
        d2.push(([edges[&[a, b]], index], 1));
    }
    Ok([
        SparseTensor::new(&[vertices.len(), edges.len()], &d1, limits)?,
        SparseTensor::new(&[edges.len(), triangles.len()], &d2, limits)?,
    ])
}

fn sphere() -> Vec<[usize; 3]> {
    vec![[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
}

// Six vertices, each link a cycle, each edge on two faces: a connected
// closed triangulated surface of Euler characteristic 1.
fn projective_plane() -> Vec<[usize; 3]> {
    vec![
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 4],
        [0, 3, 5],
        [0, 4, 5],
        [1, 2, 5],
        [1, 3, 4],
        [1, 4, 5],
        [2, 3, 4],
        [2, 3, 5],
    ]
}

// Subdivide a square into n-by-n cells, cut each along a diagonal, and
// identify opposites. Reflect x at the top seam for a Klein bottle.
fn periodic_grid(n: usize, reflected: bool) -> Vec<[usize; 3]> {
    let label = |x: usize, y: usize| {
        let x = if reflected && y == n { n - x % n } else { x };
        (y % n) * n + x % n
    };
    let mut faces = Vec::with_capacity(2 * n * n);
    for y in 0..n {
        for x in 0..n {
            let a = label(x, y);
            let b = label(x + 1, y);
            let c = label(x + 1, y + 1);
            let d = label(x, y + 1);
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    faces
}

fn cellular_control(limits: Limits) -> Result<[SparseTensor; 2]> {
    // Wedge of two Moore spaces: two loop edges at one vertex; attach the
    // faces with degrees 6 and 10. C1/d2(C2) = Z/6 + Z/10 = Z/2 + Z/30.
    Ok([
        SparseTensor::new(&[1, 2], &[] as &[([usize; 2], i64)], limits)?,
        SparseTensor::new(&[2, 2], &[([0, 0], 6), ([1, 1], 10)], limits)?,
    ])
}

fn fixtures(n: usize, limits: Limits) -> Result<Vec<(&'static str, [SparseTensor; 2])>> {
    Ok(vec![
        ("sphere", simplicial_boundaries(sphere(), limits)?),
        (
            "torus",
            simplicial_boundaries(periodic_grid(n, false), limits)?,
        ),
        (
            "projective_plane",
            simplicial_boundaries(projective_plane(), limits)?,
        ),
        (
            "klein_bottle",
            simplicial_boundaries(periodic_grid(n, true), limits)?,
        ),
        ("moore_wedge", cellular_control(limits)?),
    ])
}

fn check_expected(name: &str, report: &HomologyReport) {
    // Independent textbook targets, not fitted to the library output.
    let (free, torsion, field): (_, &[&str], _) = match name {
        "sphere" => ([1, 0, 1], &[], [[1, 0, 1]; 4]),
        "torus" => ([1, 2, 1], &[], [[1, 2, 1]; 4]),
        "projective_plane" => (
            [1, 0, 0],
            &["2"],
            [[1, 1, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0]],
        ),
        "klein_bottle" => (
            [1, 1, 0],
            &["2"],
            [[1, 2, 1], [1, 1, 0], [1, 1, 0], [1, 1, 0]],
        ),
        "moore_wedge" => (
            [1, 0, 0],
            &["2", "30"],
            [[1, 2, 2], [1, 1, 1], [1, 1, 1], [1, 0, 0]],
        ),
        _ => panic!("unknown built-in fixture"),
    };
    assert_eq!(report.free_ranks, free, "{name}");
    assert!(report.boundaries[0].torsion.is_empty(), "{name}");
    assert_eq!(report.boundaries[1].torsion, torsion, "{name}");
    assert_eq!(report.field_betti, field, "{name}");
}

fn print_report(name: &str, report: &HomologyReport) {
    let [h0, h1, h2] = report.free_ranks;
    let [a, b] = &report.boundaries;
    let torsion = |values: &[String]| {
        if values.is_empty() {
            "-".to_owned()
        } else {
            values.join(":")
        }
    };
    // These stable tab-separated lines are consumed by the independent oracle.
    println!(
        "homology\t{name}\t{h0}\t{h1}\t{h2}\t{}\t{}",
        torsion(&a.torsion),
        torsion(&b.torsion)
    );
    for (prime, [b0, b1, b2]) in PRIMES.into_iter().zip(report.field_betti) {
        println!("field\t{name}\t{prime}\t{b0}\t{b1}\t{b2}");
    }
    for (index, boundary) in report.boundaries.iter().enumerate() {
        let (rows, cols) = boundary.shape;
        println!(
            "matrix\t{name}\t{}\t{rows}\t{cols}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            index + 1,
            boundary.nonzeros,
            boundary.rank,
            boundary.operations,
            boundary.reduction.elapsed.as_micros(),
            boundary.replay.elapsed.as_micros(),
            boundary.reduction.work,
            boundary.replay.work,
            boundary.reduction.bytes,
            boundary.replay.bytes,
        );
    }
}

fn print_entries(name: &str, boundaries: &[SparseTensor; 2]) {
    for (index, tensor) in boundaries.iter().enumerate() {
        let columns = tensor.shape().extents()[1];
        for &(offset, value) in tensor.entries() {
            println!(
                "entry\t{name}\t{}\t{}\t{}\t{value}",
                index + 1,
                offset / columns,
                offset % columns
            );
        }
    }
}

fn run(n: usize, emit_entries: bool) -> Result<()> {
    let limits = Limits::default();
    println!(
        "# matrix fields: fixture, boundary, rows, columns, nonzeros, rank, operations, reduction_us, replay_us, reduction_work, replay_work, reduction_bytes, replay_bytes"
    );
    for (name, boundaries) in fixtures(n, limits)? {
        let report = checked_homology(&boundaries[0], &boundaries[1], limits)?;
        check_expected(name, &report);
        print_report(name, &report);
        if emit_entries {
            print_entries(name, &boundaries);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut grid = 3;
    let mut emit_entries = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--grid" => {
                grid = args
                    .next()
                    .ok_or_else(|| io::Error::other("--grid needs a size"))?
                    .parse()?
            }
            "--emit-entries" => emit_entries = true,
            _ => {
                return Err(io::Error::other(
                    "usage: simplicial_homology [--grid 3..=8] [--emit-entries]",
                )
                .into());
            }
        }
    }
    if !(3..=8).contains(&grid) {
        return Err(io::Error::other("grid must be between 3 and 8").into());
    }
    run(grid, emit_entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_homology_and_modular_ranks() {
        for size in [3, 4] {
            for (name, boundaries) in fixtures(size, Limits::default()).unwrap() {
                let report =
                    checked_homology(&boundaries[0], &boundaries[1], Limits::default()).unwrap();
                check_expected(name, &report);
            }
        }
    }

    #[test]
    fn rejects_non_chain_even_when_zero_modulo_two() {
        let limits = Limits::default();
        let d1 = SparseTensor::new(&[1, 1], &[([0, 0], 2)], limits).unwrap();
        let d2 = SparseTensor::new(&[1, 1], &[([0, 0], 1)], limits).unwrap();
        let err = checked_homology(&d1, &d2, limits).unwrap_err();
        assert_eq!(err.to_string(), "not a chain complex: d1*d2 != 0 over Z");
    }

    #[test]
    fn torsion_in_two_chain_degrees_and_modular_homology() {
        let limits = Limits::default();
        let d1 = SparseTensor::new(&[1, 2], &[([0, 0], 2)], limits).unwrap();
        let d2 = SparseTensor::new(&[2, 1], &[([1, 0], 3)], limits).unwrap();
        let result = checked_homology(&d1, &d2, limits).unwrap();
        assert_eq!(result.free_ranks, [0, 0, 0]);
        assert_eq!(result.boundaries[0].torsion, ["2"]);
        assert_eq!(result.boundaries[1].torsion, ["3"]);
        assert_eq!(
            result.field_betti,
            [[1, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]]
        );
    }

    #[test]
    fn rejects_wrong_shape_and_invalid_facets() {
        let limits = Limits::default();
        let d1 = SparseTensor::new(&[1, 2], &[([0, 0], 1)], limits).unwrap();
        let d2 = SparseTensor::new(&[1, 1], &[([0, 0], 1)], limits).unwrap();
        assert!(checked_homology(&d1, &d2, limits).is_err());
        assert!(simplicial_boundaries(vec![[0, 0, 1]], limits).is_err());
        assert!(simplicial_boundaries(vec![[0, 1, 2], [2, 1, 0]], limits).is_err());
    }
}
