//! Exact weighted spanning-tree counts with independently bounded CRT and Smith replay.
use std::{cmp::Ordering, collections::BTreeSet, error::Error, io, time::Instant};

use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{
        DenseTensor, Limits, PrimeField, SmithNormalFormLimits, SparseMatrix,
        big_rational_linear::{
            BigRationalSquareMode, analyze_big_rational_square, replay_big_rational_square,
        },
        big_rational_tensor::BigRationalDenseTensor,
        rational_tensor::RationalDenseTensor,
    },
    modular_reconstruction::{
        DeterminantReconstructionLimits, ModularReconstruction, ReconstructionError,
    },
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const STORAGE: Limits = Limits {
    max_order: 2,
    max_entries: 100_000,
    max_bytes: 64 * 1024 * 1024,
    max_work: 50_000_000,
};
const SCALAR: BigIntLimits = BigIntLimits {
    max_limbs: 64,
    max_work: 100_000_000,
    max_bytes: 128 * 1024 * 1024,
};
const MODULI: [u64; 6] = [
    18_446_744_073_709_551_557,
    18_446_744_073_709_551_533,
    18_446_744_073_709_551_521,
    18_446_744_073_709_551_437,
    18_446_744_073_709_551_427,
    18_446_744_073_709_551_359,
];
const SMITH_ORDER: usize = 7;
const WIDE_ORDER: usize = 24;
const SMALL_FIELDS: [u64; 4] = [2, 3, 5, 7];

#[derive(Clone, Copy, Debug)]
struct Edge {
    u: usize,
    v: usize,
    weight: u64,
}

struct Graph {
    name: &'static str,
    n: usize,
    root: usize,
    edges: Vec<Edge>,
}

fn edge(u: usize, v: usize, weight: u64) -> Edge {
    Edge { u, v, weight }
}

fn grid(name: &'static str, w: usize, h: usize, root: usize) -> Graph {
    let n = w * h;
    let mut edges = Vec::new();
    for i in 0..n {
        if i % w + 1 < w {
            edges.push(edge(i, i + 1, 1));
        }
        if i + w < n {
            edges.push(edge(i, i + w, 1));
        }
    }
    Graph {
        name,
        n,
        root,
        edges,
    }
}

fn fixtures() -> Vec<Graph> {
    let path = (0..5).map(|i| edge(i, i + 1, 1)).collect::<Vec<_>>();
    let mut cycle = path.clone();
    cycle.push(edge(0, 5, 1));
    let complete = |name, n| Graph {
        name,
        n,
        root: 0,
        edges: (0..n)
            .flat_map(|u| (u + 1..n).map(move |v| edge(u, v, 1)))
            .collect(),
    };
    vec![
        Graph {
            name: "path6",
            n: 6,
            root: 0,
            edges: path,
        },
        Graph {
            name: "cycle6",
            n: 6,
            root: 0,
            edges: cycle,
        },
        Graph {
            name: "weighted_triangle",
            n: 3,
            root: 0,
            edges: vec![edge(0, 1, 2), edge(0, 2, 3), edge(1, 2, 5)],
        },
        complete("complete8", 8),
        Graph {
            name: "bipartite3x4",
            n: 7,
            root: 0,
            edges: (0..3)
                .flat_map(|u| (3..7).map(move |v| edge(u, v, 1)))
                .collect(),
        },
        Graph {
            name: "two_triangles",
            n: 6,
            root: 0,
            edges: vec![
                edge(0, 1, 1),
                edge(0, 2, 1),
                edge(1, 2, 1),
                edge(3, 4, 1),
                edge(3, 5, 1),
                edge(4, 5, 1),
            ],
        },
        Graph {
            name: "isolated_vertex",
            n: 4,
            root: 0,
            edges: vec![edge(0, 1, 1), edge(0, 2, 1), edge(1, 2, 1)],
        },
        grid("grid3x4_corner", 3, 4, 0),
        grid("grid3x4_center", 3, 4, 4),
        grid("grid5x5", 5, 5, 12),
        grid("grid6x6", 6, 6, 14),
        grid("grid8x8", 8, 8, 27),
        grid("grid10x10", 10, 10, 44),
        complete("complete16", 16),
    ]
}

impl Graph {
    /// Independently bind the weighted edge list, reduced matrix and degree
    /// bound. The graph is simple with positive integral multiplicities.
    fn laplacian(&self) -> Result<(DenseTensor, Vec<u64>)> {
        if !(2..=100).contains(&self.n) || self.root >= self.n || self.edges.len() > 500 {
            return Err(io::Error::other("example graph limits").into());
        }
        let mut matrix = vec![0_i64; (self.n - 1) * (self.n - 1)];
        let mut degrees = vec![0_u64; self.n];
        let mut seen = BTreeSet::new();
        let minor_index = |v: usize| v - usize::from(v > self.root);
        for &Edge { u, v, weight } in &self.edges {
            if u >= v || v >= self.n || !(1..=16).contains(&weight) || !seen.insert((u, v)) {
                return Err(io::Error::other("invalid bounded graph edge").into());
            }
            degrees[u] += weight;
            degrees[v] += weight;
            if u != self.root && v != self.root {
                let (i, j) = (minor_index(u), minor_index(v));
                matrix[i * (self.n - 1) + j] = -(weight as i64);
                matrix[j * (self.n - 1) + i] = -(weight as i64);
            }
        }
        for (u, &degree) in degrees.iter().enumerate() {
            if u != self.root {
                let i = minor_index(u);
                matrix[i * (self.n - 1) + i] = degree as i64;
            }
        }
        Ok((
            DenseTensor::new(&[self.n - 1, self.n - 1], &matrix, STORAGE)?,
            degrees,
        ))
    }
    fn degree_bound(&self, degrees: &[u64], b: &mut BigIntBudget) -> Result<BigInt> {
        // Every rooted spanning tree chooses exactly one incident weighted
        // edge leaving each nonroot vertex. Count all such choices to bound
        // the determinant, even when the graph is disconnected.
        let mut value = BigInt::from_u64(1, b)?;
        for (u, &degree) in degrees.iter().enumerate() {
            if u != self.root {
                value = value.checked_mul_u64(degree, b)?;
            }
        }
        Ok(value)
    }
}

struct DegreeReport {
    bound: BigInt,
    value: BigInt,
    modular: ModularReconstruction,
}

fn specialized(
    graph: &Graph,
    matrix: &SparseMatrix,
    degrees: &[u64],
    fields: &[PrimeField],
    b: &mut BigIntBudget,
) -> Result<DegreeReport> {
    let bound = graph.degree_bound(degrees, b)?;
    let threshold = bound.checked_mul_u64(2, b)?;
    let mut modular = ModularReconstruction::new(fields.len(), b)?;
    for &field in fields {
        if modular.modulus_product().checked_cmp(&threshold, b)? == Ordering::Greater {
            break;
        }
        let residue = matrix.determinant_prime(field, STORAGE)?;
        modular.add_prime(field, residue, b)?;
    }
    let value = modular.reconstruct_signed(&bound, b)?;
    if value.is_negative() {
        return Err(io::Error::other("negative spanning-tree determinant").into());
    }
    Ok(DegreeReport {
        bound,
        value,
        modular,
    })
}

/// Replay claims against the graph, not the claimed bound or claimed residues.
/// This uses fresh matrix eliminations; it is not a cheap determinant check.
fn verify(graph: &Graph, report: &DegreeReport, b: &mut BigIntBudget) -> Result<()> {
    let (dense, degrees) = graph.laplacian()?;
    let bound = graph.degree_bound(&degrees, b)?;
    if bound != report.bound {
        return Err(io::Error::other("false graph magnitude bound").into());
    }
    let matrix = dense.to_sparse(STORAGE)?.flatten(&[true, false], STORAGE)?;
    let congruences = report.modular.congruences();
    if congruences.len() > MODULI.len() {
        return Err(io::Error::other("too many claimed congruences").into());
    }
    let mut replay = ModularReconstruction::new(MODULI.len(), b)?;
    for obs in congruences {
        let field = obs.field();
        if matrix.determinant_prime(field, STORAGE)? != obs.residue() {
            return Err(io::Error::other("false determinant residue").into());
        }
        replay.add_prime(field, obs.residue(), b)?;
    }
    let value = replay.reconstruct_signed(&bound, b)?;
    if value != report.value || replay.modulus_product() != report.modular.modulus_product() {
        return Err(io::Error::other("graph reconstruction replay mismatch").into());
    }
    Ok(())
}

fn csv<T: ToString>(values: &[T]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

struct Observation<'a> {
    route: &'a str,
    value: &'a BigInt,
    bound: &'a BigInt,
    modular: &'a ModularReconstruction,
    elapsed: u128,
    work: u64,
    bytes: usize,
}

impl Observation<'_> {
    fn emit(&self, trial: usize, graph: &Graph, b: &mut BigIntBudget) -> Result<()> {
        println!(
            "count\t{trial}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            graph.name,
            self.route,
            self.bound.to_decimal(b)?,
            self.modular.modulus_product().to_decimal(b)?,
            self.value.to_decimal(b)?,
            self.modular.congruences().len(),
            self.work,
            self.bytes,
            self.elapsed
        );
        for obs in self.modular.congruences() {
            println!(
                "residue\t{trial}\t{}\t{}\t{}\t{}",
                graph.name,
                self.route,
                obs.field().modulus(),
                obs.residue()
            );
        }
        Ok(())
    }
}

fn run_graph(trial: usize, graph: &Graph, fields: &[PrimeField]) -> Result<()> {
    let (dense, degrees) = graph.laplacian()?;
    let matrix = dense.to_sparse(STORAGE)?.flatten(&[true, false], STORAGE)?;
    let edges = graph
        .edges
        .iter()
        .map(|e| format!("{}:{}:{}", e.u, e.v, e.weight))
        .collect::<Vec<_>>();
    let entries = matrix
        .entries()
        .iter()
        .map(|(i, v)| format!("{i}:{v}"))
        .collect::<Vec<_>>();
    println!(
        "graph\t{trial}\t{}\t{}\t{}\t{}\t{}",
        graph.name,
        graph.n,
        graph.root,
        csv(&edges),
        csv(&entries)
    );
    let mut generic_budget = BigIntBudget::new(SCALAR);
    let start = Instant::now();
    let generic = matrix.determinant_reconstructed(
        fields,
        DeterminantReconstructionLimits {
            max_primes: fields.len(),
            per_prime: STORAGE,
        },
        &mut generic_budget,
    )?;
    let generic_us = start.elapsed().as_micros();
    let (work, bytes) = (generic_budget.work_used(), generic_budget.bytes_used());
    Observation {
        route: "generic",
        value: generic.determinant(),
        bound: generic.magnitude_bound(),
        modular: generic.modular(),
        elapsed: generic_us,
        work,
        bytes,
    }
    .emit(trial, graph, &mut generic_budget)?;
    let mut graph_budget = BigIntBudget::new(SCALAR);
    let start = Instant::now();
    let report = specialized(graph, &matrix, &degrees, fields, &mut graph_budget)?;
    let graph_us = start.elapsed().as_micros();
    let (work, bytes) = (graph_budget.work_used(), graph_budget.bytes_used());
    assert_eq!(&report.value, generic.determinant());
    assert!(
        report
            .bound
            .checked_cmp(generic.magnitude_bound(), &mut graph_budget)?
            != Ordering::Greater
    );
    assert!(report.modular.congruences().len() <= generic.modular().congruences().len());
    Observation {
        route: "degree",
        value: &report.value,
        bound: &report.bound,
        modular: &report.modular,
        elapsed: graph_us,
        work,
        bytes,
    }
    .emit(trial, graph, &mut graph_budget)?;
    // The opt-in library route independently validates the actual matrix
    // structure and derives the same bound without trusting graph metadata.
    let mut laplacian_budget = BigIntBudget::new(SCALAR);
    let start = Instant::now();
    let validated = matrix.determinant_reconstructed_laplacian_minor(
        fields,
        DeterminantReconstructionLimits {
            max_primes: fields.len(),
            per_prime: STORAGE,
        },
        &mut laplacian_budget,
    )?;
    let laplacian_us = start.elapsed().as_micros();
    let (work, bytes) = (laplacian_budget.work_used(), laplacian_budget.bytes_used());
    assert_eq!(validated.determinant(), &report.value);
    assert_eq!(validated.magnitude_bound(), &report.bound);
    assert_eq!(validated.modular(), &report.modular);
    Observation {
        route: "laplacian",
        value: validated.determinant(),
        bound: validated.magnitude_bound(),
        modular: validated.modular(),
        elapsed: laplacian_us,
        work,
        bytes,
    }
    .emit(trial, graph, &mut laplacian_budget)?;
    let mut replay_budget = BigIntBudget::new(SCALAR);
    let start = Instant::now();
    verify(graph, &report, &mut replay_budget)?;
    println!(
        "replay\t{trial}\t{}\t{}\t{}\t{}",
        graph.name,
        replay_budget.work_used(),
        replay_budget.bytes_used(),
        start.elapsed().as_micros()
    );
    let observations = report.modular.congruences();
    if !observations.is_empty() {
        let mut prefix = ModularReconstruction::new(fields.len(), &mut graph_budget)?;
        for obs in &observations[..observations.len() - 1] {
            prefix.add_prime(obs.field(), obs.residue(), &mut graph_budget)?;
        }
        assert_eq!(
            prefix.reconstruct_signed(&report.bound, &mut graph_budget),
            Err(ReconstructionError::InsufficientModulus)
        );
        println!(
            "insufficient\t{trial}\t{}\t{}\t{}",
            graph.name,
            prefix.modulus_product().to_decimal(&mut graph_budget)?,
            report.bound.to_decimal(&mut graph_budget)?
        );
    }
    for p in SMALL_FIELDS {
        let field = PrimeField::new(p)?;
        let residue = matrix.determinant_prime(field, STORAGE)?;
        let rank = matrix.rank_prime(field, STORAGE)?;
        assert_eq!(residue, report.value.mod_u64(p, &mut graph_budget)?);
        println!("rank\t{trial}\t{}\t{p}\t{rank}\t{residue}", graph.name);
    }
    if graph.n - 1 <= SMITH_ORDER {
        let mut budget = BigIntBudget::new(SCALAR);
        let mut replay = BigIntBudget::new(SCALAR);
        let limits = SmithNormalFormLimits::default();
        let start = Instant::now();
        let smith = matrix.smith_normal_form(limits, &mut budget)?;
        let reduction_us = start.elapsed().as_micros();
        let start = Instant::now();
        matrix.verify_smith_normal_form(
            smith.invariant_factors(),
            smith.operations(),
            limits,
            &mut replay,
        )?;
        let replay_us = start.elapsed().as_micros();
        let mut product = BigInt::from_u64(1, &mut budget)?;
        for d in smith.invariant_factors() {
            product = product.checked_mul(d, &mut budget)?;
        }
        if smith.rank() == graph.n - 1 {
            assert_eq!(product, report.value);
        } else {
            assert!(report.value.is_zero());
        }
        let factors = smith
            .invariant_factors()
            .iter()
            .map(|d| d.to_decimal(&mut budget))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        println!(
            "smith\t{trial}\t{}\t{}\t{}\t{}\t{reduction_us}\t{replay_us}",
            graph.name,
            smith.rank(),
            csv(&factors),
            smith.operations().len()
        );
    } else {
        println!(
            "skip\t{trial}\t{}\tsmith\torder_limit\t{SMITH_ORDER}",
            graph.name
        );
    }
    if graph.n - 1 <= WIDE_ORDER {
        let fixed = RationalDenseTensor::from_signed(&dense, STORAGE)?;
        let mut budget = BigIntBudget::new(SCALAR);
        let wide = BigRationalDenseTensor::from_fixed(&fixed, STORAGE, &mut budget)?;
        let mut replay = BigIntBudget::new(SCALAR);
        let mode = BigRationalSquareMode::DeterminantOnly;
        let start = Instant::now();
        let reduction = analyze_big_rational_square(&wide, mode, STORAGE, &mut budget)?;
        let reduction_us = start.elapsed().as_micros();
        let start = Instant::now();
        let checked =
            replay_big_rational_square(&wide, &reduction.operations, mode, STORAGE, &mut replay)?;
        let replay_us = start.elapsed().as_micros();
        assert_eq!(reduction.outcome, checked.outcome);
        let (num, den) = checked.outcome.determinant.to_decimal_parts(&mut replay)?;
        assert_eq!(den, "1");
        assert_eq!(num, report.value.to_decimal(&mut replay)?);
        println!(
            "wide\t{trial}\t{}\t{num}\t{}\t{}\t{reduction_us}\t{replay_us}",
            graph.name,
            checked.outcome.rank,
            reduction.operations.len()
        );
    } else {
        println!(
            "skip\t{trial}\t{}\twide\torder_limit\t{WIDE_ORDER}",
            graph.name
        );
    }
    Ok(())
}

fn checked_fields() -> Result<Vec<PrimeField>> {
    Ok(MODULI
        .iter()
        .copied()
        .map(PrimeField::new)
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let repeat = match args.next().as_deref() {
        None => 1,
        Some("--repeat") => args
            .next()
            .ok_or_else(|| io::Error::other("missing repetitions"))?
            .parse::<usize>()?,
        _ => return Err(io::Error::other("usage: graph_spanning_trees [--repeat 1..=5]").into()),
    };
    if !(1..=5).contains(&repeat) || args.next().is_some() {
        return Err(io::Error::other("repeat count must be 1..=5").into());
    }
    let fields = checked_fields()?;
    println!("# graph cofactor, exact modular determinants, small Smith/rational replay");
    for trial in 1..=repeat {
        for graph in fixtures() {
            run_graph(trial, &graph, &fields)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_graph_application() {
        let fields = checked_fields().unwrap();
        for graph in fixtures() {
            run_graph(1, &graph, &fields).unwrap();
        }
    }
    #[test]
    fn graph_binding_and_untrusted_magnitude_bound() {
        let graph = fixtures().into_iter().find(|f| f.name == "cycle6").unwrap();
        let (dense, degrees) = graph.laplacian().unwrap();
        let matrix = dense
            .to_sparse(STORAGE)
            .unwrap()
            .flatten(&[true, false], STORAGE)
            .unwrap();
        let mut budget = BigIntBudget::new(SCALAR);
        let report = specialized(
            &graph,
            &matrix,
            &degrees,
            &checked_fields().unwrap(),
            &mut budget,
        )
        .unwrap();
        assert_eq!(report.value.try_to_u64(), Some(6));
        let p2 = PrimeField::new(2).unwrap();
        assert_eq!(matrix.determinant_prime(p2, STORAGE).unwrap(), 0);
        assert!(matrix.rank_prime(p2, STORAGE).unwrap() < graph.n - 1);
        // A congruence with an externally false bound can uniquely identify
        // a different integer. This is a conditional CRT contract, not a
        // determinant error: replay must derive its bound from trusted data.
        let mut aliased = ModularReconstruction::new(1, &mut budget).unwrap();
        let p5 = PrimeField::new(5).unwrap();
        aliased
            .add_prime(
                p5,
                matrix.determinant_prime(p5, STORAGE).unwrap(),
                &mut budget,
            )
            .unwrap();
        let false_bound = BigInt::from_u64(1, &mut budget).unwrap();
        let wrong = aliased
            .reconstruct_signed(&false_bound, &mut budget)
            .unwrap();
        assert_eq!(wrong.try_to_u64(), Some(1));
        let forged = DegreeReport {
            bound: false_bound,
            value: wrong,
            modular: aliased,
        };
        assert!(verify(&graph, &forged, &mut budget).is_err());

        // The correct bound and a fabricated canonical residue are also
        // insufficient. The verifier evaluates the trusted matrix afresh.
        let mut fabricated = ModularReconstruction::new(1, &mut budget).unwrap();
        fabricated
            .add_prime(PrimeField::new(101).unwrap(), 7, &mut budget)
            .unwrap();
        let correct_bound = graph.degree_bound(&degrees, &mut budget).unwrap();
        let invented = fabricated
            .reconstruct_signed(&correct_bound, &mut budget)
            .unwrap();
        assert_eq!(invented.try_to_u64(), Some(7));
        let forged = DegreeReport {
            bound: correct_bound,
            value: invented,
            modular: fabricated,
        };
        assert!(verify(&graph, &forged, &mut budget).is_err());
        let invalid = Graph {
            name: "invalid",
            n: 2,
            root: 0,
            edges: vec![edge(0, 1, 1), edge(0, 1, 2)],
        };
        assert!(invalid.laplacian().is_err());
    }
}
