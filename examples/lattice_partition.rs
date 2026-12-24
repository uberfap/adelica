//! Exact finite Potts/graph-coloring partition sums with checked network plans.
use std::{error::Error, io, time::Instant};

use tensor_geometry::{
    bigint::{BigInt, BigIntBudget, BigIntLimits},
    explicit::{
        ContractionError, Error as TensorError, Limits, PrimeField, SparseTensor,
        big_rational_tensor::BigRationalSparseTensor, prime_tensor::PrimeSparseTensor,
        rational_tensor::RationalSparseTensor,
    },
    modular_reconstruction::ModularReconstruction,
    network_execute::{
        LabeledBigRationalTensor, LabeledPrimeTensor, LabeledSparseTensor, SparseNetworkError,
        SparseNetworkLimits, SparseNetworkOrder, execute_big_rational_sparse_network,
        execute_prime_sparse_network, execute_sparse_network,
    },
    network_plan::{
        NetworkIndex, NetworkPair, NetworkPlan, NetworkPlanLimits, SparsityAwarePlanningLimits,
        plan_sparsity_aware_network, plan_sparsity_aware_network_with_shape_cap,
        plan_tensor_network, replay_tensor_network,
    },
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TOPOLOGY: NetworkPlanLimits = NetworkPlanLimits {
    max_tensors: 128,
    max_indices: 256,
    max_work: 12_000_000,
};
const EXECUTION: Limits = Limits {
    max_order: 32,
    max_entries: 1_000_000,
    max_bytes: 64 * 1024 * 1024,
    max_work: 50_000_000,
};
const NETWORK: SparseNetworkLimits = SparseNetworkLimits {
    planning: TOPOLOGY,
    execution: EXECUTION,
};
const INTEGER: BigIntLimits = BigIntLimits {
    max_limbs: 32,
    max_work: 100_000_000,
    max_bytes: 64 * 1024 * 1024,
};
const PRIMES: [u64; 2] = [18_446_744_073_709_551_557, 18_446_744_073_709_551_533];

#[derive(Clone, Copy)]
struct Fixture {
    name: &'static str,
    width: usize,
    height: usize,
    colors: usize,
    same: i64,
    different: i64,
    expected: i128,
}

const SMALL: [Fixture; 8] = [
    Fixture {
        name: "isolated",
        width: 1,
        height: 1,
        colors: 3,
        same: 0,
        different: 1,
        expected: 3,
    },
    Fixture {
        name: "path",
        width: 1,
        height: 4,
        colors: 3,
        same: 0,
        different: 1,
        expected: 24,
    },
    Fixture {
        name: "square",
        width: 2,
        height: 2,
        colors: 3,
        same: 0,
        different: 1,
        expected: 18,
    },
    Fixture {
        name: "grid3x4",
        width: 3,
        height: 4,
        colors: 3,
        same: 0,
        different: 1,
        expected: 1122,
    },
    Fixture {
        name: "grid4x6",
        width: 4,
        height: 6,
        colors: 3,
        same: 0,
        different: 1,
        expected: 379602,
    },
    Fixture {
        name: "grid5x6",
        width: 5,
        height: 6,
        colors: 3,
        same: 0,
        different: 1,
        expected: 6204438,
    },
    Fixture {
        name: "weighted_small",
        width: 3,
        height: 4,
        colors: 2,
        same: 2,
        different: 1,
        expected: 4387122,
    },
    Fixture {
        name: "zero_interactions",
        width: 2,
        height: 2,
        colors: 2,
        same: 0,
        different: 0,
        expected: 0,
    },
];
const WIDE: Fixture = Fixture {
    name: "weighted_wide",
    width: 5,
    height: 8,
    colors: 2,
    same: 2,
    different: 1,
    expected: 1_049_257_364_108_748_551_093_826,
};

struct Lattice {
    indices: Vec<NetworkIndex>,
    labels: Vec<Vec<usize>>,
    tensors: Vec<SparseTensor>,
    schedule: Vec<NetworkPair>,
    vertices: usize,
    edges: usize,
}

impl Lattice {
    fn new(fixture: Fixture) -> Result<Self> {
        let Fixture {
            width,
            height,
            colors,
            same,
            different,
            ..
        } = fixture;
        // The example only admits these dimension/weight ranges, not arbitrary
        // unbounded graphs or weighted inputs.
        if !(1..=5).contains(&width)
            || !(1..=8).contains(&height)
            || !(2..=3).contains(&colors)
            || !(0..=2).contains(&same)
            || !(0..=2).contains(&different)
        {
            return Err(io::Error::other("fixture outside the bounded lattice domain").into());
        }
        let vertices = width * height;
        let mut edges = Vec::new();
        for row in 0..height {
            for col in 0..width {
                let v = row * width + col;
                if col + 1 < width {
                    edges.push((v, v + 1));
                }
                if row + 1 < height {
                    edges.push((v, v + width));
                }
            }
        }
        // Each edge gets two distinct half-edge labels, and every label
        // appears exactly twice: on its vertex copy factor and edge factor.
        let mut labels = vec![Vec::new(); vertices];
        for (index, &(u, v)) in edges.iter().enumerate() {
            labels[u].push(2 * index);
            labels[v].push(2 * index + 1);
        }
        let mut tensors = Vec::new();
        for axes in &labels {
            let entries = if axes.is_empty() {
                vec![(Vec::new(), colors as i64)]
            } else {
                (0..colors)
                    .map(|spin| (vec![spin; axes.len()], 1))
                    .collect()
            };
            tensors.push(SparseTensor::new(
                &vec![colors; axes.len()],
                &entries,
                EXECUTION,
            )?);
        }
        for index in 0..edges.len() {
            labels.push(vec![2 * index, 2 * index + 1]);
            let entries: Vec<_> = (0..colors)
                .flat_map(|u| {
                    (0..colors).filter_map(move |v| {
                        let weight = if u == v { same } else { different };
                        (weight != 0).then_some(([u, v], weight))
                    })
                })
                .collect();
            tensors.push(SparseTensor::new(&[colors, colors], &entries, EXECUTION)?);
        }
        // Row-major frontier schedule: add a vertex, then its edge factors
        // toward unprocessed vertices. All live indices connect processed
        // sites with the future frontier, apart from the temporary new edges.
        let mut schedule = Vec::new();
        let mut live = 0;
        for vertex in 0..vertices {
            if vertex > 0 {
                schedule.push(NetworkPair {
                    left: live,
                    right: vertex,
                });
                live = tensors.len() + schedule.len() - 1;
            }
            for (index, &(u, _)) in edges.iter().enumerate() {
                if u == vertex {
                    schedule.push(NetworkPair {
                        left: live,
                        right: vertices + index,
                    });
                    live = tensors.len() + schedule.len() - 1;
                }
            }
        }
        let indices = (0..2 * edges.len())
            .map(|label| NetworkIndex {
                label,
                cardinality: colors as u64,
            })
            .collect();
        Ok(Self {
            indices,
            labels,
            tensors,
            schedule,
            vertices,
            edges: edges.len(),
        })
    }

    fn axes(&self) -> Vec<&[usize]> {
        self.labels.iter().map(Vec::as_slice).collect()
    }

    fn signed_inputs(&self) -> Vec<LabeledSparseTensor<'_>> {
        self.labels
            .iter()
            .zip(&self.tensors)
            .map(|(labels, tensor)| LabeledSparseTensor { labels, tensor })
            .collect()
    }

    fn strip_plan(&self) -> Result<NetworkPlan> {
        Ok(replay_tensor_network(
            &self.indices,
            &self.axes(),
            &self.schedule,
            TOPOLOGY,
        )?)
    }
}

struct Sample<'a> {
    route: &'a str,
    result: String,
    products: u128,
    work: usize,
    bytes: usize,
    dense_products: u128,
    dense_peak: u128,
    plan_us: u128,
    exec_us: u128,
    arithmetic_work: u64,
    arithmetic_bytes: usize,
}

impl Sample<'_> {
    fn emit(&self, trial: usize, name: &str) {
        println!(
            "metric\t{trial}\t{name}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.route,
            self.result,
            self.products,
            self.work,
            self.bytes,
            self.dense_products,
            self.dense_peak,
            self.plan_us,
            self.exec_us,
            self.arithmetic_work,
            self.arithmetic_bytes
        );
    }
}

fn signed_sum(
    lattice: &Lattice,
    plan: &NetworkPlan,
) -> std::result::Result<(i64, u128, usize, usize), SparseNetworkError> {
    let result = execute_sparse_network(
        &lattice.indices,
        &lattice.signed_inputs(),
        SparseNetworkOrder::Plan(plan),
        NETWORK,
    )?;
    let value = result.tensor.get(&[])?;
    assert!(result.plan.output_labels.is_empty());
    Ok((
        value,
        result.joined_products as u128,
        result.execution_work,
        result.requested_bytes,
    ))
}

fn run_signed(trial: usize, fixture: Fixture, compare: bool) -> Result<()> {
    let lattice = Lattice::new(fixture)?;
    // Always require the explicit strip schedule to succeed. Report (rather
    // than silently substituting for) a heuristic that hits a resource limit.
    let routes: &[&str] = if compare {
        &[
            "strip",
            "dimension",
            "support",
            "private_axes",
            "shape_capped",
        ]
    } else {
        &["strip", "dimension", "support"]
    };
    for &route in routes {
        let start = Instant::now();
        let plan: Result<NetworkPlan> = match route {
            "strip" => lattice.strip_plan(),
            "dimension" => {
                plan_tensor_network(&lattice.indices, &lattice.axes(), TOPOLOGY).map_err(Into::into)
            }
            "private_axes" | "shape_capped" => (|| {
                // In the capped route, include the baseline shape planning
                // cost in the recorded planning time. The cap is not a
                // guess about sparse storage or execution work.
                let cap = if route == "shape_capped" {
                    plan_tensor_network(&lattice.indices, &lattice.axes(), TOPOLOGY)?
                        .cost
                        .peak_tensor_entries
                } else {
                    u128::MAX
                };
                let report = plan_sparsity_aware_network_with_shape_cap(
                    &lattice.indices,
                    &lattice.signed_inputs(),
                    cap,
                    SparsityAwarePlanningLimits {
                        topology: TOPOLOGY,
                        support: EXECUTION,
                    },
                )?;
                assert!(report.plan.cost.peak_tensor_entries <= cap);
                Ok(report.plan)
            })(),
            _ => plan_sparsity_aware_network(
                &lattice.indices,
                &lattice.signed_inputs(),
                SparsityAwarePlanningLimits {
                    topology: TOPOLOGY,
                    support: EXECUTION,
                },
            )
            .map(|report| report.plan)
            .map_err(Into::into),
        };
        let plan_us = start.elapsed().as_micros();
        let plan = match plan {
            Ok(plan) => plan,
            Err(error) if route != "strip" => {
                println!(
                    "failure\t{trial}\t{}\t{route}\tplanning\t{error:?}",
                    fixture.name
                );
                continue;
            }
            Err(error) => return Err(error),
        };
        let start = Instant::now();
        let (value, products, work, bytes) = match signed_sum(&lattice, &plan) {
            Ok(result) => result,
            Err(error) if route != "strip" => {
                println!(
                    "failure\t{trial}\t{}\t{route}\texecution\t{error:?}",
                    fixture.name
                );
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let exec_us = start.elapsed().as_micros();
        assert_eq!(
            i128::from(value),
            fixture.expected,
            "{} {route}",
            fixture.name
        );
        Sample {
            route,
            result: value.to_string(),
            products,
            work,
            bytes,
            dense_products: plan.cost.multiplications,
            dense_peak: plan.cost.peak_tensor_entries,
            plan_us,
            exec_us,
            arithmetic_work: 0,
            arithmetic_bytes: 0,
        }
        .emit(trial, fixture.name);
    }
    emit_value(trial, fixture, fixture.expected);
    Ok(())
}

fn emit_value(trial: usize, f: Fixture, count: i128) {
    println!(
        "value\t{trial}\t{}\t{}\t{}\t{}\t{}\t{}\t{count}",
        f.name, f.width, f.height, f.colors, f.same, f.different
    );
}

fn run_wide(trial: usize) -> Result<()> {
    let fixture = WIDE;
    let lattice = Lattice::new(fixture)?;
    let start = Instant::now();
    let plan = lattice.strip_plan()?;
    let plan_us = start.elapsed().as_micros();
    // Demonstrate a genuine checked overflow rather than treating a narrow
    // coefficient as an exact result.
    let narrow = signed_sum(&lattice, &plan).unwrap_err();
    assert!(matches!(
        narrow,
        SparseNetworkError::Contraction {
            error: ContractionError::Storage(TensorError::ArithmeticOverflow),
            ..
        }
    ));
    println!(
        "failure\t{trial}\t{}\tsigned_strip\texecution\t{narrow:?}",
        fixture.name
    );

    // Every configuration has V binary spins, E factors in {1,2}.
    // Therefore 0 <= Z <= B = 2^(V+E). V+E=107 here; B fits i128.
    let mut budget = BigIntBudget::new(INTEGER);
    let bound = BigInt::from_i128(1_i128 << (lattice.vertices + lattice.edges), &mut budget)?;
    let mut crt = ModularReconstruction::new(PRIMES.len(), &mut budget)?;
    for prime in PRIMES {
        let field = PrimeField::new(prime)?;
        let tensors = lattice
            .tensors
            .iter()
            .map(|t| PrimeSparseTensor::from_signed(field, t, EXECUTION))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let inputs = lattice
            .labels
            .iter()
            .zip(&tensors)
            .map(|(labels, tensor)| LabeledPrimeTensor { labels, tensor })
            .collect::<Vec<_>>();
        let start = Instant::now();
        let result = execute_prime_sparse_network(
            &lattice.indices,
            &inputs,
            SparseNetworkOrder::Plan(&plan),
            NETWORK,
        )?;
        let exec_us = start.elapsed().as_micros();
        assert!(result.plan.output_labels.is_empty());
        let residue = result.tensor.get(&[])?;
        crt.add_prime(field, residue, &mut budget)?;
        Sample {
            route: "prime_strip",
            result: residue.to_string(),
            products: result.multiplied_pairs,
            work: result.execution_work,
            bytes: result.requested_bytes,
            dense_products: plan.cost.multiplications,
            dense_peak: plan.cost.peak_tensor_entries,
            plan_us,
            exec_us,
            arithmetic_work: 0,
            arithmetic_bytes: 0,
        }
        .emit(trial, fixture.name);
        println!("residue\t{trial}\t{}\t{prime}\t{residue}", fixture.name);
    }
    let recovered = crt.reconstruct_signed(&bound, &mut budget)?;
    assert!(crt.matches_integer(&recovered, &mut budget)?);
    let count = recovered
        .try_to_i128()
        .ok_or_else(|| io::Error::other("unexpected wide fixture magnitude"))?;
    assert_eq!(count, fixture.expected);
    assert!(count > i128::from(i64::MAX));
    println!(
        "crt\t{trial}\t{}\t{}\t{}\t{count}",
        fixture.name,
        bound.to_decimal(&mut budget)?,
        crt.modulus_product().to_decimal(&mut budget)?
    );

    // A second exact representation, using arbitrary-precision rationals.
    let mut budget = BigIntBudget::new(INTEGER);
    let mut tensors = Vec::new();
    for tensor in &lattice.tensors {
        let fixed = RationalSparseTensor::from_signed(tensor, EXECUTION)?;
        tensors.push(BigRationalSparseTensor::from_fixed(
            &fixed,
            EXECUTION,
            &mut budget,
        )?);
    }
    let inputs = lattice
        .labels
        .iter()
        .zip(&tensors)
        .map(|(labels, tensor)| LabeledBigRationalTensor { labels, tensor })
        .collect::<Vec<_>>();
    let start = Instant::now();
    let direct = execute_big_rational_sparse_network(
        &lattice.indices,
        &inputs,
        SparseNetworkOrder::Plan(&plan),
        NETWORK,
        &mut budget,
    )?;
    let exec_us = start.elapsed().as_micros();
    assert!(direct.plan.output_labels.is_empty());
    let fraction = direct
        .tensor
        .get(&[])?
        .ok_or_else(|| io::Error::other("unexpected zero partition"))?;
    let (numerator, denominator) = fraction.to_decimal_parts(&mut budget)?;
    assert_eq!(denominator, "1");
    assert_eq!(numerator, count.to_string());
    Sample {
        route: "wide_rational_strip",
        result: numerator,
        products: direct.multiplied_pairs,
        work: direct.execution_work,
        bytes: direct.requested_bytes,
        dense_products: plan.cost.multiplications,
        dense_peak: plan.cost.peak_tensor_entries,
        plan_us,
        exec_us,
        arithmetic_work: direct.arithmetic_work,
        arithmetic_bytes: direct.arithmetic_requested_bytes,
    }
    .emit(trial, fixture.name);
    emit_value(trial, fixture, count);
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut repetitions = None;
    let mut compare = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--repeat" if repetitions.is_none() => {
                repetitions = Some(
                    args.next()
                        .ok_or_else(|| io::Error::other("missing repetition count"))?
                        .parse::<usize>()?,
                );
            }
            "--compare-shape-plans" if !compare => compare = true,
            _ => {
                return Err(io::Error::other(
                    "usage: lattice_partition [--repeat 1..=7] [--compare-shape-plans]",
                )
                .into());
            }
        }
    }
    let repetitions = repetitions.unwrap_or(1);
    if !(1..=7).contains(&repetitions) {
        return Err(io::Error::other("repeat count must be in 1..=7").into());
    }
    println!(
        "# metric: trial fixture route output products work bytes dense_products dense_peak plan_us exec_us arithmetic_work arithmetic_bytes"
    );
    for trial in 1..=repetitions {
        for fixture in SMALL {
            run_signed(trial, fixture, compare)?;
        }
        run_wide(trial)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_known_partition_counts() {
        for fixture in SMALL {
            run_signed(1, fixture, false).unwrap();
        }
    }

    #[test]
    fn all_shape_comparison_routes_execute_or_report() {
        for fixture in SMALL {
            run_signed(1, fixture, true).unwrap();
        }
    }

    #[test]
    fn shape_cap_avoids_large_regression_and_can_exhaust_a_greedy_path() {
        let limits = SparsityAwarePlanningLimits {
            topology: TOPOLOGY,
            support: EXECUTION,
        };
        for fixture in SMALL
            .into_iter()
            .filter(|f| f.name == "grid4x6" || f.name == "grid5x6")
        {
            let lattice = Lattice::new(fixture).unwrap();
            let dimension =
                plan_tensor_network(&lattice.indices, &lattice.axes(), TOPOLOGY).unwrap();
            let cap = dimension.cost.peak_tensor_entries;
            assert_eq!(
                i128::from(signed_sum(&lattice, &dimension).unwrap().0),
                fixture.expected
            );
            let result = plan_sparsity_aware_network_with_shape_cap(
                &lattice.indices,
                &lattice.signed_inputs(),
                cap,
                limits,
            );
            if fixture.name == "grid4x6" {
                let report = result.unwrap();
                assert!(report.plan.cost.peak_tensor_entries <= cap);
                let (value, products, _, _) = signed_sum(&lattice, &report.plan).unwrap();
                assert_eq!(i128::from(value), fixture.expected);
                assert!(products < 10_000);
            } else {
                // There exists a full shape-feasible schedule (dimension),
                // but this greedy support path is not a complete search.
                // If the heuristic changes, permit a valid improved plan.
                match result {
                    Ok(report) => {
                        assert!(report.plan.cost.peak_tensor_entries <= cap);
                        assert_eq!(i128::from(signed_sum(&lattice, &report.plan).unwrap().0), fixture.expected);
                    }
                    Err(tensor_geometry::network_plan::SparsityAwarePlanningError::ShapeCapExhausted { limit, .. }) => {
                        assert_eq!(limit, cap);
                    }
                    Err(error) => panic!("unexpected error: {error:?}"),
                }
            }
        }
    }

    #[test]
    fn wide_count_matches_two_independent_representations() {
        run_wide(1).unwrap();
    }

    #[test]
    fn rejects_out_of_domain_and_insufficient_modulus() {
        let bad = Fixture { width: 0, ..WIDE };
        assert!(Lattice::new(bad).is_err());
        let mut budget = BigIntBudget::new(INTEGER);
        let bound = BigInt::from_i128(1_i128 << 107, &mut budget).unwrap();
        let mut crt = ModularReconstruction::new(1, &mut budget).unwrap();
        crt.add_prime(PrimeField::new(PRIMES[0]).unwrap(), 1, &mut budget)
            .unwrap();
        assert!(matches!(
            crt.reconstruct_signed(&bound, &mut budget),
            Err(tensor_geometry::modular_reconstruction::ReconstructionError::InsufficientModulus)
        ));
    }
}
