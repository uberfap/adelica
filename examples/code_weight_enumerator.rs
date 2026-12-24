//! Exact Hamming weight enumerators from fixed-order linear-code trellises.
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    io,
    time::Instant,
};

use tensor_geometry::{
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{
        ContractionError, Error as TensorError, Limits, PrimeField, SparseTensor,
        big_rational_tensor::BigRationalSparseTensor,
        linear_codes::{
            LinearCode, LinearCodeError, LinearCodeLimits, LinearCodeTrellis,
            LinearCodeTrellisLimits,
        },
        rational_tensor::RationalSparseTensor,
    },
    network_execute::{
        LabeledBigRationalTensor, LabeledSparseTensor, SparseNetworkError, SparseNetworkLimits,
        SparseNetworkOrder, execute_big_rational_sparse_network, execute_sparse_network,
    },
    network_plan::{
        NetworkIndex, NetworkPair, NetworkPlan, NetworkPlanLimits, replay_tensor_network,
    },
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const STORAGE: Limits = Limits {
    max_order: 8,
    max_entries: 1_000_000,
    max_bytes: 128 * 1024 * 1024,
    max_work: 150_000_000,
};
const TRELLIS: LinearCodeTrellisLimits = LinearCodeTrellisLimits {
    max_states_per_boundary: 20_000,
    max_total_states: 400_000,
    max_total_transitions: 1_000_000,
    storage: STORAGE,
};
const NETWORK: SparseNetworkLimits = SparseNetworkLimits {
    planning: NetworkPlanLimits {
        max_tensors: 128,
        max_indices: 256,
        max_work: 2_000_000,
    },
    execution: STORAGE,
};
const ARITHMETIC: BigIntLimits = BigIntLimits {
    max_limbs: 32,
    max_work: 200_000_000,
    max_bytes: 256 * 1024 * 1024,
};
const MAX_DIRECT_MESSAGES: u128 = 100_000;
const MAX_TRANSFER_TERMS: usize = 250_000;
const MAX_PATH_TERMS: usize = 20_000_000;
const MAX_PATH_CELLS: usize = 1_000_000;

struct Fixture {
    name: &'static str,
    q: u64,
    n: usize,
    dimension: usize,
    rows: Vec<Vec<u64>>,
    alternate: Option<Vec<usize>>,
    wide: bool,
}

fn binary_hamming() -> Vec<Vec<u64>> {
    [3, 5, 6, 7]
        .into_iter()
        .map(|position| {
            let mut row = vec![0; 7];
            row[position - 1] = 1;
            for bit in 0..3 {
                row[(1 << bit) - 1] = ((position >> bit) & 1) as u64;
            }
            row
        })
        .collect()
}

fn binary_reed_muller(degree: u32) -> Vec<Vec<u64>> {
    (0_u32..16)
        .filter(|mask| mask.count_ones() <= degree)
        .map(|mask| {
            (0..16)
                .map(|point| u64::from(point & mask == mask))
                .collect()
        })
        .collect()
}

fn ternary_blocks(count: usize) -> Vec<Vec<u64>> {
    let block = [[1, 0, 1, 1], [0, 1, 1, 2]];
    (0..count)
        .flat_map(|i| {
            block.iter().map(move |entries| {
                let mut row = vec![0; count * 4];
                row[4 * i..4 * i + 4].copy_from_slice(entries);
                row
            })
        })
        .collect()
}

// The public Grassl table lists this quasi-cyclic construction due to
// T. A. Gulliver, shortened at the last coordinate. Coefficients in ascending
// exponent order; generate right cyclic shifts.
fn shortened_quasi_cyclic() -> Vec<Vec<u64>> {
    let polynomials = [
        [1, 1, 2, 0, 0, 2, 0, 0, 2, 2],
        [1, 2, 1, 2, 2, 2, 1, 0, 1, 2],
        [1, 1, 2, 2, 1, 1, 1, 2, 0, 0],
    ];
    let parent: Vec<Vec<_>> = (0..10)
        .map(|shift| {
            polynomials
                .iter()
                .flat_map(|block| (0..10).map(move |i| block[(10 + i - shift) % 10]))
                .collect()
        })
        .collect();
    let pivot = parent.iter().position(|row| row[29] != 0).unwrap();
    parent
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != pivot)
        .map(|(_, row)| {
            // Every nonzero element of F3 is its own inverse.
            let factor = row[29] * parent[pivot][29] % 3;
            (0..29)
                .map(|i| (row[i] + 6 - factor * parent[pivot][i]) % 3)
                .collect()
        })
        .collect()
}

fn fixtures() -> Vec<Fixture> {
    let simple = |name, q, n, dimension, rows| Fixture {
        name,
        q,
        n,
        dimension,
        rows,
        alternate: None,
        wide: false,
    };
    let hamming = binary_hamming();
    let extended = hamming
        .iter()
        .map(|row| {
            let mut result = row.clone();
            result.push(row.iter().sum::<u64>() % 2);
            result
        })
        .collect();
    let simplex = (0..3)
        .map(|bit| (1..=7).map(|i| ((i >> bit) & 1) as u64).collect())
        .collect();
    let blocks = |name, size, wide| Fixture {
        name,
        q: 3,
        n: 4 * size,
        dimension: 2 * size,
        rows: ternary_blocks(size),
        alternate: Some(
            (0..4)
                .flat_map(|j| (0..size).map(move |i| 4 * i + j))
                .collect(),
        ),
        wide,
    };
    let mut grassl = simple("shortened_quasi_cyclic", 3, 29, 9, shortened_quasi_cyclic());
    grassl.alternate = Some(
        (0..10)
            .flat_map(|i| (0..3).map(move |b| 10 * b + i))
            .filter(|&j| j < 29)
            .collect(),
    );
    vec![
        simple("zero", 2, 4, 0, vec![vec![0; 4]]),
        simple("free_ternary_symbol", 3, 1, 1, vec![vec![1]]),
        simple(
            "redundant_repetition",
            3,
            4,
            1,
            vec![vec![1; 4], vec![2; 4], vec![0; 4]],
        ),
        simple("binary_hamming", 2, 7, 4, hamming),
        simple("binary_simplex", 2, 7, 3, simplex),
        simple("extended_hamming", 2, 8, 4, extended),
        simple("reed_muller_first", 2, 16, 5, binary_reed_muller(1)),
        simple("reed_muller_second", 2, 16, 11, binary_reed_muller(2)),
        simple("ternary_hamming", 3, 4, 2, ternary_blocks(1)),
        blocks("ternary_blocks_3", 3, false),
        grassl,
        blocks("ternary_blocks_25", 25, true),
    ]
}

fn csv<T: ToString>(values: &[T]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn direct_histogram(fixture: &Fixture) -> Result<Option<Vec<u128>>> {
    let Some(messages) = u128::from(fixture.q).checked_pow(fixture.rows.len().try_into()?) else {
        return Ok(None);
    };
    if messages > MAX_DIRECT_MESSAGES {
        return Ok(None);
    }
    // Independent enumeration of the supplied generator image, not the
    // echelon basis or trellis. Deduplicate for redundant generators.
    let mut words = BTreeSet::new();
    for message in 0..messages {
        let mut digits = message;
        let mut word = vec![0_u64; fixture.n];
        for row in &fixture.rows {
            let coefficient = (digits % u128::from(fixture.q)) as u64;
            digits /= u128::from(fixture.q);
            for (value, g) in word.iter_mut().zip(row) {
                *value = (*value + coefficient * g) % fixture.q;
            }
        }
        words.insert(word);
    }
    let mut histogram = vec![0_u128; fixture.n + 1];
    for word in words {
        histogram[word.iter().filter(|&&c| c != 0).count()] += 1;
    }
    Ok(Some(histogram))
}

fn checked_size(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| io::Error::other("example size overflow").into())
}

fn path_histogram(trellis: &LinearCodeTrellis) -> Result<(Vec<u128>, usize, usize)> {
    let counts = trellis.state_counts();
    let mut current = vec![1_u128];
    let mut products = 0_usize;
    let mut peak = 1_usize;
    let mut credits = 0_usize;
    for (position, edges) in trellis.layers().enumerate() {
        let size = checked_size(counts[position + 1], position + 2)?;
        credits = credits
            .checked_add(checked_size(edges.len(), position + 1)?)
            .filter(|&n| n <= MAX_PATH_TERMS)
            .ok_or_else(|| io::Error::other("example path term limit"))?;
        if size > MAX_PATH_CELLS {
            return Err(io::Error::other("example path cell limit").into());
        }
        peak = peak.max(size);
        let mut next = vec![0_u128; size];
        for edge in edges {
            let delta = usize::from(edge.symbol != 0);
            for weight in 0..=position {
                let paths = current[edge.from_state * (position + 1) + weight];
                if paths != 0 {
                    products += 1; // bounded by credits above
                    let target = &mut next[edge.to_state * (position + 2) + weight + delta];
                    *target = target
                        .checked_add(paths)
                        .ok_or_else(|| io::Error::other("path count overflow"))?;
                }
            }
        }
        current = next;
    }
    Ok((current, products, peak))
}

struct TransferNetwork {
    indices: Vec<NetworkIndex>,
    labels: Vec<[usize; 2]>,
    matrices: Vec<SparseTensor>,
    plan: NetworkPlan,
    terms: usize,
}

impl TransferNetwork {
    fn new(trellis: &LinearCodeTrellis) -> Result<Option<Self>> {
        let n = trellis.coordinate_order().len();
        let terms = trellis
            .layers()
            .enumerate()
            .try_fold(0_usize, |sum, (i, layer)| {
                sum.checked_add(layer.len().checked_mul(i + 1)?)
            })
            .ok_or_else(|| io::Error::other("transfer term overflow"))?;
        if terms > MAX_TRANSFER_TERMS {
            return Ok(None);
        }
        let dimensions = trellis
            .state_counts()
            .iter()
            .enumerate()
            .map(|(i, &states)| checked_size(states, i + 1))
            .collect::<Result<Vec<_>>>()?;
        let indices = (0..=n)
            .map(|label| NetworkIndex {
                label,
                cardinality: dimensions[label] as u64,
            })
            .collect::<Vec<_>>();
        let mut matrices = Vec::new();
        let mut labels = Vec::new();
        for (i, edges) in trellis.layers().enumerate() {
            let mut entries = BTreeMap::<[usize; 2], i64>::new();
            for edge in edges {
                for weight in 0..=i {
                    let before = edge.from_state * (i + 1) + weight;
                    let after = edge.to_state * (i + 2) + weight + usize::from(edge.symbol != 0);
                    // Distinct symbols may induce the same weighted-state
                    // transition. Their multiplicities are summed, not dropped.
                    *entries.entry([before, after]).or_default() += 1;
                }
            }
            matrices.push(SparseTensor::new(
                &dimensions[i..=i + 1],
                &entries.into_iter().collect::<Vec<_>>(),
                STORAGE,
            )?);
            labels.push([i, i + 1]);
        }
        let axes = labels.iter().map(|l| l.as_slice()).collect::<Vec<_>>();
        let mut live = 0;
        let schedule = (1..n)
            .map(|right| {
                let pair = NetworkPair { left: live, right };
                live = n + right - 1;
                pair
            })
            .collect::<Vec<_>>();
        let plan = replay_tensor_network(&indices, &axes, &schedule, NETWORK.planning)?;
        Ok(Some(Self {
            indices,
            labels,
            matrices,
            plan,
            terms,
        }))
    }

    fn signed(&self) -> std::result::Result<(Vec<u128>, usize, usize, usize), SparseNetworkError> {
        let inputs = self
            .labels
            .iter()
            .zip(&self.matrices)
            .map(|(labels, tensor)| LabeledSparseTensor { labels, tensor })
            .collect::<Vec<_>>();
        let result = execute_sparse_network(
            &self.indices,
            &inputs,
            SparseNetworkOrder::Plan(&self.plan),
            NETWORK,
        )?;
        assert_eq!(result.plan.output_labels, &[0, self.matrices.len()]);
        let histogram = (0..=self.matrices.len())
            .map(|w| {
                let value = result.tensor.get(&[0, w])?;
                u128::try_from(value).map_err(|_| TensorError::ArithmeticOverflow)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((
            histogram,
            result.joined_products,
            result.execution_work,
            result.requested_bytes,
        ))
    }

    fn wide(&self) -> Result<(Vec<u128>, u128, usize, usize, u64, usize)> {
        let mut budget = BigIntBudget::new(ARITHMETIC);
        let mut tensors = Vec::new();
        for tensor in &self.matrices {
            let fixed = RationalSparseTensor::from_signed(tensor, STORAGE)?;
            tensors.push(BigRationalSparseTensor::from_fixed(
                &fixed,
                STORAGE,
                &mut budget,
            )?);
        }
        let inputs = self
            .labels
            .iter()
            .zip(&tensors)
            .map(|(labels, tensor)| LabeledBigRationalTensor { labels, tensor })
            .collect::<Vec<_>>();
        let result = execute_big_rational_sparse_network(
            &self.indices,
            &inputs,
            SparseNetworkOrder::Plan(&self.plan),
            NETWORK,
            &mut budget,
        )?;
        assert_eq!(result.plan.output_labels, &[0, self.matrices.len()]);
        let histogram = (0..=self.matrices.len())
            .map(|w| -> Result<u128> {
                let Some(entry) = result.tensor.get(&[0, w])? else {
                    return Ok(0);
                };
                let (numerator, denominator) = entry.to_decimal_parts(&mut budget)?;
                assert_eq!(denominator, "1");
                Ok(numerator.parse()?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((
            histogram,
            result.multiplied_pairs,
            result.execution_work,
            result.requested_bytes,
            result.arithmetic_work,
            result.arithmetic_requested_bytes,
        ))
    }
}

fn run_fixture(trial: usize, f: &Fixture) -> Result<()> {
    let rows = f.rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let code = LinearCode::from_generator(
        PrimeField::new(f.q)?,
        f.n,
        &rows,
        LinearCodeLimits {
            storage: STORAGE,
            ..Default::default()
        },
    )?;
    assert_eq!(code.dimension(), f.dimension);
    let start = Instant::now();
    let direct = direct_histogram(f)?;
    let elapsed = start.elapsed().as_micros();
    if let Some(histogram) = &direct {
        println!(
            "hist\t{trial}\t{}\tbase\tdirect\t{}\t{elapsed}",
            f.name,
            csv(histogram)
        );
    } else {
        println!(
            "skip\t{trial}\t{}\tbase\tdirect\tmessage_limit\t{MAX_DIRECT_MESSAGES}",
            f.name
        );
    }
    let natural = (0..f.n).collect::<Vec<_>>();
    let mut orders = vec![("natural", natural.as_slice())];
    if let Some(alternate) = &f.alternate {
        orders.push(("interleaved", alternate.as_slice()));
    }
    for (label, order) in orders {
        let start = Instant::now();
        let profile = code.trellis_profile(order, STORAGE)?;
        let exact = |p: tensor_geometry::explicit::linear_codes::CodePrimePower| {
            p.checked_value()
                .ok_or_else(|| io::Error::other("example profile exceeds u128"))
        };
        let states = profile
            .state_sizes()
            .iter()
            .copied()
            .map(exact)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let transitions = profile
            .transition_sizes()
            .iter()
            .copied()
            .map(exact)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let profile_us = start.elapsed().as_micros();
        println!(
            "profile\t{trial}\t{}\t{label}\t{}\t{}\t{}\t{}\t{}\t{}\t{profile_us}",
            f.name,
            f.q,
            f.n,
            f.dimension,
            csv(order),
            csv(&states),
            csv(&transitions)
        );
        let start = Instant::now();
        let trellis = match code.trellis(order, TRELLIS) {
            Ok(trellis) => trellis,
            Err(error @ LinearCodeError::StateLimit { .. }) if f.wide && label == "interleaved" => {
                println!("failure\t{trial}\t{}\t{label}\ttrellis\t{error:?}", f.name);
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let build_us = start.elapsed().as_micros();
        assert_eq!(
            trellis
                .state_counts()
                .iter()
                .map(|&n| n as u128)
                .collect::<Vec<_>>(),
            states
        );
        assert_eq!(
            trellis
                .layers()
                .map(|edges| edges.len() as u128)
                .collect::<Vec<_>>(),
            transitions
        );
        let start = Instant::now();
        let (hist, path_products, peak) = path_histogram(&trellis)?;
        let path_us = start.elapsed().as_micros();
        assert_eq!(
            hist.iter().sum::<u128>(),
            code.support_size().checked_value().unwrap()
        );
        assert_eq!(hist[0], 1);
        if let Some(expected) = &direct {
            assert_eq!(&hist, expected);
        }
        println!(
            "hist\t{trial}\t{}\t{label}\tpath\t{}\t{path_us}",
            f.name,
            csv(&hist)
        );
        println!(
            "pathwork\t{trial}\t{}\t{label}\t{build_us}\t{path_products}\t{peak}",
            f.name
        );
        let terms = trellis
            .layers()
            .enumerate()
            .map(|(i, edges)| edges.len() * (i + 1))
            .sum::<usize>();
        let start = Instant::now();
        let Some(network) = TransferNetwork::new(&trellis)? else {
            println!(
                "skip\t{trial}\t{}\t{label}\ttransfer\tterm_limit\t{terms}",
                f.name
            );
            continue;
        };
        let setup_us = start.elapsed().as_micros();
        assert_eq!(network.terms, terms);
        let start = Instant::now();
        let narrow = network.signed();
        let run_us = start.elapsed().as_micros();
        if hist.iter().any(|&count| count > i64::MAX as u128) {
            assert!(matches!(
                narrow,
                Err(SparseNetworkError::Contraction {
                    error: ContractionError::Storage(TensorError::ArithmeticOverflow),
                    ..
                })
            ));
            println!(
                "failure\t{trial}\t{}\t{label}\tsigned\t{:?}",
                f.name,
                narrow.unwrap_err()
            );
            let start = Instant::now();
            let (wide, products, work, bytes, arithmetic_work, arithmetic_bytes) =
                network.wide()?;
            let wide_us = start.elapsed().as_micros();
            assert_eq!(wide, hist);
            println!(
                "hist\t{trial}\t{}\t{label}\twide\t{}\t{wide_us}",
                f.name,
                csv(&wide)
            );
            println!(
                "transferwork\t{trial}\t{}\t{label}\twide\t{terms}\t{products}\t{work}\t{bytes}\t{}\t{setup_us}\t{arithmetic_work}\t{arithmetic_bytes}",
                f.name, network.plan.cost.peak_tensor_entries
            );
        } else {
            let (signed, products, work, bytes) = narrow?;
            assert_eq!(signed, hist);
            println!(
                "hist\t{trial}\t{}\t{label}\tsigned\t{}\t{run_us}",
                f.name,
                csv(&signed)
            );
            println!(
                "transferwork\t{trial}\t{}\t{label}\tsigned\t{terms}\t{products}\t{work}\t{bytes}\t{}\t{setup_us}\t0\t0",
                f.name, network.plan.cost.peak_tensor_entries
            );
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let repeat = match args.next().as_deref() {
        None => 1,
        Some("--repeat") => args
            .next()
            .ok_or_else(|| io::Error::other("missing repetitions"))?
            .parse::<usize>()?,
        _ => return Err(io::Error::other("usage: code_weight_enumerator [--repeat 1..=5]").into()),
    };
    if !(1..=5).contains(&repeat) || args.next().is_some() {
        return Err(io::Error::other("repeat count must be 1..=5").into());
    }
    println!(
        "# code weight enumerator: fixture, order, profile, histogram, logical counts and local timings"
    );
    for trial in 1..=repeat {
        for fixture in fixtures() {
            run_fixture(trial, &fixture)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_weight_enumerator_application() {
        for f in fixtures() {
            run_fixture(1, &f).unwrap();
        }
    }
    #[test]
    fn symbol_multiplicities_and_one_factor() {
        let f = fixtures()
            .into_iter()
            .find(|f| f.name == "free_ternary_symbol")
            .unwrap();
        let code = LinearCode::from_generator(
            PrimeField::new(3).unwrap(),
            1,
            &[&[1]],
            LinearCodeLimits::default(),
        )
        .unwrap();
        let trellis = code.trellis(&[0], TRELLIS).unwrap();
        let network = TransferNetwork::new(&trellis).unwrap().unwrap();
        assert_eq!(network.matrices[0].entries(), &[(0, 1), (1, 2)]);
        assert_eq!(network.signed().unwrap().0, vec![1, 2]);
        assert_eq!(path_histogram(&trellis).unwrap().0, vec![1, 2]);
        assert_eq!(direct_histogram(&f).unwrap(), Some(vec![1, 2]));
    }

    #[test]
    fn public_shortened_baseline_and_wide_formula_controls() {
        let cases = fixtures();
        let grassl = cases
            .iter()
            .find(|f| f.name == "shortened_quasi_cyclic")
            .unwrap();
        let hist = direct_histogram(grassl).unwrap().unwrap();
        assert_eq!(hist.iter().sum::<u128>(), 19_683);
        assert!(hist[1..13].iter().all(|n| *n == 0));
        assert_eq!(hist[13], 266);
        let w = cases.iter().find(|f| f.wide).unwrap();
        assert!(direct_histogram(w).unwrap().is_none());
        let mut expected = vec![0_u128; w.n + 1];
        expected[0] = 1;
        for _ in 0..25 {
            for i in (3..=w.n).rev() {
                expected[i] += 8 * expected[i - 3];
            }
        }
        let rows = w.rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let code = LinearCode::from_generator(
            PrimeField::new(3).unwrap(),
            w.n,
            &rows,
            LinearCodeLimits::default(),
        )
        .unwrap();
        let trellis = code
            .trellis(&(0..w.n).collect::<Vec<_>>(), TRELLIS)
            .unwrap();
        assert_eq!(path_histogram(&trellis).unwrap().0, expected);
        assert!(expected.iter().any(|&n| n > i64::MAX as u128));
        let alt = w.alternate.as_ref().unwrap();
        assert!(matches!(
            code.trellis(alt, TRELLIS),
            Err(LinearCodeError::StateLimit { .. })
        ));
    }
}
