use std::collections::BTreeSet;

use tensor_geometry::{
    explicit::{
        DenseTensor, Error as TensorError, Field, Limits, PrimeField, Resource,
        linear_codes::{
            LinearCode, LinearCodeError as Error, LinearCodeLimits, LinearCodeTrellis,
            LinearCodeTrellisLimits,
        },
    },
    network_execute::{SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network},
};

fn code(prime: u64, length: usize, rows: &[&[u64]]) -> LinearCode {
    LinearCode::from_generator(
        PrimeField::new(prime).unwrap(),
        length,
        rows,
        LinearCodeLimits::default(),
    )
    .unwrap()
}

#[test]
fn binary_even_parity_has_four_entries_and_rank_two_on_every_nontrivial_cut() {
    // Both initial rows end at the last coordinate. The trellis builder must
    // eliminate that duplicate end without changing their earlier pivots.
    let parity = code(2, 3, &[&[1, 0, 1], &[0, 1, 1], &[1, 0, 1], &[0, 0, 0]]);
    let limits = Limits::default();
    assert_eq!(parity.dimension(), 2);
    assert_eq!(parity.support_size().checked_value(), Some(4));
    let trellis = parity
        .trellis(&[2, 0, 1], LinearCodeTrellisLimits::default())
        .unwrap();
    assert_eq!(trellis.state_counts(), &[1, 2, 2, 1]);
    let network = trellis.to_sparse_network(limits).unwrap();
    let inputs = network.inputs().collect::<Vec<_>>();
    let result = execute_sparse_network(
        network.indices(),
        &inputs,
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(result.tensor.shape().extents(), &[2, 2, 2]);
    assert_eq!(result.tensor.entries(), &[(0, 1), (3, 1), (5, 1), (6, 1)]);
    for mask in 0..8 {
        let left = [1, 2, 4].map(|bit| mask & bit != 0);
        let expected = if mask == 0 || mask == 7 { 1 } else { 2 };
        assert_eq!(
            parity.cut_rank(&left, limits).unwrap().rank.checked_value(),
            Some(expected)
        );
        let matrix = result.tensor.flatten(&left, limits).unwrap();
        for field in [Field::Rational, Field::F2, Field::F3] {
            assert_eq!(matrix.rank(field, limits).unwrap() as u128, expected);
        }
        let alphabet_unrelated = PrimeField::new(5).unwrap();
        assert_eq!(
            matrix.rank_prime(alphabet_unrelated, limits).unwrap() as u128,
            expected
        );
    }
}

fn digits(mut number: usize, radix: u64, length: usize) -> Vec<u64> {
    let mut result = vec![0; length];
    for digit in result.iter_mut().rev() {
        *digit = number as u64 % radix;
        number /= radix as usize;
    }
    result
}

fn enumerate_codewords(generators: &[&[u64]], width: usize, prime: u64) -> BTreeSet<Vec<u64>> {
    let mut result = BTreeSet::new();
    for assignment in 0..(prime as usize).pow(generators.len() as u32) {
        let coefficients = digits(assignment, prime, generators.len());
        let word = (0..width)
            .map(|column| {
                generators
                    .iter()
                    .zip(&coefficients)
                    .map(|(row, factor)| row[column] * factor)
                    .sum::<u64>()
                    % prime
            })
            .collect();
        result.insert(word);
    }
    result
}

// Independent route-count oracle: follow every compatible edge, without
// assuming in advance that the produced trellis is deterministic.
fn count_paths(trellis: &LinearCodeTrellis, word: &[u64]) -> usize {
    let mut previous = vec![1];
    for (position, edges) in trellis.layers().enumerate() {
        let mut next = vec![0; trellis.state_counts()[position + 1]];
        let symbol = word[trellis.coordinate_order()[position]];
        for edge in edges.iter().filter(|edge| edge.symbol == symbol) {
            next[edge.to_state] += previous[edge.from_state];
        }
        previous = next;
    }
    previous[0]
}

#[test]
fn independent_small_generator_word_and_path_enumeration() {
    let limits = Limits::default();
    for (prime, width) in [(2_u64, 3_usize), (3, 2)] {
        let shape = vec![prime as usize; width];
        for generator in 0..(prime as usize).pow((2 * width) as u32) {
            let matrix = digits(generator, prime, 2 * width);
            let rows = [&matrix[..width], &matrix[width..]];
            let code = code(prime, width, &rows);
            let expected = enumerate_codewords(&rows, width, prime);
            assert_eq!(
                code.support_size().checked_value(),
                Some(expected.len() as u128)
            );
            let words = (0..(prime as usize).pow(width as u32))
                .map(|word| digits(word, prime, width))
                .collect::<Vec<_>>();
            let entries = words
                .iter()
                .map(|word| i64::from(expected.contains(word)))
                .collect::<Vec<_>>();
            let explicit = DenseTensor::new(&shape, &entries, limits).unwrap();
            for mask in 0..1usize << width {
                let left = (0..width)
                    .map(|coordinate| mask & (1 << coordinate) != 0)
                    .collect::<Vec<_>>();
                let actual = code
                    .cut_rank(&left, limits)
                    .unwrap()
                    .rank
                    .checked_value()
                    .unwrap();
                let matrix = explicit.flatten(&left, limits).unwrap();
                for field in [Field::Rational, Field::F2, Field::F3] {
                    assert_eq!(actual, matrix.rank(field, limits).unwrap() as u128);
                }
            }

            let forward = (0..width).collect::<Vec<_>>();
            let backward = (0..width).rev().collect::<Vec<_>>();
            for order in [forward, backward] {
                let profile = code.trellis_profile(&order, limits).unwrap();
                let trellis = code
                    .trellis(&order, LinearCodeTrellisLimits::default())
                    .unwrap();
                for (boundary, size) in profile.state_sizes().iter().enumerate() {
                    let prefix = (0..width)
                        .map(|coordinate| order[..boundary].contains(&coordinate))
                        .collect::<Vec<_>>();
                    let independent = explicit
                        .flatten(&prefix, limits)
                        .unwrap()
                        .rank(Field::Rational, limits)
                        .unwrap();
                    assert_eq!(size.checked_value(), Some(independent as u128));
                    assert_eq!(trellis.state_counts()[boundary], independent);
                }
                for (layer, count) in trellis.layers().zip(profile.transition_sizes()) {
                    assert_eq!(count.checked_value(), Some(layer.len() as u128));
                    assert!(layer.windows(2).all(|pair| {
                        (pair[0].from_state, pair[0].symbol) < (pair[1].from_state, pair[1].symbol)
                    }));
                }
                for word in &words {
                    let belongs = expected.contains(word);
                    assert_eq!(code.contains_word(word, limits).unwrap(), belongs);
                    assert_eq!(count_paths(&trellis, word), usize::from(belongs));
                    let trace = trellis.trace_word(word, limits).unwrap();
                    assert_eq!(trace.is_some(), belongs);
                    if let Some(trace) = trace {
                        assert_eq!(trace.len(), width + 1);
                        assert_eq!((trace[0], trace[width]), (0, 0));
                    }
                }
            }
        }
    }
}

#[test]
fn zero_subspace_and_large_validated_prime_never_need_signed_alphabet_storage() {
    let zero = code(3, 2, &[]);
    let limits = Limits::default();
    assert_eq!(zero.dimension(), 0);
    assert_eq!(zero.support_size().checked_value(), Some(1));
    assert_eq!(
        zero.cut_rank(&[true, false], limits)
            .unwrap()
            .rank
            .checked_value(),
        Some(1)
    );
    let trellis = zero
        .trellis(&[1, 0], LinearCodeTrellisLimits::default())
        .unwrap();
    assert_eq!(trellis.state_counts(), &[1, 1, 1]);
    assert_eq!(
        trellis.trace_word(&[0, 0], limits).unwrap(),
        Some(vec![0, 0, 0])
    );
    assert_eq!(trellis.trace_word(&[1, 0], limits).unwrap(), None);

    let prime = u64::MAX - 58;
    let large = code(prime, 2, &[&[prime - 1, 1]]);
    assert_eq!(
        large.support_size().checked_value(),
        Some(u128::from(prime))
    );
    assert_eq!(
        large
            .cut_rank(&[true, false], limits)
            .unwrap()
            .rank
            .checked_value(),
        Some(u128::from(prime))
    );
    assert!(large.contains_word(&[prime - 1, 1], limits).unwrap());
    assert!(!large.contains_word(&[prime - 2, 1], limits).unwrap());
    assert!(matches!(
        large.trellis(&[0, 1], LinearCodeTrellisLimits::default()),
        Err(Error::StateLimit { boundary: 1, .. })
    ));
}

#[test]
fn width_one_trellis_for_implicit_support_larger_than_u128() {
    const LENGTH: usize = 128;
    let generators = (0..LENGTH)
        .map(|row| {
            (0..LENGTH)
                .map(|column| u64::from(column == row))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = generators.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let full = code(2, LENGTH, &rows);
    assert_eq!(full.support_size().exponent(), LENGTH);
    assert_eq!(full.support_size().checked_value(), None);
    let order = (0..LENGTH).rev().collect::<Vec<_>>();
    let bounds = LinearCodeTrellisLimits {
        max_states_per_boundary: 1,
        max_total_states: LENGTH + 1,
        max_total_transitions: 2 * LENGTH,
        ..Default::default()
    };
    let trellis = full.trellis(&order, bounds).unwrap();
    assert_eq!(trellis.state_counts(), &[1; LENGTH + 1]);
    assert!(trellis.layers().all(|layer| layer.len() == 2));
    assert_eq!(
        trellis.trace_word(&[1; LENGTH], Limits::default()).unwrap(),
        Some(vec![0; LENGTH + 1])
    );
    assert!(matches!(
        full.trellis(
            &order,
            LinearCodeTrellisLimits {
                max_total_transitions: 2 * LENGTH - 1,
                ..bounds
            }
        ),
        Err(Error::TransitionLimit {
            position: 127,
            remaining: 1,
            ..
        })
    ));
}

#[test]
fn cap_wide_trellis_before_state_or_transition_enumeration() {
    const HALF: usize = 10;
    let generators = (0..HALF)
        .map(|row| {
            (0..2 * HALF)
                .map(|column| u64::from(column % HALF == row))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let rows = generators.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let paired = code(2, 2 * HALF, &rows);
    let order = (0..2 * HALF).collect::<Vec<_>>();
    let profile = paired.trellis_profile(&order, Limits::default()).unwrap();
    assert_eq!(profile.state_sizes()[HALF].exponent(), HALF);
    let limits = LinearCodeTrellisLimits {
        max_states_per_boundary: 256,
        ..Default::default()
    };
    assert!(matches!(
        paired.trellis(&order, limits),
        Err(Error::StateLimit { boundary: 9, required, limit: 256 }) if required.exponent() == 9
    ));
    let zero = code(2, 2, &[]);
    assert_eq!(
        zero.trellis(
            &[0, 1],
            LinearCodeTrellisLimits {
                max_total_states: 2,
                ..Default::default()
            }
        ),
        Err(Error::TotalStateLimit { limit: 2 }),
    );
}

#[test]
fn bad_shapes_residues_orders_and_limits_are_rejected() {
    let field = PrimeField::new(3).unwrap();
    let defaults = LinearCodeLimits::default();
    assert_eq!(
        LinearCode::from_generator(field, 0, &[], defaults),
        Err(Error::EmptyCoordinates)
    );
    assert_eq!(
        LinearCode::from_generator(field, 2, &[&[1]], defaults),
        Err(Error::GeneratorLength {
            row: 0,
            expected: 2,
            actual: 1
        }),
    );
    assert_eq!(
        LinearCode::from_generator(field, 2, &[&[1, 3]], defaults),
        Err(Error::GeneratorResidue {
            row: 0,
            coordinate: 1,
            value: 3,
            modulus: 3
        }),
    );
    assert_eq!(
        LinearCode::from_generator(
            field,
            2,
            &[&[1, 2]],
            LinearCodeLimits {
                max_generator_rows: 0,
                ..defaults
            }
        ),
        Err(Error::GeneratorRowLimit { count: 1, limit: 0 }),
    );
    assert_eq!(
        LinearCode::from_generator(
            field,
            2,
            &[&[1, 2]],
            LinearCodeLimits {
                storage: Limits {
                    max_entries: 1,
                    ..defaults.storage
                },
                ..defaults
            }
        ),
        Err(Error::Storage(TensorError::LimitExceeded(
            Resource::Entries
        ))),
    );

    let code = code(3, 2, &[&[1, 2]]);
    let limits = Limits::default();
    assert_eq!(
        code.cut_rank(&[false], limits),
        Err(Error::CoordinateCount {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        code.trellis_profile(&[0, 0], limits),
        Err(Error::DuplicateCoordinate { coordinate: 0 })
    );
    assert_eq!(
        code.trellis_profile(&[0, 2], limits),
        Err(Error::CoordinateOutOfRange {
            position: 1,
            coordinate: 2
        })
    );
    assert_eq!(
        code.trellis_profile(
            &[0, 1],
            Limits {
                max_work: 0,
                ..limits
            }
        ),
        Err(Error::Storage(TensorError::LimitExceeded(Resource::Work))),
    );
    let trellis = code
        .trellis(&[0, 1], LinearCodeTrellisLimits::default())
        .unwrap();
    assert_eq!(
        trellis.trace_word(&[0, 3], limits),
        Err(Error::WordResidue {
            coordinate: 1,
            value: 3,
            modulus: 3
        }),
    );
    assert_eq!(
        trellis.to_sparse_network(Limits {
            max_bytes: 0,
            ..limits
        }),
        Err(Error::Storage(TensorError::LimitExceeded(Resource::Bytes))),
    );
}
