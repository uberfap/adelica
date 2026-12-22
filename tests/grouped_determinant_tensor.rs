use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use tensor_geometry::explicit::exterior::{
    ExteriorBasisProduct, ExteriorBudget, ExteriorError, ExteriorLimits, ExteriorResource,
    GroupedDeterminantTensor, SubsetBasis, binomial_coefficient, exterior_basis_product,
};
use tensor_geometry::explicit::{Error as StorageError, Field, Limits, PrimeField, Resource};

fn budget() -> ExteriorBudget {
    ExteriorBudget::new(ExteriorLimits::default())
}

fn integer(value: i128) -> BigInt {
    BigInt::from_i128(value, &mut BigIntBudget::new(BigIntLimits::default())).unwrap()
}

fn subset(mask: usize, order: u32) -> Vec<u32> {
    (0..order)
        .filter(|&index| mask & (1 << index) != 0)
        .collect()
}

fn basis_by_bitmask(order: u32, degree: u32) -> Vec<Vec<u32>> {
    (0usize..(1 << order))
        .filter(|&mask| mask.count_ones() == degree)
        .map(|mask| subset(mask, order))
        .collect()
}

fn sign_by_cycles(items: &[u32]) -> i8 {
    // Independent sign: view the increasing-coordinate ranks as disjoint
    // permutation cycles, not a count of inverted cross-group pairs.
    let mut sorted = items.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return 0;
    }
    let permutation: Vec<_> = items
        .iter()
        .map(|value| sorted.binary_search(value).unwrap())
        .collect();
    let mut visited = vec![false; items.len()];
    let mut cycles = 0;
    for start in 0..items.len() {
        if !visited[start] {
            cycles += 1;
            let mut here = start;
            while !visited[here] {
                visited[here] = true;
                here = permutation[here];
            }
        }
    }
    if (items.len() - cycles) & 1 == 0 {
        1
    } else {
        -1
    }
}

#[test]
fn colex_rank_and_unrank_agree_with_every_small_bitmask() {
    // The integer order of bitmasks is exactly colex for a fixed subset size.
    for order in 0..=8 {
        for degree in 0..=order {
            let b = &mut budget();
            let basis = SubsetBasis::new(order, degree, b).unwrap();
            let oracle = basis_by_bitmask(order, degree);
            assert_eq!(
                basis.cardinality(b).unwrap().try_to_u64(),
                Some(oracle.len() as u64)
            );
            for (index, wanted) in oracle.iter().enumerate() {
                let rank = basis.index_of(wanted, b).unwrap();
                assert_eq!(rank.try_to_u64(), Some(index as u64));
                assert_eq!(
                    basis.subset_at(&integer(index as i128), b).unwrap(),
                    *wanted
                );
            }
            assert_eq!(
                basis.subset_at(&integer(oracle.len() as i128), b),
                Err(ExteriorError::IndexOutOfRange)
            );
            assert_eq!(
                basis.subset_at(&integer(-1), b),
                Err(ExteriorError::IndexOutOfRange)
            );
        }
    }
}

#[test]
fn wide_binomial_ranks_are_not_narrowed_to_machine_integers() {
    let b = &mut budget();
    let family = GroupedDeterminantTensor::new(&[128, 128], b).unwrap();
    let rank = family.cut_rank(&[true, false], b).unwrap();
    assert_eq!(rank.try_to_i128(), None);
    let mut arithmetic = BigIntBudget::new(BigIntLimits::default());
    // Golden from Python integer math.comb(256,128).
    assert_eq!(
        rank.to_decimal(&mut arithmetic).unwrap(),
        "5768658823449206338089748357862286887740211701975162032608436567264518750790"
    );
    let basis = SubsetBasis::new(128, 64, b).unwrap();
    let last: Vec<_> = (64..128).collect();
    let last_index = basis.index_of(&last, b).unwrap();
    assert_eq!(
        last_index.to_decimal(&mut arithmetic).unwrap(),
        "23951146041928082866135587776380551749"
    );
    assert_eq!(basis.subset_at(&last_index, b).unwrap(), last);
    assert_eq!(
        binomial_coefficient(4, 5, b),
        Err(ExteriorError::InvalidDegree {
            dimension: 4,
            degree: 5
        })
    );
}

#[test]
fn exterior_basis_multiplication_matches_permutation_cycles() {
    let b = &mut budget();
    for a in 0usize..32 {
        for c in 0usize..32 {
            let left = subset(a, 5);
            let right = subset(c, 5);
            let result = exterior_basis_product(5, &left, &right, b).unwrap();
            if a & c != 0 {
                assert_eq!(result, ExteriorBasisProduct::Zero);
            } else {
                let joint: Vec<_> = left.iter().chain(&right).copied().collect();
                assert_eq!(
                    result,
                    ExteriorBasisProduct::Term {
                        sign: sign_by_cycles(&joint),
                        subset: subset(a | c, 5)
                    }
                );
            }
        }
    }
    assert_eq!(
        exterior_basis_product(0, &[], &[], b).unwrap(),
        ExteriorBasisProduct::Term {
            sign: 1,
            subset: Vec::new()
        }
    );
    assert_eq!(
        exterior_basis_product(4, &[0, 0], &[0], b),
        Err(ExteriorError::UnorderedSubset { position: 1 })
    );
    assert_eq!(
        exterior_basis_product(4, &[0], &[4], b),
        Err(ExteriorError::ElementOutOfRange {
            dimension: 4,
            element: 4
        })
    );
}

#[test]
fn sparse_materialization_and_lookups_match_full_signed_oracle() {
    let b = &mut budget();
    for (degrees, expected_nonzeros) in [
        (&[1, 1, 1, 1][..], 24),
        (&[2, 0, 2][..], 6),
        (&[3, 2, 1][..], 60),
        (&[0, 3, 0, 0][..], 1),
    ] {
        let family = GroupedDeterminantTensor::new(degrees, b).unwrap();
        let tensor = family.materialize_sparse(b).unwrap();
        let oracle: Vec<_> = degrees
            .iter()
            .map(|&degree| basis_by_bitmask(family.determinant_order(), degree))
            .collect();
        let shape: Vec<_> = oracle.iter().map(Vec::len).collect();
        assert_eq!(tensor.shape().extents(), shape);
        assert_eq!(tensor.entries().len(), expected_nonzeros);
        assert_eq!(
            family.support_count(b).unwrap().try_to_u64(),
            Some(expected_nonzeros as u64)
        );
        let axis_sizes = family.basis_dimensions(b).unwrap();
        assert_eq!(
            axis_sizes
                .iter()
                .map(|size| size.try_to_u64().unwrap() as usize)
                .collect::<Vec<_>>(),
            shape
        );

        for offset in 0..tensor.shape().volume() {
            let mut quotient = offset;
            let mut coordinates = vec![0; degrees.len()];
            for (k, &extent) in shape.iter().enumerate().rev() {
                coordinates[k] = quotient % extent;
                quotient /= extent;
            }
            let chosen: Vec<&[u32]> = coordinates
                .iter()
                .enumerate()
                .map(|(i, &coord)| oracle[i][coord].as_slice())
                .collect();
            let sequence: Vec<_> = chosen
                .iter()
                .flat_map(|group| group.iter().copied())
                .collect();
            let expected = sign_by_cycles(&sequence);
            assert_eq!(family.coefficient(&chosen, b).unwrap(), expected);
            assert_eq!(tensor.get(&coordinates).unwrap(), i64::from(expected));
        }
    }
}

#[test]
fn every_small_cut_agrees_over_rationals_and_multiple_prime_fields() {
    let b = &mut budget();
    let limits = Limits::default();
    let prime = PrimeField::new(7).unwrap();
    for degrees in [&[1, 1, 1, 1][..], &[2, 0, 2][..], &[1, 2, 0, 1][..]] {
        let family = GroupedDeterminantTensor::new(degrees, b).unwrap();
        let tensor = family.materialize_sparse(b).unwrap();
        for mask in 0..(1 << degrees.len()) {
            let cut: Vec<_> = (0..degrees.len()).map(|i| mask & (1 << i) != 0).collect();
            let rank = family.cut_rank(&cut, b).unwrap().try_to_u64().unwrap() as usize;
            let matrix = tensor.flatten(&cut, limits).unwrap();
            for field in [Field::Rational, Field::F2, Field::F3] {
                assert_eq!(
                    matrix.rank(field, limits).unwrap(),
                    rank,
                    "{degrees:?}, {cut:?}, {field:?}"
                );
            }
            assert_eq!(matrix.rank_prime(prime, limits).unwrap(), rank);
        }
    }
    let family = GroupedDeterminantTensor::new(&[1, 1, 1, 1], b).unwrap();
    assert_eq!(
        family
            .cut_rank(&[true, true, false, false], b)
            .unwrap()
            .try_to_u64(),
        Some(6)
    );
}

#[test]
fn scalar_zero_degrees_and_invalid_tuple_paths_remain_distinct() {
    let b = &mut budget();
    let scalar = GroupedDeterminantTensor::new(&[], b).unwrap();
    let materialized = scalar.materialize_sparse(b).unwrap();
    assert_eq!(materialized.shape().extents(), &[]);
    assert_eq!(materialized.entries(), &[(0, 1)]);
    assert_eq!(scalar.coefficient(&[], b).unwrap(), 1);
    assert_eq!(scalar.cut_rank(&[], b).unwrap().try_to_u64(), Some(1));

    let family = GroupedDeterminantTensor::new(&[2, 0, 2], b).unwrap();
    assert_eq!(
        family.materialize_sparse(b).unwrap().shape().extents(),
        &[6, 1, 6]
    );
    assert_eq!(family.coefficient(&[&[0, 2], &[], &[1, 3]], b).unwrap(), -1);
    assert_eq!(family.coefficient(&[&[0, 2], &[], &[2, 3]], b).unwrap(), 0);
    assert_eq!(
        family.coefficient(&[&[0, 2], &[], &[2, 4]], b),
        Err(ExteriorError::ElementOutOfRange {
            dimension: 4,
            element: 4
        })
    );
    assert_eq!(
        family.coefficient(&[&[0, 2], &[1], &[1, 3]], b),
        Err(ExteriorError::WrongSubsetSize {
            expected: 0,
            actual: 1
        })
    );
    assert_eq!(
        family.cut_rank(&[true, false], b),
        Err(ExteriorError::WrongGroupCount {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        GroupedDeterminantTensor::new(&[u32::MAX, 1], b),
        Err(ExteriorError::DegreeOverflow)
    );
}

#[test]
fn sparse_output_visits_support_and_all_budgets_are_cumulative() {
    let family = GroupedDeterminantTensor::new(&[1, 1, 1, 1, 1, 1, 1], &mut budget()).unwrap();
    let limits = ExteriorLimits {
        max_materialized_entries: 5040,
        arithmetic: BigIntLimits {
            max_bytes: 100_000,
            ..BigIntLimits::default()
        },
        ..ExteriorLimits::default()
    };
    let mut measured = ExteriorBudget::new(limits);
    let result = family.materialize_sparse(&mut measured).unwrap();
    assert_eq!(result.entries().len(), 5040);
    assert_eq!(result.shape().volume(), 823_543);
    assert!(measured.bytes_used() <= 100_000);
    let exact = ExteriorLimits {
        arithmetic: BigIntLimits {
            max_work: measured.work_used(),
            max_bytes: measured.bytes_used(),
            ..limits.arithmetic
        },
        ..limits
    };
    assert_eq!(
        family
            .materialize_sparse(&mut ExteriorBudget::new(exact))
            .unwrap(),
        result
    );
    let less_work = ExteriorLimits {
        arithmetic: BigIntLimits {
            max_work: exact.arithmetic.max_work - 1,
            ..exact.arithmetic
        },
        ..exact
    };
    let less_bytes = ExteriorLimits {
        arithmetic: BigIntLimits {
            max_bytes: exact.arithmetic.max_bytes - 1,
            ..exact.arithmetic
        },
        ..exact
    };
    assert!(matches!(
        family.materialize_sparse(&mut ExteriorBudget::new(less_work)),
        Err(ExteriorError::Arithmetic(BigIntError::WorkLimit)
            | ExteriorError::Storage(StorageError::LimitExceeded(Resource::Work)))
    ));
    assert!(matches!(
        family.materialize_sparse(&mut ExteriorBudget::new(less_bytes)),
        Err(ExteriorError::Arithmetic(BigIntError::ByteLimit)
            | ExteriorError::Storage(StorageError::LimitExceeded(Resource::Bytes)))
    ));
    assert_eq!(
        family.materialize_sparse(&mut ExteriorBudget::new(ExteriorLimits {
            max_materialized_entries: 5039,
            ..limits
        })),
        Err(ExteriorError::LimitExceeded(
            ExteriorResource::MaterializedEntries
        ))
    );

    let mut one_limb = ExteriorBudget::new(ExteriorLimits {
        arithmetic: BigIntLimits {
            max_limbs: 1,
            ..limits.arithmetic
        },
        ..limits
    });
    let large = GroupedDeterminantTensor::new(&[32, 32], &mut one_limb).unwrap();
    assert_eq!(
        large.cut_rank(&[true, false], &mut one_limb),
        Err(ExteriorError::Arithmetic(BigIntError::LimbLimit))
    );
    let mut no_groups = ExteriorBudget::new(ExteriorLimits {
        max_groups: 0,
        ..limits
    });
    assert_eq!(
        family.support_count(&mut no_groups),
        Err(ExteriorError::LimitExceeded(ExteriorResource::Groups))
    );
}

#[test]
fn explicit_shape_overflow_rejects_before_allocating_the_sparse_output() {
    // All singleton groups give ambient volume n^n, but only n! entries.
    // The chosen n has n! in usize and n^n outside usize on either host.
    let dimension = if usize::BITS == 32 { 10 } else { 16 };
    let degrees = vec![1; dimension];
    let tensor = GroupedDeterminantTensor::new(&degrees, &mut budget()).unwrap();
    let mut limited = ExteriorBudget::new(ExteriorLimits {
        max_materialized_entries: usize::MAX,
        arithmetic: BigIntLimits {
            max_bytes: 4096,
            ..BigIntLimits::default()
        },
        ..ExteriorLimits::default()
    });
    assert_eq!(
        tensor.materialize_sparse(&mut limited),
        Err(ExteriorError::Storage(StorageError::ShapeOverflow))
    );
    assert!(limited.bytes_used() < 4096);
    let mut narrow = ExteriorBudget::new(ExteriorLimits {
        max_ambient_dimension: (dimension - 1) as u32,
        ..ExteriorLimits::default()
    });
    assert_eq!(
        tensor.support_count(&mut narrow),
        Err(ExteriorError::LimitExceeded(
            ExteriorResource::AmbientDimension
        ))
    );
}
