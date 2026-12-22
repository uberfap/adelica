use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use tensor_geometry::explicit::congruent_rank::{
    CongruentRankError, CongruentRankWitness, PadicOperatorError,
    reconstruct_minimum_congruent_lift, verify_minimum_congruent_rank, verify_padic_rank_profile,
};
use tensor_geometry::explicit::{
    DenseMatrix, DenseTensor, Limits, PrimeField, SmithNormalFormLimits, SmithOperation,
    SmithOperationAxis, SparseMatrix, SparseTensor,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}

fn integer(value: i128) -> BigInt {
    BigInt::from_i128(value, &mut budget()).unwrap()
}

fn dense(rows: usize, columns: usize, entries: &[i64]) -> DenseMatrix {
    DenseTensor::new(&[rows, columns], entries, Limits::default())
        .unwrap()
        .flatten(&[true, false], Limits::default())
        .unwrap()
}

fn sparse(rows: usize, columns: usize, entries: &[i64]) -> SparseMatrix {
    let coordinates: Vec<_> = entries
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, value)| value != 0)
        .map(|(i, value)| ([i / columns, i % columns], value))
        .collect();
    SparseTensor::new(&[rows, columns], &coordinates, Limits::default())
        .unwrap()
        .flatten(&[true, false], Limits::default())
        .unwrap()
}

#[test]
fn congruent_ranks_are_not_determined_by_the_first_factor_and_determinant() {
    let limits = SmithNormalFormLimits::default();
    let mut b = budget();
    let a = dense(3, 3, &[6, 0, 0, 0, 10, 0, 0, 0, 15]);
    let c = dense(3, 3, &[1, 0, 0, 0, 1, 0, 0, 0, 900]);
    let a_form = a.smith_normal_form(limits, &mut b).unwrap();
    let c_form = c.smith_normal_form(limits, &mut b).unwrap();
    for (q, expected_a, expected_c) in [(2, 1, 2), (4, 3, 2), (7, 3, 3), (30, 1, 2), (900, 3, 2)] {
        let q = integer(q);
        assert_eq!(
            a_form.minimum_congruent_rank(&q, &mut b).unwrap(),
            expected_a
        );
        assert_eq!(
            c_form.minimum_congruent_rank(&q, &mut b).unwrap(),
            expected_c
        );
    }

    let a = dense(2, 2, &[2, 0, 0, 2]);
    let a_form = a.smith_normal_form(limits, &mut b).unwrap();
    // det(A) = 0 mod 4 does not certify a rank-one integral representative.
    assert_eq!(
        a_form.minimum_congruent_rank(&integer(4), &mut b).unwrap(),
        2
    );

    let prime = PrimeField::new(2).unwrap();
    let local = c_form.padic_rank_profile(prime, &mut b).unwrap();
    assert_eq!(local.valuations(), &[0, 0, 2]);
    assert_eq!(
        (local.shape(), local.zero_tail(), local.rational_rank()),
        ((3, 3), 0, 3)
    );
    assert_eq!(local.minimum_rank_at_precision(0), 0);
    assert_eq!(local.reduction_rank(), 2);
    assert_eq!(local.minimum_rank_at_precision(2), 2);
    assert_eq!(local.minimum_rank_at_precision(3), 3);
    assert_eq!(local.minimum_rank_at_precision(usize::MAX), 3);
    assert_eq!(
        local.minimum_operator_error(0),
        PadicOperatorError::PrimePower { prime, exponent: 0 }
    );
    assert_eq!(
        local.minimum_operator_error(2),
        PadicOperatorError::PrimePower { prime, exponent: 2 }
    );
    assert_eq!(local.minimum_operator_error(3), PadicOperatorError::Zero);
}

fn digits(mut code: usize, q: usize, width: usize) -> Vec<i64> {
    (0..width)
        .map(|_| {
            let digit = (code % q) as i64;
            code /= q;
            digit
        })
        .collect()
}

fn encode(values: impl IntoIterator<Item = i64>, q: usize) -> usize {
    let mut place = 1;
    let mut code = 0;
    for value in values {
        code += value.rem_euclid(q as i64) as usize * place;
        place *= q;
    }
    code
}

// Independent global oracle when ambient rational rank is at most two.
// Any integral rational-rank-one matrix factors integrally: take a primitive
// integer column direction, so a Bezout combination of its coordinates is
// one and every column multiplier is integral. Reduce the two factors mod q.
// Conversely, every modular outer product lifts by choosing integer residues.
fn possible_rank_one(q: usize, rows: usize, columns: usize) -> Vec<bool> {
    let cardinality = q.pow((rows * columns) as u32);
    let mut possible = vec![false; cardinality];
    for left_code in 0..q.pow(rows as u32) {
        let left = digits(left_code, q, rows);
        for right_code in 0..q.pow(columns as u32) {
            let right = digits(right_code, q, columns);
            let outer = left.iter().flat_map(|&x| right.iter().map(move |&y| x * y));
            possible[encode(outer, q)] = true;
        }
    }
    possible
}

#[test]
fn exhaustive_global_ranks_agree_with_the_modular_outer_product_oracle() {
    for (q, columns) in [(2, 2), (3, 2), (4, 2), (6, 2), (2, 3), (3, 3), (4, 3)] {
        let q_exact = integer(q as i128);
        for (code, rank_one) in possible_rank_one(q, 2, columns).into_iter().enumerate() {
            let entries = digits(code, q, 2 * columns);
            let matrix = dense(2, columns, &entries);
            let mut b = budget();
            let form = matrix
                .smith_normal_form(SmithNormalFormLimits::default(), &mut b)
                .unwrap();
            let observed = form.minimum_congruent_rank(&q_exact, &mut b).unwrap();
            let expected = if code == 0 {
                0
            } else if rank_one {
                1
            } else {
                2
            };
            assert_eq!(
                observed, expected,
                "q={q}, columns={columns}, entries={entries:?}"
            );
        }
    }
}

// Generalization: the column lattice generated by an integral rank-r
// matrix is free abelian of rank r. A lattice basis gives an integral
// product X*Y, hence a sum of r integral outer products. Reduce both factors
// modulo q. The converse lifts a sum of modular outer products termwise.
fn possible_rank_two(q: usize, rank_one: &[bool], cells: usize) -> Vec<bool> {
    let outer: Vec<_> = rank_one
        .iter()
        .enumerate()
        .filter(|&(_, &possible)| possible)
        .map(|(code, _)| digits(code, q, cells))
        .collect();
    let mut rank_two = vec![false; rank_one.len()];
    for (i, left) in outer.iter().enumerate() {
        for right in &outer[i..] {
            let code = encode(left.iter().zip(right).map(|(&a, &b)| a + b), q);
            rank_two[code] = true;
        }
    }
    rank_two
}

#[test]
fn three_by_three_global_rank_agrees_with_outer_product_sums() {
    let limits = SmithNormalFormLimits::default();
    for q in [2, 3, 4] {
        let rank_one = possible_rank_one(q, 3, 3);
        let rank_two = possible_rank_two(q, &rank_one, 9);
        let q_exact = integer(q as i128);
        let check = |code| {
            let entries = digits(code, q, 9);
            let expected = if code == 0 {
                0
            } else if rank_one[code] {
                1
            } else if rank_two[code] {
                2
            } else {
                3
            };
            let mut b = budget();
            let form = dense(3, 3, &entries)
                .smith_normal_form(limits, &mut b)
                .unwrap();
            let observed = form.minimum_congruent_rank(&q_exact, &mut b).unwrap();
            assert_eq!(observed, expected, "q={q}, entries={entries:?}");
        };
        if q <= 3 {
            for code in 0..rank_one.len() {
                check(code);
            }
        } else {
            // Fixed diverse composite-ring sample plus a case whose
            // determinant is zero mod 4 but every integral lift has rank 3.
            for code in (0..rank_one.len()).step_by(967) {
                check(code);
            }
            let diagonal = [2, 0, 0, 0, 2, 0, 0, 0, 2];
            let diagonal = encode(diagonal, q);
            assert!(!rank_two[diagonal]);
            check(diagonal);
        }
    }
}

fn rank_two_rows(entries: &[i128], columns: usize) -> usize {
    if entries.iter().all(|&x| x == 0) {
        return 0;
    }
    for i in 0..columns {
        for j in i + 1..columns {
            if entries[i] * entries[columns + j] != entries[j] * entries[columns + i] {
                return 2;
            }
        }
    }
    1
}

#[test]
fn reconstruct_and_independently_check_both_dense_and_sparse_lifts() {
    let limits = SmithNormalFormLimits::default();
    let prime = PrimeField::new(3).unwrap();
    let mut state = 0x78edcba9_12345678_u64;
    let mut draw = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 32) % 13) as i64 - 6
    };
    for trial in 0..48 {
        let entries = [draw(), draw(), draw(), draw(), draw(), draw()];
        let u = dense(2, 3, &entries);
        let v = sparse(2, 3, &entries);
        let q = [2, 3, 4, 6, 9, 12][trial % 6];
        let q_exact = integer(q);
        let expected = if entries.iter().all(|&v| i128::from(v).rem_euclid(q) == 0) {
            0
        } else if possible_rank_one(q as usize, 2, 3)[encode(entries, q as usize)] {
            1
        } else {
            2
        };
        let mut b = budget();
        let form = u.smith_normal_form(limits, &mut b).unwrap();
        let witness = form.congruent_rank_witness();
        let expected_profile = form.padic_rank_profile(prime, &mut b).unwrap();
        for original in [(&u).into(), (&v).into()] {
            let lift =
                reconstruct_minimum_congruent_lift(original, witness, &q_exact, limits, &mut b)
                    .unwrap();
            let materialized: Vec<_> = lift
                .entries()
                .iter()
                .map(|x| x.try_to_i128().unwrap())
                .collect();
            assert_eq!((lift.shape(), lift.rank()), ((2, 3), expected));
            assert_eq!(rank_two_rows(&materialized, 3), expected);
            assert!(
                materialized
                    .iter()
                    .zip(entries)
                    .all(|(&x, y)| (x - i128::from(y)).rem_euclid(q) == 0)
            );
            assert_eq!(
                verify_padic_rank_profile(original, witness, prime, limits, &mut b).unwrap(),
                expected_profile
            );
        }
    }
}

#[test]
fn arbitrary_precision_modulus_and_output_are_not_narrowed() {
    let limits = SmithNormalFormLimits::default();
    let n = 1_i64 << 32;
    let entries = [n, 1, 0, n];
    let a = dense(2, 2, &entries);
    let mut b = budget();
    let q = integer(1_i128 << 64);
    let form = a.smith_normal_form(limits, &mut b).unwrap();
    assert_eq!(form.minimum_congruent_rank(&q, &mut b).unwrap(), 1);
    // Comparing factors below or equal to this wide modulus needs no
    // division scratch or allocation in the rank-only query.
    let mut no_scratch = BigIntBudget::new(BigIntLimits {
        max_bytes: 0,
        ..Default::default()
    });
    assert_eq!(form.minimum_congruent_rank(&q, &mut no_scratch).unwrap(), 1);
    assert_eq!(no_scratch.bytes_used(), 0);
    let lift = reconstruct_minimum_congruent_lift(
        (&a).into(),
        form.congruent_rank_witness(),
        &q,
        limits,
        &mut b,
    )
    .unwrap();
    let lifted: Vec<_> = lift
        .entries()
        .iter()
        .map(|v| v.try_to_i128().unwrap())
        .collect();
    assert_eq!(rank_two_rows(&lifted, 2), 1);
    assert!(
        lifted
            .iter()
            .zip(entries)
            .all(|(&x, y)| (x - i128::from(y)).rem_euclid(1_i128 << 64) == 0)
    );
    assert!(lifted.into_iter().any(|x| i64::try_from(x).is_err()));
    let p2 = PrimeField::new(2).unwrap();
    let profile = form.padic_rank_profile(p2, &mut b).unwrap();
    assert_eq!(profile.valuations(), &[0, 64]);
    assert_eq!(profile.minimum_rank_at_precision(64), 1);
    assert_eq!(profile.minimum_rank_at_precision(65), 2);
}

#[test]
fn malformed_or_wrong_problem_smith_witnesses_are_not_rank_results() {
    let limits = SmithNormalFormLimits::default();
    let a = dense(2, 2, &[2, 0, 0, 6]);
    // The same residues are not the same trusted integer matrix.
    let wrong = sparse(2, 2, &[2, 6, 0, 6]);
    let mut b = budget();
    let q = integer(6);
    let form = a.smith_normal_form(limits, &mut b).unwrap();
    let witness = form.congruent_rank_witness();
    assert_eq!(
        verify_minimum_congruent_rank((&a).into(), witness, &q, limits, &mut b).unwrap(),
        1
    );
    assert!(matches!(
        verify_minimum_congruent_rank((&wrong).into(), witness, &q, limits, &mut b),
        Err(CongruentRankError::Smith(_))
    ));
    let invalid = [SmithOperation::Swap {
        axis: SmithOperationAxis::Row,
        first: 0,
        second: 7,
    }];
    let malformed = CongruentRankWitness {
        operations: &invalid,
        ..witness
    };
    assert!(matches!(
        reconstruct_minimum_congruent_lift((&a).into(), malformed, &q, limits, &mut b),
        Err(CongruentRankError::Smith(_))
    ));
    let wrong_factors = [integer(2), integer(12)];
    let false_diagonal = CongruentRankWitness {
        invariant_factors: &wrong_factors,
        ..witness
    };
    assert!(matches!(
        verify_padic_rank_profile(
            (&a).into(),
            false_diagonal,
            PrimeField::new(2).unwrap(),
            limits,
            &mut b
        ),
        Err(CongruentRankError::Smith(_))
    ));
}

#[test]
fn zero_tails_invalid_moduli_and_shared_budgets_are_explicit() {
    let limits = SmithNormalFormLimits::default();
    let a = dense(2, 3, &[6, 6, 0, 12, 12, 0]);
    let mut b = budget();
    let form = a.smith_normal_form(limits, &mut b).unwrap();
    for invalid in [integer(0), integer(1), integer(-3)] {
        assert!(matches!(
            form.minimum_congruent_rank(&invalid, &mut b),
            Err(CongruentRankError::InvalidModulus)
        ));
    }
    let prime = PrimeField::new(3).unwrap();
    let profile = form.padic_rank_profile(prime, &mut b).unwrap();
    assert_eq!((profile.valuations(), profile.zero_tail()), (&[1][..], 1));
    assert_eq!(profile.minimum_rank_at_precision(1), 0);
    assert_eq!(profile.minimum_rank_at_precision(2), 1);
    assert_eq!(form.minimum_congruent_rank(&integer(6), &mut b).unwrap(), 0);
    let rank_error = |error| {
        matches!(
            error,
            CongruentRankError::Arithmetic(BigIntError::WorkLimit)
        )
    };
    assert!(rank_error(
        form.minimum_congruent_rank(
            &integer(3),
            &mut BigIntBudget::new(BigIntLimits {
                max_work: 0,
                ..Default::default()
            })
        )
        .unwrap_err()
    ));
    assert!(matches!(
        form.padic_rank_profile(
            prime,
            &mut BigIntBudget::new(BigIntLimits {
                max_bytes: 0,
                ..Default::default()
            })
        ),
        Err(CongruentRankError::Arithmetic(BigIntError::ByteLimit))
    ));
    assert!(matches!(
        form.minimum_congruent_rank(
            &integer(1_i128 << 65),
            &mut BigIntBudget::new(BigIntLimits {
                max_limbs: 1,
                ..Default::default()
            })
        ),
        Err(CongruentRankError::Arithmetic(BigIntError::LimbLimit))
    ));

    let q = integer(5);
    let mut only_rank = budget();
    let witness = form.congruent_rank_witness();
    assert_eq!(
        verify_minimum_congruent_rank((&a).into(), witness, &q, limits, &mut only_rank).unwrap(),
        1
    );
    let mut only_rank_capacity = BigIntBudget::new(BigIntLimits {
        max_bytes: only_rank.bytes_used(),
        ..Default::default()
    });
    assert!(matches!(
        reconstruct_minimum_congruent_lift(
            (&a).into(),
            witness,
            &q,
            limits,
            &mut only_rank_capacity
        ),
        Err(CongruentRankError::Arithmetic(BigIntError::ByteLimit))
    ));

    let zero = sparse(2, 3, &[0; 6]);
    let zero = zero.smith_normal_form(limits, &mut b).unwrap();
    let profile = zero.padic_rank_profile(prime, &mut b).unwrap();
    assert_eq!(
        (
            profile.valuations(),
            profile.zero_tail(),
            profile.reduction_rank()
        ),
        (&[][..], 2, 0)
    );
    assert_eq!(profile.minimum_operator_error(0), PadicOperatorError::Zero);
}

#[test]
fn near_u64_prime_and_minimum_signed_input_are_exact() {
    // gcd(entries)=1 and determinant is p = 2^64-59.
    let p = PrimeField::new(18_446_744_073_709_551_557).unwrap();
    let a = dense(2, 2, &[i64::MAX, 1, 57, 2]);
    let limits = SmithNormalFormLimits::default();
    let mut b = budget();
    let a = a.smith_normal_form(limits, &mut b).unwrap();
    let profile = a.padic_rank_profile(p, &mut b).unwrap();
    assert_eq!(profile.valuations(), &[0, 1]);
    assert_eq!(profile.reduction_rank(), 1);
    assert_eq!(profile.minimum_rank_at_precision(2), 2);

    let signed = dense(1, 1, &[i64::MIN]);
    let signed = signed.smith_normal_form(limits, &mut b).unwrap();
    let local = signed
        .padic_rank_profile(PrimeField::new(2).unwrap(), &mut b)
        .unwrap();
    assert_eq!(local.valuations(), &[63]);
    assert_eq!(local.minimum_rank_at_precision(63), 0);
    assert_eq!(local.minimum_rank_at_precision(64), 1);
}
