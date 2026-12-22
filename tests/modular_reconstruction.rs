//! Independent golden, exhaustive bounded-candidate, and determinant checks.

use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use tensor_geometry::explicit::{DenseTensor, Limits, PrimeField, PrimeFieldError, SparseTensor};
use tensor_geometry::modular_reconstruction::{
    DeterminantReconstructionError, DeterminantReconstructionLimits, ModularReconstruction,
    ReconstructionError,
};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 10_000_000,
        max_bytes: 8 * 1024 * 1024,
    })
}

fn int(value: i128, b: &mut BigIntBudget) -> BigInt {
    BigInt::from_i128(value, b).unwrap()
}

fn golden(key: &str) -> &'static str {
    include_str!("data/modular_reconstruction.txt")
        .lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(name, value)| (name == key).then_some(value))
        .unwrap()
}

fn golden_numbers(key: &str) -> Vec<u64> {
    golden(key).split(',').map(|x| x.parse().unwrap()).collect()
}

fn load(primes: &[u64], residues: &[u64], b: &mut BigIntBudget) -> ModularReconstruction {
    assert_eq!(primes.len(), residues.len());
    let mut out = ModularReconstruction::new(primes.len(), b).unwrap();
    for (&p, &r) in primes.iter().zip(residues) {
        out.add_congruence(p, r, b).unwrap();
    }
    out
}

#[test]
fn signed_and_rational_golden_values_use_moduli_beyond_u128() {
    let mut b = budget();
    let primes = golden_numbers("primes");
    let residues = golden_numbers("signed_residues");
    let out = load(&primes, &residues, &mut b);
    assert_eq!(
        out.modulus_product().to_decimal(&mut b).unwrap(),
        golden("modulus")
    );
    assert!(out.modulus_product().try_to_i128().is_none());
    assert_eq!(
        out.representative().to_decimal(&mut b).unwrap(),
        golden("signed_representative")
    );
    let want = BigInt::parse_decimal(golden("signed_value"), &mut b).unwrap();
    let bound = want.checked_clone(&mut b).unwrap().into_abs();
    let found = out.reconstruct_signed(&bound, &mut b).unwrap();
    assert_eq!(found, want);
    assert_eq!(found.to_decimal(&mut b).unwrap(), golden("signed_value"));
    assert!(out.matches_integer(&found, &mut b).unwrap());
    assert!(!out.matches_integer(&bound, &mut b).unwrap());

    let rational_residues = golden_numbers("rational_residues");
    let rational = load(&primes, &rational_residues, &mut b);
    assert_eq!(
        rational.representative().to_decimal(&mut b).unwrap(),
        golden("rational_representative")
    );
    // Both caps are close to u64::MAX, so 2ND also needs more than u128.
    let candidate = rational
        .reconstruct_rational(u64::MAX, u64::MAX, &mut b)
        .unwrap();
    let numerator: i128 = golden("rational_numerator").parse().unwrap();
    let denominator: u64 = golden("rational_denominator").parse().unwrap();
    assert_eq!(
        (candidate.numerator(), candidate.denominator()),
        (numerator, denominator)
    );
    assert!(
        rational
            .matches_rational(numerator, denominator, &mut b)
            .unwrap()
    );
    assert!(
        !rational
            .matches_rational(numerator + 1, denominator, &mut b)
            .unwrap()
    );
}

fn brute_rational(representative: i128, m: i128, n: u64, d: u64) -> Option<(i128, u64)> {
    let mut answer = None;
    for denominator in 1..=d {
        for numerator in -i128::from(n)..=i128::from(n) {
            let reduces = (2..=denominator).any(|k| {
                denominator.checked_rem(k) == Some(0)
                    && numerator.checked_rem(i128::from(k)) == Some(0)
            });
            if !reduces && (numerator - representative * i128::from(denominator)).rem_euclid(m) == 0
            {
                assert!(answer.is_none());
                answer = Some((numerator, denominator));
            }
        }
    }
    answer
}

#[test]
fn exhaustive_small_residue_systems_match_independent_bounded_enumeration() {
    let mut cases = 0;
    for primes in [
        &[7][..],
        &[3, 5],
        &[5, 7],
        &[7, 11],
        &[3, 5, 7],
        &[2, 3, 5, 7],
    ] {
        let m = primes.iter().product::<u64>();
        for x in 0..m {
            let mut b = budget();
            let mut out = ModularReconstruction::new(primes.len(), &mut b).unwrap();
            for &p in primes {
                out.add_prime(PrimeField::new(p).unwrap(), x % p, &mut b)
                    .unwrap();
            }
            assert_eq!(out.representative().try_to_u64(), Some(x));
            for n in 0..=7 {
                for d in 1..=6 {
                    let actual = out.reconstruct_rational(n, d, &mut b);
                    if 2 * n * d >= m {
                        assert_eq!(actual, Err(ReconstructionError::InsufficientModulus));
                    } else if let Some((num, den)) =
                        brute_rational(i128::from(x), i128::from(m), n, d)
                    {
                        let found = actual.unwrap();
                        assert_eq!((found.numerator(), found.denominator()), (num, den));
                    } else {
                        assert_eq!(actual, Err(ReconstructionError::NoBoundedCandidate));
                    }
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 21_552);
}

#[test]
fn invalid_budget_exhausted_and_ambiguous_requests_are_distinct() {
    let mut b = budget();
    let mut out = ModularReconstruction::new(2, &mut b).unwrap();
    out.add_congruence(5, 3, &mut b).unwrap();
    assert_eq!(
        out.add_congruence(9, 1, &mut b),
        Err(ReconstructionError::Field(PrimeFieldError::NotPrime(9)))
    );
    assert_eq!(
        out.add_congruence(7, 7, &mut b),
        Err(ReconstructionError::NoncanonicalResidue {
            modulus: 7,
            residue: 7
        })
    );
    assert_eq!(
        out.add_congruence(5, 3, &mut b),
        Err(ReconstructionError::DuplicatePrime(5))
    );
    let mut no_work = BigIntBudget::new(BigIntLimits {
        max_work: 0,
        ..BigIntLimits::default()
    });
    assert_eq!(
        out.add_congruence(2, 1, &mut no_work),
        Err(ReconstructionError::Arithmetic(BigIntError::WorkLimit))
    );
    let mut no_bytes = BigIntBudget::new(BigIntLimits {
        max_bytes: 0,
        ..BigIntLimits::default()
    });
    assert_eq!(
        out.add_prime(PrimeField::new(2).unwrap(), 1, &mut no_bytes),
        Err(ReconstructionError::Arithmetic(BigIntError::ByteLimit))
    );
    assert_eq!(out.modulus_product().try_to_u64(), Some(5));
    assert_eq!(out.representative().try_to_u64(), Some(3));
    assert_eq!(out.congruences().len(), 1);
    out.add_congruence(2, 1, &mut b).unwrap();
    assert_eq!(
        out.add_congruence(7, 3, &mut b),
        Err(ReconstructionError::CongruenceLimit(2))
    );
    assert_eq!(out.congruences().len(), 2);
    assert_eq!(
        out.reconstruct_signed(&int(-1, &mut b), &mut b),
        Err(ReconstructionError::InvalidBound)
    );
    assert_eq!(
        out.reconstruct_signed(&int(5, &mut b), &mut b),
        Err(ReconstructionError::InsufficientModulus)
    );
    assert_eq!(
        out.reconstruct_signed(&int(2, &mut b), &mut b),
        Err(ReconstructionError::NoBoundedCandidate)
    );
    assert_eq!(
        out.reconstruct_signed(&int(3, &mut b), &mut b)
            .unwrap()
            .try_to_i128(),
        Some(3)
    );
    assert_eq!(
        out.reconstruct_rational(1, 5, &mut b),
        Err(ReconstructionError::InsufficientModulus)
    );
    assert_eq!(
        out.reconstruct_rational(1, 0, &mut b),
        Err(ReconstructionError::InvalidBound)
    );
    assert_eq!(
        out.matches_rational(3, 0, &mut b),
        Err(ReconstructionError::InvalidBound)
    );
    assert!(!out.matches_rational(3, 5, &mut b).unwrap());
}

#[test]
fn certified_determinant_matches_large_signed_golden_and_replays_each_prime() {
    let mut b = budget();
    let primes: Vec<_> = golden_numbers("primes")
        .into_iter()
        .map(|p| PrimeField::new(p).unwrap())
        .collect();
    let n = i64::MAX;
    let input = DenseTensor::new(&[3, 3], &[0, n, 0, n, 0, 0, 0, 0, n], Limits::default()).unwrap();
    let dense = input.flatten(&[true, false], Limits::default()).unwrap();
    let sparse = input
        .to_sparse(Limits::default())
        .unwrap()
        .flatten(&[true, false], Limits::default())
        .unwrap();
    let l = DeterminantReconstructionLimits::default();
    let exact = dense.determinant_reconstructed(&primes, l, &mut b).unwrap();
    assert_eq!(
        exact.determinant().to_decimal(&mut b).unwrap(),
        golden("determinant")
    );
    assert!(exact.determinant().try_to_i128().is_none());
    assert_eq!(
        exact.magnitude_bound().to_decimal(&mut b).unwrap(),
        golden("determinant").trim_start_matches('-')
    );
    assert_eq!(
        exact
            .modular()
            .congruences()
            .iter()
            .map(|r| r.residue())
            .collect::<Vec<_>>(),
        golden_numbers("det_residues")
    );
    assert!(
        exact
            .modular()
            .matches_integer(exact.determinant(), &mut b)
            .unwrap()
    );
    assert_eq!(
        sparse
            .determinant_reconstructed(&primes, l, &mut b)
            .unwrap(),
        exact
    );
    assert_eq!(
        dense.determinant_reconstructed(&primes[..3], l, &mut b),
        Err(DeterminantReconstructionError::Reconstruction(
            ReconstructionError::InsufficientModulus
        ))
    );
    let cap = DeterminantReconstructionLimits { max_primes: 3, ..l };
    assert_eq!(
        dense.determinant_reconstructed(&primes, cap, &mut b),
        Err(DeterminantReconstructionError::Reconstruction(
            ReconstructionError::CongruenceLimit(3)
        ))
    );
}

#[test]
fn determinant_requires_no_primes_for_proved_zero_row_and_never_uses_duplicate() {
    let mut b = budget();
    let p = PrimeField::new(5).unwrap();
    let t = SparseTensor::new(&[50_000, 50_000], &[([0, 0], 7)], Limits::default()).unwrap();
    let thin = t.flatten(&[true, false], Limits::default()).unwrap();
    let l = DeterminantReconstructionLimits {
        max_primes: 0,
        ..DeterminantReconstructionLimits::default()
    };
    let exact = thin.determinant_reconstructed(&[], l, &mut b).unwrap();
    assert!(exact.determinant().is_zero());
    assert!(exact.magnitude_bound().is_zero());
    assert!(exact.modular().congruences().is_empty());

    let dense = DenseTensor::new(&[2, 2], &[3, 1, 1, 3], Limits::default())
        .unwrap()
        .flatten(&[true, false], Limits::default())
        .unwrap();
    assert_eq!(
        dense.determinant_reconstructed(
            &[p, p],
            DeterminantReconstructionLimits::default(),
            &mut b
        ),
        Err(DeterminantReconstructionError::Reconstruction(
            ReconstructionError::DuplicatePrime(5)
        ))
    );
}

#[test]
fn determinant_matches_exhaustive_small_integer_formula_even_with_zero_residues() {
    use tensor_geometry::explicit::{Error, MatrixInvariantError, Resource};
    let fields = [2, 3, 5, 7].map(|p| PrimeField::new(p).unwrap());
    let limits = Limits::default();
    let mut b = budget();
    for code in 0_i64..81 {
        let values = [1, 3, 9, 27].map(|power| (code / power) % 3 - 1);
        let tensor = DenseTensor::new(&[2, 2], &values, limits).unwrap();
        let dense = tensor.flatten(&[true, false], limits).unwrap();
        let sparse = tensor
            .to_sparse(limits)
            .unwrap()
            .flatten(&[true, false], limits)
            .unwrap();
        let expected = i128::from(values[0]) * i128::from(values[3])
            - i128::from(values[1]) * i128::from(values[2]);
        let result = dense
            .determinant_reconstructed(&fields, Default::default(), &mut b)
            .unwrap();
        assert_eq!(result.determinant().try_to_i128(), Some(expected));
        assert_eq!(
            sparse.determinant_reconstructed(&fields, Default::default(), &mut b),
            Ok(result)
        );
    }

    let matrix = DenseTensor::new(&[2, 2], &[2, 0, 0, 1], limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let result = matrix
        .determinant_reconstructed(&fields, Default::default(), &mut b)
        .unwrap();
    assert_eq!(result.determinant().try_to_i128(), Some(2));
    assert_eq!(result.modular().congruences()[0].residue(), 0);
    let tiny = DeterminantReconstructionLimits {
        per_prime: Limits {
            max_entries: 2,
            ..limits
        },
        ..Default::default()
    };
    assert_eq!(
        matrix.determinant_reconstructed(&fields, tiny, &mut b),
        Err(DeterminantReconstructionError::Matrix {
            prime: 2,
            error: MatrixInvariantError::Explicit(Error::LimitExceeded(Resource::Entries)),
        })
    );
}
