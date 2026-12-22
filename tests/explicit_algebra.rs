use tensor_geometry::explicit::{AlgebraError, DenseTensor, Error, Limits, Resource, SparseTensor};

#[test]
fn signed_elementwise_operations_agree_on_dense_and_canonical_coo() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[2, 3], &[1, 0, -2, 0, 3, -4], limits).unwrap();
    let b = DenseTensor::new(&[2, 3], &[-1, 5, 0, 0, 7, 4], limits).unwrap();
    let sa = a.to_sparse(limits).unwrap();
    let sb = b.to_sparse(limits).unwrap();

    let sums = sa.checked_add(&sb, limits).unwrap();
    assert_eq!(sums.entries(), &[(1, 5), (2, -2), (4, 10)]);
    for (dense, sparse, expected) in [
        (
            a.checked_add(&b, limits).unwrap(),
            sums,
            [0, 5, -2, 0, 10, 0],
        ),
        (
            a.checked_sub(&b, limits).unwrap(),
            sa.checked_sub(&sb, limits).unwrap(),
            [2, -5, -2, 0, -4, -8],
        ),
        (
            a.checked_hadamard(&b, limits).unwrap(),
            sa.checked_hadamard(&sb, limits).unwrap(),
            [-1, 0, 0, 0, 21, -16],
        ),
        (
            a.checked_scale(-2, limits).unwrap(),
            sa.checked_scale(-2, limits).unwrap(),
            [-2, 0, 4, 0, -6, 8],
        ),
    ] {
        assert_eq!(dense.shape().extents(), &[2, 3]);
        assert_eq!(dense.entries(), &expected);
        assert_eq!(sparse, dense.to_sparse(limits).unwrap());
    }
}

#[test]
fn shape_checks_do_not_confuse_equal_volume_with_equal_extents() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[1, 2, 3], &[1; 6], limits).unwrap();
    let b = DenseTensor::new(&[1, 3, 2], &[1; 6], limits).unwrap();
    let shape_error = AlgebraError::ExtentMismatch {
        axis: 1,
        left_extent: 2,
        right_extent: 3,
    };
    assert_eq!(a.checked_add(&b, limits), Err(shape_error));
    assert_eq!(a.checked_sub(&b, limits), Err(shape_error));
    assert_eq!(a.checked_hadamard(&b, limits), Err(shape_error));
    let sa = a.to_sparse(limits).unwrap();
    let sb = b.to_sparse(limits).unwrap();
    assert_eq!(sa.checked_add(&sb, limits), Err(shape_error));
    assert_eq!(sa.checked_sub(&sb, limits), Err(shape_error));
    assert_eq!(sa.checked_hadamard(&sb, limits), Err(shape_error));

    let scalar = DenseTensor::new(&[], &[1], limits).unwrap();
    let vector = DenseTensor::new(&[1], &[1], limits).unwrap();
    let order_error = AlgebraError::Storage(Error::OrderMismatch {
        expected: 0,
        actual: 1,
    });
    assert_eq!(scalar.checked_add(&vector, limits), Err(order_error));
    assert_eq!(
        scalar
            .to_sparse(limits)
            .unwrap()
            .checked_add(&vector.to_sparse(limits).unwrap(), limits),
        Err(order_error)
    );
}

#[test]
fn scalar_zero_and_minimum_integer_cancellation() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[], &[i64::MIN], limits).unwrap();
    let zero = a.checked_sub(&a, limits).unwrap();
    assert!(zero.shape().extents().is_empty());
    assert_eq!(zero.entries(), &[0]);
    assert_eq!(a.checked_scale(0, limits), Ok(zero));
    let sa = a.to_sparse(limits).unwrap();
    let zero = sa.checked_sub(&sa, limits).unwrap();
    assert!(zero.shape().extents().is_empty());
    assert!(zero.entries().is_empty());
    assert_eq!(sa.checked_scale(0, limits), Ok(zero));

    let extrema = DenseTensor::new(&[2], &[i64::MIN, i64::MAX], limits).unwrap();
    assert_eq!(extrema.checked_scale(1, limits).unwrap(), extrema);
    assert_eq!(
        extrema
            .checked_hadamard(&DenseTensor::new(&[2], &[0, 1], limits).unwrap(), limits)
            .unwrap()
            .entries(),
        &[0, i64::MAX]
    );
}

#[test]
fn overflow_identifies_coefficient_without_mutating_operands() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[2, 2], &[0, 1, i64::MAX, 2], limits).unwrap();
    let b = DenseTensor::new(&[2, 2], &[0, 1, 2, i64::MAX], limits).unwrap();
    let sa = a.to_sparse(limits).unwrap();
    let sb = b.to_sparse(limits).unwrap();
    let overflow = AlgebraError::CoefficientOverflow { offset: 2 };
    assert_eq!(a.checked_add(&b, limits), Err(overflow));
    assert_eq!(sa.checked_add(&sb, limits), Err(overflow));
    assert_eq!(a.checked_hadamard(&b, limits), Err(overflow));
    assert_eq!(sa.checked_hadamard(&sb, limits), Err(overflow));
    assert_eq!(a.checked_scale(2, limits), Err(overflow));
    assert_eq!(sa.checked_scale(2, limits), Err(overflow));

    let zero = DenseTensor::new(&[2], &[0, 0], limits).unwrap();
    let min = DenseTensor::new(&[2], &[0, i64::MIN], limits).unwrap();
    let overflow = AlgebraError::CoefficientOverflow { offset: 1 };
    assert_eq!(zero.checked_sub(&min, limits), Err(overflow));
    assert_eq!(min.checked_scale(-1, limits), Err(overflow));
    assert_eq!(
        zero.to_sparse(limits)
            .unwrap()
            .checked_sub(&min.to_sparse(limits).unwrap(), limits),
        Err(overflow)
    );
    assert_eq!(a.entries(), &[0, 1, i64::MAX, 2]);
    assert_eq!(sa.entries(), &[(1, 1), (2, i64::MAX), (3, 2)]);
}

#[test]
fn sparse_arithmetic_works_at_maximum_shape_volume() {
    let limits = Limits::default();
    let end = usize::MAX - 1;
    let a = SparseTensor::new(&[usize::MAX], &[([end], 2), ([0], 7)], limits).unwrap();
    let b = SparseTensor::new(&[usize::MAX], &[([1], i64::MAX), ([end], -2)], limits).unwrap();
    let result = a.checked_add(&b, limits).unwrap();
    assert_eq!(result.shape().volume(), usize::MAX);
    assert_eq!(result.entries(), &[(0, 7), (1, i64::MAX)]);
    assert_eq!(
        a.checked_hadamard(&b, limits).unwrap().entries(),
        &[(end, -4)]
    );
    assert_eq!(
        a.checked_scale(-1, limits).unwrap().entries(),
        &[(0, -7), (end, -2)]
    );

    let isolated = SparseTensor::new(&[usize::MAX], &[([2], i64::MAX)], limits).unwrap();
    assert!(
        b.checked_hadamard(&isolated, limits)
            .unwrap()
            .entries()
            .is_empty()
    );
}

#[test]
fn resource_limits_are_checked_and_sparse_cancellation_uses_final_size() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[2, 2], &[1, 2, 3, 4], limits).unwrap();
    let sa = a.to_sparse(limits).unwrap();
    for (caps, resource) in [
        (
            Limits {
                max_order: 1,
                ..limits
            },
            Resource::Order,
        ),
        (
            Limits {
                max_entries: 3,
                ..limits
            },
            Resource::Entries,
        ),
        (
            Limits {
                max_bytes: 0,
                ..limits
            },
            Resource::Bytes,
        ),
        (
            Limits {
                max_work: 0,
                ..limits
            },
            Resource::Work,
        ),
    ] {
        let error = AlgebraError::Storage(Error::LimitExceeded(resource));
        assert_eq!(a.checked_add(&a, caps), Err(error));
        assert_eq!(sa.checked_add(&sa, caps), Err(error));
    }

    let no_entries = Limits {
        max_entries: 0,
        ..limits
    };
    assert!(
        sa.checked_scale(0, no_entries)
            .unwrap()
            .entries()
            .is_empty()
    );
    assert!(
        sa.checked_sub(&sa, no_entries)
            .unwrap()
            .entries()
            .is_empty()
    );

    let sb = DenseTensor::new(&[2, 2], &[1, 2, 3, 1], limits)
        .unwrap()
        .to_sparse(limits)
        .unwrap();
    assert_eq!(
        sa.checked_sub(
            &sb,
            Limits {
                max_entries: 1,
                ..limits
            }
        )
        .unwrap()
        .entries(),
        &[(3, 3)]
    );
    assert_eq!(
        sa.checked_sub(&sb, no_entries),
        Err(AlgebraError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );

    let many: Vec<_> = (0..100).map(|i| ([i], 1)).collect();
    let t = SparseTensor::new(&[512], &many, limits).unwrap();
    let tight_work = Limits {
        max_work: 500,
        ..limits
    };
    assert!(t.checked_sub(&t, tight_work).unwrap().entries().is_empty());
    assert_eq!(
        t.checked_add(&t, tight_work),
        Err(AlgebraError::Storage(Error::LimitExceeded(Resource::Work)))
    );
}

type DenseBinary = fn(&DenseTensor, &DenseTensor, Limits) -> Result<DenseTensor, AlgebraError>;
type SparseBinary = fn(&SparseTensor, &SparseTensor, Limits) -> Result<SparseTensor, AlgebraError>;
type ExactBinary = fn(i128, i128) -> i128;

fn oracle(values: impl IntoIterator<Item = i128>) -> Result<Vec<i64>, AlgebraError> {
    values
        .into_iter()
        .enumerate()
        .map(|(offset, x)| {
            i64::try_from(x).map_err(|_| AlgebraError::CoefficientOverflow { offset })
        })
        .collect()
}

fn compare(
    actual: Result<DenseTensor, AlgebraError>,
    sparse: Result<SparseTensor, AlgebraError>,
    expected: Result<Vec<i64>, AlgebraError>,
    extents: &[usize],
    limits: Limits,
) {
    match expected {
        Ok(expected) => {
            let actual = actual.unwrap();
            let sparse = sparse.unwrap();
            let offsets: Vec<_> = expected
                .iter()
                .copied()
                .enumerate()
                .filter(|x| x.1 != 0)
                .collect();
            assert_eq!(actual.shape().extents(), extents);
            assert_eq!(sparse.shape().extents(), extents);
            assert_eq!(actual.entries(), expected);
            assert_eq!(sparse.entries(), offsets);
            assert_eq!(actual, sparse.to_dense(limits).unwrap());
        }
        Err(error) => {
            assert_eq!(actual, Err(error));
            assert_eq!(sparse, Err(error));
        }
    }
}

#[test]
fn seeded_integer_oracle_covers_sparse_merges_and_extreme_coefficients() {
    let limits = Limits::default();
    let ops: [(DenseBinary, SparseBinary, ExactBinary); 3] = [
        (
            DenseTensor::checked_add,
            SparseTensor::checked_add,
            |a, b| a + b,
        ),
        (
            DenseTensor::checked_sub,
            SparseTensor::checked_sub,
            |a, b| a - b,
        ),
        (
            DenseTensor::checked_hadamard,
            SparseTensor::checked_hadamard,
            |a, b| a * b,
        ),
    ];
    let mut state = 0xedb2_179d_04df_d67a_u64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 32) as usize) % n
    };
    for trial in 0..256 {
        let dims: Vec<_> = (0..next(5)).map(|_| 1 + next(4)).collect();
        let n = dims.iter().product::<usize>();
        let values = [0, 0, 0, -1, 1, 2, -3, i64::MAX, i64::MIN];
        let k = if trial % 2 == 0 { 7 } else { values.len() };
        let mut sample = || (0..n).map(|_| values[next(k)]).collect::<Vec<_>>();
        let left = sample();
        let right = sample();
        let a = DenseTensor::new(&dims, &left, limits).unwrap();
        let b = DenseTensor::new(&dims, &right, limits).unwrap();
        let sa = a.to_sparse(limits).unwrap();
        let sb = b.to_sparse(limits).unwrap();
        for (dense_op, sparse_op, integer_op) in ops {
            let expected = oracle(
                left.iter()
                    .zip(&right)
                    .map(|(&l, &r)| integer_op(i128::from(l), i128::from(r))),
            );
            compare(
                dense_op(&a, &b, limits),
                sparse_op(&sa, &sb, limits),
                expected,
                &dims,
                limits,
            );
        }

        let factor = [0, 1, -1, 2, -3, i64::MIN][next(6)];
        let expected = oracle(left.iter().map(|&x| i128::from(x) * i128::from(factor)));
        compare(
            a.checked_scale(factor, limits),
            sa.checked_scale(factor, limits),
            expected,
            &dims,
            limits,
        );
    }
}
