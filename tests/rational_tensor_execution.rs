use tensor_geometry::{
    einsum::{EinsumError, EinsumNetwork, EinsumParseLimits},
    explicit::{
        ContractionError, ContractionSide, DenseTensor, Error, Field, Limits, LinearSystem,
        LinearValue, Resource, SparseTensor,
        rational_tensor::{RationalDenseTensor, RationalSparseTensor},
    },
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, LabeledRationalTensor, RationalNetworkError,
        SparseNetworkLimits, SparseNetworkOrder, execute_rational_dense_network,
        execute_rational_sparse_network,
    },
    network_plan::{NetworkIndex, NetworkPair, NetworkPlanError},
};

fn q(n: i128, d: i128) -> LinearValue {
    LinearValue::from_ratio(n, d).unwrap()
}

fn coordinates(shape: &[usize], mut flat: usize) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for (i, &extent) in shape.iter().enumerate().rev() {
        out[i] = flat % extent;
        flat /= extent;
    }
    out
}

fn flat(shape: &[usize], coordinates: impl IntoIterator<Item = usize>) -> usize {
    shape
        .iter()
        .zip(coordinates)
        .fold(0, |acc, (&extent, c)| acc * extent + c)
}

// Independent oracle: every input is an integer multiple of 1/12, so
// summing unnormalized integer products needs no rational operations.
fn oracle(
    ls: &[usize],
    left: &[i128],
    rs: &[usize],
    right: &[i128],
    pairs: &[(usize, usize)],
) -> (Vec<usize>, Vec<i128>) {
    let kept_left = (0..ls.len())
        .filter(|&i| !pairs.iter().any(|&(a, _)| a == i))
        .collect::<Vec<_>>();
    let kept_right = (0..rs.len())
        .filter(|&i| !pairs.iter().any(|&(_, b)| b == i))
        .collect::<Vec<_>>();
    let shape = kept_left
        .iter()
        .map(|&i| ls[i])
        .chain(kept_right.iter().map(|&i| rs[i]))
        .collect::<Vec<_>>();
    let mut out = vec![0; shape.iter().product()];
    for (i, &a) in left.iter().enumerate() {
        let c = coordinates(ls, i);
        for (j, &b) in right.iter().enumerate() {
            let d = coordinates(rs, j);
            if pairs.iter().all(|&(i, j)| c[i] == d[j]) {
                let idx = flat(
                    &shape,
                    kept_left
                        .iter()
                        .map(|&i| c[i])
                        .chain(kept_right.iter().map(|&j| d[j])),
                );
                out[idx] += a * b;
            }
        }
    }
    (shape, out)
}

fn scaled_equal(actual: &[LinearValue], expected: &[i128], denominator: i128) {
    assert_eq!(actual.len(), expected.len());
    for (&value, &numerator) in actual.iter().zip(expected) {
        assert_eq!(
            value.numerator() * denominator,
            numerator * value.denominator()
        );
        assert!(value.denominator() > 0);
        let mut a = value.numerator().unsigned_abs();
        let mut b = value.denominator() as u128;
        while b != 0 {
            (a, b) = (b, a % b);
        }
        assert_eq!(a, 1, "output not reduced");
    }
}

fn next_value(state: &mut u64) -> i128 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    i128::from((*state >> 32) % 17) - 8
}

#[test]
fn storage_is_checked_canonical_and_preserves_wide_integers() {
    let l = Limits::default();
    let vals = [q(2, 4), q(0, 7), q(-9, 6), q(i128::MIN, 1)];
    let d = RationalDenseTensor::new(&[2, 2], &vals, l).unwrap();
    let s = RationalSparseTensor::new(
        &[2, 2],
        &[([1, 1], vals[3]), ([0, 0], vals[0]), ([1, 0], vals[2])],
        l,
    )
    .unwrap();
    assert_eq!(
        s.entries(),
        &[(0, q(1, 2)), (2, q(-3, 2)), (3, q(i128::MIN, 1))]
    );
    assert_eq!(s.get(&[0, 1]), Ok(q(0, 1)));
    assert_eq!(s.to_dense(l).unwrap(), d);
    assert_eq!(d.to_sparse(l).unwrap(), s);
    let reversed = d.permute_axes(&[1, 0], l).unwrap();
    assert_eq!(reversed.entries(), &[vals[0], vals[2], vals[1], vals[3]]);
    assert_eq!(
        s.permute_axes(&[1, 0], l).unwrap().to_dense(l).unwrap(),
        reversed
    );
    assert_eq!(s.permute_axes(&[1, 1], l), Err(Error::DuplicateAxis(1)));
    assert_eq!(
        RationalSparseTensor::new(&[2], &[([0], vals[0]), ([0], vals[2])], l),
        Err(Error::DuplicateCoordinate(0))
    );
    assert_eq!(
        RationalSparseTensor::new(&[2], &[([0], vals[1])], l),
        Err(Error::ExplicitZero(0))
    );
    assert_eq!(
        RationalSparseTensor::new(&[2], &[([2], vals[0])], l),
        Err(Error::CoordinateOutOfRange {
            axis: 0,
            value: 2,
            extent: 2
        })
    );
    assert_eq!(
        RationalDenseTensor::new(&[0], &[], l),
        Err(Error::ZeroExtent(0))
    );
    assert_eq!(
        RationalDenseTensor::new(&[usize::MAX, 2], &[], l),
        Err(Error::ShapeOverflow)
    );
    assert_eq!(
        RationalDenseTensor::new(&[2], &[vals[0]], l),
        Err(Error::EntryCountMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert!(LinearValue::from_ratio(1, 0).is_none());
    assert!(LinearValue::from_ratio(1, -1).is_none());
    let signed = DenseTensor::new(&[3], &[i64::MIN, 0, i64::MAX], l).unwrap();
    let signed_sparse = SparseTensor::new(&[3], &[([0], i64::MIN), ([2], i64::MAX)], l).unwrap();
    let rational = RationalDenseTensor::from_signed(&signed, l).unwrap();
    assert_eq!(
        rational.entries(),
        &[
            q(i128::from(i64::MIN), 1),
            q(0, 1),
            q(i128::from(i64::MAX), 1)
        ]
    );
    assert_eq!(
        RationalSparseTensor::from_signed(&signed_sparse, l)
            .unwrap()
            .to_dense(l)
            .unwrap(),
        rational
    );
}

#[test]
fn dense_and_sparse_pairs_match_scaled_integer_oracle() {
    type Fixture<'a> = (&'a [usize], &'a [usize], &'a [(usize, usize)]);
    let fixtures: &[Fixture<'_>] = &[
        (&[2, 3], &[3, 4], &[(1, 0)]),
        (&[3, 2, 2], &[2, 4, 3], &[(0, 2), (2, 0)]),
        (&[3, 2, 2], &[2, 4, 3], &[(2, 0), (0, 2)]),
        (&[3, 2], &[2, 3], &[(0, 1), (1, 0)]),
        (&[], &[2, 2], &[]),
        (&[2, 1], &[3, 2], &[]),
        (&[], &[], &[]),
    ];
    let l = Limits::default();
    let mut seed = 0x8fad_017a;
    for &(ls, rs, pairs) in fixtures {
        for _ in 0..96 {
            let a = (0..ls.iter().product())
                .map(|_| next_value(&mut seed))
                .collect::<Vec<_>>();
            let b = (0..rs.iter().product())
                .map(|_| next_value(&mut seed))
                .collect::<Vec<_>>();
            let (shape, expected) = oracle(ls, &a, rs, &b, pairs);
            let d =
                RationalDenseTensor::new(ls, &a.iter().map(|&n| q(n, 12)).collect::<Vec<_>>(), l)
                    .unwrap();
            let e =
                RationalDenseTensor::new(rs, &b.iter().map(|&n| q(n, 12)).collect::<Vec<_>>(), l)
                    .unwrap();
            let result = d.contract(&e, pairs, l).unwrap();
            let sparse = d
                .to_sparse(l)
                .unwrap()
                .contract(&e.to_sparse(l).unwrap(), pairs, l)
                .unwrap();
            assert_eq!(result.shape().extents(), shape);
            scaled_equal(result.entries(), &expected, 144);
            assert_eq!(sparse.to_dense(l).unwrap(), result);
            assert!(sparse.entries().iter().all(|(_, v)| v.numerator() != 0));
        }
    }
}

#[test]
fn pair_errors_and_checked_intermediate_overflow_are_not_silent() {
    let l = Limits::default();
    let a = RationalDenseTensor::new(&[2, 2], &[q(1, 2); 4], l).unwrap();
    let b = RationalDenseTensor::new(&[2, 2], &[q(2, 3), q(1, 4), q(-2, 3), q(-1, 4)], l).unwrap();
    assert_eq!(
        a.contract(&b, &[(0, 0), (0, 1)], l),
        Err(ContractionError::DuplicateAxis {
            side: ContractionSide::Left,
            axis: 0
        })
    );
    let unmatched = RationalDenseTensor::new(&[3], &[q(1, 1); 3], l).unwrap();
    assert!(matches!(
        a.contract(&unmatched, &[(1, 0)], l),
        Err(ContractionError::ExtentMismatch { .. })
    ));
    assert_eq!(
        a.contract(&b, &[(1, 0)], l).unwrap().entries(),
        &[q(0, 1); 4]
    );
    let zero = a
        .to_sparse(l)
        .unwrap()
        .contract(&b.to_sparse(l).unwrap(), &[(1, 0)], l)
        .unwrap();
    assert!(zero.entries().is_empty());
    assert_eq!(zero.get(&[1, 1]), Ok(q(0, 1)));

    // Product cross-cancellation avoids overflow and supports i128::MIN.
    let product = |a, b| {
        RationalDenseTensor::new(&[], &[a], l).unwrap().contract(
            &RationalDenseTensor::new(&[], &[b], l).unwrap(),
            &[],
            l,
        )
    };
    assert_eq!(
        product(q(i128::MAX, 2), q(2, i128::MAX)).unwrap().entries(),
        &[q(1, 1)]
    );
    assert_eq!(
        product(q(i128::MIN, 1), q(1, 1)).unwrap().entries(),
        &[q(i128::MIN, 1)]
    );
    for (a, b) in [
        (q(i128::MAX, 1), q(2, 1)),
        (q(1, i128::MAX), q(1, i128::MAX - 1)),
    ] {
        assert_eq!(
            product(a, b),
            Err(ContractionError::Storage(Error::ArithmeticOverflow))
        );
        let a = RationalSparseTensor::new(&[], &[([], a)], l).unwrap();
        let b = RationalSparseTensor::new(&[], &[([], b)], l).unwrap();
        assert_eq!(
            a.contract(&b, &[], l),
            Err(ContractionError::Storage(Error::ArithmeticOverflow))
        );
    }

    // Final result fits, but the specified summation order overflows a prefix.
    let a = RationalDenseTensor::new(&[3], &[q(i128::MAX, 1), q(1, 1), q(-1, 1)], l).unwrap();
    let b = RationalDenseTensor::new(&[3], &[q(1, 1); 3], l).unwrap();
    assert_eq!(
        a.contract(&b, &[(0, 0)], l),
        Err(ContractionError::Storage(Error::ArithmeticOverflow))
    );
    assert_eq!(
        a.to_sparse(l)
            .unwrap()
            .contract(&b.to_sparse(l).unwrap(), &[(0, 0)], l),
        Err(ContractionError::Storage(Error::ArithmeticOverflow))
    );
    let reordered =
        RationalDenseTensor::new(&[3], &[q(i128::MAX, 1), q(-1, 1), q(1, 1)], l).unwrap();
    let dense = reordered.contract(&b, &[(0, 0)], l).unwrap();
    assert_eq!(dense.entries(), &[q(i128::MAX, 1)]);
    assert_eq!(
        reordered
            .to_sparse(l)
            .unwrap()
            .contract(&b.to_sparse(l).unwrap(), &[(0, 0)], l)
            .unwrap()
            .to_dense(l)
            .unwrap(),
        dense
    );
}

#[test]
fn network_orders_and_einsum_match_independent_scaled_sum() {
    let l = Limits::default();
    let eq = EinsumNetwork::parse(
        "ij,jk,kl,lm->mi",
        &[&[2, 3], &[3, 2], &[2, 2], &[2, 3]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let plan = eq.plan(Default::default()).unwrap();
    let alternative = [
        NetworkPair { left: 2, right: 3 },
        NetworkPair { left: 1, right: 4 },
        NetworkPair { left: 0, right: 5 },
    ];
    let mut seed = 0x4952_8311;
    for _ in 0..64 {
        let a: [i128; 6] = std::array::from_fn(|_| next_value(&mut seed));
        let b: [i128; 6] = std::array::from_fn(|_| next_value(&mut seed));
        let c: [i128; 4] = std::array::from_fn(|_| next_value(&mut seed));
        let d: [i128; 6] = std::array::from_fn(|_| next_value(&mut seed));
        let shapes: [&[usize]; 4] = [&[2, 3], &[3, 2], &[2, 2], &[2, 3]];
        let tensors = shapes
            .iter()
            .zip([a.as_slice(), b.as_slice(), c.as_slice(), d.as_slice()])
            .map(|(shape, values)| {
                RationalDenseTensor::new(
                    shape,
                    &values.iter().map(|&n| q(n, 12)).collect::<Vec<_>>(),
                    l,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let sparse = tensors
            .iter()
            .map(|x| x.to_sparse(l).unwrap())
            .collect::<Vec<_>>();
        let mut expected = [0; 6];
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..2 {
                    for r in 0..2 {
                        for m in 0..3 {
                            expected[m * 2 + i] +=
                                a[i * 3 + j] * b[j * 2 + k] * c[k * 2 + r] * d[r * 3 + m];
                        }
                    }
                }
            }
        }
        let dense_refs = tensors.iter().collect::<Vec<_>>();
        let sparse_refs = sparse.iter().collect::<Vec<_>>();
        for mode in [
            DenseNetworkOrder::Plan(&plan),
            DenseNetworkOrder::Schedule(&alternative),
        ] {
            let out = eq
                .execute_rational_dense(&dense_refs, mode, DenseNetworkLimits::default())
                .unwrap();
            assert_eq!(out.tensor.shape().extents(), &[3, 2]);
            scaled_equal(out.tensor.entries(), &expected, 12_i128.pow(4));
            assert_eq!(out.multiplied_pairs, out.plan.cost.multiplications);
            let sparse = eq
                .execute_rational_sparse(&sparse_refs, mode, SparseNetworkLimits::default())
                .unwrap();
            assert_eq!(sparse.tensor.to_dense(l).unwrap(), out.tensor);
            assert!(sparse.multiplied_pairs <= out.multiplied_pairs);
        }
    }
}

#[test]
fn sparse_join_is_non_densifying_and_capped_by_actual_matches() {
    let l = Limits::default();
    let n = 20_000usize;
    let a = RationalSparseTensor::new(&[n, 2], &[([n - 1, 1], q(2, 3))], l).unwrap();
    let b = RationalSparseTensor::new(&[2, n], &[([1, n - 1], q(3, 5))], l).unwrap();
    let eq = EinsumNetwork::parse(
        "ij,jk->ki",
        &[&[n, 2], &[2, n]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let small = SparseNetworkLimits {
        execution: Limits {
            max_entries: 2,
            ..l
        },
        ..Default::default()
    };
    let result = eq
        .execute_rational_sparse(&[&a, &b], SparseNetworkOrder::Greedy, small)
        .unwrap();
    assert_eq!(result.tensor.shape().volume(), 400_000_000);
    assert_eq!(result.tensor.entries(), &[(399_999_999, q(2, 5))]);
    assert_eq!(result.multiplied_pairs, 1);
    assert_eq!(
        result.tensor.to_dense(l),
        Err(Error::LimitExceeded(Resource::Entries))
    );
    let empty = RationalSparseTensor::new(&[n, 2], &[] as &[([usize; 2], LinearValue)], l).unwrap();
    let result = empty.contract(&b, &[(1, 0)], small.execution).unwrap();
    assert_eq!(result.shape().volume(), 400_000_000);
    assert!(result.entries().is_empty());

    let a = RationalDenseTensor::new(&[4, 1], &[q(1, 2); 4], l)
        .unwrap()
        .to_sparse(l)
        .unwrap();
    let b = RationalDenseTensor::new(&[1, 4], &[q(1, 3); 4], l)
        .unwrap()
        .to_sparse(l)
        .unwrap();
    assert_eq!(
        a.contract(
            &b,
            &[(1, 0)],
            Limits {
                max_entries: 15,
                ..l
            }
        ),
        Err(ContractionError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
}

#[test]
fn network_validation_and_cumulative_limits_include_binding_and_permutation() {
    let l = Limits::default();
    let x = RationalDenseTensor::new(&[2, 2], &[q(1, 3), q(2, 3), q(0, 1), q(1, 2)], l).unwrap();
    let y = RationalDenseTensor::new(&[2, 2], &[q(1, 2), q(0, 1), q(1, 4), q(1, 3)], l).unwrap();
    let eq = EinsumNetwork::parse(
        "ij,jk->ki",
        &[&[2, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let d = eq
        .execute_rational_dense(
            &[&x, &y],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
        )
        .unwrap();
    let sx = x.to_sparse(l).unwrap();
    let sy = y.to_sparse(l).unwrap();
    let s = eq
        .execute_rational_sparse(
            &[&sx, &sy],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
        )
        .unwrap();
    assert_eq!(s.tensor.to_dense(l).unwrap(), d.tensor);
    let bindings = eq
        .operand_ids()
        .zip([&x, &y])
        .map(|(labels, tensor)| LabeledRationalTensor { labels, tensor })
        .collect::<Vec<_>>();
    let direct = execute_rational_dense_network(
        eq.indices(),
        &bindings,
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(direct.tensor, d.tensor);
    let mut forged = d.plan.clone();
    forged.cost.additions += 1;
    assert!(matches!(
        eq.execute_rational_dense(
            &[&x, &y],
            DenseNetworkOrder::Plan(&forged),
            DenseNetworkLimits::default()
        ),
        Err(EinsumError::RationalExecution(
            RationalNetworkError::PlanMismatch
        ))
    ));
    assert_eq!(
        eq.execute_rational_dense(
            &[&x],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default()
        )
        .unwrap_err(),
        EinsumError::ArityMismatch {
            expected: 2,
            actual: 1
        }
    );
    let wrong = RationalDenseTensor::new(&[2, 3], &[q(1, 1); 6], l).unwrap();
    assert!(matches!(
        eq.execute_rational_dense(
            &[&x, &wrong],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default()
        ),
        Err(EinsumError::RationalExecution(
            RationalNetworkError::AxisExtentMismatch {
                tensor: 1,
                axis: 1,
                ..
            }
        ))
    ));
    let indices = [NetworkIndex {
        label: 0,
        cardinality: 2,
    }];
    assert!(matches!(
        execute_rational_dense_network(
            &indices,
            &[LabeledRationalTensor {
                labels: &[0],
                tensor: &x
            }],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default()
        ),
        Err(RationalNetworkError::AxisCountMismatch { tensor: 0, .. })
    ));
    assert_eq!(
        execute_rational_sparse_network(
            &[],
            &[],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default()
        )
        .unwrap_err(),
        RationalNetworkError::Planning(NetworkPlanError::EmptyNetwork)
    );
    assert_eq!(
        eq.execute_rational_dense(
            &[&x, &y],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits {
                max_scalar_operations: 11,
                ..Default::default()
            }
        )
        .unwrap_err(),
        RationalNetworkError::ScalarOperationLimit {
            limit: 11,
            required: Some(12)
        }
        .into()
    );

    let dl = Limits {
        max_work: d.execution_work,
        max_bytes: d.requested_bytes,
        ..l
    };
    let sl = Limits {
        max_work: s.execution_work,
        max_bytes: s.requested_bytes,
        ..l
    };
    assert_eq!(
        eq.execute_rational_dense(
            &[&x, &y],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits {
                execution: dl,
                ..Default::default()
            }
        )
        .unwrap(),
        d
    );
    assert_eq!(
        eq.execute_rational_sparse(
            &[&sx, &sy],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits {
                execution: sl,
                ..Default::default()
            }
        )
        .unwrap(),
        s
    );
    for cap in [
        Limits {
            max_work: dl.max_work - 1,
            ..dl
        },
        Limits {
            max_bytes: dl.max_bytes - 1,
            ..dl
        },
    ] {
        assert!(
            eq.execute_rational_dense(
                &[&x, &y],
                DenseNetworkOrder::Greedy,
                DenseNetworkLimits {
                    execution: cap,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    for cap in [
        Limits {
            max_work: sl.max_work - 1,
            ..sl
        },
        Limits {
            max_bytes: sl.max_bytes - 1,
            ..sl
        },
    ] {
        assert!(
            eq.execute_rational_sparse(
                &[&sx, &sy],
                SparseNetworkOrder::Greedy,
                SparseNetworkLimits {
                    execution: cap,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}

#[test]
fn exact_inverse_solver_and_scalar_network_replay() {
    let l = Limits::default();
    let signed = DenseTensor::new(&[2, 2], &[2, 1, 1, 2], l).unwrap();
    let matrix = signed.flatten(&[true, false], l).unwrap();
    let inverse = matrix.inverse(Field::Rational, l).unwrap();
    assert_eq!(inverse.entries(), &[q(2, 3), q(-1, 3), q(-1, 3), q(2, 3)]);
    let x = RationalDenseTensor::from_signed(&signed, l).unwrap();
    let y = RationalDenseTensor::new(&[2, 2], inverse.entries(), l).unwrap();
    let identity = x.contract(&y, &[(1, 0)], l).unwrap();
    assert_eq!(identity.entries(), &[q(1, 1), q(0, 1), q(0, 1), q(1, 1)]);
    assert_eq!(
        x.to_sparse(l)
            .unwrap()
            .contract(&y.to_sparse(l).unwrap(), &[(1, 0)], l)
            .unwrap()
            .to_dense(l)
            .unwrap(),
        identity
    );
    let LinearSystem::Consistent(solution) = matrix.solve(&[1, 0], Field::Rational, l).unwrap()
    else {
        panic!("invertible")
    };
    assert_eq!(solution.particular(), &[q(2, 3), q(-1, 3)]);
    let v = RationalDenseTensor::new(&[2], solution.particular(), l).unwrap();
    let result = x.contract(&v, &[(1, 0)], l).unwrap();
    assert_eq!(result.entries(), &[q(1, 1), q(0, 1)]);
    let scalar = RationalDenseTensor::new(&[], &[q(7, 3)], l).unwrap();
    let equation = EinsumNetwork::parse("->", &[&[]], EinsumParseLimits::default()).unwrap();
    let dense = equation
        .execute_rational_dense(
            &[&scalar],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
        )
        .unwrap();
    assert_eq!(dense.tensor, scalar);
    assert_eq!(dense.multiplied_pairs, 0);
    let sparse = scalar.to_sparse(l).unwrap();
    let output = equation
        .execute_rational_sparse(
            &[&sparse],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
        )
        .unwrap();
    assert_eq!(output.tensor, sparse);
    assert_eq!(output.multiplied_pairs, 0);
}
