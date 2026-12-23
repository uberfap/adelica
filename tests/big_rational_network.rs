use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntError, BigIntLimits},
    einsum::{EinsumError, EinsumNetwork, EinsumParseLimits},
    explicit::{
        ContractionError, ContractionSide, Error, Limits, LinearValue, Resource,
        big_rational_tensor::{
            BigRationalDenseTensor, BigRationalSparseTensor, BigRationalTensorError,
        },
        rational_tensor::RationalSparseTensor,
    },
    network_execute::{
        BigRationalNetworkError, DenseNetworkLimits, DenseNetworkOrder, LabeledBigRationalTensor,
        SparseNetworkLimits, SparseNetworkOrder, execute_big_rational_dense_network,
        execute_big_rational_sparse_network,
    },
    network_plan::{NetworkIndex, NetworkPair, NetworkPlanError},
};

fn generous() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 150_000_000,
        max_bytes: 64 * 1024 * 1024,
    })
}

fn q(n: i128, d: i128, budget: &mut BigIntBudget) -> BigRational {
    BigRational::from_i128(n, d, budget).unwrap()
}

fn parse(text: &str, budget: &mut BigIntBudget) -> BigRational {
    let (n, d) = text.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, budget).unwrap()
}

fn parts(value: &BigRational, expected: &str) {
    let (n, d) = expected.split_once('/').unwrap();
    assert_eq!(
        value.to_decimal_parts(&mut generous()).unwrap(),
        (n.to_owned(), d.to_owned())
    );
}

fn dense(shape: &[usize], parts_txt: &[&str], budget: &mut BigIntBudget) -> BigRationalDenseTensor {
    let values = parts_txt
        .iter()
        .map(|x| parse(x, budget))
        .collect::<Vec<_>>();
    BigRationalDenseTensor::new(shape, &values, Limits::default(), budget).unwrap()
}

#[test]
fn sparse_storage_conversion_permutation_and_missing_coordinates() {
    let l = Limits::default();
    let b = &mut generous();
    let wide = "1606938044258990275541962092341162602522202993782792835301376/7";
    let sparse = BigRationalSparseTensor::new(
        &[2, 3],
        &[([1, 2], parse(wide, b)), ([0, 1], q(-2, 3, b))],
        l,
        b,
    )
    .unwrap();
    assert_eq!(
        sparse.entries().iter().map(|x| x.0).collect::<Vec<_>>(),
        [1, 5]
    );
    assert!(sparse.get(&[0, 0]).unwrap().is_none());
    parts(sparse.get(&[1, 2]).unwrap().unwrap(), wide);
    assert!(matches!(
        sparse.get(&[2, 0]),
        Err(Error::CoordinateOutOfRange { axis: 0, .. })
    ));
    let dense = sparse.to_dense(l, b).unwrap();
    assert!(dense.get(&[0, 0]).unwrap().is_zero());
    assert_eq!(dense.to_sparse(l, b).unwrap(), sparse);
    let s = sparse.permute_axes(&[1, 0], l, b).unwrap();
    assert_eq!(s.shape().extents(), &[3, 2]);
    assert_eq!(s.entries().iter().map(|x| x.0).collect::<Vec<_>>(), [2, 5]);
    assert_eq!(
        dense.permute_axes(&[1, 0], l, b).unwrap(),
        s.to_dense(l, b).unwrap()
    );
    assert_eq!(
        sparse.permute_axes(&[1, 1], l, b),
        Err(BigRationalTensorError::Storage(Error::DuplicateAxis(1)))
    );
    let fixed = RationalSparseTensor::new(
        &[2, 3],
        &[([1, 1], LinearValue::from_ratio(i128::MIN, 7).unwrap())],
        l,
    )
    .unwrap();
    let lifted = BigRationalSparseTensor::from_fixed(&fixed, l, b).unwrap();
    parts(
        lifted.get(&[1, 1]).unwrap().unwrap(),
        "-170141183460469231731687303715884105728/7",
    );

    assert_eq!(
        BigRationalSparseTensor::new(&[2], &[([0], q(1, 1, b)), ([0], q(-1, 1, b))], l, b),
        Err(BigRationalTensorError::Storage(Error::DuplicateCoordinate(
            0
        )))
    );
    assert_eq!(
        BigRationalSparseTensor::new(&[2], &[([0], q(0, 1, b))], l, b),
        Err(BigRationalTensorError::Storage(Error::ExplicitZero(0)))
    );
    assert_eq!(
        BigRationalSparseTensor::new(&[2], &[([2], q(1, 1, b))], l, b),
        Err(BigRationalTensorError::Storage(
            Error::CoordinateOutOfRange {
                axis: 0,
                value: 2,
                extent: 2
            }
        ))
    );
    assert_eq!(
        BigRationalSparseTensor::new(&[0], &[] as &[([usize; 1], BigRational)], l, b),
        Err(BigRationalTensorError::Storage(Error::ZeroExtent(0)))
    );
    assert_eq!(
        BigRationalSparseTensor::new(&[usize::MAX, 2], &[] as &[([usize; 2], BigRational)], l, b),
        Err(BigRationalTensorError::Storage(Error::ShapeOverflow))
    );
}

#[test]
fn sparse_pair_matches_independent_existing_wide_matrix_oracle() {
    let l = Limits::default();
    let mut count = 0;
    for line in include_str!("fixtures/big_rational_oracle.txt")
        .lines()
        .filter(|x| x.starts_with("t "))
    {
        let w = line.split_whitespace().collect::<Vec<_>>();
        let mut b = generous();
        let a = dense(&[2, 3], &w[1..7], &mut b)
            .to_sparse(l, &mut b)
            .unwrap();
        let c = dense(&[3, 2], &w[7..13], &mut b)
            .to_sparse(l, &mut b)
            .unwrap();
        let result = a.contract(&c, &[(1, 0)], l, &mut b).unwrap();
        let result = result.to_dense(l, &mut b).unwrap();
        for (value, expected) in result.entries().iter().zip(&w[13..]) {
            parts(value, expected);
        }
        count += 1;
    }
    assert_eq!(count, 40);
}

#[test]
fn sparse_joins_are_nondensifying_with_preflight_and_unmatched_limb_admission() {
    let l = Limits::default();
    let b = &mut generous();
    let n = 20_000usize;
    let a = BigRationalSparseTensor::new(&[n, 2], &[([n - 1, 1], q(2, 3, b))], l, b).unwrap();
    let c = BigRationalSparseTensor::new(&[2, n], &[([1, n - 1], q(3, 5, b))], l, b).unwrap();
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
        .execute_big_rational_sparse(&[&a, &c], SparseNetworkOrder::Greedy, small, b)
        .unwrap();
    assert_eq!(result.tensor.shape().volume(), 400_000_000);
    assert_eq!(result.tensor.entries()[0].0, 399_999_999);
    parts(&result.tensor.entries()[0].1, "2/5");
    assert_eq!(result.multiplied_pairs, 1);
    assert_eq!(
        result.tensor.to_dense(l, b),
        Err(BigRationalTensorError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );

    let a2 = BigRationalSparseTensor::new(
        &[n, 2],
        &[([n - 1, 1], q(2, 3, b)), ([0, 0], q(99, 7, b))],
        l,
        b,
    )
    .unwrap();
    let result2 = eq
        .execute_big_rational_sparse(&[&a2, &c], SparseNetworkOrder::Greedy, small, b)
        .unwrap();
    assert_eq!(result2.tensor, result.tensor);
    assert_eq!(result2.arithmetic_work, result.arithmetic_work);
    assert_eq!(
        result2.arithmetic_requested_bytes,
        result.arithmetic_requested_bytes
    );
    assert_eq!(result2.multiplied_pairs, 1);

    let huge = BigRationalSparseTensor::new(
        &[n, 2],
        &[(
            [0, 0],
            parse("340282366920938463463374607431768211456/1", b),
        )],
        l,
        b,
    )
    .unwrap();
    let empty =
        BigRationalSparseTensor::new(&[2, n], &[] as &[([usize; 2], BigRational)], l, b).unwrap();
    let tight = &mut BigIntBudget::new(BigIntLimits {
        max_limbs: 4,
        ..BigIntLimits::default()
    });
    assert_eq!(
        huge.contract(&c, &[(1, 0)], l, tight),
        Err(BigRationalTensorError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(
        huge.contract(&empty, &[(1, 0)], l, tight),
        Err(BigRationalTensorError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(tight.work_used(), 0);
    assert!(matches!(
        eq.execute_big_rational_sparse(&[&huge, &c], SparseNetworkOrder::Greedy, small, tight),
        Err(EinsumError::BigRationalExecution(
            BigRationalNetworkError::InputAdmission {
                tensor: 0,
                error: BigRationalTensorError::Arithmetic(BigIntError::LimbLimit)
            }
        ))
    ));
    let out = a.contract(&empty, &[(1, 0)], l, b).unwrap();
    assert_eq!(out.shape().volume(), 400_000_000);
    assert!(out.entries().is_empty());

    let a = dense(&[4, 1], &["1/2"; 4], b).to_sparse(l, b).unwrap();
    let c = dense(&[1, 4], &["1/3"; 4], b).to_sparse(l, b).unwrap();
    let mut budget = generous();
    assert_eq!(
        a.contract(
            &c,
            &[(1, 0)],
            Limits {
                max_entries: 15,
                ..l
            },
            &mut budget
        ),
        Err(BigRationalTensorError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
    assert_eq!(budget.work_used(), 0);
    assert_eq!(budget.bytes_used(), 0);

    let max = BigRationalSparseTensor::new(&[usize::MAX], &[([usize::MAX - 1], q(4, 7, b))], l, b)
        .unwrap();
    let scalar = BigRationalSparseTensor::new(&[], &[([], q(7, 2, b))], l, b).unwrap();
    let out = max.contract(&scalar, &[], l, b).unwrap();
    assert_eq!(out.shape().volume(), usize::MAX);
    assert_eq!(out.entries()[0].0, usize::MAX - 1);
    parts(&out.entries()[0].1, "2/1");
}

#[test]
fn cancellation_and_order_sensitive_intermediate_limits_match_dense() {
    let l = Limits::default();
    let b = &mut generous();
    let wide = "1606938044258990275541962092341162602522202993782792835301376/3";
    let opposite = "-1606938044258990275541962092341162602522202993782792835301376/3";
    let a = dense(&[2], &[wide, opposite], b).to_sparse(l, b).unwrap();
    let c = dense(&[2], &["3/1", "3/1"], b).to_sparse(l, b).unwrap();
    let out = a.contract(&c, &[(0, 0)], l, b).unwrap();
    assert_eq!(out.shape().extents(), &[]);
    assert!(out.get(&[]).unwrap().is_none());
    assert!(out.entries().is_empty());
    assert!(out.to_dense(l, b).unwrap().entries()[0].is_zero());
    let m = "340282366920938463463374607431768211455/1";
    let a = dense(&[3], &[m, "1/1", "-1/1"], b);
    let c = dense(&[3], &["1/1"; 3], b);
    let cap = BigIntLimits {
        max_limbs: 4,
        ..BigIntLimits::default()
    };
    let tight = &mut BigIntBudget::new(cap);
    assert_eq!(
        a.contract(&c, &[(0, 0)], l, tight),
        Err(BigRationalTensorError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(
        a.to_sparse(l, b).unwrap().contract(
            &c.to_sparse(l, b).unwrap(),
            &[(0, 0)],
            l,
            &mut BigIntBudget::new(cap)
        ),
        Err(BigRationalTensorError::Arithmetic(BigIntError::LimbLimit))
    );
    let a = dense(&[3], &[m, "-1/1", "1/1"], b);
    let d = a
        .contract(&c, &[(0, 0)], l, &mut BigIntBudget::new(cap))
        .unwrap();
    let s = a
        .to_sparse(l, b)
        .unwrap()
        .contract(
            &c.to_sparse(l, b).unwrap(),
            &[(0, 0)],
            l,
            &mut BigIntBudget::new(cap),
        )
        .unwrap();
    parts(d.get(&[]).unwrap(), m);
    assert_eq!(s.to_dense(l, b).unwrap(), d);
    assert_eq!(
        a.to_sparse(l, b)
            .unwrap()
            .contract(&c.to_sparse(l, b).unwrap(), &[(0, 0), (0, 0)], l, b),
        Err(BigRationalTensorError::Contraction(
            ContractionError::DuplicateAxis {
                side: ContractionSide::Left,
                axis: 0
            }
        ))
    );
}

#[test]
fn wide_networks_match_independent_fraction_oracle_under_two_orders() {
    let l = Limits::default();
    let eq = EinsumNetwork::parse(
        "ij,jk,kl->li",
        &[&[2, 3], &[3, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let plan = eq.plan(Default::default()).unwrap();
    let alternative = [
        NetworkPair { left: 1, right: 2 },
        NetworkPair { left: 0, right: 3 },
    ];
    let mut count = 0;
    for line in include_str!("fixtures/big_rational_network_oracle.txt")
        .lines()
        .filter(|x| !x.starts_with('#'))
    {
        let w = line.split_whitespace().collect::<Vec<_>>();
        let mut b = generous();
        let a = dense(&[2, 3], &w[0..6], &mut b);
        let c = dense(&[3, 2], &w[6..12], &mut b);
        let d = dense(&[2, 2], &w[12..16], &mut b);
        let sa = a.to_sparse(l, &mut b).unwrap();
        let sc = c.to_sparse(l, &mut b).unwrap();
        let sd = d.to_sparse(l, &mut b).unwrap();
        for order in [
            DenseNetworkOrder::Plan(&plan),
            DenseNetworkOrder::Schedule(&alternative),
        ] {
            let before = (b.work_used(), b.bytes_used());
            let dense = eq
                .execute_big_rational_dense(
                    &[&a, &c, &d],
                    order,
                    DenseNetworkLimits::default(),
                    &mut b,
                )
                .unwrap();
            assert_eq!(dense.arithmetic_work, b.work_used() - before.0);
            assert_eq!(dense.arithmetic_requested_bytes, b.bytes_used() - before.1);
            assert_eq!(dense.multiplied_pairs, dense.plan.cost.multiplications);
            assert_eq!(dense.tensor.shape().extents(), &[2, 2]);
            for (value, expected) in dense.tensor.entries().iter().zip(&w[16..]) {
                parts(value, expected);
            }
            let before = (b.work_used(), b.bytes_used());
            let sparse = eq
                .execute_big_rational_sparse(
                    &[&sa, &sc, &sd],
                    order,
                    SparseNetworkLimits::default(),
                    &mut b,
                )
                .unwrap();
            assert_eq!(sparse.arithmetic_work, b.work_used() - before.0);
            assert_eq!(sparse.arithmetic_requested_bytes, b.bytes_used() - before.1);
            assert_eq!(sparse.tensor.to_dense(l, &mut b).unwrap(), dense.tensor);
            assert!(sparse.multiplied_pairs <= dense.multiplied_pairs);
        }
        count += 1;
    }
    assert_eq!(count, 64);
}

#[test]
fn network_exact_budget_metadata_and_plan_replay_errors() {
    let l = Limits::default();
    let b = &mut generous();
    let a = dense(&[2, 2], &["1/2", "2/3", "0/1", "1/5"], b);
    let c = dense(&[2, 2], &["2/7", "1/3", "1/11", "0/1"], b);
    let sa = a.to_sparse(l, b).unwrap();
    let sc = c.to_sparse(l, b).unwrap();
    let eq = EinsumNetwork::parse(
        "ij,jk->ki",
        &[&[2, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let mut budget = generous();
    let d = eq
        .execute_big_rational_dense(
            &[&a, &c],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
            &mut budget,
        )
        .unwrap();
    let mut budget = generous();
    let s = eq
        .execute_big_rational_sparse(
            &[&sa, &sc],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
            &mut budget,
        )
        .unwrap();
    assert_eq!(s.tensor.to_dense(l, b).unwrap(), d.tensor);
    let bindings = eq
        .operand_ids()
        .zip([&a, &c])
        .map(|(labels, tensor)| LabeledBigRationalTensor { labels, tensor })
        .collect::<Vec<_>>();
    let direct = execute_big_rational_dense_network(
        eq.indices(),
        &bindings,
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
        b,
    )
    .unwrap();
    assert_eq!(direct.tensor, d.tensor);
    let mut forged = d.plan.clone();
    forged.cost.additions += 1;
    assert!(matches!(
        eq.execute_big_rational_dense(
            &[&a, &c],
            DenseNetworkOrder::Plan(&forged),
            DenseNetworkLimits::default(),
            b
        ),
        Err(EinsumError::BigRationalExecution(
            BigRationalNetworkError::PlanMismatch
        ))
    ));
    assert_eq!(
        eq.execute_big_rational_dense(
            &[&a],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
            b
        )
        .unwrap_err(),
        EinsumError::ArityMismatch {
            expected: 2,
            actual: 1
        }
    );
    let wrong = dense(&[2, 3], &["1/1"; 6], b);
    assert!(matches!(
        eq.execute_big_rational_dense(
            &[&a, &wrong],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
            b
        ),
        Err(EinsumError::BigRationalExecution(
            BigRationalNetworkError::AxisExtentMismatch {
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
        execute_big_rational_dense_network(
            &indices,
            &[LabeledBigRationalTensor {
                labels: &[0],
                tensor: &a
            }],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
            b
        ),
        Err(BigRationalNetworkError::AxisCountMismatch { tensor: 0, .. })
    ));
    assert_eq!(
        execute_big_rational_sparse_network(
            &[],
            &[],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
            b
        )
        .unwrap_err(),
        BigRationalNetworkError::Planning(NetworkPlanError::EmptyNetwork)
    );
    assert_eq!(
        eq.execute_big_rational_dense(
            &[&a, &c],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits {
                max_scalar_operations: 11,
                ..Default::default()
            },
            b
        )
        .unwrap_err(),
        BigRationalNetworkError::ScalarOperationLimit {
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
    let ad = BigIntLimits {
        max_work: d.arithmetic_work,
        max_bytes: d.arithmetic_requested_bytes,
        max_limbs: 128,
    };
    let as_ = BigIntLimits {
        max_work: s.arithmetic_work,
        max_bytes: s.arithmetic_requested_bytes,
        max_limbs: 128,
    };
    assert_eq!(
        eq.execute_big_rational_dense(
            &[&a, &c],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits {
                execution: dl,
                ..Default::default()
            },
            &mut BigIntBudget::new(ad)
        )
        .unwrap(),
        d
    );
    assert_eq!(
        eq.execute_big_rational_sparse(
            &[&sa, &sc],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits {
                execution: sl,
                ..Default::default()
            },
            &mut BigIntBudget::new(as_)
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
            eq.execute_big_rational_dense(
                &[&a, &c],
                DenseNetworkOrder::Greedy,
                DenseNetworkLimits {
                    execution: cap,
                    ..Default::default()
                },
                &mut BigIntBudget::new(ad)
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
            eq.execute_big_rational_sparse(
                &[&sa, &sc],
                SparseNetworkOrder::Greedy,
                SparseNetworkLimits {
                    execution: cap,
                    ..Default::default()
                },
                &mut BigIntBudget::new(as_)
            )
            .is_err()
        );
    }
    for cap in [
        BigIntLimits {
            max_work: ad.max_work - 1,
            ..ad
        },
        BigIntLimits {
            max_bytes: ad.max_bytes - 1,
            ..ad
        },
    ] {
        assert!(
            eq.execute_big_rational_dense(
                &[&a, &c],
                DenseNetworkOrder::Greedy,
                DenseNetworkLimits {
                    execution: dl,
                    ..Default::default()
                },
                &mut BigIntBudget::new(cap)
            )
            .is_err()
        );
    }
    for cap in [
        BigIntLimits {
            max_work: as_.max_work - 1,
            ..as_
        },
        BigIntLimits {
            max_bytes: as_.max_bytes - 1,
            ..as_
        },
    ] {
        assert!(
            eq.execute_big_rational_sparse(
                &[&sa, &sc],
                SparseNetworkOrder::Greedy,
                SparseNetworkLimits {
                    execution: sl,
                    ..Default::default()
                },
                &mut BigIntBudget::new(cap)
            )
            .is_err()
        );
    }

    let one = EinsumNetwork::parse("ij->ji", &[&[2, 2]], EinsumParseLimits::default()).unwrap();
    let result = one
        .execute_big_rational_dense(
            &[&a],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
            b,
        )
        .unwrap();
    assert_eq!(result.multiplied_pairs, 0);
    assert!(result.arithmetic_work > 0);
    assert_eq!(result.tensor, a.permute_axes(&[1, 0], l, b).unwrap());
    let result = one
        .execute_big_rational_sparse(
            &[&sa],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
            b,
        )
        .unwrap();
    assert_eq!(result.tensor, sa.permute_axes(&[1, 0], l, b).unwrap());
    assert!(matches!(
        one.execute_big_rational_sparse(
            &[&sa],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
            &mut BigIntBudget::new(BigIntLimits { max_work: 0, ..as_ })
        ),
        Err(EinsumError::BigRationalExecution(
            BigRationalNetworkError::Reorder(BigRationalTensorError::Arithmetic(
                BigIntError::WorkLimit
            ))
        ))
    ));
}
