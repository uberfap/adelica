use tensor_geometry::{
    einsum::{EinsumError, EinsumNetwork, EinsumParseLimits},
    explicit::{
        ContractionError, ContractionSide, DenseTensor, Error, Limits, PrimeField, Resource,
        SparseTensor,
        prime_tensor::{PrimeDenseTensor, PrimeSparseTensor, PrimeTensorError},
    },
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, LabeledPrimeTensor, PrimeNetworkError,
        SparseNetworkLimits, SparseNetworkOrder, execute_prime_dense_network,
        execute_prime_sparse_network,
    },
    network_plan::{NetworkIndex, NetworkPair, NetworkPlanError},
};

const LARGE_PRIME: u64 = 18_446_744_073_709_551_557;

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
        .fold(0, |acc, (&extent, value)| acc * extent + value)
}
fn add(a: u64, b: u64, p: u64) -> u64 {
    // Overflow-free residue addition without the production u128 remainder.
    if a >= p - b { a - (p - b) } else { a + b }
}
fn multiply(mut a: u64, mut b: u64, p: u64) -> u64 {
    // Independent double-and-add product testing full-width inputs, not the
    // implementation's u128 multiplication and remainder.
    let mut out = 0;
    while b != 0 {
        if b & 1 != 0 {
            out = add(out, a, p);
        }
        b >>= 1;
        a = add(a, a, p);
    }
    out
}
fn oracle(
    ls: &[usize],
    left: &[u64],
    rs: &[usize],
    right: &[u64],
    pairs: &[(usize, usize)],
    p: u64,
) -> (Vec<usize>, Vec<u64>) {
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
                out[idx] = add(out[idx], multiply(a, b, p), p);
            }
        }
    }
    (shape, out)
}

#[test]
fn isolated_storage_validation_and_full_width_residues() {
    let p = PrimeField::new(LARGE_PRIME).unwrap();
    let l = Limits::default();
    let dense = PrimeDenseTensor::new(p, &[2, 2], &[0, p.modulus() - 1, 1, 0], l).unwrap();
    let sparse =
        PrimeSparseTensor::new(p, &[2, 2], &[([1, 0], 1), ([0, 1], p.modulus() - 1)], l).unwrap();
    assert_eq!(dense.field(), p);
    assert_eq!(sparse.entries(), &[(1, p.modulus() - 1), (2, 1)]);
    assert_eq!(dense.get(&[0, 1]).unwrap(), p.modulus() - 1);
    assert_eq!(sparse.get(&[1, 1]).unwrap(), 0);
    assert_eq!(dense.to_sparse(l).unwrap(), sparse);
    assert_eq!(sparse.to_dense(l).unwrap(), dense);
    let reversed = dense.permute_axes(&[1, 0], l).unwrap();
    assert_eq!(reversed.entries(), &[0, 1, p.modulus() - 1, 0]);
    assert_eq!(
        sparse.permute_axes(&[1, 0], l).unwrap(),
        reversed.to_sparse(l).unwrap()
    );
    assert_eq!(
        PrimeDenseTensor::new(p, &[], &[p.modulus()], l),
        Err(PrimeTensorError::NoncanonicalResidue {
            offset: 0,
            value: p.modulus(),
            modulus: p.modulus()
        })
    );
    assert_eq!(
        PrimeSparseTensor::new(p, &[2], &[([0], p.modulus())], l),
        Err(PrimeTensorError::NoncanonicalResidue {
            offset: 0,
            value: p.modulus(),
            modulus: p.modulus()
        })
    );
    assert_eq!(
        PrimeSparseTensor::new(p, &[2], &[([0], 1), ([0], 2)], l),
        Err(Error::DuplicateCoordinate(0).into())
    );
    assert_eq!(
        PrimeSparseTensor::new(p, &[2], &[([0], 0)], l),
        Err(Error::ExplicitZero(0).into())
    );
    assert_eq!(
        PrimeSparseTensor::new(p, &[2], &[([2], 1)], l),
        Err(Error::CoordinateOutOfRange {
            axis: 0,
            value: 2,
            extent: 2
        }
        .into())
    );
    assert_eq!(
        PrimeDenseTensor::new(p, &[0], &[], l),
        Err(Error::ZeroExtent(0).into())
    );
    assert_eq!(
        PrimeDenseTensor::new(p, &[usize::MAX, 2], &[], l),
        Err(Error::ShapeOverflow.into())
    );
    assert_eq!(
        PrimeDenseTensor::new(p, &[2], &[1], l),
        Err(Error::EntryCountMismatch {
            expected: 2,
            actual: 1
        }
        .into())
    );
    assert_eq!(
        sparse.permute_axes(&[1, 1], l),
        Err(Error::DuplicateAxis(1))
    );
    assert_eq!(
        dense.get(&[0]),
        Err(Error::OrderMismatch {
            expected: 2,
            actual: 1
        })
    );

    let q = PrimeField::new(5).unwrap();
    let signed = DenseTensor::new(&[4], &[5, -3, i64::MIN, 0], l).unwrap();
    let signed_sparse =
        SparseTensor::new(&[4], &[([0], 5), ([1], -3), ([2], i64::MIN)], l).unwrap();
    let d = PrimeDenseTensor::from_signed(q, &signed, l).unwrap();
    let s = PrimeSparseTensor::from_signed(q, &signed_sparse, l).unwrap();
    assert_eq!(d.entries(), &[0, 2, 2, 0]);
    assert_eq!(s.entries(), &[(1, 2), (2, 2)]);
    assert_eq!(s.to_dense(l).unwrap(), d);
    assert_eq!(signed.entries(), &[5, -3, i64::MIN, 0]);
}

#[test]
fn independently_match_pair_contractions_for_seeded_shapes_and_all_fields() {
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
    let mut state = 0x9d16_b52f_8123_c719_u64;
    for modulus in [2, 3, 7, 257, LARGE_PRIME] {
        let p = PrimeField::new(modulus).unwrap();
        for &(ls, rs, pairs) in fixtures {
            for _ in 0..24 {
                let mut next = |shape: &[usize]| -> Vec<u64> {
                    (0..shape.iter().product::<usize>())
                        .map(|i| {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            if state & 3 == 0 {
                                0
                            } else if i & 3 == 1 {
                                modulus - 1
                            } else {
                                state % modulus
                            }
                        })
                        .collect()
                };
                let a = next(ls);
                let b = next(rs);
                let left = PrimeDenseTensor::new(p, ls, &a, l).unwrap();
                let right = PrimeDenseTensor::new(p, rs, &b, l).unwrap();
                let (shape, expected) = oracle(ls, &a, rs, &b, pairs, modulus);
                let d = left.contract(&right, pairs, l).unwrap();
                let s = left
                    .to_sparse(l)
                    .unwrap()
                    .contract(&right.to_sparse(l).unwrap(), pairs, l)
                    .unwrap();
                assert_eq!(d.shape().extents(), shape);
                assert_eq!(d.entries(), expected);
                assert_eq!(s.to_dense(l).unwrap(), d);
                assert!(s.entries().iter().all(|&(_, v)| v > 0 && v < modulus));
            }
        }
    }
}

#[test]
fn field_mismatch_pair_axis_and_cancellation_errors_are_exact() {
    let p = PrimeField::new(7).unwrap();
    let q = PrimeField::new(5).unwrap();
    let l = Limits::default();
    let a = PrimeDenseTensor::new(p, &[2, 2], &[1, 1, 1, 1], l).unwrap();
    let b = PrimeDenseTensor::new(p, &[2, 2], &[1, 2, 6, 5], l).unwrap();
    let different = PrimeDenseTensor::new(q, &[2, 2], &[1, 1, 1, 1], l).unwrap();
    assert_eq!(
        a.contract(&different, &[(1, 0)], l),
        Err(PrimeTensorError::FieldMismatch { left: p, right: q })
    );
    assert_eq!(
        a.contract(&b, &[(0, 0), (0, 1)], l),
        Err(ContractionError::DuplicateAxis {
            side: ContractionSide::Left,
            axis: 0
        }
        .into())
    );
    assert_eq!(
        a.contract(&b, &[(2, 0)], l),
        Err(ContractionError::AxisOutOfRange {
            side: ContractionSide::Left,
            axis: 2,
            order: 2
        }
        .into())
    );
    let unequal = PrimeDenseTensor::new(p, &[3], &[1; 3], l).unwrap();
    assert_eq!(
        a.contract(&unequal, &[(1, 0)], l),
        Err(ContractionError::ExtentMismatch {
            left_axis: 1,
            right_axis: 0,
            left_extent: 2,
            right_extent: 3
        }
        .into())
    );
    let result = a.contract(&b, &[(1, 0)], l).unwrap();
    assert_eq!(result.entries(), &[0, 0, 0, 0]);
    let result = a
        .to_sparse(l)
        .unwrap()
        .contract(&b.to_sparse(l).unwrap(), &[(1, 0)], l)
        .unwrap();
    assert!(result.entries().is_empty());
    assert_eq!(result.shape().extents(), &[2, 2]);
    assert_eq!(result.get(&[1, 1]), Ok(0));
    let huge = PrimeField::new(LARGE_PRIME).unwrap();
    let near = PrimeDenseTensor::new(huge, &[8], &[LARGE_PRIME - 1; 8], l).unwrap();
    assert_eq!(near.contract(&near, &[(0, 0)], l).unwrap().entries(), &[8]);
}

#[test]
fn network_einsum_written_order_and_plan_replay_match_an_independent_sum() {
    let l = Limits::default();
    let p = PrimeField::new(LARGE_PRIME).unwrap();
    let (a, b, c) = (
        [LARGE_PRIME - 1, 2, 5, 0, 3, 4],
        [4, 0, 1, LARGE_PRIME - 2, 2, 5],
        [2, 4, 3, 6],
    );
    let x = PrimeDenseTensor::new(p, &[2, 3], &a, l).unwrap();
    let y = PrimeDenseTensor::new(p, &[3, 2], &b, l).unwrap();
    let z = PrimeDenseTensor::new(p, &[2, 2], &c, l).unwrap();
    let eq = EinsumNetwork::parse(
        "ij,jk,kl->li",
        &[&[2, 3], &[3, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let mut expected = [0; 4];
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..2 {
                for l in 0..2 {
                    let term = multiply(
                        multiply(a[i * 3 + j], b[j * 2 + k], LARGE_PRIME),
                        c[k * 2 + l],
                        LARGE_PRIME,
                    );
                    expected[l * 2 + i] = add(expected[l * 2 + i], term, LARGE_PRIME);
                }
            }
        }
    }
    let bindings = eq
        .operand_ids()
        .zip([&x, &y, &z])
        .map(|(labels, tensor)| LabeledPrimeTensor { labels, tensor })
        .collect::<Vec<_>>();
    let plan = eq.plan(Default::default()).unwrap();
    let explicit = [
        NetworkPair { left: 1, right: 2 },
        NetworkPair { left: 0, right: 3 },
    ];
    let direct = execute_prime_dense_network(
        eq.indices(),
        &bindings,
        DenseNetworkOrder::Schedule(&explicit),
        DenseNetworkLimits::default(),
    )
    .unwrap();
    let dense = eq
        .execute_prime_dense(
            &[&x, &y, &z],
            DenseNetworkOrder::Plan(&plan),
            DenseNetworkLimits::default(),
        )
        .unwrap();
    assert_eq!(eq.output_labels().collect::<Vec<_>>(), ['l', 'i']);
    assert_eq!(direct.tensor.entries(), expected);
    assert_eq!(dense.tensor.entries(), expected);
    assert_eq!(dense.multiplied_pairs, dense.plan.cost.multiplications);
    let (a, b, c) = (
        x.to_sparse(l).unwrap(),
        y.to_sparse(l).unwrap(),
        z.to_sparse(l).unwrap(),
    );
    let sparse = eq
        .execute_prime_sparse(
            &[&a, &b, &c],
            SparseNetworkOrder::Schedule(&explicit),
            SparseNetworkLimits::default(),
        )
        .unwrap();
    assert_eq!(sparse.tensor.to_dense(l).unwrap(), dense.tensor);
    assert!(sparse.multiplied_pairs <= direct.multiplied_pairs);
    let mut forged = plan;
    forged.cost.additions += 1;
    assert!(matches!(
        eq.execute_prime_dense(
            &[&x, &y, &z],
            DenseNetworkOrder::Plan(&forged),
            DenseNetworkLimits::default()
        ),
        Err(EinsumError::PrimeExecution(PrimeNetworkError::PlanMismatch))
    ));
    assert!(matches!(
        eq.execute_prime_sparse(
            &[&a, &b, &c],
            SparseNetworkOrder::Plan(&forged),
            SparseNetworkLimits::default()
        ),
        Err(EinsumError::PrimeExecution(PrimeNetworkError::PlanMismatch))
    ));
}

#[test]
fn sparse_join_does_not_allocate_ambient_product_and_obeys_actual_limits() {
    let p = PrimeField::new(17).unwrap();
    let l = Limits::default();
    // 400M ambient output positions fit both common offset widths, while
    // one actual joined product easily satisfies a two-entry storage cap.
    let n = 20_000usize;
    let a = PrimeSparseTensor::new(p, &[n, 2], &[([n - 1, 1], 6)], l).unwrap();
    let b = PrimeSparseTensor::new(p, &[2, n], &[([1, n - 1], 5)], l).unwrap();
    let e = EinsumNetwork::parse(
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
    let result = e
        .execute_prime_sparse(&[&a, &b], SparseNetworkOrder::Greedy, small)
        .unwrap();
    assert_eq!(result.tensor.shape().volume(), 400_000_000);
    assert_eq!(result.tensor.entries(), &[(399_999_999, 13)]);
    assert_eq!(result.multiplied_pairs, 1);
    assert_eq!(
        result.tensor.to_dense(l),
        Err(Error::LimitExceeded(Resource::Entries))
    );

    let c = PrimeSparseTensor::new(
        p,
        &[4, 1],
        &[([0, 0], 1), ([1, 0], 1), ([2, 0], 1), ([3, 0], 1)],
        l,
    )
    .unwrap();
    let d = PrimeSparseTensor::new(
        p,
        &[1, 4],
        &[([0, 0], 1), ([0, 1], 1), ([0, 2], 1), ([0, 3], 1)],
        l,
    )
    .unwrap();
    assert_eq!(
        c.contract(
            &d,
            &[(1, 0)],
            Limits {
                max_entries: 15,
                ..l
            }
        ),
        Err(PrimeTensorError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
}

#[test]
fn network_validation_and_cumulative_limits_include_einsum_binding() {
    let p = PrimeField::new(3).unwrap();
    let q = PrimeField::new(5).unwrap();
    let l = Limits::default();
    let x = PrimeDenseTensor::new(p, &[2, 2], &[1, 2, 0, 1], l).unwrap();
    let y = PrimeDenseTensor::new(p, &[2, 2], &[1, 0, 2, 1], l).unwrap();
    let z = PrimeDenseTensor::new(q, &[2, 2], &[1, 1, 1, 1], l).unwrap();
    let eq = EinsumNetwork::parse(
        "ij,jk->ki",
        &[&[2, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )
    .unwrap();
    let dense = eq
        .execute_prime_dense(
            &[&x, &y],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default(),
        )
        .unwrap();
    let sparse_x = x.to_sparse(l).unwrap();
    let sparse_y = y.to_sparse(l).unwrap();
    let sparse_z = z.to_sparse(l).unwrap();
    let sparse = eq
        .execute_prime_sparse(
            &[&sparse_x, &sparse_y],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default(),
        )
        .unwrap();
    assert!(
        matches!(eq.execute_prime_dense(&[&x,&z],DenseNetworkOrder::Greedy,DenseNetworkLimits::default()),Err(EinsumError::PrimeExecution(PrimeNetworkError::FieldMismatch{tensor:1,expected,actual})) if expected==p&&actual==q)
    );
    assert!(matches!(
        eq.execute_prime_sparse(
            &[&sparse_x, &sparse_z],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default()
        ),
        Err(EinsumError::PrimeExecution(
            PrimeNetworkError::FieldMismatch { tensor: 1, .. }
        ))
    ));
    assert_eq!(
        eq.execute_prime_dense(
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
    let wrong = PrimeDenseTensor::new(p, &[2, 3], &[1; 6], l).unwrap();
    assert!(matches!(
        eq.execute_prime_dense(
            &[&x, &wrong],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default()
        ),
        Err(EinsumError::PrimeExecution(
            PrimeNetworkError::AxisExtentMismatch {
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
    let invalid = [LabeledPrimeTensor {
        labels: &[0],
        tensor: &x,
    }];
    assert!(matches!(
        execute_prime_dense_network(
            &indices,
            &invalid,
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits::default()
        ),
        Err(PrimeNetworkError::AxisCountMismatch { tensor: 0, .. })
    ));
    assert_eq!(
        execute_prime_sparse_network(
            &[],
            &[],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits::default()
        )
        .unwrap_err(),
        PrimeNetworkError::Planning(NetworkPlanError::EmptyNetwork)
    );
    assert_eq!(
        eq.execute_prime_dense(
            &[&x, &y],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits {
                max_scalar_operations: 11,
                ..Default::default()
            }
        )
        .unwrap_err(),
        PrimeNetworkError::ScalarOperationLimit {
            limit: 11,
            required: Some(12)
        }
        .into()
    );

    let dbase = Limits {
        max_bytes: dense.requested_bytes,
        max_work: dense.execution_work,
        ..l
    };
    let sbase = Limits {
        max_bytes: sparse.requested_bytes,
        max_work: sparse.execution_work,
        ..l
    };
    assert_eq!(
        eq.execute_prime_dense(
            &[&x, &y],
            DenseNetworkOrder::Greedy,
            DenseNetworkLimits {
                execution: dbase,
                max_scalar_operations: 12,
                ..Default::default()
            }
        )
        .unwrap(),
        dense
    );
    assert_eq!(
        eq.execute_prime_sparse(
            &[&sparse_x, &sparse_y],
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits {
                execution: sbase,
                ..Default::default()
            }
        )
        .unwrap(),
        sparse
    );
    for cap in [
        Limits {
            max_work: dbase.max_work - 1,
            ..dbase
        },
        Limits {
            max_bytes: dbase.max_bytes - 1,
            ..dbase
        },
    ] {
        assert!(
            eq.execute_prime_dense(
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
            max_work: sbase.max_work - 1,
            ..sbase
        },
        Limits {
            max_bytes: sbase.max_bytes - 1,
            ..sbase
        },
    ] {
        assert!(
            eq.execute_prime_sparse(
                &[&sparse_x, &sparse_y],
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
fn seeded_disconnected_four_operand_schedules_match_explicit_coordinate_sum() {
    let limits = Limits::default();
    let shapes: &[&[usize]] = &[&[2, 3], &[3, 2], &[2, 3], &[]];
    let notation =
        EinsumNetwork::parse("ij,jk,kl,->li", shapes, EinsumParseLimits::default()).unwrap();
    // Execute the scalar with the rightmost matrix first, unlike the usual
    // left-to-right hand sum, and preserve the nonsquare written order.
    let pairs = [
        NetworkPair { left: 2, right: 3 },
        NetworkPair { left: 1, right: 4 },
        NetworkPair { left: 0, right: 5 },
    ];
    let mut random = 0xca78_1fba_2901_85d3_u64;
    for modulus in [2, 11, LARGE_PRIME] {
        let p = PrimeField::new(modulus).unwrap();
        for _ in 0..24 {
            let mut coefficient = || {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                if random & 3 == 0 { 0 } else { random % modulus }
            };
            let a = [(); 6].map(|_| coefficient());
            let b = [(); 6].map(|_| coefficient());
            let c = [(); 6].map(|_| coefficient());
            let scalar = [coefficient()];
            let mut expected = [0; 6];
            for i in 0..2 {
                for j in 0..3 {
                    for k in 0..2 {
                        for l in 0..3 {
                            let ab = multiply(a[i * 3 + j], b[j * 2 + k], modulus);
                            let cd = multiply(c[k * 3 + l], scalar[0], modulus);
                            expected[l * 2 + i] =
                                add(expected[l * 2 + i], multiply(ab, cd, modulus), modulus);
                        }
                    }
                }
            }
            let d = [a.as_slice(), b.as_slice(), c.as_slice(), scalar.as_slice()]
                .into_iter()
                .zip(shapes)
                .map(|(values, shape)| PrimeDenseTensor::new(p, shape, values, limits).unwrap())
                .collect::<Vec<_>>();
            let s = d
                .iter()
                .map(|t| t.to_sparse(limits).unwrap())
                .collect::<Vec<_>>();
            let rd = d.iter().collect::<Vec<_>>();
            let rs = s.iter().collect::<Vec<_>>();
            for order in [
                DenseNetworkOrder::Greedy,
                DenseNetworkOrder::Schedule(&pairs),
            ] {
                let dense = notation
                    .execute_prime_dense(&rd, order, DenseNetworkLimits::default())
                    .unwrap();
                let sparse = notation
                    .execute_prime_sparse(&rs, order, SparseNetworkLimits::default())
                    .unwrap();
                assert_eq!(dense.tensor.shape().extents(), &[3, 2]);
                assert_eq!(dense.tensor.entries(), &expected);
                assert_eq!(sparse.tensor.to_dense(limits).unwrap(), dense.tensor);
            }
        }
    }
}
