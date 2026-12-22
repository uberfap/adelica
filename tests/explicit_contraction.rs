use tensor_geometry::explicit::{
    ContractionError, ContractionSide, DenseTensor, Error, Limits, Resource, SparseTensor,
};

fn coordinates(shape: &[usize]) -> Vec<Vec<usize>> {
    // Enumerate tuples directly; no mixed-radix encoding from the implementation.
    let mut tuples = vec![vec![]];
    for &extent in shape {
        let mut next = Vec::new();
        for prefix in &tuples {
            for digit in 0..extent {
                let mut tuple = prefix.clone();
                tuple.push(digit);
                next.push(tuple);
            }
        }
        tuples = next;
    }
    tuples
}

fn oracle(a: &DenseTensor, b: &DenseTensor, pairs: &[(usize, usize)]) -> (Vec<usize>, Vec<i64>) {
    let l = a.shape().extents();
    let r = b.shape().extents();
    let la: Vec<_> = (0..l.len())
        .filter(|&axis| !pairs.iter().any(|p| p.0 == axis))
        .collect();
    let ra: Vec<_> = (0..r.len())
        .filter(|&axis| !pairs.iter().any(|p| p.1 == axis))
        .collect();
    let extents: Vec<_> = la
        .iter()
        .map(|&i| l[i])
        .chain(ra.iter().map(|&i| r[i]))
        .collect();
    let output = coordinates(&extents);
    let mut values = vec![0; output.len()];
    let right = coordinates(r);
    for (x, &u) in coordinates(l).iter().zip(a.entries()) {
        for (y, &v) in right.iter().zip(b.entries()) {
            if pairs.iter().all(|&(i, j)| x[i] == y[j]) {
                let key: Vec<_> = la
                    .iter()
                    .map(|&i| x[i])
                    .chain(ra.iter().map(|&i| y[i]))
                    .collect();
                values[output.iter().position(|c| *c == key).unwrap()] += u * v;
            }
        }
    }
    (extents, values)
}

fn both(a: &DenseTensor, b: &DenseTensor, pairs: &[(usize, usize)]) -> DenseTensor {
    let limits = Limits::default();
    let dense = a.contract(b, pairs, limits).unwrap();
    let sparse = a
        .to_sparse(limits)
        .unwrap()
        .contract(&b.to_sparse(limits).unwrap(), pairs, limits)
        .unwrap();
    assert_eq!(dense, sparse.to_dense(limits).unwrap());
    assert_eq!(sparse, dense.to_sparse(limits).unwrap());
    dense
}

#[test]
fn signed_matrix_multiplication_and_nonconsecutive_axes() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[2, 3], &[1, 2, 0, 0, -1, 3], limits).unwrap();
    let b = DenseTensor::new(&[3, 2], &[4, 0, 1, 5, 2, -1], limits).unwrap();
    let ab = both(&a, &b, &[(1, 0)]);
    assert_eq!(ab.shape().extents(), &[2, 2]);
    assert_eq!(ab.entries(), &[6, 10, 5, -8]);

    let a = DenseTensor::new(&[2, 2, 2], &[1, 0, 0, -2, 0, 3, 0, 0], limits).unwrap();
    let b = DenseTensor::new(&[2, 3, 2], &[7, 0, 0, 0, 0, 5, 4, 0, 0, 0, 0, -1], limits).unwrap();
    let ab = both(&a, &b, &[(2, 0), (0, 2)]);
    assert_eq!(ab.shape().extents(), &[2, 3]);
    assert_eq!(ab.entries(), &[7, 0, -3, -8, 0, 0]);
    assert_eq!(ab, both(&a, &b, &[(0, 2), (2, 0)]));
}

#[test]
fn scalar_outer_product_and_exact_cancellation() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[2], &[2, -1], limits).unwrap();
    let b = DenseTensor::new(&[2], &[3, 6], limits).unwrap();
    let outer = both(&a, &b, &[]);
    assert_eq!(outer.shape().extents(), &[2, 2]);
    assert_eq!(outer.entries(), &[6, 12, -3, -6]);
    let dot = both(&a, &b, &[(0, 0)]);
    assert!(dot.shape().extents().is_empty());
    assert_eq!(dot.entries(), &[0]);
    assert!(dot.to_sparse(limits).unwrap().entries().is_empty());

    let scalar = DenseTensor::new(&[], &[-2], limits).unwrap();
    assert_eq!(both(&scalar, &a, &[]).entries(), &[-4, 2]);
    assert_eq!(both(&a, &scalar, &[]).entries(), &[-4, 2]);
    assert_eq!(both(&scalar, &scalar, &[]).entries(), &[4]);
    assert_eq!(both(&dot, &a, &[]).entries(), &[0, 0]);
}

#[test]
fn wide_cancellation_succeeds_and_final_overflow_is_typed() {
    let limits = Limits::default();
    let m = i64::MAX;
    let a = DenseTensor::new(&[7], &[m, m, m, m, m, m, 1], limits).unwrap();
    let b = DenseTensor::new(&[7], &[m, m, m, -m, -m, -m, i64::MIN], limits).unwrap();
    assert_eq!(both(&a, &b, &[(0, 0)]).entries(), &[i64::MIN]);
    let b = DenseTensor::new(&[7], &[-m, -m, -m, m, m, m, m], limits).unwrap();
    assert_eq!(both(&a, &b, &[(0, 0)]).entries(), &[m]);
    let b = DenseTensor::new(&[7], &[1, 1, 1, 1, 1, 1, 1], limits).unwrap();
    let overflow = Err(ContractionError::Storage(Error::ArithmeticOverflow));
    assert_eq!(a.contract(&b, &[(0, 0)], limits), overflow);
    assert_eq!(
        a.to_sparse(limits)
            .unwrap()
            .contract(&b.to_sparse(limits).unwrap(), &[(0, 0)], limits),
        Err(ContractionError::Storage(Error::ArithmeticOverflow))
    );

    let min = DenseTensor::new(&[], &[i64::MIN], limits).unwrap();
    let neg = DenseTensor::new(&[], &[-1], limits).unwrap();
    assert_eq!(min.contract(&neg, &[], limits), overflow);
}

#[test]
fn validation_rejects_bad_pairs_and_overflowing_output_shape() {
    let limits = Limits::default();
    let x = DenseTensor::new(&[2, 2], &[0, 1, 1, 0], limits).unwrap();
    let y = DenseTensor::new(&[3], &[0, 0, 1], limits).unwrap();
    for (pair, side) in [
        ([(2, 0)], ContractionSide::Left),
        ([(0, usize::MAX)], ContractionSide::Right),
    ] {
        let axis = if side == ContractionSide::Left {
            pair[0].0
        } else {
            pair[0].1
        };
        assert_eq!(
            x.contract(&x, &pair, limits),
            Err(ContractionError::AxisOutOfRange {
                side,
                axis,
                order: 2
            })
        );
    }
    for (pairs, side) in [
        ([(1, 0), (1, 1)], ContractionSide::Left),
        ([(0, 1), (1, 1)], ContractionSide::Right),
    ] {
        assert_eq!(
            x.contract(&x, &pairs, limits),
            Err(ContractionError::DuplicateAxis { side, axis: 1 })
        );
    }
    assert_eq!(
        x.contract(&y, &[(0, 0)], limits),
        Err(ContractionError::ExtentMismatch {
            left_axis: 0,
            right_axis: 0,
            left_extent: 2,
            right_extent: 3,
        })
    );

    let saw = SparseTensor::new(&[usize::MAX], &[([0], 1)], limits).unwrap();
    let xs = x.to_sparse(limits).unwrap();
    assert_eq!(
        xs.contract(&saw, &[], limits),
        Err(ContractionError::Storage(Error::ShapeOverflow))
    );
}

#[test]
fn sparse_work_tracks_the_join_not_the_ambient_volume() {
    let limits = Limits::default();
    let large = usize::MAX / 4;
    let a = SparseTensor::new(&[large, 2], &[([large - 1, 1], -4)], limits).unwrap();
    let b = SparseTensor::new(&[2, 3], &[([1, 2], 5)], limits).unwrap();
    let out = a.contract(&b, &[(1, 0)], limits).unwrap();
    assert_eq!(out.shape().extents(), &[large, 3]);
    assert_eq!(out.entries().len(), 1);
    assert_eq!(out.get(&[large - 1, 2]), Ok(-20));

    let b = SparseTensor::new(&[2, 3], &[([0, 2], i64::MAX)], limits).unwrap();
    let disjoint = a.contract(&b, &[(1, 0)], limits).unwrap();
    assert_eq!(disjoint.shape(), out.shape());
    assert!(disjoint.entries().is_empty());

    let b = SparseTensor::new::<[usize; 2]>(&[2, 3], &[], limits).unwrap();
    assert_eq!(a.contract(&b, &[(1, 0)], limits).unwrap(), disjoint);
}

#[test]
fn resource_limits_reject_without_returning_partial_output() {
    let limits = Limits::default();
    let a = DenseTensor::new(&[2, 2], &[1, 1, 1, 1], limits).unwrap();
    for (limits, resource) in [
        (
            Limits {
                max_order: 2,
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
        assert_eq!(
            a.contract(&a, &[], limits),
            Err(ContractionError::Storage(Error::LimitExceeded(resource)))
        );
    }

    let l = SparseTensor::new(&[2, 1], &[([0, 0], 1), ([1, 0], 1)], limits).unwrap();
    let r = SparseTensor::new(&[1, 2], &[([0, 0], 1), ([0, 1], 1)], limits).unwrap();
    let tight = Limits {
        max_entries: 2,
        ..limits
    };
    assert_eq!(
        l.contract(&r, &[(1, 0)], tight),
        Err(ContractionError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
    // Each shared key contributes nine products. Their final coefficients all
    // cancel, but the join still needs an intermediate buffer of length 18.
    let l_entries: Vec<_> = (0..3).flat_map(|i| [([i, 0], 1), ([i, 1], 1)]).collect();
    let r_entries: Vec<_> = (0..3).flat_map(|i| [([0, i], 1), ([1, i], -1)]).collect();
    let left = SparseTensor::new(&[3, 2], &l_entries, limits).unwrap();
    let right = SparseTensor::new(&[2, 3], &r_entries, limits).unwrap();
    assert!(
        left.contract(&right, &[(1, 0)], limits)
            .unwrap()
            .entries()
            .is_empty()
    );
    let admitted_inputs = Limits {
        max_entries: 6,
        ..limits
    };
    assert_eq!(
        left.contract(&right, &[(1, 0)], admitted_inputs),
        Err(ContractionError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );

    let ld = l.to_dense(limits).unwrap();
    let rd = r.to_dense(limits).unwrap();
    let exact = Limits {
        max_entries: 4,
        ..limits
    };
    assert_eq!(
        l.contract(&r, &[(1, 0)], exact)
            .unwrap()
            .to_dense(exact)
            .unwrap(),
        ld.contract(&rd, &[(1, 0)], exact).unwrap()
    );
}

#[test]
fn seeded_tuples_agree_with_pairwise_coordinate_oracle() {
    let limits = Limits::default();
    let mut state = 0x7d34_3bc9_418c_9a57_u64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 32) as usize) % n
    };
    for _ in 0..144 {
        let order_l = next(5);
        let order_r = next(5);
        let mut l: Vec<_> = (0..order_l).map(|_| 1 + next(3)).collect();
        let mut r: Vec<_> = (0..order_r).map(|_| 1 + next(3)).collect();
        let mut la: Vec<_> = (0..order_l).collect();
        let mut ra: Vec<_> = (0..order_r).collect();
        for i in (1..la.len()).rev() {
            la.swap(i, next(i + 1));
        }
        for i in (1..ra.len()).rev() {
            ra.swap(i, next(i + 1));
        }
        let count = next(order_l.min(order_r) + 1);
        let mut pairs: Vec<_> = la.into_iter().zip(ra).take(count).collect();
        for &(i, j) in &pairs {
            let extent = 1 + next(3);
            l[i] = extent;
            r[j] = extent;
        }
        let mut make_tensor = |shape: &[usize]| {
            let n = shape.iter().product::<usize>();
            let entries: Vec<_> = (0..n).map(|_| [0, 0, 0, 0, 1, -2, 3][next(7)]).collect();
            DenseTensor::new(shape, &entries, limits).unwrap()
        };
        let a = make_tensor(&l);
        let b = make_tensor(&r);
        let (shape, values) = oracle(&a, &b, &pairs);
        let out = both(&a, &b, &pairs);
        assert_eq!(out.shape().extents(), shape);
        assert_eq!(out.entries(), values);
        pairs.reverse();
        assert_eq!(out, both(&a, &b, &pairs));
    }
}
