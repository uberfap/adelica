use core::num::NonZeroUsize;

use tensor_geometry::explicit::prime_tensor_train::{
    PrimeTensorTrain, PrimeTensorTrainError, PrimeTensorTreeEdge, analyze_prime_tensor_tree,
    decompose_prime_tensor_train,
};
use tensor_geometry::explicit::{Error, Limits, PrimeField, Resource};

fn coordinates(shape: &[usize], mut flat: usize) -> Vec<usize> {
    let mut assignment = vec![0; shape.len()];
    for (x, &size) in assignment.iter_mut().zip(shape).rev() {
        *x = flat % size;
        flat /= size;
    }
    assignment
}

fn oracle_mul(a: u64, b: u64, p: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(p)) as u64
}

fn oracle_add(a: u64, b: u64, p: u64) -> u64 {
    ((u128::from(a) + u128::from(b)) % u128::from(p)) as u64
}

// Enumerate complete bond assignments, not dynamic-programming frontiers.
fn brute_train_value(train: &PrimeTensorTrain, coords: &[usize], p: u64) -> u64 {
    if let Some(scalar) = train.scalar() {
        return scalar;
    }
    let bonds = train.bond_dimensions();
    let mut total = 0;
    for choice in 0..bonds.iter().product::<usize>() {
        let bond = coordinates(bonds, choice);
        let mut term = 1;
        for (i, core) in train.cores().iter().enumerate() {
            let left = if i == 0 { 0 } else { bond[i - 1] };
            let right = if i == bonds.len() { 0 } else { bond[i] };
            let coeff = core.get(left, coords[core.axis()], right).unwrap();
            term = oracle_mul(term, coeff, p);
        }
        total = oracle_add(total, term, p);
    }
    total
}

fn index_of(coords: &[usize], shape: &[usize], axes: &[usize]) -> usize {
    axes.iter().fold(0, |idx, &i| idx * shape[i] + coords[i])
}

fn subsets(n: usize, k: usize) -> impl Iterator<Item = Vec<usize>> {
    (0..1_usize << n)
        .filter(move |s| s.count_ones() as usize == k)
        .map(move |s| (0..n).filter(|&i| s & (1 << i) != 0).collect())
}

// Exact Laplace expansion over canonical residues, independent of echelon.
fn determinant(matrix: &[Vec<u64>], rows: &[usize], cols: &[usize], p: u64) -> u64 {
    if rows.is_empty() {
        return 1;
    }
    let mut sum = 0;
    for j in 0..cols.len() {
        let rest = cols
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != j)
            .map(|(_, x)| *x)
            .collect::<Vec<_>>();
        let term = oracle_mul(
            matrix[rows[0]][cols[j]],
            determinant(matrix, &rows[1..], &rest, p),
            p,
        );
        let signed = if j % 2 == 0 || term == 0 {
            term
        } else {
            p - term
        };
        sum = oracle_add(sum, signed, p);
    }
    sum
}

fn oracle_split_rank(s: &[usize], values: &[u64], side: &[usize], p: u64) -> usize {
    let opposite = (0..s.len())
        .filter(|i| !side.contains(i))
        .collect::<Vec<_>>();
    let rows = side.iter().map(|&i| s[i]).product::<usize>();
    let cols = opposite.iter().map(|&i| s[i]).product::<usize>();
    let mut matrix = vec![vec![0; cols]; rows];
    for (offset, &entry) in values.iter().enumerate() {
        let coords = coordinates(s, offset);
        matrix[index_of(&coords, s, side)][index_of(&coords, s, &opposite)] = entry % p;
    }
    for k in (1..=rows.min(cols)).rev() {
        for lr in subsets(rows, k) {
            for lc in subsets(cols, k) {
                if determinant(&matrix, &lr, &lc, p) != 0 {
                    return k;
                }
            }
        }
    }
    0
}

fn verify_case(s: &[usize], values: &[u64], order: &[usize], p: u64) {
    let f = PrimeField::new(p).unwrap();
    let l = Limits::default();
    let train = decompose_prime_tensor_train(s, values, order, f, l).unwrap();
    let axis_order = train
        .cores()
        .iter()
        .map(|core| core.axis())
        .collect::<Vec<_>>();
    assert_eq!(axis_order, order);
    assert_eq!(train.shape().extents(), s);
    assert_eq!(train.field(), f);
    let expected = values.iter().map(|x| x % p).collect::<Vec<_>>();
    assert_eq!(train.reconstruct(l).unwrap(), expected);
    assert!(train.verify_against(s, values, f, l).unwrap());
    for (offset, &entry) in expected.iter().enumerate() {
        assert_eq!(brute_train_value(&train, &coordinates(s, offset), p), entry);
    }
    for (i, &got) in train.bond_dimensions().iter().enumerate() {
        assert_eq!(got, oracle_split_rank(s, values, &order[..=i], p).max(1));
    }
    assert!(
        train
            .cores()
            .iter()
            .flat_map(|core| core.entries())
            .all(|&x| x < p)
    );
    if let Some(first) = train.cores().first() {
        assert_eq!(first.dimensions()[0], 1);
    }
    if let Some(last) = train.cores().last() {
        assert_eq!(last.dimensions()[2], 1);
        assert!(last.get(last.dimensions()[0], 0, 0).is_none());
    }
    let mut changed = values.to_vec();
    changed[0] = ((u128::from(changed[0] % p) + 1) % u128::from(p)) as u64;
    assert!(!train.verify_against(s, &changed, f, l).unwrap());
}

#[test]
fn parity_and_permuted_axis_order() {
    // Vol. I's even-parity tensor: each proper cut has rank two.
    let f = PrimeField::new(7).unwrap();
    let l = Limits::default();
    let entries = (0..64_u64)
        .map(|x| u64::from(x.count_ones() % 2 == 0))
        .collect::<Vec<_>>();
    let order = [4, 0, 5, 1, 3, 2];
    let train = decompose_prime_tensor_train(&[2; 6], &entries, &order, f, l).unwrap();
    assert_eq!(train.bond_dimensions(), &[2; 5]);
    assert_eq!(
        train
            .cores()
            .iter()
            .map(|c| c.entries().len())
            .sum::<usize>(),
        40
    );
    assert!(train.verify_against(&[2; 6], &entries, f, l).unwrap());

    // Site grouping can change rank: δ_ab δ_cd has 1 versus 4 at the middle split.
    let pair_product = (0..16)
        .map(|i| {
            let a = coordinates(&[2; 4], i);
            u64::from(a[0] == a[1] && a[2] == a[3])
        })
        .collect::<Vec<_>>();
    verify_case(&[2; 4], &pair_product, &[3, 2, 1, 0], 7);
    verify_case(&[2; 4], &pair_product, &[0, 2, 1, 3], 7);
    let train = decompose_prime_tensor_train(&[2; 4], &pair_product, &[0, 2, 1, 3], f, l).unwrap();
    assert_eq!(train.bond_dimensions(), &[2, 4, 2]);
}

#[test]
fn zero_scalar_single_axis_and_full_width_prime() {
    let p = 18_446_744_073_709_551_557;
    verify_case(&[], &[u64::MAX], &[], p);
    verify_case(&[], &[p], &[], p);
    verify_case(&[3], &[p - 1, p, u64::MAX], &[0], p);
    verify_case(&[3, 1, 2], &[0, p, 0, 0, p, 0], &[2, 1, 0], p);
    verify_case(
        &[2, 2, 2],
        &[p - 1, p - 5, p - 17, u64::MAX, 1, p, p - 1, 5],
        &[2, 0, 1],
        p,
    );
    // Same entries, different valid prime: rank-two determinant is 0 mod 2.
    let l = Limits::default();
    let f2 = PrimeField::new(2).unwrap();
    let f3 = PrimeField::new(3).unwrap();
    let matrix = [1, 1, 1, 3];
    let mod2 = decompose_prime_tensor_train(&[2, 2], &matrix, &[0, 1], f2, l).unwrap();
    let mod3 = decompose_prime_tensor_train(&[2, 2], &matrix, &[0, 1], f3, l).unwrap();
    assert_eq!(mod2.bond_dimensions(), &[1]);
    assert_eq!(mod3.bond_dimensions(), &[2]);
    assert_eq!(
        mod2.verify_against(&[2, 2], &matrix, f3, l),
        Err(PrimeTensorTrainError::FieldMismatch {
            expected: f2,
            actual: f3
        })
    );
}

#[test]
fn exhaustive_binary_cubes_and_seeded_rectangular_cases() {
    for bits in 0..256_u64 {
        let dense = (0..8).map(|i| (bits >> i) & 1).collect::<Vec<_>>();
        verify_case(&[2, 2, 2], &dense, &[2, 0, 1], 2);
    }
    let mut state = 0x7d16_592a_eb32_2149_u64;
    for p in [2, 3, 5, 7] {
        for i in 0..32 {
            let values = (0..12)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state % 19
                })
                .collect::<Vec<_>>();
            let order = if i % 2 == 0 { &[0, 2, 1] } else { &[1, 0, 2] };
            verify_case(&[2, 3, 2], &values, order, p);
        }
    }
}

fn edge(a: usize, b: usize, cap: usize) -> PrimeTensorTreeEdge {
    PrimeTensorTreeEdge {
        axes: [a, b],
        capacity: NonZeroUsize::new(cap).unwrap(),
    }
}

#[test]
fn exact_tree_capacity_checks_and_zero_tensor() {
    let l = Limits::default();
    let f = PrimeField::new(5).unwrap();
    let shape = [2; 4];
    let pair_product = (0..16)
        .map(|i| {
            let c = coordinates(&shape, i);
            u64::from(c[0] == c[1] && c[2] == c[3])
        })
        .collect::<Vec<_>>();
    for &(edges, cuts, expected) in &[
        (
            &[edge(0, 1, 2), edge(0, 2, 1), edge(2, 3, 2)],
            [&[0, 2, 3][..], &[0, 1], &[0, 1, 2]],
            true,
        ),
        (
            &[edge(2, 0, 2), edge(1, 2, 3), edge(3, 1, 2)],
            [&[2, 1, 3][..], &[1, 3], &[3]],
            false,
        ),
        (
            &[edge(2, 1, 2), edge(2, 0, 2), edge(2, 3, 2)],
            [&[0, 2, 3][..], &[1, 2, 3], &[0, 1, 2]],
            true,
        ),
    ] {
        let analysis = analyze_prime_tensor_tree(&shape, &pair_product, edges, f, l).unwrap();
        assert_eq!(analysis.field(), f);
        assert_eq!(analysis.admitted(), expected);
        for ((got, from), component) in analysis.edges().iter().zip(edges).zip(cuts) {
            assert_eq!(got.edge, *from);
            assert_eq!(
                got.split_rank,
                oracle_split_rank(&shape, &pair_product, component, 5)
            );
            assert_eq!(got.sufficient(), got.split_rank <= from.capacity.get());
        }
    }
    let zero = analyze_prime_tensor_tree(
        &shape,
        &[5; 16],
        &[edge(0, 1, 1), edge(0, 2, 1), edge(0, 3, 1)],
        f,
        l,
    )
    .unwrap();
    assert!(zero.admitted());
    assert!(
        zero.edges()
            .iter()
            .all(|e| e.split_rank == 0 && e.minimum_bond_dimension().get() == 1)
    );
    assert!(
        analyze_prime_tensor_tree(&[1], &[6], &[], f, l)
            .unwrap()
            .admitted()
    );
}

#[test]
fn rejects_malformed_path_tree_and_inputs() {
    let f = PrimeField::new(7).unwrap();
    let l = Limits::default();
    let shape = [2; 4];
    let data = [1; 16];
    let explicit = PrimeTensorTrainError::Explicit;
    let try_path =
        |s: &[usize], d: &[u64], o: &[usize]| decompose_prime_tensor_train(s, d, o, f, l);
    let try_tree = |e: &[PrimeTensorTreeEdge]| analyze_prime_tensor_tree(&shape, &data, e, f, l);
    assert_eq!(
        try_path(&shape, &data, &[1, 0, 0, 2]),
        Err(explicit(Error::DuplicateAxis(0)))
    );
    assert_eq!(
        try_path(&shape, &data, &[0, 1, 2, 4]),
        Err(explicit(Error::AxisOutOfRange { axis: 4, order: 4 }))
    );
    assert_eq!(
        try_path(&shape, &data, &[0]),
        Err(explicit(Error::OrderMismatch {
            expected: 4,
            actual: 1
        }))
    );
    assert_eq!(
        try_path(&[1, 0], &[], &[0, 1]),
        Err(explicit(Error::ZeroExtent(1)))
    );
    let generous = Limits {
        max_entries: usize::MAX,
        ..l
    };
    assert_eq!(
        decompose_prime_tensor_train(&[usize::MAX, 2], &[], &[0, 1], f, generous),
        Err(explicit(Error::ShapeOverflow))
    );
    assert_eq!(
        try_path(&shape, &[], &[0, 1, 2, 3]),
        Err(explicit(Error::EntryCountMismatch {
            expected: 16,
            actual: 0
        }))
    );
    let train = try_path(&shape, &data, &[0, 1, 2, 3]).unwrap();
    assert_eq!(
        train.verify_against(&[4, 4], &data, f, l),
        Err(PrimeTensorTrainError::ShapeMismatch)
    );
    assert_eq!(
        train.verify_against(&shape, &data[..15], f, l),
        Err(explicit(Error::EntryCountMismatch {
            expected: 16,
            actual: 15
        }))
    );
    assert_eq!(
        try_tree(&[edge(0, 1, 1)]),
        Err(PrimeTensorTrainError::TreeEdgeCount {
            vertices: 4,
            edges: 1
        })
    );
    assert_eq!(
        try_tree(&[edge(0, 2, 1), edge(2, 1, 1), edge(1, 0, 1)]),
        Err(PrimeTensorTrainError::TreeCycle(2))
    );
    assert_eq!(
        try_tree(&[edge(0, 2, 1), edge(2, 0, 1), edge(1, 3, 1)]),
        Err(PrimeTensorTrainError::TreeCycle(1))
    );
    assert_eq!(
        try_tree(&[edge(2, 2, 1), edge(0, 1, 1), edge(0, 3, 1)]),
        Err(PrimeTensorTrainError::TreeCycle(0))
    );
    assert_eq!(
        try_tree(&[edge(0, 2, 1), edge(1, 2, 1), edge(4, 1, 1)]),
        Err(explicit(Error::AxisOutOfRange { axis: 4, order: 4 }))
    );
    assert_eq!(
        analyze_prime_tensor_tree(&[], &[1], &[], f, l),
        Err(PrimeTensorTrainError::EmptyTree)
    );
}

fn first_success(resource: Resource, f: impl Fn(Limits) -> Result<(), PrimeTensorTrainError>) {
    let l = Limits::default();
    let bounded = |cap| {
        let mut t = l;
        match resource {
            Resource::Work => t.max_work = cap,
            Resource::Bytes => t.max_bytes = cap,
            _ => panic!("test requires a cumulative budget"),
        }
        f(t)
    };
    let (mut lo, mut hi) = (0, 100_000);
    assert!(bounded(hi).is_ok());
    while hi - lo > 1 {
        let half = (hi + lo) / 2;
        if bounded(half).is_ok() {
            hi = half;
        } else {
            lo = half;
        }
    }
    assert!(lo > 0);
    assert_eq!(
        bounded(hi - 1),
        Err(PrimeTensorTrainError::Explicit(Error::LimitExceeded(
            resource
        )))
    );
    assert_eq!(bounded(hi), Ok(()));
}

#[test]
fn cumulative_work_and_bytes_enforced_at_boundaries() {
    let f = PrimeField::new(7).unwrap();
    let l = Limits::default();
    let s = [2, 2, 2];
    let data = [1, 3, 5, 7, 9, 2, 4, 6];
    let order = [0, 2, 1];
    let e = [edge(1, 0, 2), edge(2, 0, 2)];
    let train = decompose_prime_tensor_train(&s, &data, &order, f, l).unwrap();
    for resource in [Resource::Work, Resource::Bytes] {
        first_success(resource, |cap| {
            decompose_prime_tensor_train(&s, &data, &order, f, cap).map(|_| ())
        });
        first_success(resource, |cap| {
            analyze_prime_tensor_tree(&s, &data, &e, f, cap).map(|_| ())
        });
        first_success(resource, |cap| train.reconstruct(cap).map(|_| ()));
        first_success(resource, |cap| {
            train.verify_against(&s, &data, f, cap).map(|_| ())
        });
    }
    for (resource, cap) in [
        (
            Resource::Entries,
            Limits {
                max_entries: 7,
                ..l
            },
        ),
        (Resource::Order, Limits { max_order: 2, ..l }),
    ] {
        let expected = PrimeTensorTrainError::Explicit(Error::LimitExceeded(resource));
        assert_eq!(
            decompose_prime_tensor_train(&s, &data, &order, f, cap).unwrap_err(),
            expected
        );
        assert_eq!(train.reconstruct(cap).unwrap_err(), expected);
    }
}
