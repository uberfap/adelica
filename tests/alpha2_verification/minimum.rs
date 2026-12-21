use std::cmp::Ordering;
use std::num::NonZeroUsize;
use tensor_geometry::{MinCutError, MinCutLimits, Point, TensorProduct};

fn draw(seed: &mut u64, modulus: usize) -> usize {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 32) as usize) % modulus
}

// Independent arbitrary-width exact comparator, with decimal storage and
// grade-school carry. The implementation uses binary limbs and contraction.
fn decimal_product(factors: &[u32]) -> Vec<u8> {
    let mut digits = vec![1_u8];
    for &f in factors {
        let mut carry = 0_u64;
        for d in &mut digits {
            let value = u64::from(*d) * u64::from(f) + carry;
            *d = (value % 10) as u8;
            carry = value / 10;
        }
        while carry > 0 {
            digits.push((carry % 10) as u8);
            carry /= 10;
        }
    }
    digits
}

fn minimum_by_exhaustion(n: usize, edges: &[(usize, u32)]) -> (usize, Vec<u32>, Vec<u8>) {
    let mut best: Option<(usize, Vec<u32>, Vec<u8>)> = None;
    for side in (1..1 << (n - 1)).map(|k| k << 1) {
        let factors: Vec<_> = edges
            .iter()
            .filter(|&&(s, _)| s & side != 0 && s & !side != 0)
            .map(|&(_, d)| d)
            .collect();
        let rank = decimal_product(&factors);
        if best.as_ref().is_none_or(|(_, _, old)| {
            rank.len()
                .cmp(&old.len())
                .then_with(|| rank.iter().rev().cmp(old.iter().rev()))
                == Ordering::Less
        }) {
            best = Some((side, factors, rank));
        }
    }
    best.unwrap()
}

fn compare(n: usize, edges: &[(usize, u32)]) {
    // All coordinates coincide: optimization must preserve the labeled
    // site identities, unlike geometric cut support.
    let mut tensor = TensorProduct::new(vec![Point::new(0., 0.).unwrap(); n]);
    for &(s, d) in edges {
        let sites: Vec<_> = (0..n).filter(|i| s & (1 << i) != 0).collect();
        tensor.add_index(&sites, d).unwrap();
    }
    let (side, factors, rank) = minimum_by_exhaustion(n, edges);
    let actual = tensor
        .minimum_cut(MinCutLimits::default())
        .unwrap()
        .unwrap();
    let expected: Vec<_> = (0..n).map(|i| side & (1 << i) != 0).collect();
    assert_eq!(actual.side, expected, "n={n} supports={edges:?}");
    assert_eq!(actual.rank.factors(), factors);
    let checked = rank.iter().rev().try_fold(0_u128, |x, d| {
        x.checked_mul(10)?.checked_add(u128::from(*d))
    });
    assert_eq!(actual.rank.checked_value(), checked);

    let too_small = MinCutLimits {
        max_work: 0,
        ..MinCutLimits::default()
    };
    assert!(matches!(
        tensor.minimum_cut(too_small),
        Err(MinCutError::WorkLimit)
    ));
}

#[test]
fn minimum_matches_bounded_independent_exact_rank_and_first_ties() {
    let mut seed = 0xd1ba_2350_0ee9_c474;
    let dims = [1, 2, 3, 5, 6, 9, 15, 65_519, 65_521, u32::MAX - 2, u32::MAX];
    for case in 0..288 {
        let n = 2 + case % 6;
        let mut edges = (0..(2 + case % 13))
            .map(|_| {
                (
                    1 + draw(&mut seed, (1 << n) - 1),
                    dims[draw(&mut seed, dims.len())],
                )
            })
            .collect::<Vec<_>>();
        if case % 2 == 0 {
            edges.reverse();
        }
        compare(n, &edges);
    }
    // Products overflow u128, yet multiplicative ties/precedence are exact.
    let mut overflow = vec![(0b1111, u32::MAX); 10];
    overflow.extend([
        (0b0011, 15),
        (0b0110, 3),
        (0b0110, 5),
        (0b1100, 15),
        (0b1010, 1),
    ]);
    compare(4, &overflow);
}

#[test]
fn minimum_large_mask_and_typed_limb_limit() {
    let p = Point::new(0., 0.).unwrap();
    let mut t = TensorProduct::new(vec![p; 130]);
    t.add_index(&[0, 1, 2], 7).unwrap();
    let minimum = t.minimum_cut(MinCutLimits::default()).unwrap().unwrap();
    assert_eq!(minimum.side.iter().position(|&x| x), Some(3));
    assert_eq!(minimum.side.iter().filter(|&&x| x).count(), 1);
    assert_eq!(minimum.rank.checked_value(), Some(1));

    let mut t = TensorProduct::new(vec![p; 3]);
    for _ in 0..4 {
        t.add_index(&[0, 1], u32::MAX).unwrap();
        t.add_index(&[1, 2], u32::MAX - 4).unwrap();
    }
    let budget = MinCutLimits {
        max_limbs: NonZeroUsize::MIN,
        ..MinCutLimits::default()
    };
    assert!(matches!(t.minimum_cut(budget), Err(MinCutError::LimbLimit)));
    assert!(
        TensorProduct::new([p])
            .minimum_cut(budget)
            .unwrap()
            .is_none()
    );
}
