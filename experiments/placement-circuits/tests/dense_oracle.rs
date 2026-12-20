use adelica::Point;
use adelica_placement_circuits_experiment::{Node, Op, evaluate_circuit};
use std::num::NonZeroU64;

// Independent tiny matrix construction over the integers: fill entries,
// rather than reusing any production geometric cost or flattening code.
#[derive(Clone)]
struct Matrix(Vec<Vec<i128>>);

impl Matrix {
    fn diagonal(n: usize) -> Self {
        Self(
            (0..n)
                .map(|r| (0..n).map(|c| i128::from(r == c)).collect())
                .collect(),
        )
    }

    fn lifted_singleton(n: usize) -> Self {
        Self(vec![vec![1]; n])
    }

    fn block_sum(&self, other: &Self) -> Self {
        let c0 = self.0[0].len();
        let c1 = other.0[0].len();
        Self(
            self.0
                .iter()
                .map(|row| row.iter().copied().chain(vec![0; c1]).collect())
                .chain(
                    other
                        .0
                        .iter()
                        .map(|row| vec![0; c0].into_iter().chain(row.iter().copied()).collect()),
                )
                .collect(),
        )
    }

    fn kronecker(&self, other: &Self) -> Self {
        Self(
            self.0
                .iter()
                .flat_map(|x| {
                    other.0.iter().map(|y| {
                        x.iter()
                            .flat_map(|a| y.iter().map(move |b| a * b))
                            .collect()
                    })
                })
                .collect(),
        )
    }

    fn rank(mut self) -> usize {
        fn gcd(mut a: i128, mut b: i128) -> i128 {
            (a, b) = (a.abs(), b.abs());
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }
        let mut rank = 0;
        for c in 0..self.0[0].len() {
            let Some(p) = (rank..self.0.len()).find(|&r| self.0[r][c] != 0) else {
                continue;
            };
            self.0.swap(rank, p);
            let pivot = self.0[rank].clone();
            for row in &mut self.0[rank + 1..] {
                let term = row[c];
                if term == 0 {
                    continue;
                }
                // Integer row operation over Q (and C), followed by an
                // exact row rescaling, with overflow treated as test failure.
                for (value, &basis) in row[c..].iter_mut().zip(&pivot[c..]) {
                    *value = value
                        .checked_mul(pivot[c])
                        .unwrap()
                        .checked_sub(basis.checked_mul(term).unwrap())
                        .unwrap();
                }
                let scale = row[c..].iter().copied().fold(0, gcd);
                if scale > 1 {
                    for value in &mut row[c..] {
                        *value /= scale;
                    }
                }
            }
            rank += 1;
        }
        rank
    }
}

fn node(placement: usize, op: Op<'_>) -> Node<'_> {
    Node { placement, op }
}

#[test]
fn two_site_circuits_agree_with_exact_dense_matrix_rank() {
    let points = [Point::new(0.0, 0.0).unwrap(), Point::new(3.0, 4.0).unwrap()];
    let sets: [&[usize]; 2] = [&[0], &[0, 1]];
    for a in 1_u32..=4 {
        for b in 1_u32..=5 {
            let terms = [
                node(1, Op::Diagonal { cardinality: a }),
                node(0, Op::Diagonal { cardinality: b }),
                node(1, Op::Lift { child: 1 }),
                node(1, Op::BlockSum { children: &[0, 2] }),
                node(
                    1,
                    Op::Power {
                        child: 3,
                        copies: NonZeroU64::new(2).unwrap(),
                    },
                ),
                node(1, Op::Diagonal { cardinality: 2 }),
                node(1, Op::Product { children: &[4, 5] }),
                node(1, Op::Unit),
                node(1, Op::BlockSum { children: &[6, 7] }),
            ];
            let nested =
                Matrix::diagonal(a as usize).block_sum(&Matrix::lifted_singleton(b as usize));
            let exact = nested
                .kronecker(&nested)
                .kronecker(&Matrix::diagonal(2))
                .block_sum(&Matrix::diagonal(1))
                .rank();
            let expected = 5.0 * (exact as f64).log2();
            let got = evaluate_circuit(&points, &sets, &terms).unwrap();
            assert!(
                (got - expected).abs() <= 8.0 * f64::EPSILON * expected,
                "a={a}, b={b}, rank={exact}, expected={expected}, got={got}"
            );
        }
    }
}
