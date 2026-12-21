//! Seeded, bounded adversarial tests independent of the production hull,
//! projection, and crossing-index rank methods.

use tensor_geometry::{Point, TensorProduct};

fn draw(seed: &mut u64, modulus: u32) -> u32 {
    // Fixed LCG, so the exact cases are platform independent.
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 32) as u32) % modulus
}

fn point(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn squared(a: (i32, i32), b: (i32, i32)) -> i32 {
    (a.0 - b.0).pow(2) + (a.1 - b.1).pow(2)
}

fn hull_half_reference(coords: &[(i32, i32)]) -> f64 {
    let mut points = coords.to_vec();
    points.sort_unstable();
    points.dedup();
    let mut perimeter = 0.0;
    for &(ax, ay) in &points {
        for &(bx, by) in &points {
            if (ax, ay) == (bx, by) {
                continue;
            }
            // Independent supporting lines, not a monotone-chain hull.
            let is_edge = points.iter().all(|&(x, y)| {
                let turn = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
                turn > 0 || (turn == 0 && (x - ax) * (x - bx) + (y - ay) * (y - by) <= 0)
            });
            if is_edge {
                perimeter += f64::from(squared((ax, ay), (bx, by))).sqrt();
            }
        }
    }
    perimeter / 2.0
}

fn near(a: f64, b: f64, message: impl std::fmt::Display) {
    assert!((a - b).abs() <= 2e-13, "{message}: {a} versus {b}");
}

#[test]
fn seeded_integer_geometry_survives_extreme_binary_similarities() {
    let mut seed = 0x0000_0000_00ad_e11c;
    for case in 0..96 {
        let coords: [(i32, i32); 6] = std::array::from_fn(|_| {
            (
                i32::try_from(draw(&mut seed, 13)).unwrap() - 6,
                i32::try_from(draw(&mut seed, 13)).unwrap() - 6,
            )
        });
        let half = hull_half_reference(&coords);
        let squared_diameter = coords
            .iter()
            .flat_map(|&a| coords.iter().map(move |&b| squared(a, b)))
            .max()
            .unwrap();
        let diameter = f64::from(squared_diameter).sqrt();
        for exponent in [-500, 0, 500] {
            let scale = 2.0_f64.powi(exponent);
            let mut points =
                coords.map(|(x, y)| point(scale * f64::from(64 - y), scale * f64::from(32 + x)));
            points.rotate_left(case % 6);
            near(
                tensor_geometry::semiperimeter(&points).unwrap() / scale,
                half,
                format_args!("case {case}, exponent {exponent}"),
            );
            near(
                tensor_geometry::diameter(&points).unwrap() / scale,
                diameter,
                case,
            );
        }
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Exact fraction-free elimination via primitive rows. Independent of the
// existing Bareiss oracle: no previous-pivot denominator is computed.
fn rank_by_integer_rows(mut rows: Vec<Vec<i128>>) -> usize {
    let mut rank = 0;
    for column in 0..rows[0].len() {
        let Some(p) = (rank..rows.len()).find(|&r| rows[r][column] != 0) else {
            continue;
        };
        rows.swap(rank, p);
        let pivot_row = rows[rank].clone();
        for row in rows.iter_mut().skip(rank + 1) {
            let entry = row[column];
            if entry == 0 {
                continue;
            }
            for (value, &pivot_value) in row.iter_mut().zip(&pivot_row).skip(column) {
                *value = *value * pivot_row[column] - pivot_value * entry;
            }
            let divisor = row.iter().fold(0, |common, &entry| gcd(common, entry));
            if divisor > 1 {
                for entry in row {
                    *entry /= divisor;
                }
            }
        }
        rank += 1;
    }
    rank
}

type Index = (u32, usize);

fn expand_tensor(indices: &[Index]) -> ([usize; 4], Vec<[usize; 4]>) {
    let mut ambient = [1; 4];
    let mut nonzero = vec![[0; 4]];
    for &(support, dim) in indices {
        let active = |i| support & (1_u32 << i) != 0;
        nonzero = nonzero
            .iter()
            .flat_map(|entry| {
                (0..dim).map(move |label| {
                    let mut coordinate = *entry;
                    for (site, slot) in coordinate.iter_mut().enumerate() {
                        if active(site) {
                            *slot = *slot * dim + label;
                        }
                    }
                    coordinate
                })
            })
            .collect();
        for (site, d) in ambient.iter_mut().enumerate() {
            if active(site) {
                *d *= dim;
            }
        }
    }
    (ambient, nonzero)
}

fn flatten_nonzeros(shape: [usize; 4], nonzero: &[[usize; 4]], partition: u32) -> Vec<Vec<i128>> {
    let mut dimensions = [1; 2];
    let side = |i| usize::from(partition & (1_u32 << i) != 0);
    for (i, d) in shape.into_iter().enumerate() {
        dimensions[side(i)] *= d;
    }
    let mut matrix = vec![vec![0; dimensions[1]]; dimensions[0]];
    for entry in nonzero {
        let mut offsets = [0; 2];
        for (i, d) in shape.into_iter().enumerate() {
            let s = side(i);
            offsets[s] = offsets[s] * d + entry[i];
        }
        matrix[offsets[0]][offsets[1]] += 1;
    }
    matrix
}

#[test]
fn seeded_explicit_copy_tensor_ranks_and_transport() {
    let mut seed = 0x0000_000a_11ce_feef;
    let points = [point(0., 0.), point(3., 0.), point(0., 4.), point(0., 0.)];
    for case in 0..128 {
        let indices: [Index; 2] = std::array::from_fn(|_| {
            (
                1 + draw(&mut seed, 15),
                usize::try_from(1 + draw(&mut seed, 3)).unwrap(),
            )
        });
        let mut model = TensorProduct::new(points);
        for (mask, dimension) in indices {
            let sites: Vec<_> = (0..4).filter(|i| mask & (1 << i) != 0).collect();
            model
                .add_index(&sites, u32::try_from(dimension).unwrap())
                .unwrap();
        }
        let (shape, nonzero) = expand_tensor(&indices);
        assert_eq!(
            model.nonzero_entry_count().checked_value(),
            Some(nonzero.len() as u128),
        );
        let moved = points.map(|p| {
            let (x, y) = p.coordinates();
            point(x + 5.0, y - 12.0)
        });
        let independent = shape.into_iter().map(|d| (d as f64).log2()).sum::<f64>() * 13.0;
        near(model.transport_cost_to(&moved).unwrap(), independent, case);
        for mask in 0..16 {
            let matrix = flatten_nonzeros(shape, &nonzero, mask);
            assert!(matrix.iter().flatten().all(|&x| x == 0 || x == 1));
            let exact = rank_by_integer_rows(matrix) as u128;
            let side: Vec<_> = (0..4).map(|i| mask & (1 << i) != 0).collect();
            assert_eq!(
                model.cut_rank(&side).unwrap().checked_value(),
                Some(exact),
                "case {case}, partition {mask:04b}",
            );
        }
    }
}
