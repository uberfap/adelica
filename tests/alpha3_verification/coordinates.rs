use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::{
    Point,
    expression::{Arena, BlockTerm, CoordinateSensitivityError, NodeId, Op, SensitivityError},
};

type XY = (f64, f64);
const P: [XY; 5] = [(0., 0.), (3., 0.), (0., 4.), (5., 6.), (7., 8.)];

fn geometry(pos: &[XY]) -> Arena {
    Arena::new(
        pos.iter()
            .map(|&(x, y)| Point::new(x, y).unwrap())
            .collect(),
    )
    .unwrap()
}
fn binary() -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    }
}
fn cube() -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(3).unwrap(),
    }
}

fn expression(pos: &[XY; 5]) -> (Arena, NodeId, NodeId) {
    let mut a = geometry(pos);
    let [aa, bb, cc, dd, _] = std::array::from_fn(|i| a.site(i).unwrap());
    let abc = a.placement(&[cc, aa, bb]).unwrap();
    let ab = a.placement(&[aa, bb]).unwrap();
    let ac = a.placement(&[cc, aa]).unwrap();
    let cd = a.placement(&[dd, cc]).unwrap();
    let ab = a.push(ab, binary()).unwrap();
    let ac = a.push(ac, binary()).unwrap();
    let cd = a.push(cd, cube()).unwrap();
    let x = a.push(abc, Op::Lift { child: ab }).unwrap();
    let x = a
        .push(
            abc,
            Op::Power {
                child: x,
                copies: NonZeroU128::new(2).unwrap(),
            },
        )
        .unwrap();
    let y = a.push(abc, Op::Lift { child: ac }).unwrap();
    let s = a
        .push(
            abc,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: x,
                        copies: NonZeroU128::new(3).unwrap(),
                    },
                    BlockTerm {
                        child: y,
                        copies: NonZeroU128::new(5).unwrap(),
                    },
                ],
            },
        )
        .unwrap();
    let all = a.placement(&[aa, bb, cc, dd]).unwrap();
    let root = a
        .push(
            all,
            Op::Product {
                children: vec![s, cd, s],
            },
        )
        .unwrap();
    (a, root, ab)
}

fn dist(pos: &[XY; 5], i: usize, j: usize) -> f64 {
    let d = (pos[i].0 - pos[j].0, pos[i].1 - pos[j].1);
    (d.0 * d.0 + d.1 * d.1).sqrt()
}

// Independent forward scalar expression specialized to this one small
// circuit; it calls neither the arena nor its hull/adjoint machinery.
fn reference(pos: &[XY; 5]) -> f64 {
    let ab = dist(pos, 0, 1);
    let ac = dist(pos, 0, 2);
    let s = (ab + ac + dist(pos, 1, 2)) / 2.;
    let h = s * (3. * (2. * ab / s).exp2() + 5. * (ac / s).exp2()).log2();
    2. * h + 3_f64.log2() * dist(pos, 2, 3)
}

fn estimate(pos: &[XY; 5]) -> Vec<XY> {
    let (a, root, _) = expression(pos);
    let plan = a.plan(&[root]).unwrap();
    let sensitivity = plan.sensitivity().unwrap();
    let result = sensitivity.coordinate_gradient(root).unwrap();
    assert_eq!(result.site(a.site(4).unwrap()), Some((0., 0.)));
    assert_eq!(result.site(geometry(pos).site(4).unwrap()), None);
    result.components().to_vec()
}

fn near(a: f64, b: f64, error: f64) {
    assert!(
        (a - b).abs() <= error,
        "{a:.16e} != {b:.16e}, error={error:.3e}"
    );
}

#[test]
fn independent_coordinate_finite_differences_and_euler_identities() {
    for case in 0..16 {
        let t = case as f64 / 32.;
        let pos = [P[0], (3.0 + t, 0.2 - t), (t * 0.5, 4.0 - t), P[3], P[4]];
        let gradient = estimate(&pos);
        let step = 2_f64.powi(-16);
        for i in 0..5 {
            for axis in 0..2 {
                let (mut l, mut r) = (pos, pos);
                if axis == 0 {
                    l[i].0 -= step;
                    r[i].0 += step;
                } else {
                    l[i].1 -= step;
                    r[i].1 += step;
                }
                let finite = (reference(&r) - reference(&l)) / (2. * step);
                let actual = if axis == 0 {
                    gradient[i].0
                } else {
                    gradient[i].1
                };
                near(actual, finite, 3e-8);
            }
        }
        let (sx, sy) = gradient
            .iter()
            .fold((0., 0.), |(x, y), &(u, v)| (x + u, y + v));
        near(sx, 0., 4e-13);
        near(sy, 0., 4e-13);
        let dilation: f64 = pos
            .iter()
            .zip(&gradient)
            .map(|(&(x, y), &(u, v))| x * u + y * v)
            .sum();
        near(dilation, reference(&pos), 4e-13);
        let rotation: f64 = pos
            .iter()
            .zip(&gradient)
            .map(|(&(x, y), &(u, v))| x * v - y * u)
            .sum();
        near(rotation, 0., 4e-13);
        let rotated = estimate(&pos.map(|(x, y)| (53. - 8. * y, 73. + 8. * x)));
        for (u, v) in rotated.into_iter().zip(&gradient) {
            near(u.0, -v.1, 4e-13);
            near(u.1, v.0, 4e-13);
        }
    }
}

fn placement_gradient(points: &[XY]) -> Vec<XY> {
    let mut a = geometry(points);
    let mut sites: Vec<_> = (0..points.len()).map(|i| a.site(i).unwrap()).collect();
    sites.reverse();
    let p = a.placement(&sites).unwrap();
    let x = a.push(p, binary()).unwrap();
    let plan = a.plan(&[x]).unwrap();
    let s = plan.sensitivity().unwrap();
    s.coordinate_gradient(x).unwrap().components().to_vec()
}

#[test]
fn collinear_hull_edge_unused_and_subnormal_vectors() {
    let g = placement_gradient(&[(1., 0.), (2., 0.), (0., 0.)]);
    assert_eq!(g, [(0., 0.), (1., 0.), (-1., 0.)]);
    let g = placement_gradient(&[(0., 0.), (1., 0.), (2., 0.), (2., 2.), (0., 2.), (1., 1.)]);
    assert_eq!(
        g,
        [
            (-0.5, -0.5),
            (0., 0.),
            (0.5, -0.5),
            (0.5, 0.5),
            (-0.5, 0.5),
            (0., 0.)
        ]
    );

    let q = f64::from_bits(1);
    let tiny = placement_gradient(&[(0., 0.), (q, q)]);
    for (u, v) in [tiny[0], tiny[1]] {
        near(u.abs(), 0.5_f64.sqrt(), 4e-15);
        near(v.abs(), 0.5_f64.sqrt(), 4e-15);
        near(u * v, 0.5, 4e-15);
    }
    assert!(tiny[0].0 < 0. && tiny[1].0 > 0.);
}

#[test]
fn singleton_zero_coordinate_derivative_and_invalid_root() {
    let mut a = geometry(&[(1., 2.)]);
    let p = a.placement(&[a.site(0).unwrap()]).unwrap();
    let unit = a.push(p, Op::Unit).unwrap();
    let root = a
        .push(
            p,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: unit,
                    copies: NonZeroU128::new(7).unwrap(),
                }],
            },
        )
        .unwrap();
    let not_planned = a.push(p, binary()).unwrap();
    let plan = a.plan(&[root]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert!(
        matches!(s.scalar_adjoints(root),Err(SensitivityError::ZeroScaleBlock(id)) if id==root)
    );
    assert_eq!(
        s.coordinate_gradient(root).unwrap().components(),
        [(0., 0.)]
    );
    assert!(
        matches!(s.coordinate_gradient(not_planned),Err(CoordinateSensitivityError::Sensitivity(
        SensitivityError::OutsidePlan(id)
    )) if id==not_planned)
    );
    let same = Point::new(0., 0.).unwrap();
    assert!(Arena::new(vec![same, same]).is_err());
}

#[test]
fn amplified_subnormal_directions_do_not_erase_normal_derivatives() {
    let q = f64::from_bits(1);
    let count = NonZeroU128::new(1 << 127).unwrap();
    // The true y derivative is q*count/sqrt(10^2+q^2). At binary64
    // precision the exact denominator is indistinguishable from 10.
    let expected = q * (2_f64.powi(127) / 10.);
    assert!(expected.is_normal());
    for (pos, expected_y) in [
        (vec![(0., 0.), (10., q)], vec![-expected, expected]),
        (
            vec![(0., 0.), (10., q), (20., 0.)],
            vec![-expected / 2., expected, -expected / 2.],
        ),
    ] {
        let mut a = geometry(&pos);
        let ids: Vec<_> = (0..pos.len()).map(|i| a.site(i).unwrap()).collect();
        let place = a.placement(&ids).unwrap();
        let wire = a.push(place, binary()).unwrap();
        let amplified = a
            .push(
                place,
                Op::Power {
                    child: wire,
                    copies: count,
                },
            )
            .unwrap();
        let plan = a.plan(&[wire, amplified]).unwrap();
        let s = plan.sensitivity().unwrap();
        let ordinary = s.coordinate_gradient(wire).unwrap();
        // Without amplification the true derivatives round to zero; not an
        // indication of an exact zero or an instruction to force positivity.
        assert_eq!(
            ordinary
                .components()
                .iter()
                .map(|g| g.1)
                .collect::<Vec<_>>(),
            vec![0.; pos.len()]
        );
        let checked = s.coordinate_gradient(amplified).unwrap();
        for (u, y) in checked.components().iter().zip(expected_y) {
            near(u.1, y, 3e-12 * y.abs());
        }
        if pos.len() == 3 {
            assert_eq!(checked.components()[1].0, 0.);
        }
    }
}

#[test]
fn truly_unrepresentable_coordinate_derivative_is_typed() {
    // Nine compact powers give slope 2^(9*127), while the tiny wire length
    // keeps the scalar height 2^(1143-1074) finite and exact.
    let mut a = geometry(&[(0., 0.), (f64::from_bits(1), 0.)]);
    let place = a
        .placement(&[a.site(0).unwrap(), a.site(1).unwrap()])
        .unwrap();
    let mut root = a.push(place, binary()).unwrap();
    for _ in 0..9 {
        root = a
            .push(
                place,
                Op::Power {
                    child: root,
                    copies: NonZeroU128::new(1 << 127).unwrap(),
                },
            )
            .unwrap();
    }
    let plan = a.plan(&[root]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert_eq!(s.height(root), Some(2_f64.powi(69)));
    assert!(matches!(
        s.coordinate_gradient(root),
        Err(CoordinateSensitivityError::Unrepresentable { .. })
    ));
}
