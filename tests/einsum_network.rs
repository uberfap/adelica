use tensor_geometry::{
    einsum::{EinsumError as E, EinsumNetwork, EinsumParseLimits},
    explicit::{DenseTensor, Error as TensorError, Limits, Resource},
    network_execute::{DenseNetworkError, DenseNetworkLimits, DenseNetworkOrder},
    network_plan::{NetworkPlanError, NetworkPlanLimits, NetworkWorkStage},
};

fn tensor(shape: &[usize], data: &[i64]) -> DenseTensor {
    DenseTensor::new(shape, data, Limits::default()).unwrap()
}

fn parse(notation: &str, shapes: &[&[usize]]) -> Result<EinsumNetwork, E> {
    EinsumNetwork::parse(notation, shapes, EinsumParseLimits::default())
}

#[test]
fn transposed_rectangular_product_and_reusable_plan() {
    let a = tensor(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let b = tensor(&[3, 4], &[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]);
    let network = parse(" i j , j k -> k i ", &[&[2, 3], &[3, 4]]).unwrap();
    let limits = DenseNetworkLimits::default();
    let plan = network.plan(limits.planning).unwrap();
    assert_eq!(network.output_labels().collect::<String>(), "ki");
    assert_eq!(
        network.operand_ids().collect::<Vec<_>>(),
        [&[1, 2][..], &[2, 0][..]]
    );
    assert_eq!(plan.output_labels, [0, 1]);
    assert_eq!(network.label_name(1), Some('i'));
    assert_eq!(network.label_name(2), Some('j'));
    assert_eq!(network.label_name(3), None);
    assert_eq!(plan.cost.multiplications, 24);
    assert_eq!(plan.cost.additions, 16);
    let output = network
        .execute(&[&a, &b], DenseNetworkOrder::Plan(&plan), limits)
        .unwrap();
    assert_eq!(output.tensor.shape().extents(), &[4, 2]);
    assert_eq!(
        output.tensor.entries(),
        &[74, 173, 80, 188, 86, 203, 92, 218]
    );

    let reverse = [tensor_geometry::network_plan::NetworkPair { left: 1, right: 0 }];
    let scheduled = network
        .execute(&[&a, &b], DenseNetworkOrder::Schedule(&reverse), limits)
        .unwrap();
    assert_eq!(scheduled.tensor, output.tensor);

    let zero = tensor(&[2, 3], &[0; 6]);
    let replay = network
        .execute(&[&zero, &b], DenseNetworkOrder::Plan(&plan), limits)
        .unwrap();
    assert_eq!(replay.tensor.shape().extents(), &[4, 2]);
    assert_eq!(replay.tensor.entries(), &[0; 8]);
}

#[test]
fn scalar_inputs_results_and_case_sensitive_axis_permutations() {
    let l = DenseNetworkLimits::default();
    let a = tensor(&[3], &[2, -1, 4]);
    let b = tensor(&[3], &[-3, 5, 2]);
    let s = tensor(&[], &[-2]);
    let inner = parse("i,i->", &[&[3], &[3]]).unwrap();
    let got = inner
        .execute(&[&a, &b], DenseNetworkOrder::Greedy, l)
        .unwrap();
    assert_eq!(got.tensor.shape().extents(), &[]);
    assert_eq!(got.tensor.entries(), &[-3]);
    let scalar = parse("->", &[&[]]).unwrap();
    assert_eq!(
        scalar
            .execute(&[&s], DenseNetworkOrder::Greedy, l)
            .unwrap()
            .tensor,
        s
    );
    let mixed = parse(",i->i", &[&[], &[3]]).unwrap();
    assert_eq!(
        mixed
            .execute(&[&s, &a], DenseNetworkOrder::Greedy, l)
            .unwrap()
            .tensor
            .entries(),
        &[-4, 2, -8]
    );
    let only_scalars = parse(",->", &[&[], &[]]).unwrap();
    assert_eq!(
        only_scalars
            .execute(&[&s, &s], DenseNetworkOrder::Greedy, l)
            .unwrap()
            .tensor
            .entries(),
        &[4]
    );

    let input = tensor(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let transpose = parse("aA->Aa", &[&[2, 3]]).unwrap();
    let got = transpose
        .execute(&[&input], DenseNetworkOrder::Greedy, l)
        .unwrap();
    assert_eq!(got.tensor.shape().extents(), &[3, 2]);
    assert_eq!(got.tensor.entries(), &[1, 4, 2, 5, 3, 6]);
    assert_eq!(got.plan.cost.multiplications, 0);

    let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let all = parse(&format!("{letters}->{letters}"), &[&[1; 52]]).unwrap();
    assert_eq!(all.output_labels().collect::<String>(), letters);
    assert_eq!(all.indices().len(), 52);
}

// Independent fixed-topology oracle: enumerate one Cartesian product over all
// variables, multiply operand entries, and sum into each requested output.
// It neither calls the parser nor builds a pairwise contraction schedule.
fn direct(
    dimensions: &[usize],
    logical_axes: &[&[usize]],
    output: &[usize],
    inputs: &[DenseTensor],
) -> Vec<i64> {
    let mut result = vec![0; output.iter().map(|&id| dimensions[id]).product()];
    let mut coordinates = vec![0; dimensions.len()];
    let coordinate_offset =
        |axes: &[usize], xyz: &[usize]| axes.iter().fold(0, |i, &id| i * dimensions[id] + xyz[id]);
    for mut assignment in 0..dimensions.iter().product::<usize>() {
        for (c, &len) in coordinates.iter_mut().zip(dimensions).rev() {
            *c = assignment % len;
            assignment /= len;
        }
        let value = inputs
            .iter()
            .zip(logical_axes)
            .map(|(tensor, axes)| tensor.entries()[coordinate_offset(axes, &coordinates)])
            .product::<i64>();
        result[coordinate_offset(output, &coordinates)] += value;
    }
    result
}

#[test]
fn random_small_networks_match_an_independent_cartesian_sum() {
    type Case<'a> = (&'a str, &'a [usize], &'a [&'a [usize]], &'a [usize]);
    let cases: [Case<'_>; 5] = [
        (
            "ab,bc,cd->da",
            &[2, 3, 2, 4],
            &[&[0, 1], &[1, 2], &[2, 3]],
            &[3, 0],
        ),
        ("ab,bc,ca->", &[2, 3, 2], &[&[0, 1], &[1, 2], &[2, 0]], &[]),
        (
            "ab,cb,d->dca",
            &[2, 3, 2, 2],
            &[&[0, 1], &[2, 1], &[3]],
            &[3, 2, 0],
        ),
        ("ab,ba,->", &[2, 3], &[&[0, 1], &[1, 0], &[]], &[]),
        (
            "abc,cbd->da",
            &[2, 2, 3, 4],
            &[&[0, 1, 2], &[2, 1, 3]],
            &[3, 0],
        ),
    ];
    let limits = DenseNetworkLimits::default();
    let mut state = 0x1234_5678_u32;
    for (notation, dimensions, axes, output) in cases {
        let shapes = axes
            .iter()
            .map(|axis| axis.iter().map(|&id| dimensions[id]).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let shape_refs = shapes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let expected_shape = output.iter().map(|&id| dimensions[id]).collect::<Vec<_>>();
        let network = parse(notation, &shape_refs).unwrap();
        let plan = network.plan(limits.planning).unwrap();
        for _ in 0..32 {
            let inputs = shapes
                .iter()
                .map(|shape| {
                    let data = (0..shape.iter().product::<usize>())
                        .map(|_| {
                            state ^= state << 13;
                            state ^= state >> 17;
                            state ^= state << 5;
                            i64::from(state % 7) - 3
                        })
                        .collect::<Vec<_>>();
                    tensor(shape, &data)
                })
                .collect::<Vec<_>>();
            let expected = direct(dimensions, axes, output, &inputs);
            let input_refs = inputs.iter().collect::<Vec<_>>();
            let got = network
                .execute(&input_refs, DenseNetworkOrder::Plan(&plan), limits)
                .unwrap();
            assert_eq!(got.tensor.shape().extents(), expected_shape, "{notation}");
            assert_eq!(got.tensor.entries(), expected, "{notation}");
        }
    }
}

#[test]
fn malformed_notation_and_incompatible_shapes_fail_explicitly() {
    assert_eq!(parse("ij", &[&[2, 3]]), Err(E::MissingArrow));
    assert_eq!(parse("i->i->i", &[&[2]]), Err(E::MultipleArrows));
    assert_eq!(
        parse("...i->i", &[&[2]]),
        Err(E::UnsupportedEllipsis { offset: 0 })
    );
    assert_eq!(
        parse("i 3->i", &[&[2]]),
        Err(E::UnexpectedByte {
            byte: b'3',
            offset: 2
        })
    );
    assert_eq!(
        parse("i->i,", &[&[2]]),
        Err(E::UnexpectedByte {
            byte: b',',
            offset: 4
        })
    );
    assert_eq!(
        parse("i,α->i", &[&[2], &[2]]),
        Err(E::UnexpectedByte {
            byte: 0xce,
            offset: 2
        })
    );
    assert_eq!(
        parse("i,i->", &[&[2]]),
        Err(E::ArityMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        parse("->", &[]),
        Err(E::ArityMismatch {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        parse("ij->ji", &[&[2]]),
        Err(E::RankMismatch {
            operand: 0,
            labels: 2,
            axes: 1
        })
    );
    assert_eq!(
        parse("ij->ji", &[&[2, 0]]),
        Err(E::ZeroExtent {
            operand: 0,
            axis: 1
        })
    );
    assert_eq!(
        parse("ij->ji", &[&[usize::MAX, 2]]),
        Err(E::ShapeOverflow { operand: 0 })
    );
    assert_eq!(
        parse("ii->", &[&[2, 2]]),
        Err(E::RepeatedOperandLabel {
            operand: 0,
            label: 'i'
        })
    );
    assert_eq!(
        parse("i,i,i->", &[&[2], &[2], &[2]]),
        Err(E::Hyperedge { label: 'i' })
    );
    assert_eq!(
        parse("i,i->", &[&[2], &[3]]),
        Err(E::SharedExtentMismatch {
            label: 'i',
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(
        parse("i->ii", &[&[2]]),
        Err(E::DuplicateOutputLabel { label: 'i' })
    );
    assert_eq!(
        parse("i->j", &[&[2]]),
        Err(E::UnknownOutputLabel { label: 'j' })
    );
    assert_eq!(
        parse("i,i->i", &[&[2], &[2]]),
        Err(E::SummedOutputLabel { label: 'i' })
    );
    assert_eq!(
        parse("ij->i", &[&[2, 3]]),
        Err(E::MissingOutputLabel { label: 'j' })
    );
}

#[test]
fn enforced_caps_cover_parse_plan_and_actual_execution() {
    let default = EinsumParseLimits::default();
    let text = "ij,jk->ki";
    let shapes: &[&[usize]] = &[&[2, 3], &[3, 4]];
    for (limit, expected) in [
        (
            EinsumParseLimits {
                max_text_bytes: 8,
                ..default
            },
            E::TextLimit { bytes: 9, limit: 8 },
        ),
        (
            EinsumParseLimits {
                max_operands: 1,
                ..default
            },
            E::OperandLimit { count: 2, limit: 1 },
        ),
        (
            EinsumParseLimits {
                max_labels: 2,
                ..default
            },
            E::LabelLimit { limit: 2 },
        ),
        (
            EinsumParseLimits {
                max_work: 109,
                ..default
            },
            E::ParseWorkLimit,
        ),
    ] {
        assert_eq!(EinsumNetwork::parse(text, shapes, limit), Err(expected));
    }
    let network = EinsumNetwork::parse(
        text,
        shapes,
        EinsumParseLimits {
            max_work: 110,
            ..default
        },
    )
    .unwrap();
    assert_eq!(
        network.plan(NetworkPlanLimits {
            max_tensors: 1,
            ..Default::default()
        }),
        Err(E::Planning(NetworkPlanError::TooManyTensors {
            count: 2,
            limit: 1
        }))
    );
    assert_eq!(
        network.plan(NetworkPlanLimits {
            max_indices: 2,
            ..Default::default()
        }),
        Err(E::Planning(NetworkPlanError::TooManyIndices {
            count: 3,
            limit: 2
        }))
    );
    assert_eq!(
        network.plan(NetworkPlanLimits {
            max_work: 1,
            ..Default::default()
        }),
        Err(E::Planning(NetworkPlanError::WorkLimit {
            stage: NetworkWorkStage::ValidateInputs
        }))
    );
    let plan = network.plan(NetworkPlanLimits::default()).unwrap();
    assert_eq!(
        network
            .plan(NetworkPlanLimits {
                max_work: plan.work_used,
                ..Default::default()
            })
            .unwrap(),
        plan
    );
    assert!(matches!(
        network.plan(NetworkPlanLimits {
            max_work: plan.work_used - 1,
            ..Default::default()
        }),
        Err(E::Planning(NetworkPlanError::WorkLimit { .. }))
    ));

    let a = tensor(&[2, 3], &[1; 6]);
    let b = tensor(&[3, 4], &[1; 12]);
    let l = DenseNetworkLimits::default();
    let execute = |limits| network.execute(&[&a, &b], DenseNetworkOrder::Greedy, limits);
    let run = execute(l).unwrap();
    let exact = DenseNetworkLimits {
        execution: Limits {
            max_bytes: run.requested_bytes,
            max_work: run.execution_work,
            ..l.execution
        },
        ..l
    };
    assert_eq!(execute(exact).unwrap(), run);
    assert!(matches!(
        execute(DenseNetworkLimits {
            execution: Limits {
                max_bytes: run.requested_bytes - 1,
                ..exact.execution
            },
            ..l
        }),
        Err(E::Execution(_))
    ));
    assert!(matches!(
        execute(DenseNetworkLimits {
            execution: Limits {
                max_work: run.execution_work - 1,
                ..exact.execution
            },
            ..l
        }),
        Err(E::Execution(_))
    ));
    assert_eq!(
        execute(DenseNetworkLimits {
            execution: Limits {
                max_bytes: 0,
                ..l.execution
            },
            ..l
        }),
        Err(E::Storage(TensorError::LimitExceeded(Resource::Bytes)))
    );
    assert_eq!(
        execute(DenseNetworkLimits {
            max_scalar_operations: 39,
            ..l
        }),
        Err(E::Execution(DenseNetworkError::ScalarOperationLimit {
            limit: 39,
            required: Some(40)
        }))
    );
}

#[test]
fn rebinding_wrong_shapes_and_forged_plans_are_not_accepted() {
    let limits = DenseNetworkLimits::default();
    let net = parse("ij,jk->ki", &[&[2, 3], &[3, 4]]).unwrap();
    let a = tensor(&[2, 3], &[1; 6]);
    let wrong = tensor(&[2, 4], &[1; 8]);
    let b = tensor(&[3, 4], &[1; 12]);
    assert_eq!(
        net.execute(&[&a], DenseNetworkOrder::Greedy, limits),
        Err(E::ArityMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert!(matches!(
        net.execute(&[&a, &wrong], DenseNetworkOrder::Greedy, limits),
        Err(E::Execution(DenseNetworkError::AxisExtentMismatch {
            tensor: 1,
            axis: 0,
            expected: 3,
            actual: 2,
            ..
        }))
    ));
    let wrong_rank = tensor(&[3], &[1; 3]);
    assert!(matches!(
        net.execute(&[&a, &wrong_rank], DenseNetworkOrder::Greedy, limits),
        Err(E::Execution(DenseNetworkError::AxisCountMismatch {
            tensor: 1,
            labels: 2,
            axes: 1
        }))
    ));

    let mul = parse("i,i->", &[&[1], &[1]]).unwrap();
    let largest = tensor(&[1], &[i64::MAX]);
    let two = tensor(&[1], &[2]);
    assert_eq!(
        mul.execute(&[&largest, &two], DenseNetworkOrder::Greedy, limits),
        Err(E::Execution(DenseNetworkError::Contraction {
            step: 0,
            error: tensor_geometry::explicit::ContractionError::Storage(
                TensorError::ArithmeticOverflow
            ),
        }))
    );

    let mut plan = net.plan(NetworkPlanLimits::default()).unwrap();
    plan.output_labels.swap(0, 1);
    assert_eq!(
        net.execute(&[&a, &b], DenseNetworkOrder::Plan(&plan), limits),
        Err(E::Execution(DenseNetworkError::PlanMismatch))
    );
}
