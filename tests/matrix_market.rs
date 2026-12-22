use tensor_geometry::explicit::{
    DenseTensor, Error, Field, LinearSystem, MatrixMarketError as Mtx, MatrixMarketFeature,
    MatrixMarketLimits, Resource, read_matrix_market, read_matrix_market_tensor,
    write_matrix_market, write_matrix_market_tensor,
};

const SMALL: &str = "%%MatrixMarket matrix coordinate integer general\n2 2 2\n2 2 -3\n1 1 2\n";
const SORTED: &str = "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 2\n2 2 -3\n";

#[test]
fn hand_checked_integer_file_connects_to_exact_rank_and_solve() {
    let limits = MatrixMarketLimits::default();
    let matrix = read_matrix_market(SMALL, limits).unwrap();
    assert_eq!(matrix.dimensions(), (2, 2));
    assert_eq!(matrix.entries(), &[(0, 2), (3, -3)]);
    assert_eq!(matrix.rank(Field::Rational, limits.storage), Ok(2));
    assert_eq!(matrix.rank(Field::F2, limits.storage), Ok(1));
    assert_eq!(matrix.rank(Field::F3, limits.storage), Ok(1));

    let LinearSystem::Consistent(solution) = matrix
        .solve(&[1, 1], Field::Rational, limits.storage)
        .unwrap()
    else {
        panic!("an invertible rational system must have a solution");
    };
    let x = solution.particular();
    assert_eq!((x[0].numerator(), x[0].denominator()), (1, 2));
    assert_eq!((x[1].numerator(), x[1].denominator()), (-1, 3));
    assert_eq!(solution.kernel_basis().len(), 0);

    assert_eq!(write_matrix_market(&matrix, limits).unwrap(), SORTED);
    assert_eq!(read_matrix_market(SORTED, limits).unwrap(), matrix);
}

#[test]
fn pattern_symmetric_comments_and_crlf_have_hand_checked_coordinates() {
    let limits = MatrixMarketLimits::default();
    let input = "%%MATRIXMARKET matrix coordinate PAtTeRN SYMMETRIC\r\n% adjacency\r\n\r\n\
                 4 4 3\r\n4 2\r\n \t% note\r\n3 3\r\n2 1\r\n";
    let tensor = read_matrix_market_tensor(input, limits).unwrap();
    assert_eq!(tensor.shape().extents(), &[4, 4]);
    assert_eq!(
        tensor.entries(),
        &[(1, 1), (4, 1), (7, 1), (10, 1), (13, 1)]
    );
    assert_eq!(tensor.get(&[1, 3]), Ok(1));
    assert_eq!(tensor.get(&[3, 1]), Ok(1));
    assert_eq!(tensor.get(&[0, 0]), Ok(0));
    let matrix = read_matrix_market(input, limits).unwrap();
    assert_eq!(
        matrix,
        tensor.flatten(&[true, false], limits.storage).unwrap()
    );
    assert_eq!(
        write_matrix_market_tensor(&tensor, limits).unwrap(),
        "%%MatrixMarket matrix coordinate integer general\n4 4 5\n1 2 1\n2 1 1\n2 4 1\n3 3 1\n4 2 1\n"
    );

    let input = "%%MatrixMarket matrix coordinate integer symmetric\n3 3 2\n2 2 0\n3 1 -7";
    let matrix = read_matrix_market(input, limits).unwrap();
    assert_eq!(matrix.entries(), &[(2, -7), (6, -7)]);
}

#[test]
fn signed_boundaries_sparse_shape_and_all_zero_round_trip() {
    let limits = MatrixMarketLimits::default();
    let input = "%%MatrixMarket matrix coordinate integer general\n1000000000 1 3\n\
                 1000000000 1 +9223372036854775807\n2 1 -0\n1 1 -9223372036854775808";
    let matrix = read_matrix_market(input, limits).unwrap();
    assert_eq!(matrix.dimensions(), (1_000_000_000, 1));
    assert_eq!(matrix.entries(), &[(0, i64::MIN), (999_999_999, i64::MAX)]);
    assert_eq!(
        read_matrix_market(&write_matrix_market(&matrix, limits).unwrap(), limits).unwrap(),
        matrix
    );

    let input = "%%MatrixMarket matrix coordinate integer general\n1 9 0\n% end\n";
    let matrix = read_matrix_market(input, limits).unwrap();
    assert_eq!(matrix.dimensions(), (1, 9));
    assert!(matrix.entries().is_empty());
    assert_eq!(
        write_matrix_market(&matrix, limits).unwrap(),
        "%%MatrixMarket matrix coordinate integer general\n1 9 0\n"
    );
}

#[test]
fn generated_round_trips_agree_with_independent_dense_construction() {
    let limits = MatrixMarketLimits::default();
    for mut code in 0..729 {
        let expected = std::array::from_fn::<_, 6, _>(|_| {
            let digit = code % 3 - 1;
            code /= 3;
            digit
        });
        let mut file = String::from("%%MatrixMarket matrix coordinate integer general\n2 3 6\n");
        // Arbitrary row order and explicit zeros; the dense oracle does not
        // use the interchange parser or any of its index conversion logic.
        for i in [3, 1, 5, 0, 4, 2] {
            use std::fmt::Write as _;
            writeln!(file, "{} {} {}", i / 3 + 1, i % 3 + 1, expected[i]).unwrap();
        }
        let tensor = DenseTensor::new(&[2, 3], &expected, limits.storage).unwrap();
        let wanted = tensor
            .to_sparse(limits.storage)
            .unwrap()
            .flatten(&[true, false], limits.storage)
            .unwrap();
        let got = read_matrix_market(&file, limits).unwrap();
        assert_eq!(got, wanted);
        assert_eq!(
            read_matrix_market(&write_matrix_market(&got, limits).unwrap(), limits).unwrap(),
            wanted
        );
    }
}

#[test]
fn rejects_unsupported_banner_and_invalid_records_without_coercion() {
    let limits = MatrixMarketLimits::default();
    for (header, expected) in [
        ("matrix array integer general", MatrixMarketFeature::Format),
        ("matrix coordinate real general", MatrixMarketFeature::Field),
        (
            "matrix coordinate complex general",
            MatrixMarketFeature::Field,
        ),
        (
            "matrix coordinate pattern Hermitian",
            MatrixMarketFeature::Symmetry,
        ),
        (
            "matrix coordinate integer skew-symmetric",
            MatrixMarketFeature::Symmetry,
        ),
        (
            "vector coordinate integer general",
            MatrixMarketFeature::Object,
        ),
    ] {
        let file = format!("%%MatrixMarket {header}\n");
        assert_eq!(
            read_matrix_market(&file, limits),
            Err(Mtx::Unsupported(expected))
        );
    }
    for (body, expected) in [
        ("", Mtx::MissingDimensions),
        ("a 2 1\n", Mtx::InvalidDimensions { line: 2 }),
        ("0 2 0\n", Mtx::Storage(Error::ZeroExtent(0))),
        (
            "2 2 1\n0 1 1\n",
            Mtx::IndexOutOfRange {
                line: 3,
                row: 0,
                column: 1,
            },
        ),
        (
            "2 2 1\n1 3 1\n",
            Mtx::IndexOutOfRange {
                line: 3,
                row: 1,
                column: 3,
            },
        ),
        ("2 2 1\n1 1 1.0\n", Mtx::InvalidInteger { line: 3 }),
        (
            "2 2 1\n1 1 9223372036854775808\n",
            Mtx::IntegerOverflow { line: 3 },
        ),
        (
            "2 2 1\n1 1 -9223372036854775809\n",
            Mtx::IntegerOverflow { line: 3 },
        ),
        ("2 2 1\n1 1\n", Mtx::InvalidRecord { line: 3 }),
        ("2 2 1\n1 1 1 1\n", Mtx::InvalidRecord { line: 3 }),
        (
            "2 2 2\n1 1 2\n% one missing\n",
            Mtx::TooFewRecords {
                expected: 2,
                actual: 1,
            },
        ),
        ("2 2 0\n1 1 2\n", Mtx::ExtraRecord { line: 3 }),
        (
            "2 2 2\n2 1 0\n2 1 4\n",
            Mtx::Storage(Error::DuplicateCoordinate(2)),
        ),
    ] {
        assert_eq!(
            read_matrix_market(
                &format!("%%MatrixMarket matrix coordinate integer general\n{body}"),
                limits
            ),
            Err(expected),
            "{body:?}"
        );
    }
    assert_eq!(
        read_matrix_market("1 2 0\n", limits),
        Err(Mtx::InvalidBanner)
    );
    for (body, expected) in [
        ("2 3 0\n", Mtx::SymmetricNotSquare { line: 2 }),
        ("2 2 1\n1 2\n", Mtx::AboveDiagonal { line: 3 }),
        ("2 2 1\n1 1 0\n", Mtx::InvalidRecord { line: 3 }),
        (
            "2 2 2\n2 1\n2 1\n",
            Mtx::Storage(Error::DuplicateCoordinate(1)),
        ),
    ] {
        assert_eq!(
            read_matrix_market(
                &format!("%%MatrixMarket matrix coordinate pattern symmetric\n{body}"),
                limits
            ),
            Err(expected),
            "{body:?}"
        );
    }
    let file = format!(
        "%%MatrixMarket matrix coordinate integer general\n{} 2 0\n",
        usize::MAX
    );
    assert_eq!(
        read_matrix_market(&file, limits),
        Err(Mtx::Storage(Error::ShapeOverflow))
    );
}

#[test]
fn bounds_apply_to_text_records_symmetry_scratch_and_export() {
    let default = MatrixMarketLimits::default();
    let matrix = read_matrix_market(SMALL, default).unwrap();
    let limits = MatrixMarketLimits {
        max_input_bytes: SMALL.len() - 1,
        ..default
    };
    assert_eq!(read_matrix_market(SMALL, limits), Err(Mtx::InputTooLong));
    let limits = MatrixMarketLimits {
        max_input_bytes: SMALL.len(),
        max_output_bytes: SORTED.len(),
        ..default
    };
    assert_eq!(
        write_matrix_market(&read_matrix_market(SMALL, limits).unwrap(), limits).unwrap(),
        SORTED
    );
    let limits = MatrixMarketLimits {
        max_output_bytes: SORTED.len() - 1,
        ..default
    };
    assert_eq!(
        write_matrix_market(&matrix, limits),
        Err(Mtx::OutputTooLong)
    );

    let limits = MatrixMarketLimits {
        max_line_bytes: 50,
        ..default
    };
    let input = format!("{SMALL}%{}\r\n", "a".repeat(50));
    assert_eq!(
        read_matrix_market(&input, limits),
        Err(Mtx::LineTooLong { line: 5 })
    );
    let limits = MatrixMarketLimits {
        max_line_bytes: 1,
        ..default
    };
    assert_eq!(
        write_matrix_market(&matrix, limits),
        Err(Mtx::LineTooLong { line: 1 })
    );

    let symmetric = "%%MatrixMarket matrix coordinate pattern symmetric\n2 2 1\n2 1\n";
    let mut limits = default;
    limits.storage.max_entries = 1;
    assert_eq!(
        read_matrix_market(symmetric, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Entries)))
    );
    assert_eq!(
        read_matrix_market(
            "%%MatrixMarket matrix coordinate pattern symmetric\n2 2 1\n2 2\n",
            limits
        )
        .unwrap()
        .entries(),
        &[(3, 1)]
    );
    assert_eq!(
        write_matrix_market(&matrix, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Entries)))
    );

    limits = default;
    limits.storage.max_bytes = 0;
    assert_eq!(
        read_matrix_market(SMALL, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Bytes)))
    );
    assert_eq!(
        write_matrix_market(&matrix, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Bytes)))
    );

    limits = default;
    limits.storage.max_work = SMALL.len() - 1;
    assert_eq!(
        read_matrix_market(SMALL, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Work)))
    );
    limits.storage.max_work = SORTED.len();
    assert_eq!(
        write_matrix_market(&matrix, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Work)))
    );

    limits = default;
    limits.storage.max_order = 1;
    assert_eq!(
        read_matrix_market(SMALL, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Order)))
    );
    assert_eq!(
        write_matrix_market(&matrix, limits),
        Err(Mtx::Storage(Error::LimitExceeded(Resource::Order)))
    );

    let tensor = DenseTensor::new(&[2], &[1, 2], default.storage)
        .unwrap()
        .to_sparse(default.storage)
        .unwrap();
    assert_eq!(
        write_matrix_market_tensor(&tensor, default),
        Err(Mtx::Storage(Error::OrderMismatch {
            expected: 2,
            actual: 1
        }))
    );
}
