//! Compare same-support cubic-cascade controls; matrix construction is untimed.
use tensor_geometry::explicit::{Field, Limits, SparseMatrix, SparseTensor, cubic_pivot};
use tensor_geometry::sparse_rank::{LimitsForAnalysis, Report, Strategy, rank};
use std::hint::black_box;
use std::time::Instant;

fn ladder(n: usize, sign: i64) -> SparseMatrix {
    let dim = 2 * n + 9;
    let x = |t, j| 6 + 2 * t + j;
    let y = dim - 1;
    let mut entries = vec![([0, 0], sign), ([0, 1], 1), ([0, 2], 1)];
    for j in 0..2 {
        let i = 1 + j;
        entries.extend([([i, 0], 1), ([i, 1], 1), ([i, 2], 1), ([i, x(0, j)], 1)]);
    }
    entries.extend([([3, 1], 1), ([4, 2], 1)]);
    for row in 3..6 {
        for col in 3..6 {
            entries.push(([row, col], 1));
        }
    }
    for t in 1..=n {
        for j in 0..2 {
            let i = 6 + 2 * (t - 1) + j;
            entries.extend([
                ([i, x(t - 1, 0)], 1),
                ([i, x(t - 1, 1)], 1),
                ([i, x(t, j)], 1),
            ]);
        }
    }
    for i in dim - 3..dim {
        entries.extend([([i, x(n, 0)], 1), ([i, x(n, 1)], 1), ([i, y], 1)]);
    }
    assert_eq!(entries.len(), 6 * n + 31);
    let limits = Limits::default();
    SparseTensor::new(&[dim, dim], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn run(
    matrix: &SparseMatrix,
    field: Field,
    with_pivot: bool,
) -> (Result<(usize, Report), String>, usize) {
    let options = LimitsForAnalysis::default();
    if with_pivot {
        match cubic_pivot(matrix, [0, 0], field, options.backend) {
            Ok(pivot) => (
                rank(
                    black_box(&pivot.residual),
                    field,
                    Strategy::PeelCyclesAndComponents,
                    options,
                )
                .map(|report| (report.rank + 1, report))
                .map_err(|error| error.to_string()),
                pivot.cancellations,
            ),
            Err(error) => (Err(error.to_string()), 0),
        }
    } else {
        (
            rank(
                black_box(matrix),
                field,
                Strategy::PeelCyclesAndComponents,
                options,
            )
            .map(|report| (report.rank, report))
            .map_err(|error| error.to_string()),
            0,
        )
    }
}

fn main() {
    println!(
        "field,n,sign,path,status,rank,leaves,block_cells,cancellations,median_us,min_us,max_us"
    );
    for field in [Field::Rational, Field::F3] {
        for n in [16, 64, 256, 512] {
            for sign in [1, -1] {
                let matrix = ladder(n, sign);
                let mut times = [Vec::new(), Vec::new()];
                for i in 0..2 {
                    let _ = black_box(run(&matrix, field, i == 1));
                }
                for trial in 0..9 {
                    for path in [trial % 2, 1 - trial % 2] {
                        let time = Instant::now();
                        let result = black_box(run(&matrix, field, path == 1));
                        times[path].push(time.elapsed().as_secs_f64() * 1e6);
                        if let Ok((actual, _)) = result.0 {
                            assert_eq!(actual, 2 * n + 7);
                        }
                    }
                }
                for (i, ts) in times.iter_mut().enumerate() {
                    ts.sort_unstable_by(f64::total_cmp);
                    let path = if i == 0 { "baseline" } else { "one_cubic" };
                    let (result, cancels) = run(&matrix, field, i == 1);
                    match result {
                        Ok((actual, report)) => println!(
                            "{field:?},{n},{sign},{path},ok,{actual},{},{},{cancels},{:.2},{:.2},{:.2}",
                            report.leaf_pivots, report.total_block_cells, ts[4], ts[0], ts[8]
                        ),
                        Err(error) => eprintln!("{field:?},{n},{sign},{path},{error}"),
                    }
                }
            }
        }
    }
}
