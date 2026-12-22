//! Evaluate a binary code indicator over two distinct coefficient fields.
use tensor_geometry::{
    explicit::{
        Field, Limits, PrimeField,
        linear_codes::{LinearCode, LinearCodeLimits, LinearCodeTrellisLimits},
    },
    network_execute::{SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let binary = PrimeField::new(2)?;
    let code = LinearCode::from_generator(
        binary,
        3,
        &[&[1, 0, 1], &[0, 1, 1], &[1, 0, 1]],
        LinearCodeLimits::default(),
    )?;
    let cut = [true, false, false];
    let rank = code.cut_rank(&cut, limits)?.rank;
    let support = code.support_size();
    println!(
        "Binary even parity: support {}^{}, cut rank {}^{}",
        support.prime(),
        support.exponent(),
        rank.prime(),
        rank.exponent()
    );
    let trellis = code.trellis(&[2, 0, 1], LinearCodeTrellisLimits::default())?;
    assert_eq!(trellis.state_counts(), &[1, 2, 2, 1]);
    assert!(trellis.trace_word(&[1, 0, 1], limits)?.is_some());
    assert!(trellis.trace_word(&[1, 0, 0], limits)?.is_none());

    let network = trellis.to_sparse_network(limits)?;
    let inputs = network.inputs().collect::<Vec<_>>();
    let result = execute_sparse_network(
        network.indices(),
        &inputs,
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits::default(),
    )?;
    let matrix = result.tensor.flatten(&cut, limits)?;
    let binary_coefficient_rank = matrix.rank(Field::F2, limits)?;
    let ternary_coefficient_rank = matrix.rank(Field::F3, limits)?;
    assert_eq!((binary_coefficient_rank, ternary_coefficient_rank), (2, 2));
    println!(
        "Trellis widths {:?}; explicit ranks over coefficient F2/F3: {binary_coefficient_rank}/{ternary_coefficient_rank}",
        trellis.state_counts()
    );
    Ok(())
}
