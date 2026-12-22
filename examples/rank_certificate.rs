//! Recheck a rank witness without trusting the producer's elimination trace.

use tensor_geometry::explicit::rank_certificate::{
    LowerRankWitness, RankCertificate, RankCertificateField, RankMinor, UpperRankWitness,
    verify_rank_certificate,
};
use tensor_geometry::explicit::{Limits, PrimeField, SparseTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    // Rows [2, 1, 0], [4, 2, 0]. The last column is implicit zero.
    let matrix = SparseTensor::new(
        &[2, 3],
        &[([0, 0], 2), ([0, 1], 1), ([1, 0], 4), ([1, 1], 2)],
        limits,
    )?
    .flatten(&[true, false], limits)?;
    let five = PrimeField::new(5)?;
    let lower = LowerRankWitness::RationalModularMinor {
        minor: RankMinor {
            rows: &[0],
            columns: &[0],
        },
        field: five,
    };
    let probe = verify_rank_certificate(
        (&matrix).into(),
        RankCertificateField::Rational,
        RankCertificate {
            lower: Some(lower),
            upper: None,
        },
        limits,
    )?;
    assert_eq!(
        (probe.lower(), probe.upper(), probe.exact_rank()),
        (1, 2, None)
    );

    let upper = UpperRankWitness::RationalColumnSpan {
        basis_columns: &[0],
        numerators: &[1, 1, 0],
        denominators: &[1, 2, 1],
    };
    let checked = verify_rank_certificate(
        (&matrix).into(),
        RankCertificateField::Rational,
        RankCertificate {
            lower: Some(lower),
            upper: Some(upper),
        },
        limits,
    )?;
    assert_eq!(checked.exact_rank(), Some(1));
    println!(
        "Rational rank is {}: a nonzero minor proves ≥{}, and the verified column span proves ≤{}.",
        checked.exact_rank().expect("the bounds meet"),
        checked.lower(),
        checked.upper(),
    );
    Ok(())
}
