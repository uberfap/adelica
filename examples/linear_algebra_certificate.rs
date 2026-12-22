//! Write a v1 solution certificate or check one produced by an external solver.

use std::{
    env,
    error::Error,
    fs::File,
    io::{self, Read},
};
use tensor_geometry::explicit::linear_algebra_certificate::{
    LinearAlgebraCertificateClaim, LinearAlgebraCertificateCoefficients,
    LinearAlgebraCertificateField, LinearAlgebraCertificateInterchangeLimits,
    LinearAlgebraCertificateProblem, LinearAlgebraCertificateWitness,
    encode_linear_algebra_certificate, replay_linear_algebra_certificate,
};
use tensor_geometry::explicit::{DenseTensor, Field, Limits, LinearSystem};

fn main() -> Result<(), Box<dyn Error>> {
    let limits = LinearAlgebraCertificateInterchangeLimits::default();
    let a = DenseTensor::new(&[2, 2], &[2, 0, 0, 3], Limits::default())?
        .flatten(&[true, false], Limits::default())?;
    let b = [1, 2];
    let problem = LinearAlgebraCertificateProblem {
        matrix: (&a).into(),
        right_hand_side: Some(&b),
        field: LinearAlgebraCertificateField::Rational,
    };

    let make_certificate = || -> Result<String, Box<dyn Error>> {
        let LinearSystem::Consistent(solution) = a.solve(&b, Field::Rational, limits.exact)? else {
            return Err(io::Error::other("example system should be consistent").into());
        };
        let witness = LinearAlgebraCertificateWitness {
            claim: LinearAlgebraCertificateClaim::Solution,
            coefficients: LinearAlgebraCertificateCoefficients::Rational(solution.particular()),
        };
        Ok(encode_linear_algebra_certificate(problem, witness, limits)?)
    };

    let args: Vec<_> = env::args_os().skip(1).collect();
    let text = match args.as_slice() {
        [] => make_certificate()?,
        [flag] if flag == "--emit" => {
            print!("{}", make_certificate()?);
            return Ok(());
        }
        [flag, file] if flag == "--check" => {
            let mut text = String::new();
            File::open(file)?
                .take(limits.max_text_bytes as u64 + 1)
                .read_to_string(&mut text)?;
            if text.len() > limits.max_text_bytes {
                return Err(
                    io::Error::other("linear algebra certificate file is too large").into(),
                );
            }
            text
        }
        _ => {
            return Err(io::Error::other(
                "usage: linear_algebra_certificate [--emit | --check FILE]",
            )
            .into());
        }
    };
    let verified = replay_linear_algebra_certificate(problem, &text, limits)?;
    if args.is_empty() {
        assert_eq!(verified.claim(), LinearAlgebraCertificateClaim::Solution);
    }
    println!("Exact claim verified: {:?}", verified.claim());
    Ok(())
}
