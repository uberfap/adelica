use std::io::{BufRead, Write};
use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::certified_costs::{
    Enclosure, EnclosureError, distance, evaluate, half_perimeter, log2_integer,
};
use tensor_geometry::expression::{Arena, BlockTerm, Op};

fn number(word: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(word, 16).unwrap())
}

fn count(word: &str) -> NonZeroU128 {
    NonZeroU128::new(word.parse().unwrap()).unwrap()
}

fn point(words: &[&str]) -> Point {
    Point::new(number(words[0]), number(words[1])).unwrap()
}

fn block(words: &[&str]) -> Result<Enclosure, EnclosureError> {
    assert_eq!(words.len() % 3, 0);
    let mut xs = vec![0., 1.];
    for group in words.chunks(3) {
        let x = number(group[0]);
        assert!((0. ..=1.).contains(&x));
        if !xs.contains(&x) {
            xs.push(x);
        }
    }
    let mut arena = Arena::new(xs.iter().map(|&x| Point::new(x, 0.).unwrap()).collect())?;
    let ids = (0..xs.len())
        .map(|i| arena.site(i))
        .collect::<Result<Vec<_>, _>>()?;
    let whole = arena.placement(&ids)?;
    let mut terms = Vec::new();
    for group in words.chunks(3) {
        let x = number(group[0]);
        let child = if x == 0. {
            arena.push(whole, Op::Unit)?
        } else {
            let at = arena.placement(&[ids[0], ids[xs.iter().position(|&y| y == x).unwrap()]])?;
            let wire = arena.push(
                at,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(2).unwrap(),
                },
            )?;
            let lift = arena.push(whole, Op::Lift { child: wire })?;
            arena.push(
                whole,
                Op::Power {
                    child: lift,
                    copies: count(group[1]),
                },
            )?
        };
        terms.push(BlockTerm {
            child,
            copies: count(group[2]),
        });
    }
    let root = arena.push(whole, Op::BlockSum { terms })?;
    Ok(evaluate(&arena.plan(&[root])?)?[0])
}

fn probe(words: &[&str]) -> Result<Enclosure, EnclosureError> {
    match words {
        ["d", ax, ay, bx, by] => distance(point(&[ax, ay]), point(&[bx, by])),
        ["h", args @ ..] => {
            assert_eq!(args.len() % 2, 0);
            half_perimeter(&args.chunks(2).map(point).collect::<Vec<_>>())
        }
        ["l", n] => Ok(log2_integer(count(n))),
        ["a", x, y] => Enclosure::exact(number(x))?.checked_add(Enclosure::exact(number(y))?),
        ["m", x, y] => Enclosure::exact(number(x))?.checked_mul(Enclosure::exact(number(y))?),
        ["q", x, y] => Enclosure::exact(number(x))?.checked_div(Enclosure::exact(number(y))?),
        ["x", x, y] => {
            Ok(Enclosure::exact(number(x))?.nonnegative_difference(Enclosure::exact(number(y))?))
        }
        ["g", x] => Enclosure::exact(number(x))?.checked_log2(),

        ["b", args @ ..] => block(args),
        _ => panic!("bad fixture request"),
    }
}

fn main() -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let words = line.split_whitespace().collect::<Vec<_>>();
        match probe(&words) {
            Ok(x) => writeln!(
                out,
                "{:016x} {:016x}",
                x.lower().to_bits(),
                x.upper().to_bits()
            )?,
            Err(e) => writeln!(out, "ERR {e:?}")?,
        }
    }
    Ok(())
}
