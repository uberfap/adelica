use adelica_entropy_flows_experiment::{Edge, Node, Topology};
use std::num::NonZeroU128;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let edge = |child, copies| Edge {
        child,
        copies: NonZeroU128::new(copies).expect("positive"),
    };
    let groups = [edge(0, 1), edge(1, 1)];
    let power = [edge(2, 7)];
    let ops = [
        Node::Terminal,
        Node::Terminal,
        Node::Block(&groups),
        Node::Linear(&power),
    ];
    let graph = Topology::new(&ops, 3)?;
    let scale = [0., 0., 1., 0.];
    let reference = graph.evaluate(&[0., 2., 0., 0.], &scale)?;
    let target = graph.evaluate(&[0., 3., 0., 0.], &scale)?;
    let fixed = reference.retarget(&target)?;
    let loss = fixed
        .regret
        .checked_value()
        .expect("finite regression fixture");
    // Old group rank masses 1 and 4; new masses 1 and 8.
    let oracle = 7. * ((9_f64 / 5.).log2() - 4. / 5.);
    assert!((loss - oracle).abs() < 1e-12);
    println!(
        "target {:.9}, frozen-policy loss {:.9}",
        target.root_height(),
        loss
    );
    Ok(())
}
