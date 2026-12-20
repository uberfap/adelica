use super::{ExpressionPlan, NodeId, Op, SensitivityError};

pub(super) fn match_nodes(
    source: &ExpressionPlan<'_>,
    source_root: NodeId,
    target: &ExpressionPlan<'_>,
    target_root: NodeId,
) -> Result<Vec<Option<usize>>, SensitivityError> {
    let source_slot = source
        .slot(source_root)
        .ok_or(SensitivityError::OutsidePlan(source_root))?;
    let target_slot = target
        .slot(target_root)
        .ok_or(SensitivityError::OutsidePlan(target_root))?;
    let mut matched = vec![None; source.node_ids().len()];
    let mut used = vec![false; target.node_ids().len()];
    matched[source_slot] = Some(target_slot);
    used[target_slot] = true;
    let mut pending = vec![(source_slot, target_slot)];
    while let Some((i, j)) = pending.pop() {
        let a = source.arena().node(source.node_ids()[i])?;
        let b = target.arena().node(target.node_ids()[j])?;
        if !same_op(a.op, b.op) {
            return Err(SensitivityError::IncompatibleTopology);
        }
        let left = source
            .arena()
            .placement_sites(a.placement)?
            .iter()
            .map(|id| id.index());
        let right = target
            .arena()
            .placement_sites(b.placement)?
            .iter()
            .map(|id| id.index());
        if !left.eq(right) {
            return Err(SensitivityError::IncompatibleTopology);
        }
        for (left, right) in a.op.children().zip(b.op.children()) {
            let l = source.slot(left).expect("reachable source child");
            let r = target.slot(right).expect("reachable target child");
            match matched[l] {
                Some(known) if known == r => {}
                None if !used[r] => {
                    matched[l] = Some(r);
                    used[r] = true;
                    pending.push((l, r));
                }
                _ => return Err(SensitivityError::IncompatibleTopology),
            }
        }
    }
    Ok(matched)
}

fn same_op(a: &Op, b: &Op) -> bool {
    match (a, b) {
        (Op::Unit, Op::Unit) | (Op::Lift { .. }, Op::Lift { .. }) => true,
        (Op::Diagonal { cardinality: a }, Op::Diagonal { cardinality: b }) => a == b,
        (Op::Power { copies: a, .. }, Op::Power { copies: b, .. }) => a == b,
        (Op::Product { children: a }, Op::Product { children: b }) => a.len() == b.len(),
        (Op::BlockSum { terms: a }, Op::BlockSum { terms: b }) => {
            a.iter().map(|x| x.copies).eq(b.iter().map(|x| x.copies))
        }
        _ => false,
    }
}
