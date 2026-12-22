// SPDX-License-Identifier: MIT OR Apache-2.0
//! Use same-block weights to resolve the scope of unindexed expert projections.

use std::collections::BTreeMap;

use super::{NameParts, ParamKind, RoleAssignment, RoleConfidence, RoleScope, TensorRole};

struct Projection<'a> {
    component: String,
    role: TensorRole,
    tensor: &'a mut RoleAssignment,
}

impl Projection<'_> {
    fn confirm(self, reason: &'static str) {
        self.tensor.scope = RoleScope::StackedExperts;
        self.tensor.role = self.role;
        self.tensor.alternatives.clear();
        self.tensor.confidence = RoleConfidence::Heuristic;
        self.tensor.evidence.push(reason);
    }
}

#[derive(Default)]
struct ExpertBlock<'a> {
    weights: Vec<Projection<'a>>,
    biases: Vec<Projection<'a>>,
    routers: Vec<&'a mut RoleAssignment>,
}

/// Normalize outermost-first weights to (experts, hidden, intermediate).
/// A fused gate/up has twice the intermediate width.
fn expert_shape(role: TensorRole, dims: &[usize]) -> Option<(usize, usize, usize)> {
    let &[experts, rows, cols] = dims else {
        return None;
    };
    if experts == 0 || rows == 0 || cols == 0 {
        return None;
    }
    match role {
        TensorRole::MlpGateUp if rows % 2 == 0 => Some((experts, cols, rows / 2)),
        TensorRole::MlpGate | TensorRole::MlpUp => Some((experts, cols, rows)),
        TensorRole::MlpDown => Some((experts, rows, cols)),
        _ => None,
    }
}

impl<'a> ExpertBlock<'a> {
    fn add_projection(&mut self, p: Projection<'a>) {
        match p.tensor.param {
            ParamKind::Weight => self.weights.push(p),
            ParamKind::Bias => self.biases.push(p),
            ParamKind::Other => {}
        }
    }

    fn consistent(&self) -> bool {
        let Some((first, others)) = self.weights.split_first() else {
            return false;
        };
        let Some(shape @ (experts, hidden, _)) = expert_shape(first.role, &first.tensor.dims)
        else {
            return false;
        };
        let sibling = others.iter().any(|p| p.role != first.role);
        (sibling || !self.routers.is_empty())
            && others
                .iter()
                .all(|p| expert_shape(p.role, &p.tensor.dims) == Some(shape))
            && self.routers.iter().all(|t| t.dims == [experts, hidden])
    }

    fn resolve(self) {
        if !self.consistent() {
            for p in self.weights {
                p.tensor.evidence.push("unconfirmed_expert_axis");
            }
            return;
        }

        // Only confirmed weights can establish the expected [experts, output]
        // bias shape. Two names for the same role need not share parameters.
        let bias_shapes: BTreeMap<_, _> = self
            .weights
            .iter()
            .map(|p| (p.component.as_str(), &p.tensor.dims[..2]))
            .collect();
        for p in self.biases {
            if bias_shapes.get(p.component.as_str()).copied() == Some(p.tensor.dims.as_slice()) {
                p.confirm("bias_matches_stacked_weight");
            }
        }
        for p in self.weights {
            p.confirm("consistent_leading_expert_axis");
        }
        for t in self.routers {
            if t.role == TensorRole::Unknown {
                t.role = TensorRole::MoeRouter;
                t.alternatives.clear();
                t.confidence = RoleConfidence::Heuristic;
                t.evidence.push("gate_matches_stacked_expert_axis");
            }
        }
    }
}

// A single candidate role means only the scope remains unresolved.
fn projection_role(t: &RoleAssignment) -> Option<TensorRole> {
    match t.alternatives.as_slice() {
        &[role] if role.is_mlp_projection() => Some(role),
        _ => None,
    }
}

fn is_router_weight(t: &RoleAssignment) -> bool {
    t.param == ParamKind::Weight
        && (t.role == TensorRole::MoeRouter || t.alternatives.contains(&TensorRole::MoeRouter))
}

/// Match only direct siblings in the same block. Another MLP in this
/// layer must neither confirm the expert axis nor supply its router.
pub(in crate::analysis::transformer) fn refine_stacked_experts(tensors: &mut [RoleAssignment]) {
    if !tensors.iter().any(|t| projection_role(t).is_some()) {
        return;
    }
    let mut blocks = BTreeMap::<String, ExpertBlock>::new();
    for t in tensors {
        if t.scope != RoleScope::Layer {
            continue;
        }
        if let Some(role) = projection_role(t) {
            let parts = NameParts::new(&t.name);
            if parts.parent() != "experts" || parts.in_attention {
                continue;
            }
            let prefix = parts.segments[..parts.segments.len() - 2].join(".");
            blocks
                .entry(prefix)
                .or_default()
                .add_projection(Projection {
                    component: parts.component,
                    role,
                    tensor: t,
                });
        } else if is_router_weight(t) {
            let parts = NameParts::new(&t.name);
            let prefix = parts.segments[..parts.segments.len() - 1].join(".");
            blocks.entry(prefix).or_default().routers.push(t);
        }
    }
    for block in blocks.into_values() {
        block.resolve();
    }
}
