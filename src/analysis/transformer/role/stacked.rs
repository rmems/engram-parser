// SPDX-License-Identifier: MIT OR Apache-2.0
//! Use same-block weights to resolve the scope of unindexed expert projections.

use std::collections::BTreeMap;

use super::{NameParts, ParamKind, RoleAssignment, RoleConfidence, RoleScope, TensorRole};

struct Candidate<'a> {
    component: String,
    role: TensorRole,
    tensor: &'a mut RoleAssignment,
}

impl<'a> Candidate<'a> {
    fn in_block(t: &'a mut RoleAssignment) -> Option<(String, Self)> {
        if t.scope != RoleScope::Layer || t.param == ParamKind::Other {
            return None;
        }
        let (role, depth) = if let Some(role) = projection_role(t) {
            (role, 2) // experts.<projection>
        } else if t.role == TensorRole::MoeRouter || t.alternatives.contains(&TensorRole::MoeRouter)
        {
            (TensorRole::MoeRouter, 1)
        } else {
            return None;
        };
        let parts = NameParts::new(&t.name);
        if role.is_mlp_projection() && (parts.parent() != "experts" || parts.in_attention) {
            return None;
        }
        let prefix = parts.segments[..parts.segments.len().checked_sub(depth)?].join(".");
        Some((
            prefix,
            Self {
                component: parts.component,
                role,
                tensor: t,
            },
        ))
    }

    fn confirm(self, reason: &'static str) {
        if self.tensor.role != TensorRole::Unknown {
            return; // Preserve existing router confidence and evidence.
        }
        if self.role.is_mlp_projection() {
            self.tensor.scope = RoleScope::StackedExperts;
        }
        self.tensor.role = self.role;
        self.tensor.alternatives.clear();
        self.tensor.confidence = RoleConfidence::Heuristic;
        self.tensor.evidence.push(reason);
    }
}

#[derive(Default)]
struct ExpertBlock<'a> {
    weights: Vec<Candidate<'a>>,
    biases: Vec<Candidate<'a>>,
    routers: Vec<Candidate<'a>>,
}

#[derive(Clone, Copy)]
enum MatrixOrder {
    OutputFirst,
    InputFirst,
}

impl MatrixOrder {
    fn axes(self, a: usize, b: usize) -> (usize, usize) {
        match self {
            Self::OutputFirst => (a, b),
            Self::InputFirst => (b, a),
        }
    }

    fn matches_bias(self, weight: &[usize], bias: &[usize]) -> bool {
        match *weight {
            [experts, _] => bias == [experts], // Router
            [experts, a, b] => bias == [experts, self.axes(a, b).0],
            _ => false,
        }
    }
}

/// Normalize both matrix orders to (experts, hidden, intermediate).
/// A fused gate/up has twice the intermediate width.
fn expert_shape(
    role: TensorRole,
    dims: &[usize],
    order: MatrixOrder,
) -> Option<(usize, usize, usize)> {
    let &[experts, a, b] = dims else {
        return None;
    };
    let (output, input) = order.axes(a, b);
    if experts == 0 || input == 0 || output == 0 {
        return None;
    }
    match role {
        TensorRole::MlpGateUp if output % 2 == 0 => Some((experts, input, output / 2)),
        TensorRole::MlpGate | TensorRole::MlpUp => Some((experts, input, output)),
        TensorRole::MlpDown => Some((experts, output, input)),
        _ => None,
    }
}

impl<'a> ExpertBlock<'a> {
    fn add(&mut self, p: Candidate<'a>) {
        match p.tensor.param {
            ParamKind::Weight if p.role == TensorRole::MoeRouter => self.routers.push(p),
            ParamKind::Weight => self.weights.push(p),
            ParamKind::Bias => self.biases.push(p),
            ParamKind::Other => {}
        }
    }

    fn consistent(&self, order: MatrixOrder) -> bool {
        let Some((first, others)) = self.weights.split_first() else {
            return false;
        };
        let Some(shape @ (experts, hidden, _)) =
            expert_shape(first.role, &first.tensor.dims, order)
        else {
            return false;
        };
        let sibling = others.iter().any(|p| p.role != first.role);
        (sibling || !self.routers.is_empty())
            && others
                .iter()
                .all(|p| expert_shape(p.role, &p.tensor.dims, order) == Some(shape))
            && self
                .routers
                .iter()
                .all(|p| p.tensor.dims == [experts, hidden])
    }

    fn resolve_biases(&mut self, orders: &[MatrixOrder]) {
        if self.biases.is_empty() {
            return;
        }
        // Both the router and an expert projection may be named `gate`.
        let weights: BTreeMap<_, _> = self
            .weights
            .iter()
            .chain(&self.routers)
            .map(|p| ((p.role, p.component.as_str()), p.tensor.dims.as_slice()))
            .collect();
        for p in self.biases.drain(..) {
            let key = (p.role, p.component.as_str());
            let Some(weight) = weights.get(&key) else {
                continue;
            };
            // The expert axis can be certain even if the output axis is not.
            if orders
                .iter()
                .all(|order| order.matches_bias(weight, &p.tensor.dims))
            {
                p.confirm("bias_matches_confirmed_weight");
            }
        }
    }

    fn resolve(mut self) {
        let orders: Vec<_> = [MatrixOrder::OutputFirst, MatrixOrder::InputFirst]
            .into_iter()
            .filter(|&order| self.consistent(order))
            .collect();
        if orders.is_empty() {
            for p in self.weights {
                p.tensor.evidence.push("unconfirmed_expert_axis");
            }
            return;
        }
        self.resolve_biases(&orders);
        for p in self.weights {
            p.confirm("consistent_leading_expert_axis");
        }
        for p in self.routers {
            p.confirm("gate_matches_stacked_expert_axis");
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

/// Match only direct siblings in the same block. Another MLP in this
/// layer must neither confirm the expert axis nor supply its router.
pub(in crate::analysis::transformer) fn refine_stacked_experts(tensors: &mut [RoleAssignment]) {
    if !tensors.iter().any(|t| projection_role(t).is_some()) {
        return;
    }
    let mut blocks = BTreeMap::<String, ExpertBlock>::new();
    for (prefix, candidate) in tensors.iter_mut().filter_map(Candidate::in_block) {
        blocks.entry(prefix).or_default().add(candidate);
    }
    for block in blocks.into_values() {
        block.resolve();
    }
}
