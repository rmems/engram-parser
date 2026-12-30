// SPDX-License-Identifier: MIT OR Apache-2.0

//! Check the public component view against the same open checkpoint as the topology.

use std::collections::BTreeMap;

use engram_parser::Checkpoint;
use engram_parser::analysis::transformer::{
    Component, ComponentKind, RoleConfidence, RoleScope, TensorRole, TransformerComponents,
    TransformerTopology, discover_topology,
};

use super::ModelSpec;

pub(super) fn assert_components(
    ckpt: &dyn Checkpoint,
    topo: &TransformerTopology,
    spec: &ModelSpec,
) {
    let view = topo.components();
    assert_eq!(
        view.to_json(),
        discover_topology(ckpt).components().to_json()
    );

    assert_inventory(ckpt, topo, &view);
    let heads = view
        .global
        .iter()
        .filter(|c| c.kind == ComponentKind::OutputHead)
        .count();
    assert_eq!(heads, usize::from(!topo.summary.tied_embeddings_hint));
    let stack = topo.summary.primary_stack.as_deref().unwrap();
    let mut primary = view.layers.iter().filter(|l| l.stack == stack);
    for i in 0..spec.layers {
        let layer = primary.next().expect("missing primary component layer");
        assert_eq!(layer.index, i);
        assert_feed_forward(&layer.components, stack, i, spec);
    }
    assert!(primary.next().is_none());
}

fn assert_inventory(
    ckpt: &dyn Checkpoint,
    topo: &TransformerTopology,
    view: &TransformerComponents,
) {
    // Remove each name exactly once, including the unclassified tail. A set
    // comparison alone would miss a tensor assigned to two components.
    let mut source = BTreeMap::new();
    for t in ckpt.tensors() {
        assert!(
            source.insert(t.name.as_str(), t).is_none(),
            "duplicate source {}",
            t.name
        );
    }
    let roles: BTreeMap<_, _> = topo
        .tensors()
        .into_iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let mut check = |name: &str, dims: &[usize], dtype: &str, role, confidence| {
        let t = source
            .remove(name)
            .unwrap_or_else(|| panic!("extra or repeated member {name}"));
        assert_eq!(dims, t.shape.dims(), "{name}");
        assert_eq!(dtype, t.dtype.label(), "{name}");
        let a = roles[name];
        assert_eq!((role, confidence), (a.role, a.confidence), "{name}");
    };
    for layer in &view.layers {
        for c in &layer.components {
            assert_eq!(c.stack.as_ref(), Some(&layer.stack));
            assert_eq!(c.layer, Some(layer.index));
        }
    }
    for c in view
        .global
        .iter()
        .chain(view.layers.iter().flat_map(|l| &l.components))
    {
        assert_eq!(
            c.members.iter().map(|m| m.confidence).max(),
            Some(c.weakest_confidence)
        );
        for m in &c.members {
            check(&m.name, &m.dims, &m.dtype, m.role, m.confidence);
            assert!(matches!(
                m.confidence,
                RoleConfidence::Exact | RoleConfidence::Heuristic
            ));
            let a = roles[m.name.as_str()];
            assert_eq!(
                (&c.stack, c.layer, m.scope, m.param),
                (&a.stack, a.layer, a.scope, a.param),
                "{}",
                m.name
            );
        }
    }
    for u in &view.unclassified {
        check(&u.name, &u.dims, &u.dtype, u.role, u.confidence);
        assert!(matches!(
            u.confidence,
            RoleConfidence::Unknown | RoleConfidence::Ambiguous
        ));
        let a = roles[u.name.as_str()];
        assert_eq!(u.alternatives, a.alternatives, "{}", u.name);
        assert_eq!(
            (&u.stack, u.layer, u.scope, u.param),
            (&a.stack, a.layer, a.scope, a.param),
            "{}",
            u.name
        );
    }
    assert!(source.is_empty(), "missing members: {:?}", source.keys());
}

// Compare the same logical projections despite GGUF's leading expert axis
// and Safetensors' one component per expert. No token routing is observed.
fn assert_feed_forward(components: &[Component], stack: &str, i: usize, spec: &ModelSpec) {
    use ComponentKind::{MlpBlock, MoeRouter, RoutedExpert, StackedExperts};
    use TensorRole::{MlpDown, MlpGate, MlpUp};

    let gguf = stack == "blk";
    let label = format!("{stack}.{i}");
    let mut routers = 0;
    let mut blocks = 0;
    for c in components {
        assert_eq!(c.is_router, c.kind == MoeRouter, "{label}");
        assert_eq!(
            c.conditional,
            matches!(c.kind, MoeRouter | RoutedExpert | StackedExperts),
            "{label}"
        );
        if c.kind == MoeRouter {
            routers += 1;
            assert!(!c.is_gate);
            let [router] = c.members.as_slice() else {
                panic!("{label}: expected one router weight")
            };
            let suffix = if gguf { "ffn_gate_inp" } else { "mlp.gate" };
            assert_eq!(router.name, format!("{label}.{suffix}.weight"));
            assert_eq!(router.role, TensorRole::MoeRouter);
            assert_eq!(router.dims, [spec.experts.unwrap(), spec.hidden]);
            assert_eq!(
                router.confidence,
                if gguf {
                    RoleConfidence::Exact
                } else {
                    RoleConfidence::Heuristic
                }
            );
            continue;
        }
        if !matches!(c.kind, MlpBlock | RoutedExpert | StackedExperts) {
            assert!(!c.is_gate);
            continue;
        }
        let (kind, scope) = match spec.experts {
            None => (MlpBlock, RoleScope::Layer),
            Some(_) if gguf => (StackedExperts, RoleScope::StackedExperts),
            Some(_) => (RoutedExpert, RoleScope::Expert(blocks)),
        };
        assert_eq!(c.kind, kind, "{label}");
        assert_eq!(c.expert_index, (kind == RoutedExpert).then_some(blocks));
        assert!(c.is_gate);
        assert_eq!(c.members.len(), 3);
        for (role, projection) in [(MlpDown, "down"), (MlpGate, "gate"), (MlpUp, "up")] {
            let m = c.members.iter().find(|m| m.role == role).unwrap();
            let suffix = match kind {
                StackedExperts => format!("ffn_{projection}_exps"),
                RoutedExpert => format!("mlp.experts.{blocks}.{projection}_proj"),
                _ if gguf => format!("ffn_{projection}"),
                _ => format!("mlp.{projection}_proj"),
            };
            assert_eq!(m.name, format!("{label}.{suffix}.weight"));
            assert_eq!(m.scope, scope, "{}", m.name);
            assert_eq!(m.confidence, RoleConfidence::Exact, "{}", m.name);
            if kind == StackedExperts {
                assert_eq!(m.dims.first().copied(), spec.experts, "{}", m.name);
            }
        }
        blocks += 1;
    }
    assert_eq!(routers, usize::from(spec.experts.is_some()), "{label}");
    assert_eq!(
        blocks,
        if gguf { 1 } else { spec.experts.unwrap_or(1) },
        "{label}"
    );
}
