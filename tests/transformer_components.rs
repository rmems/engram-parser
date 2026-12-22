// SPDX-License-Identifier: MIT OR Apache-2.0

//! Component view golden snapshots and integration checks (RM-1799).

mod common;
use common::*;

use engram_parser::analysis::transformer::{
    ComponentKind, FeedForwardKind, RoleConfidence, RoleScope, TensorRole, discover_topology,
    discover_topology_from_parts,
};
use engram_parser::{
    CheckpointMetadata, GgufBackend, TensorDType, TensorInfo, TensorLocation, TensorShape,
};
use std::fs;
use std::path::Path;

const HIDDEN: usize = 8;
const FFN: usize = 16;
const VOCAB: usize = 32;

fn f32_tensor(name: &'static str, dims_innermost_first: Vec<usize>) -> TensorSpec {
    let n: usize = dims_innermost_first.iter().product();
    TensorSpec {
        name,
        dims: dims_innermost_first,
        ggml_type: GGML_F32,
        payload: f32_vec_to_le_bytes(&vec![0.0; n]),
    }
}

fn dense_gguf() -> GgufBackend {
    let kv = [
        ("general.alignment", KvValue::U32(ALIGNMENT)),
        ("general.architecture", KvValue::Str("llama")),
        ("llama.block_count", KvValue::U32(2)),
    ];
    let mut tensors = vec![
        f32_tensor("token_embd.weight", vec![HIDDEN, VOCAB]),
        f32_tensor("output_norm.weight", vec![HIDDEN]),
        f32_tensor("output.weight", vec![HIDDEN, VOCAB]),
        f32_tensor("rope_freqs.weight", vec![4]),
    ];
    for name in [
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
        "blk.1.attn_norm.weight",
        "blk.1.ffn_norm.weight",
    ] {
        tensors.push(f32_tensor(name, vec![HIDDEN]));
    }
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_output.weight",
    ] {
        tensors.push(f32_tensor(name, vec![HIDDEN, HIDDEN]));
    }
    for name in [
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.1.ffn_gate.weight",
        "blk.1.ffn_up.weight",
    ] {
        tensors.push(f32_tensor(name, vec![HIDDEN, FFN]));
    }
    tensors.push(f32_tensor("blk.0.ffn_down.weight", vec![FFN, HIDDEN]));
    tensors.push(f32_tensor("blk.1.ffn_down.weight", vec![FFN, HIDDEN]));
    tensors.push(f32_tensor("blk.1.custom_probe.weight", vec![3]));
    GgufBackend::from_bytes(build_gguf(&kv, &tensors), "mem://dense-components").expect("parse")
}

fn moe_gguf() -> GgufBackend {
    let n_experts = 4;
    let kv = [
        ("general.alignment", KvValue::U32(ALIGNMENT)),
        ("general.architecture", KvValue::Str("olmoe")),
        ("olmoe.block_count", KvValue::U32(1)),
        ("olmoe.expert_count", KvValue::U32(n_experts as u32)),
    ];
    let tensors = vec![
        f32_tensor("token_embd.weight", vec![HIDDEN, VOCAB]),
        f32_tensor("output_norm.weight", vec![HIDDEN]),
        f32_tensor("blk.0.attn_norm.weight", vec![HIDDEN]),
        f32_tensor("blk.0.attn_qkv.weight", vec![HIDDEN, 3 * HIDDEN]),
        f32_tensor("blk.0.attn_output.weight", vec![HIDDEN, HIDDEN]),
        f32_tensor("blk.0.ffn_norm.weight", vec![HIDDEN]),
        f32_tensor("blk.0.ffn_gate_inp.weight", vec![HIDDEN, n_experts]),
        f32_tensor("blk.0.ffn_gate_exps.weight", vec![HIDDEN, FFN, n_experts]),
        f32_tensor("blk.0.ffn_up_exps.weight", vec![HIDDEN, FFN, n_experts]),
        f32_tensor("blk.0.ffn_down_exps.weight", vec![FFN, HIDDEN, n_experts]),
    ];
    GgufBackend::from_bytes(build_gguf(&kv, &tensors), "mem://moe-components").expect("parse")
}

fn mock(name: &str, dims: &[usize]) -> TensorInfo {
    TensorInfo::new(
        name,
        TensorDType::BF16,
        TensorShape::outermost_first(dims.to_vec()),
        dims.iter().product::<usize>() * 2,
        TensorLocation::new("model.safetensors", 0, None),
    )
}

fn golden_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/golden")
        .join(name)
}

#[test]
fn dense_gguf_components_match_golden() {
    let topo = discover_topology(&dense_gguf());
    let json = topo.components().to_json();
    let expected =
        fs::read_to_string(golden_path("transformer_components_dense.json")).expect("golden file");
    assert_eq!(json, expected.trim_end());
}

#[test]
fn moe_gguf_components_match_golden() {
    let topo = discover_topology(&moe_gguf());
    let json = topo.components().to_json();
    let expected =
        fs::read_to_string(golden_path("transformer_components_moe.json")).expect("golden file");
    assert_eq!(json, expected.trim_end());
}

#[test]
fn stacked_expert_projections_belong_to_one_conditional_component() {
    let gate = "model.layers.0.mlp.gate.weight";
    let fused = "model.layers.0.mlp.experts.gate_up_proj";
    let down = "model.layers.0.mlp.experts.down_proj";
    let inv = [
        mock(gate, &[8, 32]),
        mock(fused, &[8, 128, 32]),
        mock(down, &[8, 32, 64]),
    ];
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    let layer = topo.layer(0).unwrap();
    assert_eq!(layer.feed_forward, FeedForwardKind::Moe);
    assert_eq!(layer.expert_count, Some(8));
    assert!(layer.has_router);
    assert!(!layer.has_dense_mlp);
    assert_eq!(topo.tensor(gate).unwrap().role, TensorRole::MoeRouter);
    for (name, role) in [(fused, TensorRole::MlpGateUp), (down, TensorRole::MlpDown)] {
        let t = topo.tensor(name).unwrap();
        assert_eq!((t.role, t.scope), (role, RoleScope::StackedExperts));
        assert_eq!(t.confidence, RoleConfidence::Heuristic);
        assert!(t.evidence.contains(&"consistent_leading_expert_axis"));
    }

    let view = topo.components();
    assert!(view.unclassified.is_empty());
    let components = &view.layers[0].components;
    assert_eq!(components.len(), 2);
    assert_eq!(components[0].kind, ComponentKind::MoeRouter);
    let stacked = &components[1];
    assert_eq!(stacked.kind, ComponentKind::StackedExperts);
    assert!(stacked.conditional && stacked.is_gate);
    assert_eq!(stacked.parameter_count, 8 * (128 * 32 + 32 * 64));
    assert_eq!(
        stacked
            .members
            .iter()
            .map(|m| m.name.as_str())
            .collect::<Vec<_>>(),
        [down, fused]
    );
}

#[test]
fn gpt_oss_bf16_input_first_experts_include_their_biases() {
    let inv = [
        mock("model.layers.0.mlp.router.weight", &[32, 2880]),
        mock("model.layers.0.mlp.router.bias", &[32]),
        mock("model.layers.0.mlp.experts.gate_up_proj", &[32, 2880, 5760]),
        mock("model.layers.0.mlp.experts.gate_up_proj_bias", &[32, 5760]),
        mock("model.layers.0.mlp.experts.down_proj", &[32, 2880, 2880]),
        mock("model.layers.0.mlp.experts.down_proj_bias", &[32, 2880]),
    ];
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    let layer = topo.layer(0).unwrap();
    assert_eq!(layer.expert_count, Some(32));
    assert!(!layer.has_dense_mlp);
    let view = topo.components();
    let groups = &view.layers[0].components;
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].kind, ComponentKind::MoeRouter);
    assert_eq!(groups[0].parameter_count, 32 * (2880 + 1));
    assert_eq!(groups[1].kind, ComponentKind::StackedExperts);
    assert_eq!(groups[1].members.len(), 4);
    assert_eq!(groups[1].parameter_count, 32 * (2880 + 1) * (5760 + 2880));
    assert!(view.unclassified.is_empty());
}

#[test]
fn input_first_bias_requires_the_output_dimension() {
    let bias = "model.layers.0.mlp.experts.up_proj.bias";
    let mut inv = vec![
        mock("model.layers.0.mlp.router.weight", &[8, 32]),
        mock("model.layers.0.mlp.experts.up_proj.weight", &[8, 32, 64]),
        mock(bias, &[8, 32]),
    ];
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert_eq!(topo.layer(0).unwrap().expert_count, Some(8));
    assert_eq!(
        topo.tensor(bias).unwrap().confidence,
        RoleConfidence::Ambiguous
    );
    inv[2] = mock(bias, &[8, 64]);
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert_eq!(topo.tensor(bias).unwrap().scope, RoleScope::StackedExperts);

    // Both orders fit without the router. Only the expert axis is certain.
    inv[0] = mock("model.layers.0.mlp.experts.down_proj.weight", &[8, 64, 32]);
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert_eq!(topo.layer(0).unwrap().expert_count, Some(8));
    assert_eq!(
        topo.tensor(bias).unwrap().confidence,
        RoleConfidence::Ambiguous
    );
}

#[test]
fn stacked_expert_gate_is_a_projection_distinct_from_the_router() {
    let gate = "model.layers.0.mlp.experts.gate.weight";
    let gate_bias = "model.layers.0.mlp.experts.gate.bias";
    let router = "model.layers.0.mlp.gate.weight";
    let router_bias = "model.layers.0.mlp.gate.bias";
    let inv = [
        mock(router_bias, &[8]),
        mock(gate, &[8, 64, 32]),
        mock(gate_bias, &[8, 64]),
        mock("model.layers.0.mlp.experts.down_proj", &[8, 32, 64]),
        mock(router, &[8, 32]),
    ];
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert_eq!(topo.tensor(router).unwrap().role, TensorRole::MoeRouter);
    assert_eq!(
        topo.tensor(router_bias).unwrap().role,
        TensorRole::MoeRouter
    );
    assert_eq!(topo.tensor(gate).unwrap().role, TensorRole::MlpGate);
    assert_eq!(topo.tensor(gate_bias).unwrap().role, TensorRole::MlpGate);
    assert_eq!(topo.layer(0).unwrap().expert_count, Some(8));
    let view = topo.components();
    let router = &view.layers[0].components[0];
    assert_eq!(router.kind, ComponentKind::MoeRouter);
    assert_eq!(router.parameter_count, 8 * (32 + 1));
    let stacked = view.layers[0]
        .components
        .iter()
        .find(|c| c.kind == ComponentKind::StackedExperts)
        .unwrap();
    assert!(stacked.members.iter().any(|m| m.name == gate));
    assert_eq!(stacked.parameter_count, 8 * (2 * 64 * 32 + 64));
    assert!(view.unclassified.is_empty());
}

#[test]
fn stacked_experts_do_not_confirm_an_unmatched_router_bias() {
    let bias = "model.layers.0.mlp.gate.bias";
    for (weight, width) in [("router", 8), ("gate", 4)] {
        let inv = [
            mock(bias, &[width]),
            mock(&format!("model.layers.0.mlp.{weight}.weight"), &[8, 32]),
            mock("model.layers.0.mlp.experts.gate_up_proj", &[8, 128, 32]),
            mock("model.layers.0.mlp.experts.down_proj", &[8, 32, 64]),
        ];
        let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
        assert_eq!(
            topo.tensor(bias).unwrap().confidence,
            RoleConfidence::Ambiguous
        );
        assert_eq!(topo.layer(0).unwrap().expert_count, Some(8));
    }
}

#[test]
fn stacked_expert_bias_requires_a_confirmed_matching_weight() {
    let bias = "model.layers.0.mlp.experts.gate_up_proj.bias";
    let down = "model.layers.0.mlp.experts.down_proj.bias";
    let alias = "model.layers.0.mlp.experts.w13.bias";
    let inv = [
        mock(bias, &[8, 128]),
        mock(down, &[8, 64]),   // Wrong output width.
        mock(alias, &[8, 128]), // Same role but no w13 weight.
        mock(
            "model.layers.0.mlp.experts.gate_up_proj.weight",
            &[8, 128, 32],
        ),
        mock("model.layers.0.mlp.experts.down_proj", &[8, 32, 64]),
    ];
    // A matching bias cannot validate the expert axis on its own.
    let isolated = discover_topology_from_parts(&inv[..4], &CheckpointMetadata::new());
    assert_eq!(isolated.layer(0).unwrap().expert_count, None);
    assert_eq!(
        isolated.tensor(bias).unwrap().confidence,
        RoleConfidence::Ambiguous
    );

    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert_eq!(topo.tensor(bias).unwrap().scope, RoleScope::StackedExperts);
    assert!(!topo.layer(0).unwrap().has_dense_mlp);
    let view = topo.components();
    let stacked = &view.layers[0].components[0];
    assert_eq!(stacked.kind, ComponentKind::StackedExperts);
    assert_eq!(stacked.parameter_count, 8 * (128 * 32 + 32 * 64 + 128));
    assert_eq!(view.unclassified.len(), 2);
    for name in [down, alias] {
        assert_eq!(
            topo.tensor(name).unwrap().confidence,
            RoleConfidence::Ambiguous
        );
    }
}

#[test]
fn separate_stacked_experts_preserve_real_dense_and_shared_projections() {
    let inv = [
        mock("model.layers.0.mlp.experts.gate_proj.weight", &[8, 64, 32]),
        mock("model.layers.0.mlp.experts.up_proj.weight", &[8, 64, 32]),
        mock("model.layers.0.mlp.experts.down_proj.weight", &[8, 32, 64]),
        mock("model.layers.0.mlp.up_proj.weight", &[128, 32]),
        mock("model.layers.0.mlp.down_proj.weight", &[32, 128]),
        mock("model.layers.0.mlp.shared_expert.up_proj.weight", &[64, 32]),
    ];
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    let layer = topo.layer(0).unwrap();
    assert_eq!(layer.expert_count, Some(8));
    assert!(layer.has_dense_mlp && layer.has_shared_expert);
    assert!(!layer.has_router);
    let view = topo.components();
    let groups: Vec<_> = view.layers[0]
        .components
        .iter()
        .map(|c| (c.kind, c.members.len()))
        .collect();
    assert_eq!(
        groups,
        [
            (ComponentKind::MlpBlock, 2),
            (ComponentKind::StackedExperts, 3),
            (ComponentKind::SharedExpert, 1),
        ]
    );
}

#[test]
fn conflicting_expert_shapes_stay_unclassified() {
    let fused = "model.layers.0.mlp.experts.gate_up_proj";
    let down = "model.layers.0.mlp.experts.down_proj";
    for (router_shape, fused_shape, down_shape) in [
        ([4, 32], [8, 128, 32], &[8, 32, 64][..]), // router disagrees
        ([8, 32], [8, 128, 32], &[4, 32, 64]),     // leading axes disagree
        ([8, 32], [8, 128, 32], &[8, 16, 64]),     // hidden widths disagree
        ([8, 32], [8, 128, 32], &[8, 32, 32]),     // fused width disagrees
        ([8, 32], [8, 32, 128], &[8, 32, 64]),     // mixed matrix orientations
        ([8, 32], [8, 129, 32], &[8, 32, 64]),     // odd fused width
        ([0, 32], [0, 128, 32], &[0, 32, 64]),     // empty expert axis
        ([8, 32], [8, 128, 32], &[32, 64, 8]),     // expert axis last
        ([8, 32], [8, 128, 32], &[32, 64]),        // missing expert axis
    ] {
        let inv = [
            mock("model.layers.0.mlp.gate.weight", &router_shape),
            mock(fused, &fused_shape),
            mock(down, down_shape),
        ];
        let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
        let layer = topo.layer(0).unwrap();
        assert_eq!(
            layer.expert_count, None,
            "{router_shape:?} {fused_shape:?} {down_shape:?}"
        );
        assert!(!layer.has_dense_mlp);
        assert!(!layer.has_router);
        for name in [fused, down] {
            let t = topo.tensor(name).unwrap();
            assert_eq!(t.role, TensorRole::Unknown);
            assert_eq!(t.confidence, RoleConfidence::Ambiguous);
            assert!(t.evidence.contains(&"unconfirmed_expert_axis"));
        }
        let view = topo.components();
        assert!(view.layers[0].components.is_empty());
        assert_eq!(view.unclassified.len(), 3);
    }
}

#[test]
fn only_matching_weights_in_the_same_block_confirm_an_expert_axis() {
    let up = "model.layers.0.mlp.experts.up_proj.weight";
    let mut inv = vec![
        mock(up, &[8, 64, 32]),
        mock("model.layers.0.other.gate.weight", &[8, 32]),
        mock("model.layers.0.mlp.experts.down_proj.scales", &[8, 32, 64]),
        mock("model.layers.0.mlp.experts.gate_proj.bias", &[8, 64, 32]),
        mock("model.layers.0.mlp.experts.custom", &[8, 64, 32]),
        mock("model.layers.1.mlp.experts.down_proj", &[8, 32, 64]),
        mock("model.layers.2.mlp.up_proj.weight", &[8, 64, 32]),
    ];
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert!(!topo.summary.is_moe);
    assert_eq!(
        topo.tensor(up).unwrap().confidence,
        RoleConfidence::Ambiguous
    );
    assert!(!topo.layer(0).unwrap().has_dense_mlp);
    assert!(topo.layer(2).unwrap().has_dense_mlp);

    inv.push(mock("model.layers.0.mlp.gate.weight", &[8, 32]));
    let topo = discover_topology_from_parts(&inv, &CheckpointMetadata::new());
    assert_eq!(topo.layer(0).unwrap().expert_count, Some(8));
    assert_eq!(topo.tensor(up).unwrap().scope, RoleScope::StackedExperts);
    assert_eq!(
        topo.tensor("model.layers.0.other.gate.weight")
            .unwrap()
            .confidence,
        RoleConfidence::Ambiguous
    );
    assert_eq!(topo.layer(1).unwrap().expert_count, None);
}

#[test]
fn hf_moe_inventory_builds_expert_and_shared_components() {
    let mut inv = vec![
        mock("model.layers.0.block_sparse_moe.gate.weight", &[3, HIDDEN]),
        mock(
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            &[FFN, HIDDEN],
        ),
        mock(
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            &[FFN, HIDDEN],
        ),
        mock(
            "model.layers.0.block_sparse_moe.experts.1.w2.weight",
            &[HIDDEN, FFN],
        ),
    ];
    inv.push(mock(
        "model.layers.0.self_attn.q_proj.weight",
        &[HIDDEN, HIDDEN],
    ));
    let topo = engram_parser::analysis::transformer::discover_topology_from_parts(
        &inv,
        &engram_parser::CheckpointMetadata::new(),
    );
    let view = topo.components();
    let layer = view.layers.first().expect("layer");
    assert!(
        layer
            .components
            .iter()
            .any(|c| c.kind == ComponentKind::MoeRouter)
    );
    assert!(
        layer
            .components
            .iter()
            .any(|c| c.kind == ComponentKind::SharedExpert)
    );
    assert_eq!(
        layer
            .components
            .iter()
            .filter(|c| c.kind == ComponentKind::RoutedExpert)
            .count(),
        2
    );
}

#[test]
fn unclassified_unknown_and_ambiguous_are_sorted() {
    let inv = vec![
        mock("blk.1.custom_probe.weight", &[3]),
        mock("model.layers.0.mlp.gate.weight", &[FFN, HIDDEN]),
    ];
    let topo = engram_parser::analysis::transformer::discover_topology_from_parts(
        &inv,
        &engram_parser::CheckpointMetadata::new(),
    );
    let view = topo.components();
    assert_eq!(view.unclassified.len(), 2);
    assert_eq!(view.unclassified[0].name, "blk.1.custom_probe.weight");
    assert_eq!(view.unclassified[0].confidence, RoleConfidence::Unknown);
    assert_eq!(view.unclassified[1].name, "model.layers.0.mlp.gate.weight");
    assert_eq!(view.unclassified[1].confidence, RoleConfidence::Ambiguous);
    assert_eq!(view.unclassified[1].role, TensorRole::Unknown);
}

#[test]
fn components_json_is_deterministic() {
    let topo = discover_topology(&moe_gguf());
    let a = topo.components().to_json();
    let b = topo.components().to_json();
    assert_eq!(a, b);
}

/// Regenerate `tests/fixtures/golden/transformer_components_*.json`:
/// `UPDATE_GOLDEN=1 cargo test --test transformer_components update_component_goldens -- --ignored`
#[test]
#[ignore = "run manually to refresh golden JSON"]
fn update_component_goldens() {
    if std::env::var("UPDATE_GOLDEN").ok().as_deref() != Some("1") {
        panic!("set UPDATE_GOLDEN=1 to write golden files");
    }
    let dense = discover_topology(&dense_gguf()).components().to_json();
    let moe = discover_topology(&moe_gguf()).components().to_json();
    fs::write(golden_path("transformer_components_dense.json"), dense).unwrap();
    fs::write(golden_path("transformer_components_moe.json"), moe).unwrap();
}
