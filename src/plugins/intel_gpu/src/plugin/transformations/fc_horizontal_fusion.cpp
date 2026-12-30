// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fc_horizontal_fusion.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string_view>
#include <vector>

#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

namespace {

/// @brief Hints the OS to evict the file-backed Constants that folding @p source reads.
void evict_fold_inputs(const ov::Output<ov::Node>& source) {
    auto* node = source.get_node();
    while (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v1::Transpose>(node)) {
        node = node->get_input_node_ptr(0);
    }
    if (auto* constant = ov::as_type<ov::op::v0::Constant>(node)) {
        ov::weight_sharing::Extension::hint_evict(*constant);
    }
}

bool is_constant_like(const ov::Node* node) {
    for (int depth = 0; depth < 3 && node; ++depth) {
        if (ov::is_type<ov::op::v0::Constant>(node)) {
            return true;
        }
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            node = node->get_input_node_ptr(0);
            continue;
        }
        if (ov::is_type<ov::op::v1::Transpose>(node)) {
            if (!ov::is_type<ov::op::v0::Constant>(node->get_input_node_ptr(1))) {
                return false;
            }
            node = node->get_input_node_ptr(0);
            continue;
        }
        return false;
    }
    return false;
}

bool is_squeezable_to_2d(const ov::PartialShape& pshape, size_t max_rank) {
    if (!pshape.is_static() || pshape.size() < 2) {
        return false;
    }
    if (pshape.size() > 2 && pshape.size() > max_rank) {
        return false;
    }
    const auto shape = pshape.to_shape();
    for (size_t i = 0; i + 2 < shape.size(); ++i) {
        if (shape[i] != 1) {
            return false;
        }
    }
    return true;
}

bool is_channel_bias_shape(const ov::Shape& shape, int64_t expected_n) {
    if (shape.empty() || static_cast<int64_t>(shape.back()) != expected_n) {
        return false;
    }
    return ov::shape_size(shape) == shape.back();
}

ov::Output<ov::Node> reshape_constant_output(const ov::Output<ov::Node>& output, const ov::Shape& target_shape) {
    if (output.get_shape() == target_shape) {
        return output;
    }
    const auto orig_node = output.get_node_shared_ptr();
    std::shared_ptr<ov::Node> reshaped;
    if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(orig_node)) {
        reshaped = std::make_shared<ov::op::v0::Constant>(*constant, target_shape);
    } else {
        std::vector<int64_t> pattern_vals(target_shape.begin(), target_shape.end());
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{pattern_vals.size()}, pattern_vals);
        reshaped = std::make_shared<ov::op::v1::Reshape>(output, pattern, false);
    }
    reshaped->set_friendly_name(orig_node->get_friendly_name());
    ov::copy_runtime_info(orig_node, reshaped);
    return reshaped;
}

}  // namespace

FullyConnectedHorizontalFusion::FullyConnectedHorizontalFusion(bool fuse_mlp_swiglu, bool evict_folded_weights) {
    using namespace ov::pass::pattern;

    // Three FCs connected to the same input
    size_t min_num_fcs_to_fuse = 3;
    // Note:
    // For cldnn, two fcs in mlp will be fused at horizontal fc fusion, and then swiglu will be fused at prepare_primitive_fusion
    // i.e., eltwise((fc + swish), fc) => fused_fc + swiglu => fused_fc_swilgu
    // Onednn gemms are to be handled in a different way (TBD)
    if (fuse_mlp_swiglu) {
        min_num_fcs_to_fuse = 2;
    }
    // Four covers the qkv, z, a and b projections of a linear-attention layer, or Q, K and V next to an indexer query, all
    // reading one input. Larger groups are not fused.
    constexpr size_t max_num_fcs_to_fuse = 4;

    auto is_target_pattern = [min_num_fcs_to_fuse](const Output<Node>& output) {
        const auto fc = ov::as_type_ptr<op::FullyConnected>(output.get_node_shared_ptr());
        if (!fc || !fc->get_input_partial_shape(0).is_dynamic() || fc->get_input_partial_shape(0).rank().is_dynamic()) {
            return false;
        }
        const auto& fc_type_info = fc->get_type_info();
        const bool is_compressed = (fc_type_info == op::FullyConnectedCompressed::get_type_info_static());
        if (!is_compressed && !fc->get_input_element_type(0).is_real()) {
            return false;
        }

        const auto input = fc->input_value(0);
        size_t user_fc_count = 0;
        size_t nodes_with_zp = 0;
        for (const auto& u : input.get_node_shared_ptr()->get_users()) {
            if (u->get_type_info() != fc_type_info) {
                continue;
            }
            const auto fc_user = ov::as_type_ptr<op::FullyConnected>(u);
            if (!fc_user || fc_user->input_value(0) != input) {
                continue;
            }

            // Skip horizontal fusion when the weight is not a constant. The fused-weight Concat
            // created during fusion relies on constant-folding at compile time; with a non-constant
            // weight (e.g. weights provided as runtime inputs) it cannot fold, survives to program
            // build, and may hit formats/types without a Concat implementation. Even when a Concat
            // impl exists, concatenating weights on every inference is pure overhead with no benefit.
            if (!is_constant_like(fc_user->get_input_node_ptr(1))) {
                return false;
            }
            if (!is_compressed && !fc_user->get_input_element_type(1).is_real()) {
                return false;
            }

            const auto num_inputs = fc_user->inputs().size();
            if (is_compressed) {
                if (num_inputs != 4 && num_inputs != 5) {
                    return false;
                }
                if (num_inputs == 5) {
                    nodes_with_zp++;
                }
            } else if (num_inputs != 3) {
                return false;
            }

            for (size_t i = 2; i < num_inputs; ++i) {
                const auto* fc_input = fc_user->get_input_node_ptr(i);
                if (!is_constant_like(fc_input) && !ov::is_type<op::Placeholder>(fc_input)) {
                    return false;
                }
            }
            user_fc_count++;
        }
        return (user_fc_count >= min_num_fcs_to_fuse) && (user_fc_count <= max_num_fcs_to_fuse) &&
               (!is_compressed || nodes_with_zp == user_fc_count || nodes_with_zp == 0);
    };

    auto target_fc = wrap_type<op::FullyConnected, op::FullyConnectedCompressed>(is_target_pattern);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto m_fc = pattern_map.at(target_fc).get_node_shared_ptr();
        const auto& fc_type_info = m_fc->get_type_info();
        const bool is_compressed = (fc_type_info == op::FullyConnectedCompressed::get_type_info_static());
        const auto input = m_fc->input_value(0);
        auto input_node = input.get_node_shared_ptr();
        std::vector<std::shared_ptr<op::FullyConnected>> fc_nodes;
        ov::NodeVector fc_nodes_vec;
        ov::OutputVector weight_nodes;
        ov::OutputVector weight_evict_sources;
        ov::OutputVector scale_nodes;
        ov::OutputVector zp_nodes;
        ov::OutputVector folded_inputs;

        for (auto user : input_node->get_users()) {
            if (user->get_type_info() != fc_type_info) {
                continue;
            }
            auto fc_user = ov::as_type_ptr<op::FullyConnected>(user);
            if (fc_user && fc_user->input_value(0) == input) {
                if (is_compressed) {
                    OPENVINO_ASSERT(fc_user->inputs().size() >= 4, "Compressed FC should have at least 4 inputs");
                }
                fc_nodes.push_back(fc_user);
                fc_nodes_vec.push_back(fc_user);
                weight_evict_sources.push_back(fc_user->input_value(1));
                if (is_compressed) {
                    scale_nodes.push_back(fc_user->input_value(3));
                    if (fc_user->inputs().size() > 4) {
                        zp_nodes.push_back(fc_user->input_value(4));
                    }
                }
            }
        }
        if (fc_nodes.size() < min_num_fcs_to_fuse || fc_nodes.size() > max_num_fcs_to_fuse) {
            return false;
        }
        if (fc_nodes[0]->get_output_partial_shape(0).rank().is_dynamic()) {
            return false;
        }
        const size_t fc_out_rank = fc_nodes[0]->get_output_partial_shape(0).size();

        // Weight layout depends on transpose_b: [N, K] when transpose_b=true (default),
        // [K, N] when transpose_b=false. Leading singleton dims [1, ..., 1, N/K, K/N]
        // (e.g. from MatMulMultiplyFusion) are squeezed to 2D only when weight_rank <= input_rank,
        // so squeezing does not change MatMul/FC output rank.
        const size_t weight_idx = 1;
        const size_t input_rank = static_cast<size_t>(input.get_partial_shape().rank().get_length());
        const size_t max_weight_rank = is_compressed ? 2 : input_rank;
        if (!is_squeezable_to_2d(fc_nodes[0]->get_input_partial_shape(weight_idx), max_weight_rank)) {
            return false;
        }
        const bool transpose_b = fc_nodes[0]->get_transpose_b();
        const auto weight_dtype = fc_nodes[0]->get_input_element_type(weight_idx);
        const auto output_type = fc_nodes[0]->get_output_type();
        const auto output_elem_type = fc_nodes[0]->get_output_element_type(0);
        const auto first_w_shape = fc_nodes[0]->get_input_shape(weight_idx);
        const size_t first_k_axis = transpose_b ? (first_w_shape.size() - 1) : (first_w_shape.size() - 2);
        const auto k_size = first_w_shape[first_k_axis];

        bool transpose_b_scale = true;
        bool transpose_b_zp = true;
        if (is_compressed) {
            const auto first_compressed = ov::as_type_ptr<op::FullyConnectedCompressed>(fc_nodes[0]);
            transpose_b_scale = first_compressed->get_transpose_b_scale();
            transpose_b_zp = first_compressed->get_transpose_b_zp();
        }
        // Scale/ZP are [N, groups] when transposed, [groups, N] otherwise.
        auto get_param_n_axis = [](const ov::Output<ov::Node>& output, bool transposed) -> int64_t {
            const auto rank = static_cast<int64_t>(output.get_partial_shape().size());
            return transposed ? 0 : std::max<int64_t>(0, rank - 1);
        };

        std::vector<int64_t> orig_n_sizes;
        orig_n_sizes.reserve(fc_nodes.size());
        weight_nodes.reserve(fc_nodes.size());
        for (const auto& fc : fc_nodes) {
            if (!is_squeezable_to_2d(fc->get_input_partial_shape(weight_idx), max_weight_rank)) {
                return false;
            }
            if (fc->get_output_partial_shape(0).rank() != static_cast<int64_t>(fc_out_rank)) {
                return false;
            }
            const auto w_shape = fc->get_input_shape(weight_idx);
            const size_t w_n_axis = transpose_b ? (w_shape.size() - 2) : (w_shape.size() - 1);
            const size_t w_k_axis = transpose_b ? (w_shape.size() - 1) : (w_shape.size() - 2);
            if (k_size != w_shape[w_k_axis]) {
                return false;
            }
            if (weight_dtype != fc->get_input_element_type(weight_idx)) {
                return false;
            }
            if (output_type != fc->get_output_type() || output_elem_type != fc->get_output_element_type(0)) {
                return false;
            }
            if (transpose_b != fc->get_transpose_b() || fc->get_weights_layout() == op::FcWeightsLayout::GNK) {
                return false;
            }
            if (is_compressed) {
                const auto fc_compressed = ov::as_type_ptr<op::FullyConnectedCompressed>(fc);
                if (transpose_b_scale != fc_compressed->get_transpose_b_scale() ||
                    transpose_b_zp != fc_compressed->get_transpose_b_zp()) {
                    return false;
                }
            }
            orig_n_sizes.push_back(static_cast<int64_t>(w_shape[w_n_axis]));
            const ov::Shape w_shape_2d{w_shape[w_shape.size() - 2], w_shape.back()};
            weight_nodes.push_back(reshape_constant_output(fc->input_value(weight_idx), w_shape_2d));
        }

        // Concatenates and folds the given constant-like nodes into a Constant right away, instead of relying on ConstantFolding pass:
        // unfolded Concat on weights (e.g. in case of unsupported precision) may then fail the pipeline if the GPU also doesn't support this.
        // So if the concatenation at ov::Model is not possible, the transformation just returns false
        auto concat_and_fold = [](const ov::OutputVector& outputs,
                                  int64_t axis,
                                  std::string_view name_suffix,
                                  const ov::OutputVector* rt_sources = nullptr) -> std::shared_ptr<ov::Node> {
            const auto& reference_shape = outputs.front().get_partial_shape();
            if (!reference_shape.is_static() || axis < 0 || axis >= reference_shape.rank().get_length()) {
                return nullptr;
            }
            for (const auto& output : outputs) {
                const auto& shape = output.get_partial_shape();
                if (!shape.is_static() || shape.rank() != reference_shape.rank() || output.get_element_type() != outputs.front().get_element_type()) {
                    return nullptr;
                }
                for (int64_t dim = 0; dim < shape.rank().get_length(); ++dim) {
                    if (dim != axis && shape[dim] != reference_shape[dim]) {
                        return nullptr;
                    }
                }
            }
            auto concat = std::make_shared<ov::op::v0::Concat>(outputs, axis);
            auto folded = ov::util::get_constant_from_source(concat);
            if (!folded) {
                GPU_DEBUG_TRACE_DETAIL << "FullyConnectedHorizontalFusion: failed to constant-fold the concat of " << name_suffix << std::endl;
                return nullptr;
            }
            const auto nodes = ov::as_node_vector(rt_sources ? *rt_sources : outputs);
            folded->set_friendly_name(nodes[0]->get_friendly_name() + std::string(name_suffix));
            ov::copy_runtime_info(nodes, folded);
            return folded;
        };

        // Fold weights, scales, and zero points before the graph is modified below, so that bailing out leaves the model intact
        auto fused_weight = concat_and_fold(weight_nodes, transpose_b ? 0 : 1, "_fused_weight", &weight_evict_sources);
        if (!fused_weight) {
            return false;
        }
        folded_inputs.insert(folded_inputs.end(), weight_evict_sources.begin(), weight_evict_sources.end());

        std::shared_ptr<ov::Node> fused_scale;
        std::shared_ptr<ov::Node> fused_zps;
        if (is_compressed) {
            fused_scale = concat_and_fold(scale_nodes, get_param_n_axis(scale_nodes[0], transpose_b_scale), "_fused_scale");
            if (!fused_scale) {
                return false;
            }
            folded_inputs.insert(folded_inputs.end(), scale_nodes.begin(), scale_nodes.end());

            if (!zp_nodes.empty()) {
                if (!zp_nodes[0].get_partial_shape().is_static()) {
                    return false;
                }
                const bool single_zp_value = (ov::shape_size(zp_nodes[0].get_shape()) == 1);
                if (single_zp_value) {
                    auto extract_scalar_zp = [](const ov::Output<ov::Node>& zp, int32_t& val) -> bool {
                        if (!zp.get_partial_shape().is_static() || ov::shape_size(zp.get_shape()) != 1) {
                            return false;
                        }
                        auto zp_const = ov::util::get_constant_from_source(zp);
                        if (!zp_const) {
                            return false;
                        }
                        val = zp_const->cast_vector<int32_t>()[0];
                        return true;
                    };
                    int32_t scalar_zp_val = 0;
                    if (!extract_scalar_zp(zp_nodes[0], scalar_zp_val)) {
                        return false;
                    }
                    for (size_t i = 1; i < zp_nodes.size(); ++i) {
                        int32_t cur_zp_val = 0;
                        if (!extract_scalar_zp(zp_nodes[i], cur_zp_val) || cur_zp_val != scalar_zp_val) {
                            return false;
                        }
                    }
                    fused_zps = zp_nodes[0].get_node_shared_ptr();
                } else {
                    fused_zps = concat_and_fold(zp_nodes, get_param_n_axis(zp_nodes[0], transpose_b_zp), "_fused_zps");
                    if (!fused_zps) {
                        return false;
                    }
                    folded_inputs.insert(folded_inputs.end(), zp_nodes.begin(), zp_nodes.end());
                }
            }
        }

        // Collect per-FC biases and post-FC scalar Multiply (+ optional post-Multiply Add) chains.
        // Supported per-branch patterns (any mix across sibling FCs):
        //   - FC(direct_bias?)
        //   - FC -> Add(bias)
        //   - FC(direct_bias?) -> Multiply(scalar)
        //   - FC -> Add(bias) -> Multiply(scalar)
        //   - FC(direct_bias?) -> Multiply(scalar) -> Add(bias)   (e.g. compressed Whisper Q)
        // Missing biases are zero-padded; missing scalar multipliers default to 1.0 when hoisting.
        auto match_channel_add = [&](const ov::Output<ov::Node>& producer,
                                     int64_t expected_n,
                                     ov::Output<ov::Node>& bias_out) -> std::shared_ptr<ov::Node> {
            const auto& target_inputs = producer.get_target_inputs();
            if (target_inputs.size() != 1) {
                return nullptr;
            }
            auto user = target_inputs.begin()->get_node()->shared_from_this();
            if (!ov::is_type<ov::op::v1::Add>(user) || user->get_output_element_type(0) != producer.get_element_type()) {
                return nullptr;
            }
            const bool on_0 = user->input_value(0) == producer;
            const bool on_1 = user->input_value(1) == producer;
            if (on_0 == on_1) {
                return nullptr;
            }
            const auto other = user->input_value(on_0 ? 1 : 0);
            if (!is_constant_like(other.get_node()) || !other.get_partial_shape().is_static()) {
                return nullptr;
            }
            const auto b_shape = other.get_shape();
            if (b_shape.size() > fc_out_rank || !is_channel_bias_shape(b_shape, expected_n)) {
                return nullptr;
            }
            bias_out = other;
            return user;
        };

        auto match_scalar_mul = [&](const ov::Output<ov::Node>& producer,
                                    ov::Output<ov::Node>& scale_out,
                                    std::shared_ptr<ov::op::v0::Constant>& const_out) -> std::shared_ptr<ov::Node> {
            const auto& target_inputs = producer.get_target_inputs();
            if (target_inputs.size() != 1) {
                return nullptr;
            }
            auto user = target_inputs.begin()->get_node()->shared_from_this();
            if (!ov::is_type<ov::op::v1::Multiply>(user) || user->get_output_element_type(0) != producer.get_element_type()) {
                return nullptr;
            }
            const bool on_0 = user->input_value(0) == producer;
            const bool on_1 = user->input_value(1) == producer;
            if (on_0 == on_1) {
                return nullptr;
            }
            const auto other = user->input_value(on_0 ? 1 : 0);
            if (!is_constant_like(other.get_node()) || !other.get_partial_shape().is_static()) {
                return nullptr;
            }
            const auto s_shape = other.get_shape();
            if (s_shape.size() > fc_out_rank || ov::shape_size(s_shape) != 1 || other.get_element_type() != producer.get_element_type()) {
                return nullptr;
            }
            auto folded = ov::util::get_constant_from_source(other);
            if (!folded) {
                return nullptr;
            }
            const auto vals = folded->cast_vector<double>();
            if (vals.empty() || !std::isfinite(vals[0])) {
                return nullptr;
            }
            scale_out = other;
            const_out = folded;
            return user;
        };

        const size_t split_size = fc_nodes.size();
        std::vector<ov::Output<ov::Node>> per_fc_bias(split_size);
        std::vector<std::shared_ptr<ov::Node>> bias_add_users(split_size, nullptr);
        std::vector<std::shared_ptr<ov::Node>> mul_users(split_size, nullptr);
        std::vector<ov::Output<ov::Node>> mul_inputs(split_size);
        std::vector<std::shared_ptr<ov::op::v0::Constant>> mul_consts(split_size, nullptr);
        std::vector<ov::Output<ov::Node>> post_mul_bias(split_size);
        std::vector<std::shared_ptr<ov::Node>> post_mul_add_users(split_size, nullptr);
        bool any_direct_bias = false;
        bool any_add_bias = false;
        bool has_missing_bias = false;
        bool any_mul = false;
        bool any_post_mul_add = false;

        for (size_t i = 0; i < split_size; ++i) {
            const auto& fc = fc_nodes[i];
            ov::Output<ov::Node> cur = fc->output(0);
            if (!ov::is_type<op::Placeholder>(fc->get_input_node_ptr(2))) {
                per_fc_bias[i] = fc->input_value(2);
                any_direct_bias = true;
            } else if (auto add_u = match_channel_add(cur, orig_n_sizes[i], per_fc_bias[i])) {
                bias_add_users[i] = add_u;
                any_add_bias = true;
                cur = add_u->output(0);
            } else {
                has_missing_bias = true;
            }

            if (auto mul_u = match_scalar_mul(cur, mul_inputs[i], mul_consts[i])) {
                mul_users[i] = mul_u;
                any_mul = true;
                cur = mul_u->output(0);

                ov::Output<ov::Node> post_b;
                if (auto post_add_u = match_channel_add(cur, orig_n_sizes[i], post_b)) {
                    if (post_b.get_element_type() == output_elem_type) {
                        post_mul_bias[i] = post_b;
                        post_mul_add_users[i] = post_add_u;
                        any_post_mul_add = true;
                    }
                }
            }
        }

        // If any branch has a post-Multiply Add (e.g. FC -> Mul -> Add alongside FC -> Add),
        // fold any pre-Multiply bias into the post-Multiply Add so that the hoisted sequence
        // is `FusedFC(no bias) -> Multiply -> Add -> VariadicSplit`, allowing both Multiply and
        // Add to fuse into FusedFC as post-ops without leaving unfused kernels after the split.
        auto all_finite = [](const std::shared_ptr<ov::op::v0::Constant>& c) -> bool {
            const auto vals = c->cast_vector<double>();
            return std::all_of(vals.begin(), vals.end(), [](double v) {
                return std::isfinite(v);
            });
        };

        std::shared_ptr<ov::Node> fused_post_mul_bias;
        if (any_post_mul_add) {
            ov::OutputVector eff_post_inputs;
            ov::OutputVector eff_post_evict;
            eff_post_inputs.reserve(split_size);
            bool post_bias_ok = true;
            for (size_t i = 0; i < split_size; ++i) {
                ov::Shape seg_shape(fc_out_rank, 1);
                seg_shape.back() = static_cast<size_t>(orig_n_sizes[i]);

                ov::Output<ov::Node> pre_scaled;
                if (per_fc_bias[i].get_node()) {
                    if (!per_fc_bias[i].get_partial_shape().is_static() ||
                        per_fc_bias[i].get_element_type() != output_elem_type ||
                        !is_channel_bias_shape(per_fc_bias[i].get_shape(), orig_n_sizes[i])) {
                        post_bias_ok = false;
                        break;
                    }
                    eff_post_evict.push_back(per_fc_bias[i]);
                    pre_scaled = reshape_constant_output(per_fc_bias[i], seg_shape);
                    if (mul_users[i]) {
                        auto mul_b = std::make_shared<ov::op::v1::Multiply>(pre_scaled, mul_consts[i]);
                        auto folded_b = ov::util::get_constant_from_source(mul_b);
                        if (!folded_b || !all_finite(folded_b)) {
                            post_bias_ok = false;
                            break;
                        }
                        pre_scaled = folded_b;
                    }
                }

                ov::Output<ov::Node> post_b;
                if (post_mul_bias[i].get_node()) {
                    eff_post_evict.push_back(post_mul_bias[i]);
                    post_b = reshape_constant_output(post_mul_bias[i], seg_shape);
                }

                if (pre_scaled.get_node() && post_b.get_node()) {
                    auto sum_b = std::make_shared<ov::op::v1::Add>(pre_scaled, post_b);
                    auto folded_sum = ov::util::get_constant_from_source(sum_b);
                    if (!folded_sum || !all_finite(folded_sum)) {
                        post_bias_ok = false;
                        break;
                    }
                    eff_post_inputs.push_back(folded_sum);
                } else if (post_b.get_node()) {
                    eff_post_inputs.push_back(post_b);
                } else if (pre_scaled.get_node()) {
                    eff_post_inputs.push_back(pre_scaled);
                } else {
                    eff_post_inputs.push_back(ov::op::v0::Constant::create(output_elem_type, seg_shape, {0}));
                }
            }

            if (post_bias_ok) {
                fused_post_mul_bias = concat_and_fold(eff_post_inputs, static_cast<int64_t>(fc_out_rank) - 1, "_fused_post_bias", &eff_post_evict);
            }
            if (fused_post_mul_bias) {
                folded_inputs.insert(folded_inputs.end(), eff_post_evict.begin(), eff_post_evict.end());
            } else {
                // Fall back: leave post-Multiply Add users downstream of VariadicSplit.
                std::fill(post_mul_add_users.begin(), post_mul_add_users.end(), nullptr);
                any_post_mul_add = false;
            }
        }

        std::shared_ptr<ov::Node> fused_bias;
        if (fused_post_mul_bias || (!any_direct_bias && !any_add_bias)) {
            fused_bias = std::make_shared<op::Placeholder>();
        } else {
            ov::element::Type bias_dtype = ov::element::dynamic;
            size_t min_bias_rank = std::numeric_limits<size_t>::max();
            size_t max_bias_rank = 0;
            bool bias_compatible = true;
            for (size_t i = 0; i < split_size; ++i) {
                if (!per_fc_bias[i].get_node()) {
                    continue;
                }
                if (!per_fc_bias[i].get_partial_shape().is_static()) {
                    bias_compatible = false;
                    break;
                }
                if (bias_dtype == ov::element::dynamic) {
                    bias_dtype = per_fc_bias[i].get_element_type();
                } else if (bias_dtype != per_fc_bias[i].get_element_type()) {
                    bias_compatible = false;
                    break;
                }
                const size_t r = per_fc_bias[i].get_shape().size();
                min_bias_rank = std::min(min_bias_rank, r);
                max_bias_rank = std::max(max_bias_rank, r);
            }

            const bool need_normalize = has_missing_bias || (min_bias_rank != max_bias_rank);
            if (bias_compatible && need_normalize) {
                for (size_t i = 0; i < split_size; ++i) {
                    if (per_fc_bias[i].get_node() && !is_channel_bias_shape(per_fc_bias[i].get_shape(), orig_n_sizes[i])) {
                        bias_compatible = false;
                        break;
                    }
                }
            }

            if (!bias_compatible) {
                if (any_direct_bias) {
                    return false;
                }
                // Keep Add users (and any Multiply users chained after them) unfused if biases are incompatible.
                for (size_t i = 0; i < split_size; ++i) {
                    if (bias_add_users[i]) {
                        bias_add_users[i] = nullptr;
                        mul_users[i] = nullptr;
                        mul_consts[i] = nullptr;
                    }
                }
                any_mul = std::any_of(mul_users.begin(), mul_users.end(), [](const auto& n) { return n != nullptr; });
                fused_bias = std::make_shared<op::Placeholder>();
            } else {
                ov::OutputVector bias_concat_inputs;
                ov::OutputVector bias_evict_sources;
                bias_concat_inputs.reserve(split_size);
                for (size_t i = 0; i < split_size; ++i) {
                    if (per_fc_bias[i].get_node()) {
                        bias_evict_sources.push_back(per_fc_bias[i]);
                        if (need_normalize) {
                            ov::Shape target_shape(max_bias_rank, 1);
                            target_shape.back() = static_cast<size_t>(orig_n_sizes[i]);
                            bias_concat_inputs.push_back(reshape_constant_output(per_fc_bias[i], target_shape));
                        } else {
                            bias_concat_inputs.push_back(per_fc_bias[i]);
                        }
                    } else {
                        ov::Shape zero_shape(max_bias_rank, 1);
                        zero_shape.back() = static_cast<size_t>(orig_n_sizes[i]);
                        bias_concat_inputs.push_back(ov::op::v0::Constant::create(bias_dtype, zero_shape, {0}));
                    }
                }
                fused_bias = concat_and_fold(bias_concat_inputs, static_cast<int64_t>(max_bias_rank) - 1, "_fused_bias", &bias_evict_sources);
                if (!fused_bias) {
                    if (any_direct_bias) {
                        return false;
                    }
                    for (size_t i = 0; i < split_size; ++i) {
                        if (bias_add_users[i]) {
                            bias_add_users[i] = nullptr;
                            mul_users[i] = nullptr;
                            mul_consts[i] = nullptr;
                        }
                    }
                    any_mul = std::any_of(mul_users.begin(), mul_users.end(), [](const auto& n) { return n != nullptr; });
                    fused_bias = std::make_shared<op::Placeholder>();
                } else {
                    folded_inputs.insert(folded_inputs.end(), bias_evict_sources.begin(), bias_evict_sources.end());
                }
            }
        }

        // Prepare hoisted Multiply constant (scalar when all branches share the same value,
        // or per-channel [1, ..., 1, sum(N)] with 1.0 for unscaled branches).
        std::shared_ptr<ov::op::v0::Constant> hoisted_mul_const;
        if (any_mul) {
            bool all_have_mul = true;
            bool all_equal = true;
            double first_val = 0.0;
            bool have_first = false;
            int64_t total_n = 0;
            for (size_t i = 0; i < split_size; ++i) {
                total_n += orig_n_sizes[i];
                if (!mul_users[i]) {
                    all_have_mul = false;
                    all_equal = false;
                    continue;
                }
                const double val = mul_consts[i]->cast_vector<double>()[0];
                if (!have_first) {
                    first_val = val;
                    have_first = true;
                } else if (val != first_val) {
                    all_equal = false;
                }
            }

            if (all_have_mul && all_equal) {
                hoisted_mul_const = mul_consts[0];
            } else {
                std::vector<double> channel_scales;
                channel_scales.reserve(static_cast<size_t>(total_n));
                for (size_t i = 0; i < split_size; ++i) {
                    const double val = mul_users[i] ? mul_consts[i]->cast_vector<double>()[0] : 1.0;
                    channel_scales.insert(channel_scales.end(), static_cast<size_t>(orig_n_sizes[i]), val);
                }
                ov::Shape scale_shape(fc_out_rank, 1);
                scale_shape.back() = static_cast<size_t>(total_n);
                hoisted_mul_const = ov::op::v0::Constant::create(output_elem_type, scale_shape, channel_scales);
            }
            for (size_t i = 0; i < split_size; ++i) {
                if (mul_users[i]) {
                    folded_inputs.push_back(mul_inputs[i]);
                }
            }
        }

        // The fusion can no longer be declined, so the folded sources are not read again. Evicting them earlier would make
        // a declined group re-read them from disk when the callback runs again for its sibling FCs.
        if (evict_folded_weights) {
            for (const auto& source : folded_inputs) {
                evict_fold_inputs(source);
            }
        }

        // Create new fc with merged weights, bias, and (if compressed) scale/zp.
        // GNK FCs are rejected above, so the default NK / KN layout is correct.
        std::shared_ptr<ov::Node> new_fc;
        if (is_compressed) {
            if (fused_zps) {
                new_fc = std::make_shared<op::FullyConnectedCompressed>(input,
                                                                        fused_weight,
                                                                        fused_bias,
                                                                        fused_scale,
                                                                        fused_zps,
                                                                        output_type,
                                                                        transpose_b,
                                                                        transpose_b_scale,
                                                                        transpose_b_zp);
            } else {
                new_fc = std::make_shared<op::FullyConnectedCompressed>(input,
                                                                        fused_weight,
                                                                        fused_bias,
                                                                        fused_scale,
                                                                        output_type,
                                                                        transpose_b,
                                                                        transpose_b_scale,
                                                                        transpose_b_zp);
            }
        } else {
            new_fc = std::make_shared<op::FullyConnected>(input,
                                                          fused_weight,
                                                          fused_bias,
                                                          output_type,
                                                          transpose_b);
        }

        auto new_fc_name = fc_nodes[0]->get_friendly_name() + "_fused_" + std::to_string(split_size) + "FCs";
        new_fc->set_friendly_name(new_fc_name);
        ov::NodeVector rt_sources = fc_nodes_vec;
        for (const auto& add_user : bias_add_users) {
            if (add_user) {
                GPU_DEBUG_TRACE_DETAIL << "Absorbed Add op user " << add_user->get_friendly_name() << " into fused FC "
                                       << new_fc_name << std::endl;
                rt_sources.push_back(add_user);
            }
        }
        copy_runtime_info(rt_sources, new_fc);

        std::shared_ptr<ov::Node> split_input = new_fc;
        if (hoisted_mul_const) {
            auto new_mul = std::make_shared<ov::op::v1::Multiply>(split_input, hoisted_mul_const);
            new_mul->set_friendly_name(new_fc_name + "_mul");
            ov::NodeVector fused_mul_nodes;
            for (const auto& mu : mul_users) {
                if (mu) {
                    fused_mul_nodes.push_back(mu);
                }
            }
            ov::copy_runtime_info(fused_mul_nodes, new_mul);
            split_input = new_mul;
        }
        if (fused_post_mul_bias) {
            auto new_add = std::make_shared<ov::op::v1::Add>(split_input, fused_post_mul_bias);
            new_add->set_friendly_name(new_fc_name + "_add");
            ov::NodeVector fused_add_nodes;
            for (size_t i = 0; i < split_size; ++i) {
                if (post_mul_add_users[i]) {
                    fused_add_nodes.push_back(post_mul_add_users[i]);
                } else if (bias_add_users[i]) {
                    fused_add_nodes.push_back(bias_add_users[i]);
                }
            }
            ov::copy_runtime_info(fused_add_nodes, new_add);
            split_input = new_add;
        }

        // Split output and connect to the orig users
        auto split_name = fc_nodes[0]->get_friendly_name() + "_split";
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {split_input->get_output_partial_shape(0).size() - 1});
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{split_size}, orig_n_sizes);
        auto output_split = std::make_shared<ov::op::v1::VariadicSplit>(split_input, axis_const, split_const);
        copy_runtime_info(fc_nodes_vec, output_split);
        output_split->set_friendly_name(split_name);
        for (size_t i = 0; i < split_size; ++i) {
            auto orig_fc = fc_nodes[i];
            std::shared_ptr<ov::Node> orig_out = orig_fc;
            if (post_mul_add_users[i]) {
                orig_out = post_mul_add_users[i];
            } else if (mul_users[i]) {
                orig_out = mul_users[i];
            } else if (bias_add_users[i]) {
                orig_out = bias_add_users[i];
            }
            output_split->output(i).get_tensor().add_names(orig_out->output(0).get_names());
            for (auto u : orig_out->get_users()) {
                for (size_t idx = 0; idx < u->inputs().size(); ++idx) {
                    if (u->get_input_node_shared_ptr(idx) == orig_out) {
                        u->input(idx).replace_source_output(output_split->output(i));
                    }
                }
            }
            if (post_mul_add_users[i]) {
                post_mul_add_users[i]->clear_control_dependencies();
            }
            if (mul_users[i]) {
                mul_users[i]->clear_control_dependencies();
            }
            if (bias_add_users[i]) {
                bias_add_users[i]->clear_control_dependencies();
            }
            orig_fc->clear_control_dependencies();
        }

        GPU_DEBUG_TRACE_DETAIL << "Created a new fused FC " << new_fc_name << std::endl;
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(target_fc, "FullyConnectedHorizontalFusion");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
