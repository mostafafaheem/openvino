// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"

#include <string>
#include <memory>

#include "openvino/core/model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"

#include <transformations/utils/utils.hpp>
#include "plugin/transformations/fc_horizontal_fusion.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_different_output_ports_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto lengths = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{3});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis, lengths);
    ov::OutputVector outputs;
    for (size_t expert = 0; expert < 3; ++expert) {
        auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{8, 256}, {1});
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 2}, {0.125f});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(split->output(expert), weights, bias, scales));
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input, lengths});
    model_ref = model->clone();
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_same_nonzero_output_port) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 256});
    auto lengths = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{2});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis, lengths);
    auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, -1});
    ov::OutputVector outputs;
    for (size_t width : {8, 16, 24}) {
        auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{width, 256}, {1});
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{width, 2}, {0.125f});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(split->output(1), weights, bias, scales);
        outputs.push_back(std::make_shared<ov::op::v1::Reshape>(fc, pattern, true));
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input, lengths});
    auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{48, 256}, {1});
    auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 2}, {0.125f});
    auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(split->output(1), weights, bias, scales);
    auto output_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto output_lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {8, 16, 24});
    auto output_split = std::make_shared<ov::op::v1::VariadicSplit>(fused, output_axis, output_lengths);
    ov::OutputVector reference_outputs;
    for (const auto& output : output_split->outputs()) {
        reference_outputs.push_back(std::make_shared<ov::op::v1::Reshape>(output, pattern, true));
    }
    model_ref = std::make_shared<ov::Model>(reference_outputs, ov::ParameterVector{input, lengths})->clone();
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

namespace {
// `widths.size()` u8 per-channel FCs with zero points (e.g. a linear-attention qkv/z/a/b projection) on one input. FC i has
// weights i + 1, scales 0.125 * (i + 1) and zero points 128 + i, so that the fused constants show the concatenation order.
std::shared_ptr<ov::Model> make_u8_fc_group(const std::vector<size_t>& widths) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
    ov::OutputVector outputs;
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto value = static_cast<float>(i + 1);
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{widths[i], 256}, {value});
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{widths[i], 1}, {0.125F * value});
        auto zps = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{widths[i], 1}, {127.0F + value});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, bias, scales, zps);
        outputs.push_back(std::make_shared<ov::op::v0::Convert>(fc, ov::element::f32));
    }
    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
}
}  // namespace

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_four_fcs) {
    const std::vector<size_t> widths = {64, 32, 16, 16};
    model = make_u8_fc_group(widths);
    {
        // The fused constants: the rows of each FC in order
        std::vector<float> weights_values;
        std::vector<float> scale_values;
        std::vector<float> zp_values;
        for (size_t i = 0; i < widths.size(); ++i) {
            const auto value = static_cast<float>(i + 1);
            weights_values.insert(weights_values.end(), widths[i] * 256, value);
            scale_values.insert(scale_values.end(), widths[i], 0.125F * value);
            zp_values.insert(zp_values.end(), widths[i], 127.0F + value);
        }
        const size_t rows = scale_values.size();
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, 256});
        auto weights = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{rows, 256}, weights_values);
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{rows, 1}, scale_values);
        auto zps = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{rows, 1}, zp_values);
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, bias, scales, zps);
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{widths.size()}, widths);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fused, axis, lengths);
        ov::OutputVector outputs;
        for (const auto& output : split->outputs()) {
            outputs.push_back(std::make_shared<ov::op::v0::Convert>(output, ov::element::f32));
        }
        model_ref = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    }
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_five_fcs_no_fusion) {
    model = make_u8_fc_group({64, 32, 16, 16, 16});
    manager.register_pass<FullyConnectedHorizontalFusion>();
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_no_bias_no_zp) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias1, scale_fused);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_parameter_weights_no_fusion) {
    // Weights-as-inputs / share_weights rewrites weight Constants into Parameters. The fused-weight
    // Concat would be unfoldable and reach GPU program build (no i4/u4 concat kernel). Horizontal
    // fusion must NOT fire in this case, so model_ref is identical to model (3 separate FCs).
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1, weight2, weight3});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1, weight2, weight3});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_convert_parameter_weights_no_fusion) {
    // Convert(Parameter) weight form must also block horizontal fusion (is_constant returns false
    // because the Convert input is a Parameter, not a Constant).
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        auto weight3_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Convert>(weight1_p, ov::element::f16);
        auto weight2 = std::make_shared<ov::op::v0::Convert>(weight2_p, ov::element::f16);
        auto weight3 = std::make_shared<ov::op::v0::Convert>(weight3_p, ov::element::f16);
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1_p, weight2_p, weight3_p});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{512, 4096});
        auto weight3_p = std::make_shared<ov::op::v0::Parameter>(ov::element::u4, ov::Shape{128, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Convert>(weight1_p, ov::element::f16);
        auto weight2 = std::make_shared<ov::op::v0::Convert>(weight2_p, ov::element::f16);
        auto weight3 = std::make_shared<ov::op::v0::Convert>(weight3_p, ov::element::f16);
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input, weight1_p, weight2_p, weight3_p});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_bias_no_zp) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");

        auto bias1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1024});
        auto bias2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 512});
        auto bias3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 128});
 
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1664});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias_fused, scale_fused);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_eltwise_bias_zp) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
 
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);

        auto add_input1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1024});
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, add_input1);

        auto add_input2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 512});
        auto add2 = std::make_shared<ov::op::v1::Add>(fc2, add_input2);

        auto add_input3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 128});
        auto add3 = std::make_shared<ov::op::v1::Add>(fc3, add_input3);

        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(add1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(add2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(add3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1664});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias_fused, scale_fused);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_eltwise_bias_zp_scaling) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        weight3->set_friendly_name("weight1_3");

        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();

        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3);

        auto add_input1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1024});
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, add_input1);

        auto add_input2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 512});
        auto add2 = std::make_shared<ov::op::v1::Add>(fc2, add_input2);

        auto add_input3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 128});
        auto add3 = std::make_shared<ov::op::v1::Add>(fc3, add_input3);

        const std::vector<float> scale_factor = {8.f};
        auto mul_input1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul1 = std::make_shared<ov::op::v1::Multiply>(add1, mul_input1);

        auto mul_input2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(add2, mul_input2);

        auto mul_input3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul3 = std::make_shared<ov::op::v1::Multiply>(add3, mul_input3);

        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(mul1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(mul2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(mul3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto bias_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, 1664});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias_fused, scale_fused);
        const std::vector<float> scale_factor = {8.f};
        auto mul_input = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{}, scale_factor);
        auto mul = std::make_shared<ov::op::v1::Multiply>(fc_fused, mul_input);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(mul, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}
TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_transpose_b_false) {
    // transpose_b=false => weights are in [K, N] layout (opposite of the default [N, K]).
    // Horizontal fusion must concat along the N axis (1) and use the N dims as split sizes,
    // otherwise the fused FC shape-inference throws (contraction dim mismatch).
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        // [K, N] weights: K=4096, N=1024 / 512 / 128
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 1024});
        weight1->set_friendly_name("weight1_1");
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 512});
        weight2->set_friendly_name("weight1_2");
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 128});
        weight3->set_friendly_name("weight1_3");
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias2 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto bias3 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{512, 32});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight1, bias1, scale1, ov::element::dynamic, false);
        fc1->set_friendly_name("fc1");
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight2, bias2, scale2, ov::element::dynamic, false);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight3, bias3, scale3, ov::element::dynamic, false);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
        // [K, N] weights
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{4096, 1664});
        auto bias1 = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1664, 32});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight_fused, bias1, scale_fused, ov::element::dynamic, false);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        std::vector<int64_t> orig_n_sizes = {1024, 512, 128};
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, orig_n_sizes);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_u3_weights_byte_packed) {
    // u3 weights are byte-packed, so the fused weight must preserve the original packed data
    const std::vector<int64_t> pattern = {7, -1};
    auto make_weight = [](const ov::Shape& shape, const std::vector<uint8_t>& bytes) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::u3, shape, bytes.data());
    };
    auto make_scale = [](size_t output_channels) {
        return std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{output_channels, 1});
    };
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 8});
        auto weight1 = make_weight(ov::Shape{2, 8}, {0x11, 0x22, 0x33, 0x44, 0x55, 0x66});
        auto weight2 = make_weight(ov::Shape{3, 8}, {0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF});
        auto weight3 = make_weight(ov::Shape{1, 8}, {0x01, 0x02, 0x03});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                 weight1,
                                                                                 std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                 make_scale(2));
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                 weight2,
                                                                                 std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                 make_scale(3));
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                 weight3,
                                                                                 std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                 make_scale(1));
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 8});
        auto fused_weight = make_weight(ov::Shape{6, 8},
                                        {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99,
                                         0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, 0x02, 0x03});
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                      fused_weight,
                                                                                      std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                      make_scale(6));
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {2, 3, 1});
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto reshape1 = std::make_shared<ov::op::v1::Reshape>(split->output(0), reshape_pattern, true);
        auto reshape2 = std::make_shared<ov::op::v1::Reshape>(split->output(1), reshape_pattern, true);
        auto reshape3 = std::make_shared<ov::op::v1::Reshape>(split->output(2), reshape_pattern, true);
        auto result1 = std::make_shared<ov::op::v0::Result>(reshape1);
        auto result2 = std::make_shared<ov::op::v0::Result>(reshape2);
        auto result3 = std::make_shared<ov::op::v0::Result>(reshape3);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_u3_misaligned_no_fusion) {
    // With K=4 each u3 row occupies 12 bits, so Concat along N (or along the zp's first axis) is not byte aligned and
    // Concat::evaluate fails. The fused constant can't be folded, hence the transformation must bail out and leave
    // the FCs untouched. Two independent groups of 3 FCs cover different failure points:
    //  1. u3 weights: the weights folding fails.
    //  2. u4 weights with u3 zero points and bias Adds: the zero points folding fails after the biases are collected.
    //     The bias Adds must not be bypassed, as the pass has to leave the model intact when it returns false.
    auto make_model = []() {
        ov::ResultVector results;
        ov::ParameterVector params;
        {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4});
            params.push_back(input);
            for (size_t n : {2, 3, 1}) {
                auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u3, ov::Shape{n, 4});
                auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{n, 1});
                auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                        weight,
                                                                                        std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                        scale);
                results.push_back(std::make_shared<ov::op::v0::Result>(fc));
            }
        }
        {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 4096});
            params.push_back(input);
            for (size_t n : {1024, 512, 128}) {
                auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{n, 4096});
                auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{n, 32});
                auto zp = std::make_shared<ov::op::v0::Constant>(ov::element::u3, ov::Shape{1, 1, 4});
                auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                        weight,
                                                                                        std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                                                                        scale,
                                                                                        zp);
                auto add_input = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, n});
                auto add = std::make_shared<ov::op::v1::Add>(fc, add_input);
                results.push_back(std::make_shared<ov::op::v0::Result>(add));
            }
        }
        return std::make_shared<ov::Model>(results, params);
    };
    model = make_model();
    model_ref = make_model();
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Non-transposed scale/ZP are [groups, N], so they must be concatenated on the last axis.
TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_non_transposed_scale_zp) {
    std::vector<int64_t> pattern = {7, -1};
    const std::vector<size_t> n_sizes = {1024, 512, 128};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        ov::ResultVector results;
        for (size_t i = 0; i < n_sizes.size(); ++i) {
            auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{n_sizes[i], 4096});
            auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
            auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, n_sizes[i]});
            auto zp = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32, n_sizes[i]});
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
                input, weight, bias, scale, zp, ov::element::dynamic, true, false, false);
            auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc, reshape_pattern, true)));
        }
        model = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        // Fused params are folded to Constants; scale/ZP grow along the last (N) axis.
        auto weight_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1664, 4096});
        auto scale_fused = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, 1664});
        auto zp_fused = std::make_shared<ov::op::v0::Constant>(ov::element::u8, ov::Shape{32, 1664});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc_fused = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight_fused, bias, scale_fused, zp_fused, ov::element::dynamic, true, false, false);
        auto axis_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {fc_fused->get_output_partial_shape(0).size() - 1});
        auto split_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1024, 512, 128});
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc_fused, axis_const, split_const);
        ov::ResultVector results;
        for (size_t i = 0; i < n_sizes.size(); ++i) {
            auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
            results.push_back(std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(split->output(i), reshape_pattern, true)));
        }
        model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// FCs with different scale orientations must not be fused.
TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_scale_orientation_no_fusion) {
    std::vector<int64_t> pattern = {7, -1};
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 7, 4096});
        auto weight1 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{1024, 4096});
        auto weight2 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{512, 4096});
        auto weight3 = std::make_shared<ov::op::v0::Constant>(ov::element::u4, ov::Shape{128, 4096});
        auto scale1 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1024, 32});
        auto scale2 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{32, 512});
        auto scale3 = std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{128, 32});
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight1, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale1, ov::element::dynamic, true, true, true);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight2, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale2, ov::element::dynamic, true, false, true);
        auto fc3 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, weight3, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale3, ov::element::dynamic, true, true, true);
        auto reshape_pattern = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{2}, pattern);
        auto result1 = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc1, reshape_pattern, true));
        auto result2 = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc2, reshape_pattern, true));
        auto result3 = std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Reshape>(fc3, reshape_pattern, true));
        model = std::make_shared<ov::Model>(ov::ResultVector{result1, result2, result3}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    model_ref = model->clone();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
namespace {

std::shared_ptr<ov::Model> make_i8_fc_model(const std::vector<ov::Shape>& scale_shapes, bool transpose_b = true) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 256});
    ov::ResultVector results;
    const std::vector<size_t> rows{4, 2, 2};
    for (size_t i = 0; i < rows.size(); ++i) {
        const ov::Shape weight_shape = transpose_b ? ov::Shape{rows[i], 256} : ov::Shape{256, rows[i]};
        auto weight = ov::op::v0::Constant::create(ov::element::i8, weight_shape, {static_cast<int8_t>(i + 1)});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scale = ov::op::v0::Constant::create(ov::element::f16, scale_shapes[i], {0.25f * (i + 1)});
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight, bias, scale, ov::element::dynamic, transpose_b);
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            fc, ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}), true);
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

}  // namespace

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_q5_q6_groups) {
    model = make_i8_fc_model({{4, 8}, {2, 8}, {2, 16}});
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

class FullyConnectedHorizontalFusionMatchingI8Group32 : public testing::WithParamInterface<bool>, public TransformationTestsF {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<bool>& info) {
        return info.param ? "evict_folded_weights" : "keep_folded_weights";
    }
};

TEST_P(FullyConnectedHorizontalFusionMatchingI8Group32, Fuse) {
    model = make_i8_fc_model({{4, 8}, {2, 8}, {2, 8}});
    manager.register_pass<FullyConnectedHorizontalFusion>(/*fuse_mlp_swiglu=*/false, /*evict_folded_weights=*/GetParam());
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 7, 256});
    std::vector<int8_t> codes(8 * 256, 1);
    std::fill(codes.begin() + 4 * 256, codes.begin() + 6 * 256, 2);
    std::fill(codes.begin() + 6 * 256, codes.end(), 3);
    auto weight = ov::op::v0::Constant::create(ov::element::i8, {8, 256}, codes);
    std::vector<float> scales(8 * 8, 0.25f);
    std::fill(scales.begin() + 4 * 8, scales.begin() + 6 * 8, 0.5f);
    std::fill(scales.begin() + 6 * 8, scales.end(), 0.75f);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, {8, 8}, scales);
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weight, std::make_shared<ov::intel_gpu::op::Placeholder>(), scale);
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc,
                                                             ov::op::v0::Constant::create(ov::element::i64, {1}, {2}),
                                                             ov::op::v0::Constant::create(ov::element::i64, {3}, {4, 2, 2}));
    ov::ResultVector results;
    for (size_t i = 0; i < 3; ++i) {
        auto reshape = std::make_shared<ov::op::v1::Reshape>(
            split->output(i), ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 0, -1}), true);
        results.push_back(std::make_shared<ov::op::v0::Result>(reshape));
    }
    model_ref = std::make_shared<ov::Model>(results, ov::ParameterVector{input});
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         FullyConnectedHorizontalFusionMatchingI8Group32,
                         ::testing::Bool(),
                         FullyConnectedHorizontalFusionMatchingI8Group32::get_test_case_name);

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_compressed_dynamic_mixed_add_bias) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});
        auto w0 = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{8, 256}, {1});
        auto w1 = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{8, 256}, {2});
        auto w2 = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{8, 256}, {3});
        auto s0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 8}, {0.25f});
        auto s1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 8}, {0.5f});
        auto s2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{8, 8}, {0.75f});
        auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w0, std::make_shared<ov::intel_gpu::op::Placeholder>(), s0);
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>(), s1);
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>(), s2);
        auto add0 = std::make_shared<ov::op::v1::Add>(fc0, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 8}, {1.0f}));
        auto add2 = std::make_shared<ov::op::v1::Add>(fc2, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 8}, {2.0f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(add0, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(fc1, ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(add2, ov::element::f32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});
        std::vector<int8_t> w(24 * 256, 1);
        std::fill(w.begin() + 8 * 256, w.begin() + 16 * 256, 2);
        std::fill(w.begin() + 16 * 256, w.end(), 3);
        std::vector<float> s(24 * 8, 0.25f);
        std::fill(s.begin() + 8 * 8, s.begin() + 16 * 8, 0.5f);
        std::fill(s.begin() + 16 * 8, s.end(), 0.75f);
        std::vector<float> b(24, 0.0f);
        std::fill(b.begin(), b.begin() + 8, 1.0f);
        std::fill(b.begin() + 16, b.end(), 2.0f);
        auto wf = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{24, 256}, w);
        auto sf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{24, 8}, s);
        auto bf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 24}, b);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, wf, bf, sf);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc,
                                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3}),
                                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {8, 8, 8}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(split->output(0), ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_uncompressed_4d_leading_ones_weights_and_mixed_bias_ranks) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 64});
        auto w0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 32, 64}, {1.0f});
        auto w1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 32, 64}, {2.0f});
        auto w2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 64}, {3.0f});
        auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w0, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto add0 = std::make_shared<ov::op::v1::Add>(fc0, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 32}, {1.0f}));
        auto add2 = std::make_shared<ov::op::v1::Add>(fc2, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32}, {2.0f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(add0, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(fc1, ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(add2, ov::element::f32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 64});
        std::vector<float> fused_w(96 * 64, 1.0f);
        std::fill(fused_w.begin() + 32 * 64, fused_w.begin() + 64 * 64, 2.0f);
        std::fill(fused_w.begin() + 64 * 64, fused_w.end(), 3.0f);
        std::vector<float> fused_b(96, 0.0f);
        std::fill(fused_b.begin(), fused_b.begin() + 32, 1.0f);
        std::fill(fused_b.begin() + 64, fused_b.end(), 2.0f);
        auto wf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{96, 64}, fused_w);
        auto bf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 96}, fused_b);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, wf, bf);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(fc,
                                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3}),
                                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {32, 32, 32}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(split->output(0), ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_compressed_and_uncompressed_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
    auto w0 = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{32, 64}, {1});
    auto w1 = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{32, 64}, {1});
    auto s0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 1}, {0.5f});
    auto s1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 1}, {0.5f});
    auto w2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 64}, {1.0f});
    auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w0, std::make_shared<ov::intel_gpu::op::Placeholder>(), s0);
    auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>(), s1);
    auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>());
    model = std::make_shared<ov::Model>(ov::OutputVector{fc0, fc1, fc2}, ov::ParameterVector{input});
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_static_input_no_fusion) {
    ov::ParameterVector params;
    ov::OutputVector outputs;
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 16, 64});
        params.push_back(input);
        for (int i = 0; i < 3; ++i) {
            auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 64}, {1.0f});
            outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w, std::make_shared<ov::intel_gpu::op::Placeholder>()));
        }
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 1, 16, 64});
        params.push_back(input);
        for (int i = 0; i < 3; ++i) {
            auto w = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{32, 64}, {1});
            auto s = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32, 2}, {0.5f});
            outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w, std::make_shared<ov::intel_gpu::op::Placeholder>(), s));
        }
    }
    model = std::make_shared<ov::Model>(outputs, params);
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_uncompressed_i8_no_fusion) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::PartialShape{1, -1, 64});
    ov::OutputVector outputs;
    for (int i = 0; i < 3; ++i) {
        auto w = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{32, 64}, {1});
        outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w, std::make_shared<ov::intel_gpu::op::Placeholder>(), ov::element::f32));
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_non_squeezable_weights_no_fusion) {
    ov::ParameterVector params;
    ov::OutputVector outputs;
    // 1. Leading singleton weight dims exceeding input rank (squeezing would change FC output rank).
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        params.push_back(input);
        for (int i = 0; i < 3; ++i) {
            auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 32, 64}, {1.0f});
            outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w, std::make_shared<ov::intel_gpu::op::Placeholder>()));
        }
    }
    // 2. Non-singleton leading weight dim (batched 3D weights).
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, -1, 64});
        params.push_back(input);
        for (int i = 0; i < 3; ++i) {
            auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{2, 32, 64}, {1.0f});
            outputs.push_back(std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w, std::make_shared<ov::intel_gpu::op::Placeholder>()));
        }
    }
    model = std::make_shared<ov::Model>(outputs, params);
    manager.register_pass<FullyConnectedHorizontalFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_scalar_zp_convert_transpose_chain) {
    auto make_scalar_zp = []() {
        auto zp_c = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{1, 1}, {8});
        auto zp_t = std::make_shared<ov::op::v1::Transpose>(zp_c, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {1, 0}));
        return std::make_shared<ov::op::v0::Convert>(zp_t, ov::element::f16);
    };
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
        ov::OutputVector outputs;
        for (int i = 0; i < 3; ++i) {
            auto w = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{16, 64}, {1});
            auto s = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 1}, {0.5f});
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
                input, w, std::make_shared<ov::intel_gpu::op::Placeholder>(), s, make_scalar_zp());
            outputs.push_back(std::make_shared<ov::op::v0::Convert>(fc, ov::element::f32));
        }
        model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
        auto wf = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{48, 64}, {1});
        auto sf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 1}, {0.5f});
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(
            input, wf, std::make_shared<ov::intel_gpu::op::Placeholder>(), sf, make_scalar_zp());
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {16, 16, 16}));
        ov::OutputVector outputs;
        for (const auto& out : split->outputs()) {
            outputs.push_back(std::make_shared<ov::op::v0::Convert>(out, ov::element::f32));
        }
        model_ref = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_uncompressed_f32_mixed_direct_and_add_bias) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 64});
        auto w0 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 64}, {1.0f});
        auto w1 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32, 64}, {2.0f});
        auto w2 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 64}, {3.0f});
        auto b0 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 16}, {1.5f});
        auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w0, b0);
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32}, {-0.5f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(fc0, ov::element::f16);
        auto out1 = std::make_shared<ov::op::v0::Convert>(add1, ov::element::f16);
        auto out2 = std::make_shared<ov::op::v0::Convert>(fc2, ov::element::f16);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 64});
        std::vector<float> fused_w(64 * 64, 1.0f);
        std::fill(fused_w.begin() + 16 * 64, fused_w.begin() + 48 * 64, 2.0f);
        std::fill(fused_w.begin() + 48 * 64, fused_w.end(), 3.0f);
        std::vector<float> fused_b(64, 0.0f);
        std::fill(fused_b.begin(), fused_b.begin() + 16, 1.5f);
        std::fill(fused_b.begin() + 16, fused_b.begin() + 48, -0.5f);
        auto wf = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{64, 64}, fused_w);
        auto bf = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 64}, fused_b);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, wf, bf);
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {16, 32, 16}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(split->output(0), ov::element::f16);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f16);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_add_bias_rank_exceeds_fc_output_no_absorb) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        auto w0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {1.0f});
        auto w1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {2.0f});
        auto w2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {3.0f});
        auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w0, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto add0 = std::make_shared<ov::op::v1::Add>(fc0, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 16}, {1.0f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(add0, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(fc1, ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(fc2, ov::element::f32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        std::vector<float> fused_w(48 * 64, 1.0f);
        std::fill(fused_w.begin() + 16 * 64, fused_w.begin() + 32 * 64, 2.0f);
        std::fill(fused_w.begin() + 32 * 64, fused_w.end(), 3.0f);
        auto wf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 64}, fused_w);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, wf, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            fc,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {16, 16, 16}));
        auto add0 = std::make_shared<ov::op::v1::Add>(split->output(0), ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 16}, {1.0f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(add0, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_scalar_multiply_and_post_add) {
    // Whisper compressed decoder QKV pattern:
    //   K: FCCompressed -> Multiply(0.5)
    //   V: FCCompressed -> Add(b_v)
    //   Q: FCCompressed -> Multiply(0.5) -> Add(b_q)
    // Must hoist per-channel Multiply [0.5..., 1.0..., 0.5...] and Add [0..., b_v..., b_q...]
    // before VariadicSplit so both fuse into the merged FC as post-ops.
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 64});
        auto wk = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{16, 64}, {1});
        auto wv = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{16, 64}, {2});
        auto wq = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{16, 64}, {3});
        auto sk = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 2}, {0.25f});
        auto sv = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 2}, {0.5f});
        auto sq = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 2}, {0.75f});
        auto fck = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, wk, std::make_shared<ov::intel_gpu::op::Placeholder>(), sk);
        auto fcv = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, wv, std::make_shared<ov::intel_gpu::op::Placeholder>(), sv);
        auto fcq = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, wq, std::make_shared<ov::intel_gpu::op::Placeholder>(), sq);
        auto mul_k = std::make_shared<ov::op::v1::Multiply>(fck, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {0.5f}));
        auto add_v = std::make_shared<ov::op::v1::Add>(fcv, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 16}, {1.5f}));
        auto mul_q = std::make_shared<ov::op::v1::Multiply>(fcq, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {0.5f}));
        auto add_q = std::make_shared<ov::op::v1::Add>(mul_q, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 16}, {-0.25f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(mul_k, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(add_v, ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(add_q, ov::element::f32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 64});
        std::vector<int8_t> w(48 * 64, 1);
        std::fill(w.begin() + 16 * 64, w.begin() + 32 * 64, 2);
        std::fill(w.begin() + 32 * 64, w.end(), 3);
        std::vector<float> s(48 * 2, 0.25f);
        std::fill(s.begin() + 16 * 2, s.begin() + 32 * 2, 0.5f);
        std::fill(s.begin() + 32 * 2, s.end(), 0.75f);
        std::vector<float> mul_vals(48, 0.5f);
        std::fill(mul_vals.begin() + 16, mul_vals.begin() + 32, 1.0f);
        std::vector<float> add_vals(48, 0.0f);
        std::fill(add_vals.begin() + 16, add_vals.begin() + 32, 1.5f);
        std::fill(add_vals.begin() + 32, add_vals.end(), -0.25f);

        auto wf = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{48, 64}, w);
        auto sf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 2}, s);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, wf, std::make_shared<ov::intel_gpu::op::Placeholder>(), sf);
        auto mul = std::make_shared<ov::op::v1::Multiply>(fc, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 48}, mul_vals));
        auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 1, 48}, add_vals));
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            add,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {16, 16, 16}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(split->output(0), ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_scalar_multiply_no_post_add) {
    // When no branch has a post-Multiply Add, pre-Multiply biases stay in the fused FC's bias input
    // and only the per-channel Multiply is hoisted before VariadicSplit.
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
        auto w0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {1.0f});
        auto w1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {2.0f});
        auto w2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {3.0f});
        auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w0, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto mul0 = std::make_shared<ov::op::v1::Multiply>(fc0, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 16}, {1.0f}));
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(fc2, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(mul0, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(add1, ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(mul2, ov::element::f32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
        std::vector<float> fused_w(48 * 64, 1.0f);
        std::fill(fused_w.begin() + 16 * 64, fused_w.begin() + 32 * 64, 2.0f);
        std::fill(fused_w.begin() + 32 * 64, fused_w.end(), 3.0f);
        std::vector<float> fused_b(48, 0.0f);
        std::fill(fused_b.begin() + 16, fused_b.begin() + 32, 1.0f);
        std::vector<float> mul_vals(48, 0.5f);
        std::fill(mul_vals.begin() + 16, mul_vals.begin() + 32, 1.0f);
        std::fill(mul_vals.begin() + 32, mul_vals.end(), 2.0f);

        auto wf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 64}, fused_w);
        auto bf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 48}, fused_b);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, wf, bf);
        auto mul = std::make_shared<ov::op::v1::Multiply>(fc, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 48}, mul_vals));
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            mul,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {16, 16, 16}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(split->output(0), ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FullyConnectedHorizontalFusion_mixed_pre_bias_scaled_into_post_add) {
    // Direct bias on branch 0 followed by Multiply(2.0) must be scaled by 2.0 when folded
    // into the hoisted post-Multiply Add triggered by branch 2's post-Multiply Add.
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
        auto w0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {1.0f});
        auto w1 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {2.0f});
        auto w2 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 64}, {3.0f});
        auto b0 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 16}, {1.5f});
        auto fc0 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w0, b0);
        auto fc1 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w1, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto fc2 = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, w2, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto mul0 = std::make_shared<ov::op::v1::Multiply>(fc0, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {2.0f}));
        auto add1 = std::make_shared<ov::op::v1::Add>(fc1, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 16}, {-0.5f}));
        auto mul2 = std::make_shared<ov::op::v1::Multiply>(fc2, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.5f}));
        auto add2 = std::make_shared<ov::op::v1::Add>(mul2, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 16}, {0.25f}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(mul0, ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(add1, ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(add2, ov::element::f32);
        model = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
        manager.register_pass<FullyConnectedHorizontalFusion>();
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 64});
        std::vector<float> fused_w(48 * 64, 1.0f);
        std::fill(fused_w.begin() + 16 * 64, fused_w.begin() + 32 * 64, 2.0f);
        std::fill(fused_w.begin() + 32 * 64, fused_w.end(), 3.0f);
        std::vector<float> mul_vals(48, 2.0f);
        std::fill(mul_vals.begin() + 16, mul_vals.begin() + 32, 1.0f);
        std::fill(mul_vals.begin() + 32, mul_vals.end(), 0.5f);
        std::vector<float> add_vals(48, 3.0f);  // 1.5 * 2.0
        std::fill(add_vals.begin() + 16, add_vals.begin() + 32, -0.5f);
        std::fill(add_vals.begin() + 32, add_vals.end(), 0.25f);

        auto wf = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{48, 64}, fused_w);
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(input, wf, std::make_shared<ov::intel_gpu::op::Placeholder>());
        auto mul = std::make_shared<ov::op::v1::Multiply>(fc, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 48}, mul_vals));
        auto add = std::make_shared<ov::op::v1::Add>(mul, ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 48}, add_vals));
        auto split = std::make_shared<ov::op::v1::VariadicSplit>(
            add,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {16, 16, 16}));
        auto out0 = std::make_shared<ov::op::v0::Convert>(split->output(0), ov::element::f32);
        auto out1 = std::make_shared<ov::op::v0::Convert>(split->output(1), ov::element::f32);
        auto out2 = std::make_shared<ov::op::v0::Convert>(split->output(2), ov::element::f32);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{out0, out1, out2}, ov::ParameterVector{input});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}
