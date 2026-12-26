// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/activation.hpp"

#include <cmath>
#include <limits>

#include "common_test_utils/test_enums.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/runtime/core.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"

using namespace CPUTestUtils;
using namespace ov::test::utils;

namespace ov {
namespace test {
namespace Activation {
namespace {

const std::vector<ov::element::Type>& netPrc() {
    static const std::vector<ov::element::Type> netPrc {
        ov::element::f32,
        ov::element::bf16,
    };

    return netPrc;
}

const std::map<ActivationTypes, std::vector<std::vector<float>>>& activationTypesBlocked() {
    static const std::map<ActivationTypes, std::vector<std::vector<float>>> activationTypesBlocked {
        {Mish,        {{}}},
        {SoftSign,    {{}}}
    };

    return activationTypesBlocked;
}

const std::vector<CPUSpecificParams>& cpuParams3Dblocked() {
    static const std::vector<CPUSpecificParams> cpuParams3Dblocked {
        CPUSpecificParams({nCw16c}, {nCw16c}, {}, {}),
    };

    return cpuParams3Dblocked;
}

const auto blockedCases3D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypesBlocked())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3Dblocked())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation3D_Eltwise_CPU_Blocked, ActivationLayerCPUTest, blockedCases3D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Activation (2D) ============= */
const std::vector<CPUSpecificParams>& cpuParams4Dblocked() {
    static const std::vector<CPUSpecificParams> cpuParams4Dblocked {
        CPUSpecificParams({nChw16c}, {nChw16c}, {}, {}),
    };

    return cpuParams4Dblocked;
}

const auto basicCases4D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic4D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams4Dblocked())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation4D_Eltwise_CPU_Blocked, ActivationLayerCPUTest, basicCases4D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Activation (3D) ============= */
const std::vector<CPUSpecificParams>& cpuParams5Dblocked() {
    static const std::vector<CPUSpecificParams> cpuParams5Dblocked {
        CPUSpecificParams({nCdhw16c}, {nCdhw16c}, {}, {}),
    };

    return cpuParams5Dblocked;
}

const auto basicCases5D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic5D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams5Dblocked())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation5D_Eltwise_CPU_Blocked, ActivationLayerCPUTest, basicCases5D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Clamp with NaN and inf ============= */
// NaN must be propagated, +-inf is clamped to the bounds
class ClampNanLayerCPUTest : public ActivationLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
        auto* data = inputs.begin()->second.data<float>();
        data[0] = std::numeric_limits<float>::quiet_NaN();
        data[1] = -std::numeric_limits<float>::quiet_NaN();
        data[2] = std::numeric_limits<float>::infinity();
        data[3] = -std::numeric_limits<float>::infinity();
    }
};

TEST_P(ClampNanLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

INSTANTIATE_TEST_SUITE_P(smoke_ClampNan_CPU, ClampNanLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(Clamp, std::vector<float>{-2.0f, 2.0f})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
        ::testing::Values(false)),
    ClampNanLayerCPUTest::getTestCaseName);

/* ============= Exp with NaN and inf ============= */
// exp(NaN) must stay NaN, exp(+inf) is +inf and exp(-inf) is 0
class ExpNanLayerCPUTest : public ActivationLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
        auto* data = inputs.begin()->second.data<float>();
        data[0] = std::numeric_limits<float>::quiet_NaN();
        data[1] = -std::numeric_limits<float>::quiet_NaN();
        data[2] = std::numeric_limits<float>::infinity();
        data[3] = -std::numeric_limits<float>::infinity();
    }

    // The generic comparison skips elements that are NaN or infinite in both results,
    // so the special values are checked exactly.
    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        ActivationLayerCPUTest::compare(expected, actual);
        const auto* out = actual[0].data<const float>();
        EXPECT_TRUE(std::isnan(out[0])) << "exp(NaN) is " << out[0];
        EXPECT_TRUE(std::isnan(out[1])) << "exp(-NaN) is " << out[1];
        EXPECT_EQ(out[2], std::numeric_limits<float>::infinity());
        EXPECT_EQ(out[3], 0.0f);
    }
};

TEST_P(ExpNanLayerCPUTest, CompareWithRefs) {
    run();
    if (std::get<7>(GetParam())) {
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
    }
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

INSTANTIATE_TEST_SUITE_P(smoke_ExpNan_CPU, ExpNanLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(Exp, std::vector<float>{})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
        ::testing::Values(false, true)),
    ExpNanLayerCPUTest::getTestCaseName);

/* ============= SoftPlus with negative inputs, NaN and inf ============= */
class SoftPlusNegativeLayerCPUTest : public ActivationLayerCPUTest {
protected:
    static constexpr float kTestValues[] = {
        -80.0f,
        -50.0f,
        -20.0f,
        -17.0f,
        -16.6f,
        -16.3f,
        -16.0f,
        -15.0f,
        -12.0f,
        -10.0f,
        -5.0f,
        0.0f,
        5.0f,
        20.0f,
        100.0f,
    };

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ActivationLayerCPUTest::generate_inputs(targetInputStaticShapes);
        auto* data = inputs.begin()->second.data<float>();
        const size_t size = inputs.begin()->second.get_size();
        const size_t n_vals = std::size(kTestValues);
        ASSERT_GE(size, n_vals + 4);
        for (size_t i = 0; i < n_vals; ++i) {
            data[i] = kTestValues[i];
        }
        data[n_vals + 0] = std::numeric_limits<float>::quiet_NaN();
        data[n_vals + 1] = -std::numeric_limits<float>::quiet_NaN();
        data[n_vals + 2] = std::numeric_limits<float>::infinity();
        data[n_vals + 3] = -std::numeric_limits<float>::infinity();
    }

    void compare(const std::vector<ov::Tensor>& expected, const std::vector<ov::Tensor>& actual) override {
        ActivationLayerCPUTest::compare(expected, actual);
        const auto* out = actual[0].data<const float>();
        const size_t n_vals = std::size(kTestValues);
        for (size_t i = 0; i < n_vals; ++i) {
            const double x = static_cast<double>(kTestValues[i]);
            const double ref = (x > 0.0 ? x : 0.0) + std::log1p(std::exp(-std::abs(x)));
            const double rel_err = std::abs(static_cast<double>(out[i]) - ref) / ref;
            EXPECT_LT(rel_err, 1e-5) << "softplus(" << kTestValues[i] << ") = " << out[i] << ", expected " << ref;
        }
        EXPECT_TRUE(std::isnan(out[n_vals + 0])) << "softplus(NaN) is " << out[n_vals + 0];
        EXPECT_TRUE(std::isnan(out[n_vals + 1])) << "softplus(-NaN) is " << out[n_vals + 1];
        EXPECT_EQ(out[n_vals + 2], std::numeric_limits<float>::infinity());
        EXPECT_EQ(out[n_vals + 3], 0.0f);
    }
};

TEST_P(SoftPlusNegativeLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, "Eltwise");
}

INSTANTIATE_TEST_SUITE_P(smoke_SoftPlusNegative_CPU,
                         SoftPlusNegativeLayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
                                            ::testing::Values(activationShapes()),
                                            ::testing::Values(std::make_pair(SoftPlus, std::vector<float>{})),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::Values(ov::element::f32),
                                            ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
                                            ::testing::Values(false)),
                         SoftPlusNegativeLayerCPUTest::getTestCaseName);

TEST(SoftPlusNegativePostOpCPUTest, MatMulFusedSoftPlusNegativeInputs) {
    static constexpr float kTestValues[] = {
        -80.0f,
        -50.0f,
        -20.0f,
        -17.0f,
        -16.6f,
        -16.3f,
        -16.0f,
        -15.0f,
        -12.0f,
        -10.0f,
        -5.0f,
        0.0f,
        5.0f,
        20.0f,
        100.0f,
    };
    const size_t n_vals = std::size(kTestValues);
    const size_t total = n_vals + 4;
    std::vector<float> input_data(total);
    for (size_t i = 0; i < n_vals; ++i) {
        input_data[i] = kTestValues[i];
    }
    input_data[n_vals + 0] = std::numeric_limits<float>::quiet_NaN();
    input_data[n_vals + 1] = -std::numeric_limits<float>::quiet_NaN();
    input_data[n_vals + 2] = std::numeric_limits<float>::infinity();
    input_data[n_vals + 3] = -std::numeric_limits<float>::infinity();

    // Use [total, 1] x [1, 1] so NaN/inf lanes cannot contaminate finite rows via 0 * inf/NaN dot products.
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{total, 1});
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, std::vector<float>{1.0f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(param, weights);
    auto softplus = std::make_shared<ov::op::v4::SoftPlus>(matmul);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(softplus)},
                                             ov::ParameterVector{param});

    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_CPU);
    const auto runtime_model = compiled.get_runtime_model();
    bool saw_fused_producer = false;
    for (const auto& op : runtime_model->get_ops()) {
        const auto& rt_info = op->get_rt_info();
        const auto it = rt_info.find("layerType");
        if (it != rt_info.end()) {
            const auto layer_type = it->second.as<std::string>();
            EXPECT_NE(layer_type, "Eltwise") << "Expected SoftPlus to fuse as a post-op into MatMul/FullyConnected, "
                                                "not run as a standalone Eltwise node";
            if (layer_type == "MatMul" || layer_type == "FullyConnected") {
                saw_fused_producer = true;
            }
        }
    }
    EXPECT_TRUE(saw_fused_producer);

    auto req = compiled.create_infer_request();
    ov::Tensor in_tensor(ov::element::f32, ov::Shape{total, 1}, input_data.data());
    req.set_input_tensor(in_tensor);
    req.infer();
    const auto* out = req.get_output_tensor().data<const float>();
    for (size_t i = 0; i < n_vals; ++i) {
        const double x = static_cast<double>(kTestValues[i]);
        const double ref = (x > 0.0 ? x : 0.0) + std::log1p(std::exp(-std::abs(x)));
        const double rel_err = std::abs(static_cast<double>(out[i]) - ref) / ref;
        EXPECT_LT(rel_err, 1e-5) << "fused softplus(" << kTestValues[i] << ") = " << out[i] << ", expected " << ref;
    }
    EXPECT_TRUE(std::isnan(out[n_vals + 0])) << "fused softplus(NaN) is " << out[n_vals + 0];
    EXPECT_TRUE(std::isnan(out[n_vals + 1])) << "fused softplus(-NaN) is " << out[n_vals + 1];
    EXPECT_EQ(out[n_vals + 2], std::numeric_limits<float>::infinity());
    EXPECT_EQ(out[n_vals + 3], 0.0f);
}

}  // namespace
}  // namespace Activation
}  // namespace test
}  // namespace ov
