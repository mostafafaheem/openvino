// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "strided_slice_kernel_opt.h"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {

template <typename T>
void makeJitConstForParam(JitConstants& jit, const std::string& name, const T& vec) {
    jit.AddConstant(MakeJitConstant(name + "_BATCH", vec[0]));
    jit.AddConstant(MakeJitConstant(name + "_FEATURE", vec[1]));
    if (vec.size() == 6) {
        jit.AddConstant(MakeJitConstant(name + "_W", vec[2]));
        jit.AddConstant(MakeJitConstant(name + "_Z", vec[3]));
        jit.AddConstant(MakeJitConstant(name + "_Y", vec[4]));
        jit.AddConstant(MakeJitConstant(name + "_X", vec[5]));
    } else if (vec.size() == 5) {
        jit.AddConstant(MakeJitConstant(name + "_W", 0));
        jit.AddConstant(MakeJitConstant(name + "_Z", vec[2]));
        jit.AddConstant(MakeJitConstant(name + "_Y", vec[3]));
        jit.AddConstant(MakeJitConstant(name + "_X", vec[4]));
    } else {
        jit.AddConstant(MakeJitConstant(name + "_W", 0));
        jit.AddConstant(MakeJitConstant(name + "_Z", 0));
        jit.AddConstant(MakeJitConstant(name + "_Y", vec[2]));
        jit.AddConstant(MakeJitConstant(name + "_X", vec[3]));
    }
}

constexpr size_t kSubgroupWidth = 16;
constexpr size_t kElemsPerWi = 4;

size_t GetVecSize(const strided_slice_params& params) {
    // 4-byte coalesced word per lane (64 bytes per SIMD16 subgroup = 1 full cache line).
    const size_t elem_bytes = BytesPerElement(params.inputs[0].GetDType());
    if (elem_bytes == 1) {
        return 4;
    }
    if (elem_bytes == 2) {
        return 2;
    }
    return 1;
}

bool is_all_zero(const std::vector<uint8_t>& mask) {
    return std::all_of(mask.begin(), mask.end(), [](uint8_t v) {
        return v == 0;
    });
}

bool is_plain_layout(DataLayout layout) {
    return layout == DataLayout::bfyx || layout == DataLayout::bfzyx || layout == DataLayout::bfwzyx;
}

inline std::string GetInputTypeStr(uint32_t idx) {
    return "INPUT" + std::to_string(idx) + "_TYPE";
}

inline std::string GetToInputTypeStr(uint32_t idx) {
    return "TO_" + GetInputTypeStr(idx);
}

}  // namespace

ParamsKey StridedSliceKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::INT64);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::INT64);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableInputLayout(DataLayout::bfwzyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfwzyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

bool StridedSliceKernelOpt::Validate(const Params& p) const {
    if (p.GetType() != KernelType::STRIDED_SLICE) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& params = static_cast<const strided_slice_params&>(p);
    if (params.inputs.empty() || !params.fused_ops.empty() || !params.activations.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    if (in.GetDType() != out.GetDType() || in.GetLayout() != out.GetLayout() || !is_plain_layout(in.GetLayout())) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (in.PitchesDifferFromLogicalDims() || out.PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (!is_all_zero(params.shrink_axis_mask) || !is_all_zero(params.new_axis_mask) || !is_all_zero(params.ellipsis_mask)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (!params.has_dynamic_tensors()) {
        const bool any_const = params.begin_type != base_params::ArgType::Input || params.end_type != base_params::ArgType::Input ||
                               params.stride_type != base_params::ArgType::Input;
        if (any_const && params.striding_params.size() < 3) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (params.stride_type != base_params::ArgType::Input && (params.striding_params[2].empty() || params.striding_params[2].back() != 1)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    return true;
}

CommonDispatchData StridedSliceKernelOpt::SetDefault(const strided_slice_params& params) const {
    CommonDispatchData dispatchData;
    if (params.has_dynamic_tensors()) {
        return dispatchData;
    }

    const auto& out = params.outputs[0];
    const size_t vec_size = GetVecSize(params);
    const size_t x_vecs = CeilDiv(out.X().v, vec_size);
    const size_t x_groups = CeilDiv(x_vecs, kSubgroupWidth * kElemsPerWi);
    const size_t y_total = out.W().v * out.Z().v * out.Y().v;
    const size_t max_lws_y = std::min<size_t>(16, std::max<size_t>(1, params.engineInfo.maxWorkGroupSize / kSubgroupWidth));
    size_t lws_y = max_lws_y;
    while (lws_y > 1 && (y_total % lws_y != 0)) {
        lws_y--;
    }

    dispatchData.gws = {x_groups * kSubgroupWidth, y_total, out.Batch().v * out.Feature().v};
    dispatchData.lws = {kSubgroupWidth, lws_y, 1};
    return dispatchData;
}

JitConstants StridedSliceKernelOpt::GetJitConstants(const strided_slice_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);
    const size_t vec_size = GetVecSize(params);

    jit.AddConstant(MakeJitConstant("VEC_SIZE", vec_size));
    jit.AddConstant(MakeJitConstant("ELEMS_PER_WI", kElemsPerWi));
    jit.AddConstant(MakeJitConstant("SG_WIDTH", kSubgroupWidth));
    if (vec_size > 1) {
        jit.AddConstant(MakeJitConstant("VLOAD", "CAT(vload, VEC_SIZE)"));
        jit.AddConstant(MakeJitConstant("VSTORE", "CAT(vstore, VEC_SIZE)"));
    }

    if (params.begin_type == base_params::ArgType::Input || params.has_dynamic_tensors()) {
        jit.AddConstant(MakeJitConstant("BEGIN_TYPE", GetInputTypeStr(params.GetIndexBegin())));
        jit.AddConstant(MakeJitConstant("TO_BEGIN_TYPE", GetToInputTypeStr(params.GetIndexBegin())));
        jit.AddConstant(MakeJitConstant("BEGIN_DIMS", params.begin_dims));
        makeJitConstForParam(jit, "BEGIN", params.begin_mask);
    } else {
        makeJitConstForParam(jit, "SLICE_BEGIN", params.striding_params[0]);
    }
    if (params.end_type == base_params::ArgType::Input || params.has_dynamic_tensors()) {
        jit.AddConstant(MakeJitConstant("END_TYPE", GetInputTypeStr(params.GetIndexEnd())));
        jit.AddConstant(MakeJitConstant("TO_END_TYPE", GetToInputTypeStr(params.GetIndexEnd())));
        jit.AddConstant(MakeJitConstant("END_DIMS", params.end_dims));
        makeJitConstForParam(jit, "END", params.end_mask);
    } else {
        makeJitConstForParam(jit, "SLICE_END", params.striding_params[1]);
    }
    if (params.stride_type == base_params::ArgType::Input || params.has_dynamic_tensors()) {
        jit.AddConstant(MakeJitConstant("STRIDE_TYPE", GetInputTypeStr(params.GetIndexStride())));
        jit.AddConstant(MakeJitConstant("STRIDE_DIMS", params.stride_dims));
    } else {
        makeJitConstForParam(jit, "SLICE_STEPS", params.striding_params[2]);
    }

    std::vector<int> dims_indexes(params.outputs[0].Dimentions());
    std::iota(dims_indexes.begin(), dims_indexes.end(), 0);
    makeJitConstForParam(jit, "DIM_IDX", dims_indexes);

    return jit;
}

void StridedSliceKernelOpt::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const strided_slice_params&>(params);
        auto dispatchData = SetDefault(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

KernelsData StridedSliceKernelOpt::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<strided_slice_params>(params);
    strided_slice_params& newParams = *static_cast<strided_slice_params*>(kd.params.get());

    auto dispatchData = SetDefault(newParams);
    auto entry_point = GetEntryPoint(kernelName, newParams.layerID, params);
    auto cldnn_jit = GetJitConstants(newParams);
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    auto& kernel = kd.kernels[0];
    GetUpdateDispatchDataFunc(kd);

    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     "",
                     false,
                     false,
                     static_cast<int>(newParams.inputs.size()),
                     0,
                     1,
                     newParams.is_shape_agnostic);

    return {kd};
}

KernelsPriority StridedSliceKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_2;
}

}  // namespace kernel_selector
