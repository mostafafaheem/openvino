// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convolution_kernel_bfyx_depthwise_weights_lwg.h"
#include <vector>

namespace kernel_selector {
ParamsKey ConvolutionKernel_bfyx_depthwise_weights_lwg::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputWeightsType(WeightsType::F16);
    k.EnableInputWeightsType(WeightsType::F32);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBiasPerFeature();
    k.EnableNonBiasTerm();
    k.EnableBatching();
    k.EnableDilation();
    k.EnableGroupedConvolution();
    k.EnableDynamicShapesSupport();
    return k;
}

DeviceFeaturesKey ConvolutionKernel_bfyx_depthwise_weights_lwg::get_required_device_features_key(const Params& params) const {
    auto k = get_common_subgroups_device_features_key(params);
    k.requires_subgroup_shuffle();

    return k;
}

bool ConvolutionKernel_bfyx_depthwise_weights_lwg::Validate(const Params& p) const {
    if (!ConvolutionKernelBase::Validate(p) || !ConvolutionCheckInput(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const convolution_params& cp = static_cast<const convolution_params&>(p);

    if ((cp.filterSize.x > 5) || (cp.filterSize.y > 5) || (cp.groups == 1) ||
        (cp.weights.IFM().v != 1) || (cp.weights.OFM().v != 1)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

ConvolutionKernelBase::DispatchData ConvolutionKernel_bfyx_depthwise_weights_lwg::SetDefault(const convolution_params& params, int /*autoTuneIndex*/) const {
    DispatchData dispatchData = Parent::SetDefault(params);
    if (!params.has_dynamic_tensors()) {
        const auto& out = params.outputs[0];
        constexpr size_t kElemsPerWi = 8;
        const size_t yx_total = out.X().v * out.Y().v;
        const size_t x_groups = CeilDiv(yx_total, 16 * kElemsPerWi);
        size_t lws_f = std::min<size_t>(16, std::max<size_t>(1, params.engineInfo.maxWorkGroupSize / 16));
        while (lws_f > 1 && (out.Feature().v % lws_f != 0)) {
            lws_f--;
        }

        dispatchData.gws = {x_groups * 16, out.Feature().v, out.Batch().v};
        dispatchData.lws = {16, lws_f, 1};
    }

    return dispatchData;
}

KernelsPriority ConvolutionKernel_bfyx_depthwise_weights_lwg::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_2;
}

JitConstants ConvolutionKernel_bfyx_depthwise_weights_lwg::GetJitConstants(const convolution_params& params,
                                                                           const DispatchData& dispatchData) const {
    auto mem_consts = ConvolutionKernelBase::GetJitConstants(params, dispatchData);
    mem_consts.AddConstant(MakeJitConstant("ELEMS_PER_WI", 8));

    if (params.padding_begin.x != 0 || params.padding_begin.y != 0 || params.padding_end.x != 0 || params.padding_end.y != 0) {
        mem_consts.AddConstant(MakeJitConstant("BOUNDARY_CHECK", 1));
    }

    return mem_consts;
}

KernelsData ConvolutionKernel_bfyx_depthwise_weights_lwg::GetKernelsData(const Params& params) const {
    return GetTunedKernelsDataByIndex(params);
}
}  // namespace kernel_selector
