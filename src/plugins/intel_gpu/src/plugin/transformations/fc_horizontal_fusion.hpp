// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/**
 * @brief Merges parallel FullyConnected ops that share the same input into one wider FC.
 *
 * When 3 or 4 FCs (2 to 4 when @p fuse_mlp_swiglu is enabled) read the same input,
 * they are concatenated along the output channel dimension into a single FC followed
 * by a VariadicSplit. All ops in the group must be the same type (all uncompressed or
 * all compressed).
 *
 * Targets dynamic activation shapes, squeezes leading singleton weight dimensions
 * when it preserves output rank, merges direct or single-user Add biases (zero-padding
 * missing entries when only some FCs in the group have a bias), and hoists post-FC
 * scalar Multiply (and post-Multiply Add) ops before the VariadicSplit.
 */
class FullyConnectedHorizontalFusion: public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FullyConnectedHorizontalFusion");
    FullyConnectedHorizontalFusion(bool fuse_mlp_swiglu = false, bool evict_folded_weights = false);
};

}   // namespace ov::intel_gpu
