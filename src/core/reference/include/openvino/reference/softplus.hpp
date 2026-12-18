// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cmath>
#include <cstddef>

namespace ov {
namespace reference {
template <typename T>
void softplus(const T* arg, T* out, size_t count) {
    for (size_t i = 0; i < count; i++) {
        const auto x = static_cast<double>(arg[i]);
        out[i] = static_cast<T>((x > 0.0 ? x : 0.0) + std::log1p(std::exp(-std::abs(x))));
    }
}
}  // namespace reference
}  // namespace ov
