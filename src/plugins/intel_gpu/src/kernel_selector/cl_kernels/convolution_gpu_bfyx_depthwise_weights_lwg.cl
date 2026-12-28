// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_shuffle.cl"
#include "include/batch_headers/fetch_data.cl"

REQD_SUB_GROUP_SIZE(16)
KERNEL(convolution_depthwise_weights_lwg)(
    OPTIONAL_SHAPE_INFO_ARG
    __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    __global FILTER_TYPE* weights
#if BIAS_TERM
    , __global BIAS_TYPE* biases
#endif
)
{
    const uint lid = (uint)get_local_id(0);
    const uint yx_base = (uint)get_group_id(0) * (16 * ELEMS_PER_WI) + lid;
    const uint f = (uint)get_global_id(1);
    const uint b = (uint)get_global_id(2);
    const uint out_yx_total = OUTPUT_SIZE_X * OUTPUT_SIZE_Y;

    const uint g = (f / FILTER_OFM_NUM);
    const uint in_group_offset = g * INPUT0_FEATURE_PITCH * FILTER_IFM_NUM;
    const uint filter_offset = f*FILTER_GROUPS_PITCH;
    const uint input_offset = b*INPUT0_BATCH_PITCH + INPUT0_OFFSET + in_group_offset;

#if FILTER_SIZE_Y * FILTER_SIZE_X % 16 == 0 && !FP16_UNIT_USED
    UNIT_TYPE w = DT_FILTER_BLOCK_READ(weights, filter_offset);
#elif FILTER_SIZE_X * FILTER_SIZE_Y > 16 && FILTER_SIZE_X * FILTER_SIZE_Y <= 25
    UNIT_TYPE w[2] = { UNIT_VAL_ZERO };
    w[0] = weights[filter_offset + lid];
    if (16 + lid < FILTER_SIZE_X * FILTER_SIZE_Y)
        w[1] = weights[filter_offset + 16 + lid];
#else
    UNIT_TYPE w = UNIT_VAL_ZERO;
    if (lid < FILTER_SIZE_X * FILTER_SIZE_Y)
        w = weights[filter_offset + lid];
#endif

    // Broadcast filter weights across the subgroup before guarding out-of-bounds lanes
    // so every lane participates in sub_group_shuffle and ragged lanes never read past input.
    UNIT_TYPE fw[FILTER_SIZE_Y * FILTER_SIZE_X];
    __attribute__((opencl_unroll_hint(FILTER_SIZE_Y)))
    for (uint j = 0; j < FILTER_SIZE_Y; ++j)
    {
        __attribute__((opencl_unroll_hint(FILTER_SIZE_X)))
        for (uint i = 0; i < FILTER_SIZE_X; ++i)
        {
#if FILTER_SIZE_X * FILTER_SIZE_Y > 16 && FILTER_SIZE_X * FILTER_SIZE_Y <= 25
            const uint id = (j*FILTER_Y_PITCH + i*FILTER_X_PITCH) / 16;
            const uint idx = (j*FILTER_Y_PITCH + i*FILTER_X_PITCH) % 16;
            fw[j * FILTER_SIZE_X + i] = _sub_group_shuffle(w[id], idx);
#else
            fw[j * FILTER_SIZE_X + i] = _sub_group_shuffle(w, j*FILTER_Y_PITCH + i*FILTER_X_PITCH);
#endif
        }
    }

#if BIAS_TERM && BIAS_PER_OFM
    const UNIT_TYPE bias_ofm = (UNIT_TYPE)biases[f];
#endif

    const uint out_x_size = OUTPUT_SIZE_X;
    const uint out_y_size = OUTPUT_SIZE_Y;
    const uint in_x_size = INPUT0_SIZE_X;
    const uint in_x_pitch = INPUT0_X_PITCH;
    const uint in_y_pitch = INPUT0_Y_PITCH;
    const uint out_row_base = b * OUTPUT_BATCH_PITCH + f * OUTPUT_FEATURE_PITCH + OUTPUT_OFFSET;

#if defined(cl_intel_subgroups) && FILTER_SIZE_Y == 1 && STRIDE_SIZE_X == 1 && DILATION_SIZE_X == 1 && !BOUNDARY_CHECK
    if (out_y_size == 1 && in_x_pitch == 1 && OUTPUT_X_PITCH == 1)
    {
        const uint x_start = (uint)get_group_id(0) * (16 * ELEMS_PER_WI);
        UNIT_TYPE s_cur = (x_start + lid < in_x_size) ? input[input_offset + x_start + lid] : UNIT_VAL_ZERO;

        __attribute__((opencl_unroll_hint(ELEMS_PER_WI)))
        for (uint e = 0; e < ELEMS_PER_WI; ++e)
        {
            const uint x_blk = x_start + e * 16;
            const uint x_next = x_blk + 16 + lid;
            const UNIT_TYPE s_next = (x_next < in_x_size) ? input[input_offset + x_next] : UNIT_VAL_ZERO;

            UNIT_TYPE dotProd = s_cur * fw[0];
#if FILTER_SIZE_X >= 2
            dotProd = mad(_sub_group_shuffle_down(s_cur, s_next, 1), fw[1], dotProd);
#endif
#if FILTER_SIZE_X >= 3
            dotProd = mad(_sub_group_shuffle_down(s_cur, s_next, 2), fw[2], dotProd);
#endif
#if FILTER_SIZE_X >= 4
            dotProd = mad(_sub_group_shuffle_down(s_cur, s_next, 3), fw[3], dotProd);
#endif
#if FILTER_SIZE_X >= 5
            dotProd = mad(_sub_group_shuffle_down(s_cur, s_next, 4), fw[4], dotProd);
#endif

            const uint x = x_blk + lid;
            if (x < out_x_size)
            {
#if BIAS_TERM
#if   BIAS_PER_OUTPUT
                dotProd += (UNIT_TYPE)biases[GET_DATA_INDEX(BIAS, b, f, 0, x)];
#elif BIAS_PER_OFM
                dotProd += bias_ofm;
#endif
#endif
                output[out_row_base + x] = ACTIVATION(dotProd, ACTIVATION_PARAMS);
            }
            s_cur = s_next;
        }
        return;
    }
#endif

    __attribute__((opencl_unroll_hint(ELEMS_PER_WI)))
    for (uint e = 0; e < ELEMS_PER_WI; ++e)
    {
        const uint yx = yx_base + e * 16;
        if (yx >= out_yx_total)
            break;

        const uint x = (out_y_size == 1) ? yx : (yx % out_x_size);
        const uint y = (out_y_size == 1) ? 0 : (yx / out_x_size);
        const int input_x = (int)x * STRIDE_SIZE_X - PADDING_SIZE_X;
        const int input_y = (int)y * STRIDE_SIZE_Y - PADDING_SIZE_Y;

        UNIT_TYPE dotProd = UNIT_VAL_ZERO;

        __attribute__((opencl_unroll_hint(FILTER_SIZE_Y)))
        for (uint j = 0; j < FILTER_SIZE_Y ; ++j)
        {
            const int input_offset_y = input_y + j * DILATION_SIZE_Y;
#if BOUNDARY_CHECK
            const bool zero_y = input_offset_y >= (int)INPUT0_SIZE_Y || input_offset_y < 0;

            if(!zero_y)
            {
#endif
                __attribute__((opencl_unroll_hint(FILTER_SIZE_X)))
                for (uint i = 0; i < FILTER_SIZE_X ; ++i)
                {
                    const int input_offset_x = input_x + i * DILATION_SIZE_X;
#if BOUNDARY_CHECK
                    const bool zero_x = input_offset_x >= (int)in_x_size || input_offset_x < 0;

                    if(!zero_x)
                    {
#endif
                        dotProd = mad(input[input_offset + (uint)input_offset_x*in_x_pitch + (uint)input_offset_y*in_y_pitch],
                                      fw[j * FILTER_SIZE_X + i], dotProd);
                    }
                }
#if BOUNDARY_CHECK
            }
        }
#endif

#if BIAS_TERM
#if   BIAS_PER_OUTPUT
        const uint bias_index = GET_DATA_INDEX(BIAS, b, f, y, x);
        dotProd += (UNIT_TYPE)biases[bias_index];
#elif BIAS_PER_OFM
        dotProd += bias_ofm;
#endif
#endif

        const uint dst_index = out_row_base + y * OUTPUT_Y_PITCH + x * OUTPUT_X_PITCH;
        output[dst_index] = ACTIVATION(dotProd, ACTIVATION_PARAMS);
    }
}
