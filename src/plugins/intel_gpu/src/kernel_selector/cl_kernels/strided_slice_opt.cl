// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

inline int FUNC(clamp_to_int)(long val)
{
    return (int)clamp(val, (long)INT_MIN, (long)INT_MAX);
}

inline void FUNC(calculate_index_opt)(int* step, int* begin_num, int* end_num, const uint out_num)
{
    int real_begin = *begin_num < 0 ? *begin_num + (int)out_num : *begin_num;
    int real_end = *end_num < 0 ? *end_num + (int)out_num : *end_num;
    if (*step < 0) {
        real_begin = max((int)(0), min((int)(out_num - 1), real_begin));
        real_end = max((int)(-1), min((int)out_num, real_end));
        if (real_begin < real_end) {
            const int real_stride = -(*step);
            real_end -= max((int)(0), real_end - 1 - real_begin) % real_stride;
            int tmp = real_begin;
            real_begin = --real_end;
            real_end = --tmp;
        }
    } else {
        real_begin = max((int)(0), min((int)out_num, real_begin));
        real_end = max((int)(0), min((int)out_num, real_end));
        if (real_begin > real_end) {
            const int real_stride = *step;
            real_end += max((int)(0), real_begin - real_end - 1) % real_stride;
            int tmp = real_begin;
            real_begin = ++real_end;
            real_end = ++tmp;
            *step = -real_stride;
        }
    }
    *begin_num = real_begin;
    *end_num = real_end;
}

KERNEL(strided_slice_opt)(OPTIONAL_SHAPE_INFO_ARG
                          const __global INPUT0_TYPE* input,
#ifdef BEGIN_TYPE
                          const __global BEGIN_TYPE* begin,
#endif
#ifdef END_TYPE
                          const __global END_TYPE* end,
#endif
#ifdef STRIDE_TYPE
                          const __global STRIDE_TYPE* stride,
#endif
                          __global OUTPUT_TYPE* output)
{
    const uint out_x_size = OUTPUT_SIZE_X;
    const uint lid0 = (uint)get_local_id(0);
    const uint vec_base = (uint)get_group_id(0) * (SG_WIDTH * ELEMS_PER_WI) + lid0;
    if (vec_base * VEC_SIZE >= out_x_size) {
        return;
    }

    const uint bf = (uint)get_global_id(2);
    const uint feature = bf % OUTPUT_FEATURE_NUM;
    const uint batch = bf / OUTPUT_FEATURE_NUM;

#if OUTPUT_DIMS == 4
    const uint w = 0;
    const uint z = 0;
    const uint y = (uint)get_global_id(1);
#elif OUTPUT_DIMS == 5
    const uint w = 0;
    const uint zy = (uint)get_global_id(1);
    const uint z = zy / OUTPUT_SIZE_Y;
    const uint y = zy % OUTPUT_SIZE_Y;
#elif OUTPUT_DIMS == 6
    const uint wzy = (uint)get_global_id(1);
    const uint z_y = OUTPUT_SIZE_Z * OUTPUT_SIZE_Y;
    const uint w = wzy / z_y;
    const uint zy = wzy % z_y;
    const uint z = zy / OUTPUT_SIZE_Y;
    const uint y = zy % OUTPUT_SIZE_Y;
#endif

    int step_batch, step_feature, step_w, step_z, step_y, step_x;
    int begin_batch, begin_feature, begin_w, begin_z, begin_y, begin_x;
    int end_batch, end_feature, end_w, end_z, end_y, end_x;

#ifdef STRIDE_TYPE
    step_batch = DIM_IDX_BATCH < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_BATCH]) : 1;
    step_feature = DIM_IDX_FEATURE < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_FEATURE]) : 1;
#if OUTPUT_DIMS == 6
    step_w = DIM_IDX_W < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_W]) : 1;
    step_z = DIM_IDX_Z < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_Z]) : 1;
#elif OUTPUT_DIMS == 5
    step_w = 1;
    step_z = DIM_IDX_Z < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_Z]) : 1;
#else
    step_w = 1;
    step_z = 1;
#endif
    step_y = DIM_IDX_Y < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_Y]) : 1;
    step_x = DIM_IDX_X < STRIDE_DIMS ? FUNC_CALL(clamp_to_int)((long)stride[DIM_IDX_X]) : 1;
#else
    step_batch = SLICE_STEPS_BATCH;
    step_feature = SLICE_STEPS_FEATURE;
    step_w = SLICE_STEPS_W;
    step_z = SLICE_STEPS_Z;
    step_y = SLICE_STEPS_Y;
    step_x = SLICE_STEPS_X;
#endif

#ifdef BEGIN_TYPE
    begin_batch = (BEGIN_BATCH == 0) ? (DIM_IDX_BATCH < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_BATCH]) : 0) : 0;
    begin_feature = (BEGIN_FEATURE == 0) ? (DIM_IDX_FEATURE < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_FEATURE]) : 0) : 0;
#if OUTPUT_DIMS == 6
    begin_w = (BEGIN_W == 0) ? (DIM_IDX_W < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_W]) : 0) : 0;
    begin_z = (BEGIN_Z == 0) ? (DIM_IDX_Z < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_Z]) : 0) : 0;
#elif OUTPUT_DIMS == 5
    begin_w = 0;
    begin_z = (BEGIN_Z == 0) ? (DIM_IDX_Z < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_Z]) : 0) : 0;
#else
    begin_w = 0;
    begin_z = 0;
#endif
    begin_y = (BEGIN_Y == 0) ? (DIM_IDX_Y < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_Y]) : 0) : 0;
    begin_x = (BEGIN_X == 0) ? (DIM_IDX_X < BEGIN_DIMS ? FUNC_CALL(clamp_to_int)((long)begin[DIM_IDX_X]) : 0) : 0;
#else
    begin_batch = SLICE_BEGIN_BATCH;
    begin_feature = SLICE_BEGIN_FEATURE;
    begin_w = SLICE_BEGIN_W;
    begin_z = SLICE_BEGIN_Z;
    begin_y = SLICE_BEGIN_Y;
    begin_x = SLICE_BEGIN_X;
#endif

#ifdef END_TYPE
    end_batch = (END_BATCH == 0) ? (DIM_IDX_BATCH < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_BATCH]) : 0) : (int)INPUT0_BATCH_NUM;
    end_feature = (END_FEATURE == 0) ? (DIM_IDX_FEATURE < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_FEATURE]) : 0) : (int)INPUT0_FEATURE_NUM;
#if OUTPUT_DIMS == 6
    end_w = (END_W == 0) ? (DIM_IDX_W < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_W]) : 0) : (int)INPUT0_SIZE_W;
    end_z = (END_Z == 0) ? (DIM_IDX_Z < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_Z]) : 0) : (int)INPUT0_SIZE_Z;
#elif OUTPUT_DIMS == 5
    end_w = 0;
    end_z = (END_Z == 0) ? (DIM_IDX_Z < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_Z]) : 0) : (int)INPUT0_SIZE_Z;
#else
    end_w = 0;
    end_z = 0;
#endif
    end_y = (END_Y == 0) ? (DIM_IDX_Y < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_Y]) : 0) : (int)INPUT0_SIZE_Y;
    end_x = (END_X == 0) ? (DIM_IDX_X < END_DIMS ? FUNC_CALL(clamp_to_int)((long)end[DIM_IDX_X]) : 0) : (int)INPUT0_SIZE_X;
#else
    end_batch = SLICE_END_BATCH;
    end_feature = SLICE_END_FEATURE;
    end_w = SLICE_END_W;
    end_z = SLICE_END_Z;
    end_y = SLICE_END_Y;
    end_x = SLICE_END_X;
#endif

    FUNC_CALL(calculate_index_opt)(&step_batch, &begin_batch, &end_batch, INPUT0_BATCH_NUM);
    FUNC_CALL(calculate_index_opt)(&step_feature, &begin_feature, &end_feature, INPUT0_FEATURE_NUM);
#if OUTPUT_DIMS == 6
    FUNC_CALL(calculate_index_opt)(&step_w, &begin_w, &end_w, INPUT0_SIZE_W);
    FUNC_CALL(calculate_index_opt)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
#elif OUTPUT_DIMS == 5
    FUNC_CALL(calculate_index_opt)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
#endif
    FUNC_CALL(calculate_index_opt)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
    FUNC_CALL(calculate_index_opt)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);

    const uint in_row_offset = INPUT0_OFFSET +
        (uint)(begin_batch + (int)batch * step_batch) * INPUT0_BATCH_PITCH +
        (uint)(begin_feature + (int)feature * step_feature) * INPUT0_FEATURE_PITCH +
#if OUTPUT_DIMS == 6
        (uint)(begin_w + (int)w * step_w) * INPUT0_W_PITCH +
        (uint)(begin_z + (int)z * step_z) * INPUT0_Z_PITCH +
#elif OUTPUT_DIMS == 5
        (uint)(begin_z + (int)z * step_z) * INPUT0_Z_PITCH +
#endif
        (uint)(begin_y + (int)y * step_y) * INPUT0_Y_PITCH;

    const uint out_row_offset = OUTPUT_OFFSET +
        batch * OUTPUT_BATCH_PITCH +
        feature * OUTPUT_FEATURE_PITCH +
#if OUTPUT_DIMS == 6
        w * OUTPUT_W_PITCH +
        z * OUTPUT_Z_PITCH +
#elif OUTPUT_DIMS == 5
        z * OUTPUT_Z_PITCH +
#endif
        y * OUTPUT_Y_PITCH;

    __attribute__((opencl_unroll_hint(ELEMS_PER_WI)))
    for (uint e = 0; e < ELEMS_PER_WI; ++e) {
        const uint x_base = (vec_base + e * SG_WIDTH) * VEC_SIZE;
        if (x_base >= out_x_size) {
            break;
        }
#if VEC_SIZE == 1
        const uint in_x = (uint)(begin_x + (int)x_base * step_x);
        output[out_row_offset + x_base] = input[in_row_offset + in_x];
#else
        if (step_x == 1 && (x_base + VEC_SIZE <= out_x_size)) {
            const uint in_pos = in_row_offset + (uint)(begin_x + (int)x_base);
            const uint out_pos = out_row_offset + x_base;
            if (((in_pos & (VEC_SIZE - 1)) == 0) && ((out_pos & (VEC_SIZE - 1)) == 0)) {
                *((__global uint*)(output + out_pos)) = *((const __global uint*)(input + in_pos));
            } else {
                VSTORE(VLOAD(0, input + in_pos), 0, output + out_pos);
            }
        } else {
            const uint count = min((uint)VEC_SIZE, out_x_size - x_base);
            for (uint i = 0; i < count; ++i) {
                const uint in_x = (uint)(begin_x + (int)(x_base + i) * step_x);
                output[out_row_offset + x_base + i] = input[in_row_offset + in_x];
            }
        }
#endif
    }
}
