#include "rover.h"
#include "ggml.h"

#include <math.h>
#include <stdlib.h>
#include <riscv_vector.h>

#define ROVER_HEADROOM 1.5f

bool rover_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * s = getenv("ROVER");
        enabled = !(s && s[0] == '0');
    }
    return enabled != 0;
}

bool rover_supported(int mode, int n_dims, float freq_base, float freq_scale,
                     float ext_factor, float attn_factor,
                     bool has_freq_factors, bool forward) {
    return rover_enabled()
        && mode == GGML_ROPE_TYPE_NORMAL
        && n_dims == ROVER_HEAD_DIM
        && freq_base == 10000.0f
        && freq_scale == 1.0f
        && ext_factor == 0.0f
        && attn_factor == 1.0f
        && !has_freq_factors
        && forward;
}

// vfrope.fvx v16, v8, rs1 (e16, m8)
// v8~v15: 입력, v16~v23: 출력
static inline size_t rover_vfrope_m8(
    const int16_t * x, int16_t * y, size_t n, uint64_t rs1) {

    size_t vl;

    __asm__ volatile(
        "vsetvli %[vl], %[n], e16, m8, ta, mu\n\t"
        "vle16.v v8, (%[x])\n\t"
        ".insn r 0x57, 0x4, 0x25, x16, %[rs1], x8\n\t"
        "vse16.v v16, (%[y])\n\t"
        : [vl] "=&r"(vl)
        : [n] "r"(n), [x] "r"(x), [y] "r"(y), [rs1] "r"(rs1)
        : "memory", "vl", "vtype",
          "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19",
          "v20", "v21", "v22", "v23");

    return vl;
}

// Scalar fallback
static void rover_rope_scalar_f32(
    const float * src, float * dst, int n_dims, int32_t pos) {

    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        const float theta = pos * powf(10000.0f, -(float)i0 / n_dims);
        const float c = cosf(theta);
        const float s = sinf(theta);
        const float x0 = src[i0];
        const float x1 = src[i0 + 1];

        dst[i0]     = x0 * c - x1 * s;
        dst[i0 + 1] = x0 * s + x1 * c;
    }
}

void rover_rope_f32(
    const float * src, float * dst, int n_dims, int32_t pos) {

    int16_t qx[ROVER_HEAD_DIM] __attribute__((aligned(64)));
    int16_t qy[ROVER_HEAD_DIM] __attribute__((aligned(64)));

    const size_t n = (size_t)n_dims;

    // 1. max|x|
    float amax = 0.0f;

    {
        vfloat32m1_t acc = __riscv_vfmv_s_f_f32m1(0.0f, 1);

        for (size_t i = 0, vl; i < n; i += vl) {
            vl = __riscv_vsetvl_e32m8(n - i);

            vfloat32m8_t v = __riscv_vfabs_v_f32m8(
                __riscv_vle32_v_f32m8(src + i, vl), vl);

            acc = __riscv_vfredmax_vs_f32m8_f32m1(v, acc, vl);
        }

        amax = __riscv_vfmv_f_s_f32m1_f32(acc);
    }

    if (amax == 0.0f) {
        for (size_t i = 0; i < n; i++) {
            dst[i] = 0.0f;
        }
        return;
    }

    if (!isfinite(amax)) {
        rover_rope_scalar_f32(src, dst, n_dims, pos);
        return;
    }

    const float k    = 32767.0f / (ROVER_HEADROOM * amax);
    const float kinv = 1.0f / k;

    // 2. F32 -> Q1.15
    for (size_t i = 0, vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m8(n - i);

        vfloat32m8_t v = __riscv_vfmul_vf_f32m8(
            __riscv_vle32_v_f32m8(src + i, vl), k, vl);

        __riscv_vse16_v_i16m4(
            qx + i,
            __riscv_vfncvt_x_f_w_i16m4(v, vl),
            vl);
    }

    // 3. vfrope.fvx
    for (size_t off = 0, vl; off < n; off += vl) {
        const uint64_t rs1 =
            ((uint64_t)(uint32_t)pos << 16) | (uint64_t)off;

        vl = rover_vfrope_m8(
            qx + off, qy + off, n - off, rs1);
    }

    // 4. Q1.15 -> F32
    for (size_t i = 0, vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m4(n - i);

        vfloat32m8_t v = __riscv_vfwcvt_f_x_v_f32m8(
            __riscv_vle16_v_i16m4(qy + i, vl), vl);

        __riscv_vse32_v_f32m8(
            dst + i,
            __riscv_vfmul_vf_f32m8(v, kinv, vl),
            vl);
    }
}
