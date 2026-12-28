// RoVER: vfrope.fvx custom instruction 기반 RoPE (GGML_RV_ROVER)
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 하드웨어 LUT 조건: d = 128, theta base = 10000, 위치 0..4095, NORMAL(인접 pair) 모드
#define ROVER_HEAD_DIM 128
#define ROVER_MAX_POS  4096

// 환경변수 ROVER=0 이면 비활성 (같은 바이너리로 기존 경로와 비교용)
bool rover_enabled(void);

// 이 RoPE 호출을 RoVER로 처리할 수 있는지 판정
bool rover_supported(int mode, int n_dims, float freq_base, float freq_scale,
                          float ext_factor, float attn_factor, bool has_freq_factors, bool forward);

// head 하나(n_dims=128, F32)를 위치 pos로 회전. src/dst는 같아도 됨
void rover_rope_f32(const float * src, float * dst, int n_dims, int32_t pos);

#ifdef __cplusplus
}
#endif
