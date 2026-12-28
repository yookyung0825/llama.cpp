#!/usr/bin/env python3
"""
analyze_e8m0.py - MXFP4 GGUF의 블록 지수(E8M0) 분포 분석

목적:
  MXFP4 weight tensor에서 reduction-axis(row) E8M0 exponent span을 측정하여
  block partial sum alignment에 필요한 accumulator width를 실측 근거로 결정한다.

배경:
  MXFP4 dot product:
      y = sum_b 2^(s_b - 1) * (sum_{i in block b} int5_i * x_i)
  - 블록 내부: 32 x |int5|<=12 x |int8|<=127 -> |psum| <= 48768 (signed 17b)
  - 블록 간: s_b가 다르므로 부분합을 더하려면 지수 정렬이 필요.
  - 이론상 E8M0는 s in [-127,+127] -> 271b (비현실적).
  - 실제 span을 재면 정수 누산기 폭이 결정된다.

측정하는 것:
  1) row(reduction-axis) 내부 exponent span
     -> align-to-min(왼쪽 시프트, 무손실) 방식의 정확한 누산기 폭
  2) (row_max - e) 분포
     -> align-to-max(오른쪽 시프트, 하위비트 손실) 방식에서 필요한 guard bit
  두 방식이 하드웨어 설계의 실제 갈림길이다.

중요 (llama.cpp quantize_row_mxfp4_ref 확인):
      e = amax > 0 ? floor(log2(amax)) - 2 + 127 : 0
  all-zero 블록은 e=0 (지수 -127)로 저장된다. 이 블록은 합에 정확히 0을
  기여하지만 지수만 극단값이라 span을 오염시킨다. 반드시 제외해야 한다.

Accumulator width:
  loose (참고):  psum_bits + span + ceil(log2(blocks_per_row))
  tight (사용):  bitlen(PSUM_MAX * sum_b 2^(s_b - s_min)) + 1(sign)
  loose는 "모든 블록이 동시에 s_max이면서 span도 최대"라는 불가능한 상황을
  가정하므로 과대평가된다. tight는 실제 지수 분포로 정확히 계산한다.

가정:
  - block_mxfp4 = { uint8_t e; uint8_t qs[16]; }  // 17 bytes
  - dims[0] = reduction axis, contiguous (ggml row-major)

사용:
  python3 analyze_e8m0.py model.gguf
  python3 analyze_e8m0.py model.gguf --list-types
  python3 analyze_e8m0.py model.gguf --type 39 --max-tensors 8
"""

import struct
import argparse
import math
from collections import Counter

BLOCK_BYTES = 17
QK = 32
E8M0_BIAS = 127
E8M0_NAN = 255

# 한 블록 부분합의 최대 크기: 32 MAC x |int5|<=12 x |int8|<=127
W_ABS_MAX = 12          # kvalues_fp4 최대 절대값
A_ABS_MAX = 127         # q8_0 activation 최대 절대값
PSUM_MAX = QK * W_ABS_MAX * A_ABS_MAX          # 48768
PSUM_BITS = PSUM_MAX.bit_length() + 1          # 17 (signed)


# ---------------- helpers ----------------

def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"unexpected EOF: wanted {n}, got {len(b)}")
    return b

def read_u32(f): return struct.unpack("<I", read_exact(f, 4))[0]
def read_u64(f): return struct.unpack("<Q", read_exact(f, 8))[0]
def read_str(f): return read_exact(f, read_u64(f)).decode("utf-8", errors="replace")

def align_up(x, a): return ((x + a - 1) // a) * a
def ceil_log2(n):   return (n - 1).bit_length() if n > 1 else 0

def prod(xs):
    r = 1
    for x in xs: r *= x
    return r

def pct(sorted_vals, q):
    """nearest-rank percentile"""
    if not sorted_vals: return 0
    idx = max(0, min(math.ceil(q * len(sorted_vals)) - 1, len(sorted_vals) - 1))
    return sorted_vals[idx]


# ---------------- GGUF parser ----------------

def skip_value(f, vtype):
    if   vtype in (0, 1):        read_exact(f, 1)
    elif vtype in (2, 3):        read_exact(f, 2)
    elif vtype in (4, 5, 6):     read_exact(f, 4)
    elif vtype == 7:             read_exact(f, 1)
    elif vtype == 8:             read_str(f)
    elif vtype == 9:
        et = read_u32(f)
        for _ in range(read_u64(f)): skip_value(f, et)
    elif vtype in (10, 11, 12):  read_exact(f, 8)
    else: raise ValueError(f"unknown GGUF value type: {vtype}")


def parse_gguf(path):
    f = open(path, "rb")
    if read_exact(f, 4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    version   = read_u32(f)
    n_tensors = read_u64(f)
    n_kv      = read_u64(f)

    alignment = 32
    for _ in range(n_kv):
        key   = read_str(f)
        vtype = read_u32(f)
        if key == "general.alignment" and vtype == 4:
            alignment = read_u32(f)
        else:
            skip_value(f, vtype)

    tensors = []
    for _ in range(n_tensors):
        name   = read_str(f)
        n_dims = read_u32(f)
        dims   = [read_u64(f) for _ in range(n_dims)]
        ttype  = read_u32(f)
        offset = read_u64(f)
        tensors.append(dict(name=name, dims=dims, ttype=ttype, offset=offset))

    data_start = align_up(f.tell(), alignment)
    return f, version, tensors, data_start, alignment


# ---------------- type guessing ----------------

def expected_mxfp4_size(t):
    ne = prod(t["dims"])
    if ne % QK != 0: return None
    return (ne // QK) * BLOCK_BYTES


def guess_mxfp4_type(tensors, alignment, min_blocks=1024):
    """
    GGUF는 tensor를 offset 순으로 연속 배치하고 각 offset은 alignment 배수다.
    따라서 offset[i+1] - offset[i] == align_up(size_i, alignment) 가 '정확히' 성립.
    tolerance 창을 쓰면 Q4_0(18B/32blk) 등이 작은 tensor에서 오검출되므로
    정확 일치만 인정하고, 작은 tensor는 aliasing 위험이 있어 제외한다.
    """
    matches = Counter()
    ts = sorted(tensors, key=lambda t: t["offset"])
    for i, t in enumerate(ts[:-1]):
        expect = expected_mxfp4_size(t)
        if expect is None:
            continue
        if expect // BLOCK_BYTES < min_blocks:
            continue                                  # 작은 tensor는 판별력 낮음
        observed = ts[i + 1]["offset"] - t["offset"]
        if observed == align_up(expect, alignment):   # 정확 일치만
            matches[t["ttype"]] += 1
    if not matches:
        return None, matches
    return matches.most_common(1)[0][0], matches


# ---------------- tensor analysis ----------------

def analyze_tensor_rowwise(f, data_start, t, sample_rows=0):
    dims = t["dims"]
    if not dims: return None
    ne = prod(dims)
    if ne % QK != 0: return None

    row_len = dims[0]
    if row_len % QK != 0: return None

    n_blocks       = ne // QK
    blocks_per_row = row_len // QK
    if blocks_per_row == 0: return None
    n_rows   = n_blocks // blocks_per_row
    row_bytes = blocks_per_row * BLOCK_BYTES

    stride = max(1, n_rows // sample_rows) if sample_rows else 1

    row_spans, acc_tight, acc_loose = [], [], []
    guard_hist = Counter()                 # (row_max - e) -> 블록 수. 메모리 O(1)
    zero_blocks = nan_blocks = total_blocks = contrib_blocks = 0
    gmin = gmax = None

    for r in range(n_rows):
        if r % stride:                     # 샘플링 시 건너뜀
            continue
        f.seek(data_start + t["offset"] + r * row_bytes)
        raw = f.read(row_bytes)
        if len(raw) != row_bytes: return None

        exps = raw[0::BLOCK_BYTES]
        total_blocks += len(exps)

        cnt = Counter(exps)                # C 레벨 집계
        nan_blocks += cnt.pop(E8M0_NAN, 0)

        # e==0 인 블록만 payload 확인: all-zero면 합에 0 기여 -> 제외
        n_e0 = cnt.get(0, 0)
        if n_e0:
            n_zero = 0
            for bi in range(blocks_per_row):
                if exps[bi] == 0 and not any(raw[bi*BLOCK_BYTES+1:(bi+1)*BLOCK_BYTES]):
                    n_zero += 1
            zero_blocks += n_zero
            if n_zero >= n_e0: del cnt[0]
            else:              cnt[0] = n_e0 - n_zero

        if not cnt: continue

        rmin, rmax = min(cnt), max(cnt)
        span = rmax - rmin
        n_c  = sum(cnt.values())
        contrib_blocks += n_c
        row_spans.append(span)

        # tight: |sum| <= PSUM_MAX * sum_b 2^(s_b - rmin)
        S = sum(c << (e - rmin) for e, c in cnt.items())
        acc_tight.append((PSUM_MAX * S).bit_length() + 1)      # +1 = sign
        acc_loose.append(PSUM_BITS + span + ceil_log2(n_c))    # 참고용

        for e, c in cnt.items():
            guard_hist[rmax - e] += c

        gmin = rmin if gmin is None else min(gmin, rmin)
        gmax = rmax if gmax is None else max(gmax, rmax)

    if not row_spans: return None

    rs = sorted(row_spans); at = sorted(acc_tight)

    # guard 히스토그램에서 percentile / 초과비율
    tot = sum(guard_hist.values())
    def guard_pct(q):
        acc, thr = 0, q * tot
        for g in sorted(guard_hist):
            acc += guard_hist[g]
            if acc >= thr: return g
        return max(guard_hist)
    def guard_exceed(G):
        return sum(c for g, c in guard_hist.items() if g > G)

    lossless_bits = PSUM_BITS + ceil_log2(blocks_per_row) + max(guard_hist)

    return dict(
        name=t["name"], n_blocks=n_blocks, blocks_per_row=blocks_per_row,
        n_rows=n_rows, rows_scanned=len(row_spans),
        zero_blocks=zero_blocks, nan_blocks=nan_blocks,
        total_blocks=total_blocks, contrib_blocks=contrib_blocks,
        exp_min=gmin - E8M0_BIAS, exp_max=gmax - E8M0_BIAS,
        tensor_span=gmax - gmin,
        row_span_max=max(rs), row_span_p99=pct(rs, 0.99), row_span_mean=sum(rs)/len(rs),
        acc_tight_max=max(at), acc_tight_p99=pct(at, 0.99),
        acc_loose_max=max(acc_loose),
        base_bits=PSUM_BITS + ceil_log2(blocks_per_row),
        lossless_bits=lossless_bits,
        guard_max=max(guard_hist), guard_p99=guard_pct(0.99), guard_p50=guard_pct(0.50),
        guard_hist=guard_hist, guard_total=tot,
    )


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser(description="Analyze E8M0 exponent span in MXFP4 GGUF tensors.")
    ap.add_argument("gguf")
    ap.add_argument("--max-tensors", type=int, default=0, help="0=all")
    ap.add_argument("--type", type=int, default=None, help="ggml type enum for MXFP4")
    ap.add_argument("--list-types", action="store_true")
    ap.add_argument("--sample-rows", type=int, default=0,
                    help="tensor당 스캔할 row 수 (0=전체). 큰 모델 속도용")
    args = ap.parse_args()

    f, version, tensors, data_start, alignment = parse_gguf(args.gguf)
    print(f"GGUF v{version} | tensors={len(tensors)} data_start={data_start} alignment={alignment}")
    print(f"PSUM_MAX = {QK}*{W_ABS_MAX}*{A_ABS_MAX} = {PSUM_MAX}  ->  signed {PSUM_BITS} bits\n")

    if args.list_types:
        for tt, c in sorted(Counter(t["ttype"] for t in tensors).items()):
            print(f"  type {tt:>4}: {c}")
        return

    if args.type is not None:
        mx_type = args.type
        print(f"MXFP4 ggml type enum = {mx_type} (수동 지정)\n")
    else:
        mx_type, matches = guess_mxfp4_type(tensors, alignment)
        if mx_type is None:
            raise SystemExit("MXFP4 type 추정 실패. --list-types 로 확인 후 --type 지정.")
        print(f"MXFP4 ggml type enum = {mx_type} (정확 크기 일치 기반)")
        for tt, c in matches.most_common():
            print(f"    type {tt:>4}: {c} tensors matched")
        print()

    mx = [t for t in tensors if t["ttype"] == mx_type]
    if args.max_tensors: mx = mx[:args.max_tensors]
    print(f"분석 대상: {len(mx)} tensors\n")

    hdr = (f"{'tensor':<40} {'blk/row':>8} {'zero':>7} {'span_max':>9} {'span_p99':>9} "
           f"{'acc_tight':>10} {'acc_loose':>10} {'guard_p99':>10}")
    print(hdr); print("-" * len(hdr))

    res = []
    for t in mx:
        r = analyze_tensor_rowwise(f, data_start, t, args.sample_rows)
        if not r: continue
        res.append(r)
        print(f"{r['name'][:40]:<40} {r['blocks_per_row']:>8} {r['zero_blocks']:>7} "
              f"{r['row_span_max']:>9} {r['row_span_p99']:>9} "
              f"{r['acc_tight_max']:>10} {r['acc_loose_max']:>10} {r['guard_p99']:>10}")

    if not res: raise SystemExit("분석된 tensor 없음")

    tot_zero = sum(r['zero_blocks'] for r in res)
    tot_blk  = sum(r['total_blocks'] for r in res)
    acc_t    = max(r['acc_tight_max'] for r in res)
    acc_l    = max(r['acc_loose_max'] for r in res)
    span_m   = max(r['row_span_max'] for r in res)
    guard_m  = max(r['guard_max'] for r in res)
    guard_99 = max(r['guard_p99'] for r in res)
    bpr_max  = max(r['blocks_per_row'] for r in res)

    tot_zero = sum(r['zero_blocks'] for r in res)
    tot_blk  = sum(r['total_blocks'] for r in res)
    acc_t    = max(r['acc_tight_max'] for r in res)
    acc_l    = max(r['acc_loose_max'] for r in res)
    span_m   = max(r['row_span_max'] for r in res)

    # 텐서별로 계산 후 최대 (서로 다른 텐서의 max를 섞지 않는다)
    base_b     = max(r['base_bits'] for r in res)
    lossless_b = max(r['lossless_bits'] for r in res)
    guard_m    = max(r['guard_max'] for r in res)
    guard_99   = max(r['guard_p99'] for r in res)

    # guard 초과 비율 (전 텐서 합산)
    g_total = sum(r['guard_total'] for r in res)
    def exceed_frac(G):
        n = sum(c for r in res for g, c in r['guard_hist'].items() if g > G)
        return 100.0 * n / max(g_total, 1)

    print("\n" + "=" * 78)
    print("요약")
    print("=" * 78)
    print(f"  all-zero 블록 (span 계산에서 제외)  : {tot_zero} / {tot_blk} "
          f"({100.0*tot_zero/max(tot_blk,1):.3f}%)")
    print(f"  reduction-axis row span 최대        : {span_m}")
    print()
    print("  [A] align-to-min (왼쪽 시프트) - 무손실, 폭이 span에 비례")
    print(f"      accumulator width (tight)      : {acc_t} bits   <- 실제 지수분포 기반, 권장")
    print(f"      accumulator width (loose)      : {acc_l} bits   (보수적 상한)")
    print()
    print("  [B] align-to-max (오른쪽 시프트) - 폭 고정, 하위비트 손실")
    print(f"      base accumulator width         : ~{base_b} bits  (guard=0, 손실 있음)")
    print(f"      required guard bits            : p99={guard_99}, max={guard_m}")
    print(f"      lossless with max guard        : ~{lossless_b} bits  (= [A] loose 와 동일 양)")
    print()
    print("  guard bit 예산별 잘려나가는 블록 비율 (기여 < 2^-G):")
    for G in (4, 8, 12, 16, 24):
        print(f"      guard={G:>2} bits -> acc ~{base_b+G:>3} bits | 초과 블록 {exceed_frac(G):6.3f}%")
    print()
    print(f"  (참고) 이론 최악 E8M0 전범위        : {254 + PSUM_BITS} bits")
    print()

    if acc_t <= 48:
        print("  판정: span이 좁다 -> [A] 무손실 정수 누산으로 충분. FP 누산/정규화 불필요.")
    elif acc_t <= 80:
        print("  판정: 중간 -> [A] 가능하나 폭이 큼. [B] + 적정 guard bit 검토.")
    else:
        print("  판정: span이 넓다 -> [A] 부담. [B] + guard 또는 running-max/FP 누산 검토.")

    worst_acc   = max(res, key=lambda r: r["acc_tight_max"])
    worst_span  = max(res, key=lambda r: r["row_span_max"])
    worst_guard = max(res, key=lambda r: r["guard_max"])
    print("\nWorst tensors:")
    print(f"  acc_tight_max : {worst_acc['name']} ({worst_acc['acc_tight_max']} bits)")
    print(f"  row_span_max  : {worst_span['name']} ({worst_span['row_span_max']})")
    print(f"  guard_max     : {worst_guard['name']} ({worst_guard['guard_max']})")

    print("\n주의:")
    print("  - weight의 E8M0만 측정. activation(q8_0)은 블록당 FP16 scale -> 시프트 아닌 곱셈.")
    print("    activation도 MX(E8M0)면 두 scale이 지수 덧셈으로 합쳐져 시프트만 남는다.")
    print("  - dims[0]을 reduction axis로 보는 ggml row-major layout 가정.")
    print("  - acc_tight = bitlen(PSUM_MAX * sum_b 2^(s_b - s_min)) + 1(sign).")
    print("  - guard bit G를 쓰면 잘린 기여는 최대 블록 대비 2^-G 이하 -> 양자화 잡음과 비교해 결정.")


if __name__ == "__main__":
    main()
