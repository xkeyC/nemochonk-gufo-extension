// gfx1151 kernels of NemoChonk (Mistral 5 Nano). Included once, by engine.hip. Terms: T tokens of one sequence at positions
// p0..p0+T-1; bf16 values are u16. The small-batch layout (one 32-weight block per lane, inputs staged in LDS) and the WMMA tile
// conventions follow gufo's SmallBatchQ8_0ExactFp32VecGEMMKernel and W8A8BlockedWmmaGEMMKernel (MIT, gufo contributors).
#pragma once
#include <hip/hip_runtime.h>

namespace gufo::models::nemochonk {

typedef unsigned int u32; typedef unsigned short u16; typedef unsigned char u8; typedef long long i64;
typedef float f4 __attribute__((ext_vector_type(4))); typedef float f8 __attribute__((ext_vector_type(8)));
typedef int i32x4 __attribute__((__vector_size__(16))); typedef int i32x8 __attribute__((ext_vector_type(8)));
#define UNROLL _Pragma("unroll")
#define DEV __device__ __forceinline__
#define KERNEL(threads) __launch_bounds__(threads) __global__ void

constexpr int D = 3072, VOCAB = 262144;
// Gated DeltaProduct: heads, key and value width, Householder updates; convolved channels (q, k, v), then gate, decay and beta rows.
constexpr int GH = 24, KD = 128, VD = 64, HP = 3, QKV = GH * (KD * (1 + HP) + VD * HP), GOUT = GH * VD, GIN = QKV + GOUT + GH * (1 + HP);
constexpr int SLOTS = 5, RING = 8, MAXROWS = 4;   // the state after p tokens is in slot p % SLOTS, the input of position p in row p % RING
// Batched decode: up to BATCH sessions a pass, BROWS rows in all (each session's rows are at most MAXROWS).
constexpr int BATCH = 4, BROWS = 12;
// Sparse MQA: heads, head width, indexer heads and width, selected keys; rows of its fused projection.
constexpr int QH = 16, HD = 256, IH = 4, ID = 128, SEL = 2048;
constexpr int PK = QH * HD, PV = PK + HD, PIK = PV + HD, PIW = PIK + ID, PIQ = PIW + 32, PN = PIQ + IH * ID;
// Latent MoE.
constexpr int NE = 512, TOPK = 10, LAT = 768, EH = 4096, TILES = 4;
constexpr int ROW_GAP = 128;   // rows of 4,096 bytes and its multiples collide in DRAM

DEV float f_of(u32 b) { return __uint_as_float(b); }
DEV float bf(u16 b) { return __uint_as_float((u32)b << 16); }
DEV u16 to_bf(float f) { u32 u = __float_as_uint(f); return (u16)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }   // nearest even
DEV f4 bf4(const u16 *p) { const uint2 v = *(const uint2 *)p; return f4{f_of(v.x << 16), f_of(v.x & 0xffff0000u), f_of(v.y << 16), f_of(v.y & 0xffff0000u)}; }
DEV void put_bf4(u16 *p, f4 v) { *(uint2 *)p = uint2{(u32)to_bf(v.x) | (u32)to_bf(v.y) << 16, (u32)to_bf(v.z) | (u32)to_bf(v.w) << 16}; }
DEV float sb(u32 w, int i) { return (float)((int)(w << (24 - 8 * i)) >> 24); }   // signed byte i
DEV float dot4(f4 a, f4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
// v of lane ^ O (wave32, every lane active): permlanex16 swaps the two rows of 16, DPP row_xmask xors within a row. The same
// butterfly as __shfl_xor, without its trips through the LDS unit.
template <int O> DEV float lane_xor(float v) {
  const int i = __float_as_int(v);
  if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
  else return __int_as_float(__builtin_amdgcn_update_dpp(i, i, 0x160 | O, 0xf, 0xf, false));
}
DEV float wave_sum(float v) { v += lane_xor<16>(v); v += lane_xor<8>(v); v += lane_xor<4>(v); v += lane_xor<2>(v); v += lane_xor<1>(v); return v; }
DEV float wave_max(float v) { v = fmaxf(v, lane_xor<16>(v)); v = fmaxf(v, lane_xor<8>(v)); v = fmaxf(v, lane_xor<4>(v)); v = fmaxf(v, lane_xor<2>(v)); return fmaxf(v, lane_xor<1>(v)); }
DEV float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
DEV float clamp_relu2(float a) { const float q = expf(-fmaxf(a, 0.f) * .125f), h = 16.f * (1.f - q) / (1.f + q); return h * h; }   // (16 tanh(relu(a) / 16))^2

// An int8 matrix: rows of K weights `stride` bytes apart, one bf16 scale per 32 weights. Scales are grouped by 32 rows so that a
// tile reads them at once: [row / 32][K block][slot(row % 32)], even rows first.
struct Lin { const u8 *w; const u16 *sc; int N, K, stride; };
DEV int slot_of(int r) { return (r & 1) * 16 + (r >> 1); }

// bf16 source rows -> Lin rows from `row0`; each source column is first scaled by `col` (a folded norm weight) if given.
KERNEL(256) k_quant_rows(const u16 *src, const u16 *col, u8 *w, u16 *sc, int row0, int K, int stride) {
  const int lane = threadIdx.x & 31, kb = blockIdx.x * 8 + (threadIdx.x >> 5), row = row0 + blockIdx.y, c = kb * 32 + lane;
  float v = bf(src[(i64)blockIdx.y * K + c]); if (col) v *= bf(col[c]);
  const u16 s = to_bf(wave_max(fabsf(v)) / 127.f); const float f = bf(s);
  w[(i64)row * stride + c] = (u8)(int)(f > 0.f ? fminf(fmaxf(rintf(v / f), -127.f), 127.f) : 0.f);
  if (lane == 0) sc[((i64)(row / 32) * (K / 32) + kb) * 32 + slot_of(row & 31)] = s;
}

// ---- Small batches: out[t] = W x[t]. A wave owns 4 rows; lane i reads block i (32 weights) of a 1,024-input tile. ----
constexpr int PAD = 36;   // 32 inputs + 4 to keep LDS banks apart
template <int B, int F32> DEV void stage(float *lds, const void *x, i64 xs, const int *tok, int K, int col0) {
  for (int flat = threadIdx.x; flat < B * 256; flat += 256) {
    const int t = flat >> 8, v = flat & 255, c = col0 + v * 4; f4 f = {0.f, 0.f, 0.f, 0.f};
    if (c < K) f = F32 ? *(const f4 *)((const float *)x + tok[t] * xs + c) : bf4((const u16 *)x + tok[t] * xs + c);
    *(f4 *)(lds + t * 32 * PAD + (v >> 3) * PAD + (v & 7) * 4) = f;
  }
}
// NORM divides x by its RMS first; ACT applies the clamped squared ReLU to the output.
template <int B, int F32, int NORM, int ACT> KERNEL(256) k_matvec(const void *x, int xs, Lin m, void *out, int os, int out32, int T, float eps) {
  constexpr int R = 4; __shared__ float lds[B * 32 * PAD];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row0 = (blockIdx.x * 8 + wave) * R, K = m.K;
  int tok[B]; UNROLL for (int t = 0; t < B; t++) tok[t] = t < T ? t : T - 1;
  float sum[R][B], ss[B]; UNROLL for (int t = 0; t < B; t++) { ss[t] = 0.f; UNROLL for (int r = 0; r < R; r++) sum[r][t] = 0.f; }
  for (int col0 = 0; col0 < K; col0 += 1024) {
    stage<B, F32>(lds, x, xs, tok, K, col0); __syncthreads();
    const int c = col0 + lane * 32;
    if (c < K) {
      uint4 q[R][2]; float scale[R]; const u16 *sc = m.sc + ((i64)blockIdx.x * (K / 32) + c / 32) * 32;
      UNROLL for (int r = 0; r < R; r++) { const uint4 *p = (const uint4 *)(m.w + (i64)(row0 + r) * m.stride + c); q[r][0] = p[0]; q[r][1] = p[1]; scale[r] = bf(sc[slot_of(wave * R + r)]); }
      float dot[R][B]; UNROLL for (int r = 0; r < R; r++) UNROLL for (int t = 0; t < B; t++) dot[r][t] = 0.f;
      UNROLL for (int g = 0; g < 8; g++) UNROLL for (int t = 0; t < B; t++) {
        const f4 v = *(const f4 *)(lds + t * 32 * PAD + lane * PAD + g * 4); if (NORM) ss[t] += dot4(v, v);
        UNROLL for (int r = 0; r < R; r++) { const u32 p = ((const u32 *)&q[r][g >> 2])[g & 3]; dot[r][t] += sb(p, 0) * v.x; dot[r][t] += sb(p, 1) * v.y; dot[r][t] += sb(p, 2) * v.z; dot[r][t] += sb(p, 3) * v.w; }
      }
      UNROLL for (int r = 0; r < R; r++) UNROLL for (int t = 0; t < B; t++) sum[r][t] += scale[r] * dot[r][t];
    }
    __syncthreads();
  }
  UNROLL for (int t = 0; t < B; t++) {
    const float mul = NORM ? rsqrtf(wave_sum(ss[t]) / K + eps) : 1.f;
    UNROLL for (int r = 0; r < R; r++) {
      float y = wave_sum(sum[r][t]) * mul; if (ACT) y = clamp_relu2(y);
      if (lane == 0 && t < T) { const i64 o = (i64)t * os + row0 + r; if (out32) ((float *)out)[o] = y; else ((u16 *)out)[o] = to_bf(y); }
    }
  }
}

// ---- The drafter's output head at 4 bits. A draft only proposes (the target verifies it over the int8 head), so it reads half
// the bytes: a Lin with two weights a byte (low nibble first) and scale = max / 7, made from the int8 head at load. ----
DEV float sn(u32 w, int bit) { return (float)((int)(w << (28 - bit)) >> 28); }   // signed nibble at `bit`
KERNEL(256) k_requant4(Lin m, u8 *w, u16 *sc, int stride) {   // grid (rows, K / 256): a wave per block of 32
  const int lane = threadIdx.x & 31, kb = blockIdx.y * 8 + (threadIdx.x >> 5), row = blockIdx.x, c = kb * 32 + lane;
  const i64 at = ((i64)(row / 32) * (m.K / 32) + kb) * 32 + slot_of(row & 31);
  const float v = (float)(signed char)m.w[(i64)row * m.stride + c] * bf(m.sc[at]);
  const u16 s = to_bf(wave_max(fabsf(v)) / 7.f); const float f = bf(s); const int x = f > 0.f ? (int)fminf(fmaxf(rintf(v / f), -7.f), 7.f) : 0;
  const int odd = __shfl_down(x, 1); if (!(lane & 1)) w[(i64)row * stride + c / 2] = (u8)((x & 15) | (odd & 15) << 4);
  if (lane == 0) sc[at] = s;
}
// out[t] = W x[t] for T <= B bf16 rows xs apart, as k_matvec<B, 0, 0, 0> with out32 (rows VOCAB apart).
template <int B> KERNEL(256) k_matvec4(const u16 *x, int xs, Lin m, float *out, int T) {
  constexpr int R = 4; __shared__ float lds[B * 32 * PAD];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row0 = (blockIdx.x * 8 + wave) * R, K = m.K;
  int tok[B]; UNROLL for (int t = 0; t < B; t++) tok[t] = t < T ? t : T - 1;
  float sum[R][B]; UNROLL for (int r = 0; r < R; r++) UNROLL for (int t = 0; t < B; t++) sum[r][t] = 0.f;
  for (int col0 = 0; col0 < K; col0 += 1024) {
    stage<B, 0>(lds, x, xs, tok, K, col0); __syncthreads();
    const int c = col0 + lane * 32;
    if (c < K) {
      uint4 q[R]; float scale[R]; const u16 *sc = m.sc + ((i64)blockIdx.x * (K / 32) + c / 32) * 32;
      UNROLL for (int r = 0; r < R; r++) { q[r] = *(const uint4 *)(m.w + (i64)(row0 + r) * m.stride + c / 2); scale[r] = bf(sc[slot_of(wave * R + r)]); }
      float dot[R][B]; UNROLL for (int r = 0; r < R; r++) UNROLL for (int t = 0; t < B; t++) dot[r][t] = 0.f;
      UNROLL for (int g = 0; g < 8; g++) {   // weights 4g..4g+3: word g / 2, nibbles from bit 16 (g & 1)
        const int b = (g & 1) * 16;
        UNROLL for (int t = 0; t < B; t++) {
          const f4 v = *(const f4 *)(lds + t * 32 * PAD + lane * PAD + g * 4);
          UNROLL for (int r = 0; r < R; r++) { const u32 p = ((const u32 *)&q[r])[g >> 1]; dot[r][t] += sn(p, b) * v.x + sn(p, b + 4) * v.y + sn(p, b + 8) * v.z + sn(p, b + 12) * v.w; }
        }
      }
      UNROLL for (int r = 0; r < R; r++) UNROLL for (int t = 0; t < B; t++) sum[r][t] += scale[r] * dot[r][t];
    }
    __syncthreads();
  }
  UNROLL for (int t = 0; t < B; t++) UNROLL for (int r = 0; r < R; r++) { const float y = wave_sum(sum[r][t]); if (lane == 0 && t < T) out[(i64)t * VOCAB + row0 + r] = y; }
}

// ---- Large batches: int8 activations with one scale per 32 inputs, WMMA. ----
DEV i32x8 wmma(uint4 a, uint4 b, i32x8 c) {
  return (i32x8)__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const i32x4 *)&a, true, *(const i32x4 *)&b, (int __attribute__((__vector_size__(32))))c, true);
}
DEV f8 to_f8(i32x8 v) { return __builtin_convertvector(v, f8); }
// `pairs` stores the even inputs of a block first, the nibble order of the packed experts. `norm` as NORM above.
template <int F32> KERNEL(256) k_quant(const void *x, int xs, int K, u8 *q, float *qs, int pairs, int norm, float eps) {
  __shared__ float red[8]; const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5; const i64 t = blockIdx.x;
  const auto get = [&](int c) { return F32 ? ((const float *)x)[t * xs + c] : bf(((const u16 *)x)[t * xs + c]); };
  float mul = 1.f;
  if (norm) {
    float ss = 0.f; for (int c = threadIdx.x; c < K; c += 256) { const float v = get(c); ss += v * v; }
    ss = wave_sum(ss); if (lane == 0) red[wave] = ss; __syncthreads();
    ss = 0.f; UNROLL for (int i = 0; i < 8; i++) ss += red[i]; mul = rsqrtf(ss / K + eps);
  }
  for (int b = wave; b < K / 32; b += 8) {
    const float v = get(b * 32 + lane), s = wave_max(fabsf(v)) / 127.f;
    q[t * K + b * 32 + (pairs ? slot_of(lane) : lane)] = (u8)(int)(s > 0.f ? rintf(v / s) : 0.f); if (lane == 0) qs[t * (K / 32) + b] = s * mul;
  }
}
// 128 rows x 128 tokens per block of 8 waves; wave (wr, wc) owns rows wr * 32.. and tokens wc * 64... K goes through LDS 64 bytes (two
// blocks of 32) at a time, double buffered, the next stage fetched into registers while this one computes; a row of LDS has one
// uint4 of padding against bank conflicts. WMMA: lane = (token of the tile, row parity), so accumulator l holds row 2 l + parity.
constexpr int GBM = 128, GBN = 128, GKS = 2, GRW = GKS * 2 + 1;
template <int ACT> KERNEL(256) k_gemm(const u8 *x, const float *xs, Lin m, void *out, int os, int out32, int T) {
  __shared__ uint4 Ws[2][GBM][GRW], Xs[2][GBN][GRW], Wsc[2][GBM / 32][GKS][4]; __shared__ float Xsc[2][GKS][GBN];
  const int tid = threadIdx.x, lane = tid & 31, sub = lane & 15, par = lane >> 4, wave = tid >> 5, wr = wave & 3, wc = wave >> 2;
  const int r_block = blockIdx.x * GBM, t_block = blockIdx.y * GBN, kbs = m.K / 32, stages = kbs / GKS;
  const u8 *wsrc[2], *xsrc[2]; int dst[2];   // a thread stages 2 uint4 of weights and 2 of activations: row idx / 4, part idx % 4
  UNROLL for (int j = 0; j < 2; j++) {
    const int idx = tid + 256 * j, row = idx >> 2, part = idx & 3; dst[j] = row * GRW + part;
    wsrc[j] = m.w + (i64)min(r_block + row, m.N - 1) * m.stride + part * 16; xsrc[j] = x + (i64)min(t_block + row, T - 1) * m.K + part * 16;
  }
  const int sg = tid >> 3, skb = (tid >> 2) & 1, sq = tid & 3, xt = tid & 127, xk = tid >> 7;   // threads 0..31 stage weight scales
  const u16 *ssrc = m.sc + ((i64)min(r_block / 32 + sg, m.N / 32 - 1) * kbs + skb) * 32 + sq * 8; const float *xssrc = xs + (i64)min(t_block + xt, T - 1) * kbs + xk;
  struct { uint4 w[2], x[2], s; float xs; } pre;
  const auto fetch = [&](int st) {
    UNROLL for (int j = 0; j < 2; j++) { pre.w[j] = *(const uint4 *)(wsrc[j] + st * GKS * 32); pre.x[j] = *(const uint4 *)(xsrc[j] + st * GKS * 32); }
    if (tid < 32) pre.s = *(const uint4 *)(ssrc + (i64)st * GKS * 32); pre.xs = xssrc[st * GKS];
  };
  const auto store = [&](int b) {
    UNROLL for (int j = 0; j < 2; j++) { (&Ws[b][0][0])[dst[j]] = pre.w[j]; (&Xs[b][0][0])[dst[j]] = pre.x[j]; }
    if (tid < 32) Wsc[b][sg][skb][sq] = pre.s; Xsc[b][xk][xt] = pre.xs;
  };
  const int nt = min(4, (T - (t_block + wc * 64) + 15) / 16);   // token tiles of this wave that hold tokens (may be none)
  f8 acc[4][2]; UNROLL for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = f8{};
  fetch(0); store(0); __syncthreads();
  for (int st = 0; st < stages; st++) {
    const int b = st & 1; if (st + 1 < stages) fetch(st + 1);
    UNROLL for (int k = 0; k < GKS; k++) {
      uint4 a[2][2], xv[4][2]; f8 rs[2]; float xsv[4];
      UNROLL for (int i = 0; i < 2; i++) {
        UNROLL for (int h = 0; h < 2; h++) a[i][h] = Ws[b][wr * 32 + 16 * i + sub][k * 2 + h];
        const uint4 sv = Wsc[b][wr][k][par * 2 + i]; UNROLL for (int l = 0; l < 4; l++) { const u32 v = ((const u32 *)&sv)[l]; rs[i][2 * l] = f_of(v << 16); rs[i][2 * l + 1] = f_of(v & 0xffff0000u); }
      }
      UNROLL for (int t = 0; t < 4; t++) { UNROLL for (int h = 0; h < 2; h++) xv[t][h] = Xs[b][wc * 64 + 16 * t + sub][k * 2 + h]; xsv[t] = Xsc[b][k][wc * 64 + 16 * t + sub]; }
      UNROLL for (int t = 0; t < 4; t++) if (t < nt) {
        acc[t][0] += to_f8(wmma(a[0][1], xv[t][1], wmma(a[0][0], xv[t][0], i32x8{}))) * (rs[0] * xsv[t]);
        acc[t][1] += to_f8(wmma(a[1][1], xv[t][1], wmma(a[1][0], xv[t][0], i32x8{}))) * (rs[1] * xsv[t]);
      }
    }
    if (st + 1 < stages) store(b ^ 1);
    __syncthreads();
  }
  const int row0 = r_block + wr * 32; if (row0 >= m.N) return;
  UNROLL for (int t = 0; t < 4; t++) { const int tok = t_block + wc * 64 + 16 * t + sub; if (tok < T) UNROLL for (int i = 0; i < 2; i++) UNROLL for (int l = 0; l < 8; l++) {
    const float y = ACT ? clamp_relu2(acc[t][i][l]) : acc[t][i][l]; const i64 o = (i64)tok * os + row0 + 16 * i + 2 * l + par;
    if (out32) ((float *)out)[o] = y; else ((u16 *)out)[o] = to_bf(y);
  } }
}

// ---- Residual streams: S[t] is 3 x D fp32. ----
// A token whose `use` byte is set takes its row of `rows` (an image embedding) in place of its token embedding.
DEV const u16 *embedding(const u16 *table, const int *ids, const u16 *rows, const u8 *use, i64 t) { return rows && use[t] ? rows + t * D : table + (i64)ids[t] * D; }
KERNEL(256) k_embed(const u16 *table, const int *ids, const u16 *rows, const u8 *use, float *S) {
  const u16 *e = embedding(table, ids, rows, use, blockIdx.x);
  UNROLL for (int c = threadIdx.x * 4; c < D; c += 1024) { const f4 v = bf4(e + c); UNROLL for (int k = 0; k < 3; k++) *(f4 *)(S + ((i64)blockIdx.x * 3 + k) * D + c) = v; }
}
// Writes the update u0 + u1 to the streams (x = x * keep + u * gain), then reads up to two norms of their mixes.
// Zero by default: a block whose next layer has no MoE never sets its shortcut, and a garbage Read there made k_residual read
// address 0 (or write into a live buffer) on about half the runs (2026-12-17).
struct Write { float keep[3]{}, gain[3]{}; };
struct Read { const u16 *w{}; u16 *out{}; float mix[3]{}; };
KERNEL(256) k_residual(float *S, const u16 *u0, const u16 *u1, Write wr, Read a, Read b, float eps) {
  __shared__ float red[8][2]; const i64 t = blockIdx.x; float *s = S + t * 3 * D; f4 ma[3], mb[3]; float sa = 0.f, sbb = 0.f;
  UNROLL for (int i = 0; i < 3; i++) {
    const int c = threadIdx.x * 4 + i * 1024; f4 u = {0.f, 0.f, 0.f, 0.f}; ma[i] = mb[i] = u;
    if (u0) u = bf4(u0 + t * D + c); if (u1) u += bf4(u1 + t * D + c);
    UNROLL for (int k = 0; k < 3; k++) {
      f4 v = *(const f4 *)(s + k * D + c); if (u0) { v = wr.keep[k] == 0.f ? u * wr.gain[k] : v * wr.keep[k] + u * wr.gain[k]; *(f4 *)(s + k * D + c) = v; }
      ma[i] += v * a.mix[k]; mb[i] += v * b.mix[k];
    }
    sa += dot4(ma[i], ma[i]); sbb += dot4(mb[i], mb[i]);
  }
  sa = wave_sum(sa); sbb = wave_sum(sbb); if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5][0] = sa; red[threadIdx.x >> 5][1] = sbb; } __syncthreads();
  sa = sbb = 0.f; UNROLL for (int i = 0; i < 8; i++) { sa += red[i][0]; sbb += red[i][1]; } sa = rsqrtf(sa / D + eps); sbb = rsqrtf(sbb / D + eps);
  UNROLL for (int i = 0; i < 3; i++) { const int c = threadIdx.x * 4 + i * 1024; if (a.out) put_bf4(a.out + t * D + c, ma[i] * sa * bf4(a.w + c)); if (b.out) put_bf4(b.out + t * D + c, mb[i] * sbb * bf4(b.w + c)); }
}
// The drafter's input: normed token embedding, then the normed hidden state of the token before.
KERNEL(256) k_mtp_in(const u16 *table, const int *ids, const u16 *rows, const u8 *use, const u16 *h, const u16 *we, const u16 *wh, u16 *out, float eps) {
  __shared__ float red[8][2]; const i64 t = blockIdx.x; const u16 *e = embedding(table, ids, rows, use, t), *g = h + t * D; f4 a[3], b[3]; float sa = 0.f, sbb = 0.f;
  UNROLL for (int i = 0; i < 3; i++) { const int c = threadIdx.x * 4 + i * 1024; a[i] = bf4(e + c); b[i] = bf4(g + c); sa += dot4(a[i], a[i]); sbb += dot4(b[i], b[i]); }
  sa = wave_sum(sa); sbb = wave_sum(sbb); if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5][0] = sa; red[threadIdx.x >> 5][1] = sbb; } __syncthreads();
  sa = sbb = 0.f; UNROLL for (int i = 0; i < 8; i++) { sa += red[i][0]; sbb += red[i][1]; } sa = rsqrtf(sa / D + eps); sbb = rsqrtf(sbb / D + eps);
  UNROLL for (int i = 0; i < 3; i++) { const int c = threadIdx.x * 4 + i * 1024; put_bf4(out + t * 2 * D + c, a[i] * sa * bf4(we + c)); put_bf4(out + (t * 2 + 1) * D + c, b[i] * sbb * bf4(wh + c)); }
}
template <class Out> DEV void argmax(const float *x, Out put) {
  __shared__ float lv[8]; __shared__ int li[8]; const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5; float best = -INFINITY; int at = 0;
  for (int c = threadIdx.x * 4; c < VOCAB; c += 1024) { const f4 v = *(const f4 *)(x + c); UNROLL for (int j = 0; j < 4; j++) if (v[j] > best) { best = v[j]; at = c + j; } }
  const auto take = [&](float v, int i) { if (v > best || (v == best && i < at)) { best = v; at = i; } };
  UNROLL for (int o = 16; o > 0; o >>= 1) { const float v = __shfl_xor(best, o); const int i = __shfl_xor(at, o); take(v, i); }
  if (lane == 0) { lv[wave] = best; li[wave] = at; } __syncthreads();
  if (threadIdx.x == 0) { UNROLL for (int w = 1; w < 8; w++) take(lv[w], li[w]); put(at); }
}
KERNEL(256) k_argmax(const float *x, int *out) { argmax(x, [&](int at) { *out = at; }); }
// Batched: the argmax of row i of x (rows VOCAB apart) goes to *out.p[i].
struct IdOut { int *p[BROWS]; };
KERNEL(256) k_argmax_rows(const float *x, IdOut out) { argmax(x + (i64)blockIdx.x * VOCAB, [&](int at) { *out.p[blockIdx.x] = at; }); }
// Gathers: row i (D bf16 values) from c.src[i] to c.dst[i]; token i of dst from *src.p[i].
struct RowCopy { const u16 *src[BROWS]; u16 *dst[BROWS]; };
KERNEL(256) k_copy_rows(RowCopy c) { const int i = blockIdx.x; for (int k = threadIdx.x; k < D / 4; k += 256) ((uint2 *)c.dst[i])[k] = ((const uint2 *)c.src[i])[k]; }
struct IdSrc { const int *p[BROWS]; };
KERNEL(32) k_take_ids(IdSrc src, int *dst, int n) { if ((int)threadIdx.x < n) dst[threadIdx.x] = *src.p[threadIdx.x]; }

// ---- Gated DeltaProduct, one head per block: the causal convolution of q, k and v, decay and update gates, the Householder updates
// of the 64 x 128 state and its gated, normalized readout (the norm's weight is folded into the output projection). A wave owns 8
// value rows, a lane 4 key columns. Up to MAXROWS tokens keep the state after each one, so a rejected draft only moves the position.
// A session of the pass: its T tokens at p0.. are rows row0.. of x and out; its ring and state are this layer's.
struct GdpSeg { u16 *ring; float *state; int row0, T, p0; };
struct GdpSegs { GdpSeg s[BATCH]; };
// Grid (GH, sessions).
KERNEL(256) k_gdp(const u16 *__restrict__ x0, const u16 *__restrict__ conv, GdpSegs segs, const float *a_log, const float *dt_bias, u16 *__restrict__ out0, float eps) {
  const GdpSeg sg = segs.s[blockIdx.y]; const int p0 = sg.p0, T = sg.T;
  const u16 *__restrict__ x = x0 + (i64)sg.row0 * GIN; u16 *__restrict__ out = out0 + (i64)sg.row0 * GOUT; u16 *__restrict__ ring = sg.ring; float *__restrict__ state = sg.state;
  // W tokens at a time: a thread owns channels threadIdx.x + 256 j, loads all their inputs for the W tokens before using any (the
  // conv's last three inputs carry over in registers), and the gates go through LDS, so the token loop never waits on memory.
  constexpr int W = 8, CONV = KD * (1 + HP) + VD * HP, CH = CONV + VD, NC = CH / 256, NG = 1 + HP;
  static_assert(CH % 256 == 0 && 256 % VD == 0);
  __shared__ float ch[W * CH], yo[W * VD], ys[W * 8], gt[W * NG];
  const int h = blockIdx.x, lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row0 = wave * 8, col0 = lane * 4;
  f4 S[8]; { const float *p = state + (((i64)(p0 % SLOTS) * GH + h) * VD + row0) * KD + col0; UNROLL for (int r = 0; r < 8; r++) S[r] = p0 > 0 ? *(const f4 *)(p + r * KD) : f4{0.f, 0.f, 0.f, 0.f}; }
  const auto unit = [&](f4 v, float s) { return v * (s / sqrtf(wave_sum(dot4(v, v)) + 1e-6f)); };
  const float rate = -expf(a_log[h]), bias = dt_bias[h];
  int g[NC]; f4 w[NC]; float s0[NC], s1[NC], s2[NC];
  UNROLL for (int j = 0; j < NC; j++) {
    const int c = threadIdx.x + 256 * j;
    g[j] = c < KD ? h * KD + c : c < KD * (1 + HP) ? (GH + h * HP) * KD + c - KD : c < CONV ? GH * (1 + HP) * KD + h * HP * VD + c - KD * (1 + HP) : QKV + h * VD + c - CONV;
    if (c < CONV) {
      const auto in = [&](int t) { return p0 + t >= 0 ? bf(ring[(i64)((p0 + t) % RING) * QKV + g[j]]) : 0.f; };
      w[j] = bf4(conv + (i64)g[j] * 4); s0[j] = in(-3); s1[j] = in(-2); s2[j] = in(-1);
    }
  }
  const int gi = threadIdx.x % NG, gcol = gi ? GH + h * HP + gi - 1 : h;   // threads < W * NG stage gate gi of token threadIdx.x / NG
  for (int t0 = 0; t0 < T; t0 += W) {
    const int n = min(W, T - t0);
    u16 raw[NC][W]; UNROLL for (int j = 0; j < NC; j++) UNROLL for (int t = 0; t < W; t++) if (t < n) raw[j][t] = x[(i64)(t0 + t) * GIN + g[j]];
    if (threadIdx.x < W * NG && (int)threadIdx.x / NG < n) gt[threadIdx.x] = bf(x[(i64)(t0 + threadIdx.x / NG) * GIN + QKV + GOUT + gcol]);
    UNROLL for (int j = 0; j < NC; j++) {
      const int c = threadIdx.x + 256 * j;
      if (c < CONV) {
        UNROLL for (int t = 0; t < W; t++) if (t < n) {
          if (t0 + t >= T - RING) ring[(i64)((p0 + t0 + t) % RING) * QKV + g[j]] = raw[j][t];
          const float v = bf(raw[j][t]), a = s0[j] * w[j].x + s1[j] * w[j].y + s2[j] * w[j].z + v * w[j].w; ch[t * CH + c] = bf(to_bf(a * sigmoid(a))); s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = v;
        }
      } else UNROLL for (int t = 0; t < W; t++) if (t < n) { const float z = bf(raw[j][t]); ch[t * CH + c] = z * sigmoid(z); }
    }
    __syncthreads();
    for (int t = 0; t < n; t++) {
      const float *c = ch + t * CH;
      const float d = gt[t * NG] + bias, e = expf(rate * (d > 20.f ? d : log1pf(expf(d))));
      UNROLL for (int r = 0; r < 8; r++) S[r] *= e;
      UNROLL for (int p = 0; p < HP; p++) {
        const f4 k = unit(*(const f4 *)(c + KD * (1 + p) + col0), 1.f); const float b = sigmoid(gt[t * NG + 1 + p]);
        UNROLL for (int r = 0; r < 8; r++) S[r] += k * ((c[KD * (1 + HP) + p * VD + row0 + r] - wave_sum(dot4(S[r], k))) * b);
      }
      const f4 q = unit(*(const f4 *)(c + col0), 0.08838834764831845f); float ss = 0.f;   // 128^-0.5
      UNROLL for (int r = 0; r < 8; r++) { const float o = wave_sum(dot4(S[r], q)) * c[CONV + row0 + r]; ss += o * o; if (lane == 0) yo[t * VD + row0 + r] = o; }
      if (lane == 0) ys[t * 8 + wave] = ss;
      if (T <= MAXROWS || t0 + t == T - 1) { float *p = state + (((i64)((p0 + t0 + t + 1) % SLOTS) * GH + h) * VD + row0) * KD + col0; UNROLL for (int r = 0; r < 8; r++) *(f4 *)(p + r * KD) = S[r]; }
    }
    __syncthreads();
    for (int t = threadIdx.x / VD; t < n; t += 256 / VD) {
      const int i = threadIdx.x % VD; float ss = 0.f; UNROLL for (int w8 = 0; w8 < 8; w8++) ss += ys[t * 8 + w8];
      out[(i64)(t0 + t) * GOUT + h * VD + i] = to_bf(yo[t * VD + i] * rsqrtf(ss / VD + eps));
    }
    __syncthreads();
  }
}

// ---- Sparse MQA. A cache row holds K then V (bf16); indexer keys are int8 rows of 128 with one scale. ----
// Stores the rows of T tokens and, with `queries`, the indexer's int8 queries and their head weights. The projection's indexer
// query rows already include the norm weight; c1 and c2 are its products with the norm's weight and bias.
KERNEL(256) k_mqa_store(const float *P, const u16 *X, const u16 *kw, const u16 *kb, const float *c1, const float *c2, u16 *kv, u8 *ik, float *is, u8 *qi, float *qw, int p0, int queries, float eps) {
  __shared__ float v[IH * ID], red[16]; const i64 t = blockIdx.x, pos = p0 + t; const float *p = P + t * PN; const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  UNROLL for (int i = tid; i < 2 * HD; i += 256) kv[pos * 2 * HD + i] = to_bf(p[PK + i]);
  if (tid < ID) v[tid] = p[PIK + tid]; __syncthreads();
  if (tid < ID) { float mean = 0.f, var = 0.f; for (int i = 0; i < ID; i++) mean += v[i]; mean /= ID; for (int i = 0; i < ID; i++) { const float d = v[i] - mean; var += d * d; } v[ID + tid] = (v[tid] - mean) * rsqrtf(var / ID + eps) * bf(kw[tid]) + bf(kb[tid]); }
  __syncthreads();
  if (tid < ID) { float m = 0.f; for (int i = 0; i < ID; i++) m = fmaxf(m, fabsf(v[ID + i])); m /= 127.f; ik[pos * ID + tid] = (u8)(int)(m > 0.f ? rintf(v[ID + tid] / m) : 0.f); if (tid == 0) is[pos] = m; }
  if (!queries) return;
  __syncthreads();
  f4 x[3]; float s = 0.f; UNROLL for (int i = 0; i < 3; i++) { x[i] = bf4(X + t * D + tid * 4 + i * 1024); s += x[i].x + x[i].y + x[i].z + x[i].w; }
  s = wave_sum(s); if (lane == 0) red[wave] = s; __syncthreads(); float mean = 0.f; UNROLL for (int i = 0; i < 8; i++) mean += red[i]; mean /= D;
  s = 0.f; UNROLL for (int i = 0; i < 3; i++) { const f4 d = x[i] - mean; s += dot4(d, d); }
  s = wave_sum(s); if (lane == 0) red[8 + wave] = s; __syncthreads(); float r = 0.f; UNROLL for (int i = 0; i < 8; i++) r += red[8 + i]; r = rsqrtf(r / D + eps);
  UNROLL for (int i = tid; i < IH * ID; i += 256) v[i] = (p[PIQ + i] - mean * c1[i]) * r + c2[i];
  __syncthreads();
  UNROLL for (int i = tid; i < IH * ID; i += 256) { const int h = i / ID; float m = 0.f; for (int j = 0; j < ID; j++) m = fmaxf(m, fabsf(v[h * ID + j])); m /= 127.f; qi[(t * IH * ID) + i] = (u8)(int)(m > 0.f ? rintf(v[i] / m) : 0.f); if (i % ID == 0) qw[t * IH + h] = m * p[PIW + h]; }
}
// scores[t][j] = sum over the heads of weight * relu(q . k_j) for j <= p0 + t. A wave scores 16 keys for 4 tokens at a time.
KERNEL(256) k_mqa_score(const u8 *ik, const float *is, const u8 *qi, const float *qw, float *scores, int stride, int p0, int T) {
  const int lane = threadIdx.x & 31, sub = lane & 15, par = lane >> 4, tt = blockIdx.y * 4 + (sub >> 2), t = min(tt, T - 1), h = sub & 3;
  const uint4 *q = (const uint4 *)(qi + ((i64)t * IH + h) * ID); const float w = qw[t * IH + h];
  for (int rep = 0; rep < 4; rep++) {
    const int key = blockIdx.x * 512 + rep * 128 + (threadIdx.x >> 5) * 16; const uint4 *k = (const uint4 *)(ik + (i64)(key + sub) * ID); i32x8 c = {};
    UNROLL for (int g = 0; g < ID / 16; g++) c = wmma(k[g], q[g], c);
    f8 v; UNROLL for (int l = 0; l < 8; l++) { float a = c[l] > 0 ? (float)c[l] * w : 0.f; a += __shfl_xor(a, 1); a += __shfl_xor(a, 2); v[l] = a; }
    if (h == 0 && tt < T) UNROLL for (int l = 0; l < 8; l++) { const int j = key + 2 * l + par; if (j < stride) scores[(i64)t * stride + j] = j <= p0 + t ? v[l] * is[j] : -INFINITY; }
  }
}
// The SEL best keys of each token in position order (all of them if there are no more); ties go to the lower position.
// A radix select finds the SEL-th key byte by byte: each pass histograms the keys that share the prefix so far, and a block
// scan of the histogram picks the next byte. Then the block walks the keys in position order and puts each chosen key at
// (greater keys before it) + min(equal keys before it, need). PICK threads each keep 4 loads in flight: one block per token
// must cover up to the whole context, and in decode there are only 1 to 4 tokens.
constexpr int PICK = 1024;
KERNEL(PICK) k_mqa_pick(const float *scores, int stride, int p0, int *idx, int *count) {
  constexpr int NW = PICK / 32, U = 4;
  __shared__ int hist[256], sfx[257], wt[NW], dec[2];
  const i64 t = blockIdx.x; const int n = p0 + t + 1, tid = threadIdx.x, lane = tid & 31, w = tid >> 5; int *o = idx + t * SEL;
  if (n <= SEL) { for (int j = tid; j < n; j += PICK) o[j] = j; if (tid == 0) count[t] = n; return; }
  const float *s = scores + t * stride; const auto key = [&](int j) { const u32 u = __float_as_uint(s[j]); return u ^ ((u32)((int)u >> 31) | 0x80000000u); };   // sorts as the floats do
  u32 prefix = 0; int need = SEL;   // keys still to take among those that share the prefix
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    const u32 hi = shift == 24 ? 0u : ~0u << (shift + 8);
    for (int base = 0; base < n; base += PICK * U) {
      u32 u[U]; UNROLL for (int k = 0; k < U; k++) { const int j = base + k * PICK + tid; u[k] = j < n ? key(j) : 0u; }
      UNROLL for (int k = 0; k < U; k++) { const int j = base + k * PICK + tid; if (j < n && (u[k] & hi) == prefix) atomicAdd(&hist[(u[k] >> shift) & 255], 1); }
    }
    __syncthreads();
    if (tid < 256) {   // sfx[b] = hist[b] + ... + hist[255]; thread i scans bin 255 - i
      int v = hist[255 - tid]; UNROLL for (int d = 1; d < 32; d <<= 1) { const int x = __shfl_up(v, d); if (lane >= d) v += x; }
      if (lane == 31) wt[w] = v;
      sfx[255 - tid] = v;
    }
    if (tid == 0) sfx[256] = 0;
    __syncthreads();
    int add = 0; if (tid < 256) for (int i = 0; i < w; i++) add += wt[i];
    __syncthreads();
    if (tid < 256) sfx[255 - tid] += add;
    __syncthreads();
    // The byte is the highest bin whose suffix still holds `need` keys (bin 0 if none does).
    if (tid < 256 && (tid == 0 || sfx[tid] >= need) && sfx[tid + 1] < need) { dec[0] = tid; dec[1] = need - sfx[tid + 1]; }
    __syncthreads();
    prefix |= (u32)dec[0] << shift; need = dec[1];
    __syncthreads();
  }
  int gbase = 0, ebase = 0;
  for (int base = 0; base < n; base += PICK * U) {
    const int j0 = base + tid * U; u32 u[U]; int ge = 0;   // greater keys in the low 16 bits, equal keys in the high
    UNROLL for (int k = 0; k < U; k++) { const int j = j0 + k; u[k] = j < n ? key(j) : 0u; if (j < n) ge += u[k] > prefix ? 1 : u[k] == prefix ? 0x10000 : 0; }
    int v = ge; UNROLL for (int d = 1; d < 32; d <<= 1) { const int x = __shfl_up(v, d); if (lane >= d) v += x; }
    if (lane == 31) wt[w] = v;
    __syncthreads();
    int before = v - ge, tot = 0; UNROLL for (int i = 0; i < NW; i++) { if (i < w) before += wt[i]; tot += wt[i]; }
    int g = gbase + (before & 0xffff), e = ebase + (before >> 16);
    UNROLL for (int k = 0; k < U; k++) { const int j = j0 + k; if (j < n) { if (u[k] > prefix) o[g++ + min(e, need)] = j; else if (u[k] == prefix) { if (e < need) o[g + e] = j; e++; } } }
    gbase += tot & 0xffff; ebase += tot >> 16; __syncthreads();
  }
  if (tid == 0) count[t] = SEL;
}
// One token per block. Keys and values go through LDS. Scoring takes 256 keys x 64 dims per stage, and a thread scores 4 keys for
// 4 of the 16 heads into `probs`, which then become the softmax's unnormalized terms. The values go 64 keys at a time with their
// probabilities, and each wave sums the values of 2 heads. Both prefetch the next stage into registers.
KERNEL(256) k_mqa_attend(const float *P, const u16 *kv, const int *idx, const int *count, int p0, float *probs, float *out) {
  constexpr int KB = 256, DS = 64, KR = DS / 8 + 1, NS = HD / DS, VB = 64;
  __shared__ float q[QH * HD], red[8 * QH]; __shared__ uint4 buf[KB * KR];
  static_assert(VB * HD / 8 + VB * QH / 4 <= KB * KR);   // uint4: VB value rows, then VB x QH probabilities
  const i64 t = blockIdx.x; const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, n = count ? count[t] : p0 + t + 1;
  const int *list = idx ? idx + t * SEL : nullptr; float *pr = probs + t * SEL * QH; const float *qs = P + t * PN;
  UNROLL for (int i = tid * 4; i < QH * HD; i += 1024) *(f4 *)(q + i) = *(const f4 *)(qs + i);
  const auto row = [&](int j) { return (i64)(list ? list[j] : j) * 2 * HD; };
  const auto reduce = [&](float *v, auto op) { UNROLL for (int h = 0; h < QH; h++) { float m = v[h]; UNROLL for (int o = 16; o > 0; o >>= 1) m = op(m, __shfl_xor(m, o)); if (lane == 0) red[wave * QH + h] = m; } __syncthreads(); UNROLL for (int h = 0; h < QH; h++) { v[h] = red[h]; UNROLL for (int w = 1; w < 8; w++) v[h] = op(v[h], red[w * QH + h]); } __syncthreads(); };
  // scoring
  const int kq = tid & 63, hq = tid >> 6, nst = (n + KB - 1) / KB * NS; const u16 *src[8]; uint4 pre[8];
  const auto rows = [&](int j0) { UNROLL for (int m = 0; m < 8; m++) { const int key = j0 + (tid >> 3) + 32 * m; src[m] = kv + (key < n ? row(key) : 0) + (tid & 7) * 8; } };
  const auto load = [&](int d0) { UNROLL for (int m = 0; m < 8; m++) pre[m] = *(const uint4 *)(src[m] + d0); };
  float top4[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, s[4][4];
  rows(0); load(0);
  for (int st = 0; st < nst; st++) {
    const int j0 = st / NS * KB, d0 = st % NS * DS;
    __syncthreads(); UNROLL for (int m = 0; m < 8; m++) buf[((tid >> 3) + 32 * m) * KR + (tid & 7)] = pre[m]; __syncthreads();
    if (st + 1 < nst) { if ((st + 1) % NS == 0) rows(j0 + KB); load((st + 1) % NS * DS); }
    if (d0 == 0) UNROLL for (int i = 0; i < 4; i++) UNROLL for (int h = 0; h < 4; h++) s[i][h] = 0.f;
    for (int c = 0; c < DS; c += 8) {
      f4 a[4][2]; UNROLL for (int i = 0; i < 4; i++) { const u16 *kp = (const u16 *)&buf[(kq + 64 * i) * KR + c / 8]; a[i][0] = bf4(kp); a[i][1] = bf4(kp + 4); }
      UNROLL for (int h = 0; h < 4; h++) UNROLL for (int j = 0; j < 2; j++) { const f4 b = *(const f4 *)(q + (4 * hq + h) * HD + d0 + c + 4 * j); UNROLL for (int i = 0; i < 4; i++) { s[i][h] += a[i][j].x * b.x; s[i][h] += a[i][j].y * b.y; s[i][h] += a[i][j].z * b.z; s[i][h] += a[i][j].w * b.w; } }
    }
    if (d0 == HD - DS) UNROLL for (int i = 0; i < 4; i++) { const int key = j0 + kq + 64 * i; if (key < n) { const f4 v = f4{s[i][0], s[i][1], s[i][2], s[i][3]} * .0625f; *(f4 *)(pr + key * QH + 4 * hq) = v; UNROLL for (int l = 0; l < 4; l++) top4[l] = fmaxf(top4[l], v[l]); } }   // 256^-0.5
  }
  float top[QH]; UNROLL for (int h = 0; h < QH; h++) top[h] = h / 4 == hq ? top4[h % 4] : -INFINITY;
  __syncthreads(); reduce(top, [](float a, float b) { return fmaxf(a, b); });
  float sum[QH]; UNROLL for (int h = 0; h < QH; h++) sum[h] = 0.f;
  for (int j = tid; j < n; j += 256) UNROLL for (int h = 0; h < QH; h += 4) { f4 v = *(const f4 *)(pr + j * QH + h); UNROLL for (int l = 0; l < 4; l++) { v[l] = expf(v[l] - top[h + l]); sum[h + l] += v[l]; } *(f4 *)(pr + j * QH + h) = v; }
  __syncthreads(); reduce(sum, [](float a, float b) { return a + b; });
  // values
  const int h0 = wave * 2; const float inv[2] = {1.f / sum[h0], 1.f / sum[h0 + 1]};
  uint4 *Vs = buf; float *Ps = (float *)(buf + VB * HD / 8);   // VB rows of HD bf16 values, then VB x QH probabilities
  const u16 *vsrc[8]; uint4 vpre[8]; f4 ppre;
  const auto vrows = [&](int j0) { UNROLL for (int m = 0; m < 8; m++) { const int key = j0 + (tid >> 5) + 8 * m; vsrc[m] = kv + (key < n ? row(key) : 0) + HD + (tid & 31) * 8; } };
  const auto vload = [&](int j0) { UNROLL for (int m = 0; m < 8; m++) vpre[m] = *(const uint4 *)vsrc[m]; const int key = j0 + (tid >> 2); ppre = key < n ? *(const f4 *)(pr + key * QH + (tid & 3) * 4) : f4{}; };
  f4 acc[2][2] = {};
  vrows(0); vload(0);
  for (int j0 = 0; j0 < n; j0 += VB) {
    __syncthreads(); UNROLL for (int m = 0; m < 8; m++) Vs[((tid >> 5) + 8 * m) * (HD / 8) + (tid & 31)] = vpre[m]; *(f4 *)(Ps + (tid >> 2) * QH + (tid & 3) * 4) = ppre; __syncthreads();
    if (j0 + VB < n) { vrows(j0 + VB); vload(j0 + VB); }
    const int m = min(VB, n - j0);
    for (int j = 0; j < m; j++) {
      const u16 *v = (const u16 *)&Vs[j * (HD / 8) + lane]; const uint2 pb = *(const uint2 *)(Ps + j * QH + h0); const f4 a = bf4(v), b = bf4(v + 4);
      acc[0][0] += a * f_of(pb.x); acc[0][1] += b * f_of(pb.x); acc[1][0] += a * f_of(pb.y); acc[1][1] += b * f_of(pb.y);
    }
  }
  UNROLL for (int h = 0; h < 2; h++) UNROLL for (int j = 0; j < 2; j++) *(f4 *)(out + t * QH * HD + (h0 + h) * HD + lane * 8 + 4 * j) = acc[h][j] * inv[h];
}

// ---- Few tokens (decode, verify, drafts): one block per token leaves most of the GPU idle, so a token's keys are split in runs of
// SPLIT; block (s, t) gives the 16 heads' partial softmax over run s (max, sum, unnormalized values) and k_mqa_merge joins the runs.
// A token sees at most SEL keys, so it has at most MAX_SPLITS runs. Each token's runs depend only on its own keys, whatever the batch.
constexpr int SPLIT = 32, MAX_SPLITS = SEL / SPLIT, PART = QH * HD + 2 * QH;   // PART: floats of one run's partial
KERNEL(256) k_mqa_part(const float *P, const u16 *kv, const int *idx, const int *count, int p0, float *part) {
  __shared__ float sc[SPLIT][QH]; const i64 t = blockIdx.y; const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int n = count ? count[t] : p0 + t + 1, j0 = s * SPLIT; if (j0 >= n) return;
  const int *list = idx ? idx + t * SEL : nullptr; const auto row = [&](int j) { return (i64)(list ? list[j] : j) * 2 * HD; };
  f4 qr[QH][2]; const float *qs = P + t * PN + lane * 8; UNROLL for (int h = 0; h < QH; h++) { qr[h][0] = *(const f4 *)(qs + h * HD); qr[h][1] = *(const f4 *)(qs + h * HD + 4); }
  UNROLL for (int i = 0; i < SPLIT / 8; i++) {   // a wave scores a key, a lane 8 of its 256 columns
    const int k = wave + i * 8, j = j0 + k; float sh[QH];
    if (j < n) { const u16 *kp = kv + row(j) + lane * 8; const f4 a = bf4(kp), b = bf4(kp + 4); UNROLL for (int h = 0; h < QH; h++) sh[h] = wave_sum(dot4(a, qr[h][0]) + dot4(b, qr[h][1])) * .0625f; }   // 256^-0.5
    else UNROLL for (int h = 0; h < QH; h++) sh[h] = -INFINITY;
    if (lane == 0) UNROLL for (int h = 0; h < QH; h++) sc[k][h] = sh[h];
  }
  __syncthreads();
  float *o = part + (t * MAX_SPLITS + s) * PART;
  { const int h = tid >> 4, k = tid & 15; const float a = sc[k][h], b = sc[k + 16][h]; float m = fmaxf(a, b); UNROLL for (int x = 8; x > 0; x >>= 1) m = fmaxf(m, __shfl_xor(m, x));
    const float ea = expf(a - m), eb = expf(b - m); float l = ea + eb; UNROLL for (int x = 8; x > 0; x >>= 1) l += __shfl_xor(l, x);
    __syncthreads(); sc[k][h] = ea; sc[k + 16][h] = eb; if (k == 0) { o[QH * HD + h] = m; o[QH * HD + QH + h] = l; } }
  __syncthreads();
  const int c = (tid & 63) * 4, h0 = (tid >> 6) * 4, last = min(SPLIT, n - j0); f4 acc[4] = {};
  for (int k = 0; k < last; k++) { const f4 v = bf4(kv + row(j0 + k) + HD + c), p = *(const f4 *)&sc[k][h0]; UNROLL for (int h = 0; h < 4; h++) acc[h] += v * p[h]; }
  UNROLL for (int h = 0; h < 4; h++) *(f4 *)(o + (h0 + h) * HD + c) = acc[h];
}
KERNEL(256) k_mqa_merge(const float *part, const int *count, int p0, float *out) {
  const i64 t = blockIdx.x; const int tid = threadIdx.x, h = tid >> 4, c = (tid & 15) * 16, n = count ? count[t] : p0 + t + 1, runs = (n + SPLIT - 1) / SPLIT;
  const float *base = part + t * MAX_SPLITS * PART; float m = -INFINITY; for (int s = 0; s < runs; s++) m = fmaxf(m, base[s * PART + QH * HD + h]);
  f4 acc[4] = {}; float l = 0.f;
  for (int s = 0; s < runs; s++) { const float *o = base + s * PART, w = expf(o[QH * HD + h] - m); l += w * o[QH * HD + QH + h]; UNROLL for (int i = 0; i < 4; i++) acc[i] += *(const f4 *)(o + h * HD + c + 4 * i) * w; }
  const float inv = 1.f / l; UNROLL for (int i = 0; i < 4; i++) *(f4 *)(out + t * QH * HD + h * HD + c + 4 * i) = acc[i] * inv;
}

// ---- Latent MoE. Experts are MXFP4: e2m1 nibbles (low first), one ue8m0 scale per 32, scales grouped by 32 rows as Lin's. ----
struct Mx { const u8 *w, *sc; int N, K, stride; };   // [expert][N][stride], [expert][N / 32][K / 32][32]
// Four codes (a byte each) -> four int8 at twice their value.
DEV u32 e2m1_i8(u32 n) {
  const u32 m = n & 0x07070707u, s = (n & 0x08080808u) >> 3, mask = s * 0xffu;
  const u32 pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, m), neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, m);
  return (pos & ~mask) | (neg & mask);
}
DEV float half_scale(u32 e) { return f_of(((e - 1) & 0xff) << 23); }   // 2^(e-127) / 2 for e >= 2
// Top 10 experts by sigmoid(logit) + bias, ties to the lower index; weights are the sigmoids normalized to 3.16.
KERNEL(256) k_route(const float *logits, int stride, const float *bias, int *ids, float *weights) {
  __shared__ float key[NE], val[TOPK]; __shared__ int top[TOPK]; const i64 t = blockIdx.x; const int tid = threadIdx.x; float sg[2];
  UNROLL for (int i = 0; i < 2; i++) { const int e = tid + i * 256; sg[i] = sigmoid(logits[t * stride + e]); key[e] = sg[i] + bias[e]; } __syncthreads();
  UNROLL for (int i = 0; i < 2; i++) { const int e = tid + i * 256; const float k = key[e]; int rank = 0; for (int j = 0; j < NE; j++) rank += key[j] > k || (key[j] == k && j < e); if (rank < TOPK) { top[rank] = e; val[rank] = sg[i]; } } __syncthreads();
  if (tid < TOPK) { float sum = 0.f; UNROLL for (int i = 0; i < TOPK; i++) sum += val[i]; ids[t * TOPK + tid] = top[tid]; weights[t * TOPK + tid] = val[tid] / sum * 3.16f; }
}
// One (token, expert) pair per block row. ACT: x has one row per token and the output is activated.
template <int ACT> KERNEL(256) k_expert(const float *x, int xs, const int *ids, Mx m, float *out) {
  constexpr int R = 4; __shared__ float lds[32 * PAD]; const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row0 = (blockIdx.x * 8 + wave) * R, pair = blockIdx.y, e = ids[pair], tok[1] = {ACT ? pair / TOPK : pair}, K = m.K;
  float sum[R]; UNROLL for (int r = 0; r < R; r++) sum[r] = 0.f;
  for (int col0 = 0; col0 < K; col0 += 1024) {
    stage<1, 1>(lds, x, xs, tok, K, col0); __syncthreads();
    const int c = col0 + lane * 32;
    if (c < K) {
      uint4 q[R]; u32 s[R]; const u8 *sc = m.sc + (((i64)e * (m.N / 32) + blockIdx.x) * (K / 32) + c / 32) * 32;
      UNROLL for (int r = 0; r < R; r++) { q[r] = *(const uint4 *)(m.w + ((i64)e * m.N + row0 + r) * m.stride + c / 2); s[r] = sc[slot_of(wave * R + r)]; }
      float dot[R]; UNROLL for (int r = 0; r < R; r++) dot[r] = 0.f;
      UNROLL for (int g = 0; g < 4; g++) {
        const f4 a = *(const f4 *)(lds + lane * PAD + g * 8), b = *(const f4 *)(lds + lane * PAD + g * 8 + 4);
        UNROLL for (int r = 0; r < R; r++) { const u32 p = ((const u32 *)&q[r])[g], lo = e2m1_i8(p & 0x0f0f0f0fu), hi = e2m1_i8((p >> 4) & 0x0f0f0f0fu);
          dot[r] += sb(lo, 0) * a.x; dot[r] += sb(hi, 0) * a.y; dot[r] += sb(lo, 1) * a.z; dot[r] += sb(hi, 1) * a.w; dot[r] += sb(lo, 2) * b.x; dot[r] += sb(hi, 2) * b.y; dot[r] += sb(lo, 3) * b.z; dot[r] += sb(hi, 3) * b.w; }
      }
      UNROLL for (int r = 0; r < R; r++) sum[r] += half_scale(s[r]) * dot[r];
    }
    __syncthreads();
  }
  UNROLL for (int r = 0; r < R; r++) { float a = wave_sum(sum[r]); if (ACT) a = clamp_relu2(a); if (lane == 0) out[(i64)pair * m.N + row0 + r] = a; }
}
// Each token's experts, weighted and summed.
KERNEL(256) k_expert_sum(const float *x, const float *weights, float *out) {
  const int n = blockIdx.x * 256 + threadIdx.x; const i64 t = blockIdx.y; float sum = 0.f;
  for (int k = 0; k < TOPK; k++) sum += weights[t * TOPK + k] * x[(t * TOPK + k) * LAT + n];
  out[t * LAT + n] = sum;
}
// Large batches group the pairs by expert: `list` holds each expert's pairs padded with -1 to 16, `blocks` runs of up to TILES x 16 of them.
KERNEL(256) k_group_count(const int *ids, int pairs, int *count) { const int i = blockIdx.x * 256 + threadIdx.x; if (i < pairs) atomicAdd(&count[ids[i]], 1); }
KERNEL(32) k_group_plan(const int *count, int *start, int4 *blocks, int *nblocks) {
  if (threadIdx.x) return; int off = 0, nb = 0;
  for (int e = 0; e < NE; e++) { const int tiles = (count[e] + 15) / 16; start[e] = off; for (int i = 0; i < tiles; i += TILES) blocks[nb++] = int4{e, off + i * 16, min(TILES, tiles - i), 0}; off += tiles * 16; }
  *nblocks = nb;
}
KERNEL(256) k_group_place(const int *ids, int pairs, int *start, int *list) { const int i = blockIdx.x * 256 + threadIdx.x; if (i < pairs) list[atomicAdd(&start[ids[i]], 1)] = i; }
// x is int8 with even inputs first; ACT reads a row per token and writes int8 in list order, else rows are in list order and the output is fp32 by pair.
// 256 rows x up to TILES * 16 pairs per block of 8 waves; a wave owns 32 rows and all the block's tiles. K goes through LDS 64 inputs
// (two blocks of 32) at a time, double buffered, the next stage fetched into registers while this one computes: the pairs'
// activations, the weights decoded once to int8 (even inputs, then odd, per block of 32) and the scale bytes as floats, so the
// half-waves don't each decode the same weights. A row of LDS has one uint4 of padding against bank conflicts.
constexpr int EBM = 256, EKS = 2; static_assert(EH % EBM == 0 && LAT % EBM == 0 && EH % (32 * EKS) == 0 && LAT % (32 * EKS) == 0);
template <int ACT> KERNEL(256) k_expert_tiles(const u8 *x, const float *xsc, const int *list, const int4 *blocks, const int *nblocks, Mx m, void *out, float *outs) {
  constexpr int XP = EKS * 2, NX = (XP + 3) / 4, ERW = XP + 1, NW = EKS;   // 16-byte activation parts per row; per thread; raw weight uint4 per thread
  __shared__ uint4 Xs[2][TILES * 16][ERW], Ws[2][EBM][ERW]; __shared__ float Xsc[2][EKS][TILES * 16]; __shared__ alignas(16) float Wsf[2][EBM / 32][EKS][32];
  const int block = blockIdx.y; if (block >= *nblocks) return; const int4 bl = blocks[block];
  const int tid = threadIdx.x, lane = tid & 31, sub = lane & 15, par = lane >> 4, wave = tid >> 5, rb = blockIdx.x * EBM, row0 = rb + wave * 32, kbs = m.K / 32, nt = bl.z, stages = kbs / EKS;
  const i64 ebase = (i64)bl.x * m.N + rb;
  const auto src = [&](int r) { const int p = bl.y + min(r, nt * 16 - 1), id = list[p]; return ACT ? (id >= 0 ? (i64)(id / TOPK) : (i64)0) : (i64)p; };
  const u8 *xsrc[NX]; int xr[NX], xpart[NX]; bool xdo[NX];
  UNROLL for (int j = 0; j < NX; j++) { const int idx = tid + 256 * j; xdo[j] = idx < 64 * XP; xr[j] = min(idx / XP, 63); xpart[j] = idx % XP; xsrc[j] = x + src(xr[j]) * m.K + xpart[j] * 16; }
  const int sr = tid & 63, sk = tid >> 6; const bool sdo = tid < 64 * EKS; const float *xssrc = xsc + src(sr) * kbs + (sdo ? sk : 0);
  const u8 *wsrc[NW]; int wr[NW], wk[NW];
  UNROLL for (int j = 0; j < NW; j++) { const int idx = tid + 256 * j; wr[j] = idx / EKS; wk[j] = idx % EKS; wsrc[j] = m.w + (ebase + wr[j]) * m.stride + wk[j] * 16; }
  const u8 *ssrc = m.sc + (ebase / 32 + wave) * kbs * 32 + lane;   // thread: scale byte `lane` of its wave's group of 32 rows
  struct { uint4 x[NX], w[NW]; float xs; u8 s[EKS]; } pre;
  const auto fetch = [&](int st) {
    UNROLL for (int j = 0; j < NX; j++) if (xdo[j]) pre.x[j] = *(const uint4 *)(xsrc[j] + st * EKS * 32);
    if (sdo) pre.xs = xssrc[st * EKS];
    UNROLL for (int j = 0; j < NW; j++) pre.w[j] = *(const uint4 *)(wsrc[j] + (i64)st * EKS * 16);
    UNROLL for (int k = 0; k < EKS; k++) pre.s[k] = ssrc[(st * EKS + k) * 32];
  };
  const auto dec = [](const uint4 &q, int hi) { uint4 r; UNROLL for (int j = 0; j < 4; j++) ((u32 *)&r)[j] = e2m1_i8((((const u32 *)&q)[j] >> (4 * hi)) & 0x0f0f0f0fu); return r; };
  const auto store = [&](int b) {
    UNROLL for (int j = 0; j < NX; j++) if (xdo[j]) Xs[b][xr[j]][xpart[j]] = pre.x[j];
    if (sdo) Xsc[b][sk][sr] = pre.xs;
    UNROLL for (int j = 0; j < NW; j++) { Ws[b][wr[j]][wk[j] * 2] = dec(pre.w[j], 0); Ws[b][wr[j]][wk[j] * 2 + 1] = dec(pre.w[j], 1); }
    UNROLL for (int k = 0; k < EKS; k++) Wsf[b][wave][k][lane] = half_scale(pre.s[k]);
  };
  f8 acc[TILES][2]; UNROLL for (int t = 0; t < TILES; t++) acc[t][0] = acc[t][1] = f8{};
  fetch(0); store(0); __syncthreads();
  for (int st = 0; st < stages; st++) {
    const int b = st & 1; if (st + 1 < stages) fetch(st + 1);
    UNROLL for (int k = 0; k < EKS; k++) {
      uint4 a[2][2]; f8 rs[2];
      UNROLL for (int i = 0; i < 2; i++) {
        UNROLL for (int h = 0; h < 2; h++) a[i][h] = Ws[b][wave * 32 + 16 * i + sub][k * 2 + h];
        const float4 r0 = *(const float4 *)&Wsf[b][wave][k][par * 16 + 8 * i], r1 = *(const float4 *)&Wsf[b][wave][k][par * 16 + 8 * i + 4];
        rs[i] = f8{r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
      }
      UNROLL for (int t = 0; t < TILES; t++) if (t < nt) {
        const uint4 x0 = Xs[b][t * 16 + sub][k * 2], x1 = Xs[b][t * 16 + sub][k * 2 + 1]; const float xs = Xsc[b][k][t * 16 + sub];
        acc[t][0] += to_f8(wmma(a[0][1], x1, wmma(a[0][0], x0, i32x8{}))) * (rs[0] * xs);
        acc[t][1] += to_f8(wmma(a[1][1], x1, wmma(a[1][0], x0, i32x8{}))) * (rs[1] * xs);
      }
    }
    if (st + 1 < stages) store(b ^ 1);
    __syncthreads();
  }
  UNROLL for (int t = 0; t < TILES; t++) if (t < nt) {
    const int pos = bl.y + t * 16 + sub, pid = list[pos];
    if (ACT) {
      float top = 0.f; UNROLL for (int i = 0; i < 2; i++) UNROLL for (int l = 0; l < 8; l++) { acc[t][i][l] = clamp_relu2(acc[t][i][l]); top = fmaxf(top, acc[t][i][l]); }
      top = fmaxf(top, __shfl_xor(top, 16)); const float inv = top > 0.f ? 127.f / top : 0.f; u32 p[4] = {0, 0, 0, 0}; UNROLL for (int l = 0; l < 16; l++) p[l >> 2] |= (u32)(acc[t][l >> 3][l & 7] * inv + .5f) << (8 * (l & 3));
      *(uint4 *)((u8 *)out + (i64)pos * m.N + row0 + par * 16) = uint4{p[0], p[1], p[2], p[3]}; if (par == 0) outs[(i64)pos * (m.N / 32) + row0 / 32] = top / 127.f;
    } else if (pid >= 0) UNROLL for (int i = 0; i < 2; i++) UNROLL for (int l = 0; l < 8; l++) ((float *)out)[(i64)pid * m.N + row0 + 16 * i + 2 * l + par] = acc[t][i][l];
  }
}

}  // namespace gufo::models::nemochonk
