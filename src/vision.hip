// NemoChonk's Pixtral vision encoder. The equations follow Mistral's reference (vLLM's pixtral.py with the Mistral checkpoint
// layout): a 14 x 14 patch convolution, RMSNorm, 30 pre-norm layers with 2D rotary attention over all patches of the image and
// a SwiGLU feed-forward, then the projector norm, the 2 x 2 patch merger (F.unfold order) and the GELU(tanh) adapter.
// Matrix products are fp16 x fp16 -> fp32 with hipBLASLt (the bf16 weights converted at load; norm weights stay bf16), and
// attention is one fused kernel; the residual stream and softmax are fp32. fp16 activations keep this within 7e-4 NMSE of a float32 forward where bf16 ones give 1.3e-2:
// most of that came from the SwiGLU product, which reaches ~5e4 and so is stored scaled by 1/64.
#include "vision_encoder.hpp"

#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gufo::models::nemochonk {
namespace {

typedef unsigned short u16; typedef long long i64;
constexpr int VD = 2048, VH = 16, VHD = 128, VFF = 6144, VL = 30, PATCH_IN = 3 * kPatch * kPatch, OUT = VisionEncoder::kDim;
constexpr float VEPS = 1e-5f, ROPE_THETA = 10000.f, ACT_SCALE = 64.f;

void Check(hipError_t rc, const char *what) { if (rc != hipSuccess) throw std::runtime_error(std::string("nemochonk vision: ") + what + ": " + hipGetErrorString(rc)); }
void CheckBlas(hipblasStatus_t rc, const char *what) { if (rc != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("nemochonk vision: hipBLAS ") + what + " failed (" + std::to_string(static_cast<int>(rc)) + ")"); }

__device__ __forceinline__ float bf(u16 b) { return __uint_as_float(static_cast<unsigned>(b) << 16); }
__device__ __forceinline__ u16 to_bf(float f) { const unsigned u = __float_as_uint(f); return static_cast<u16>((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
__device__ __forceinline__ u16 to_h(float f) { return __half_as_ushort(__float2half_rn(f)); }   // the activations' fp16
__device__ __forceinline__ float block_sum(float v, float *red) {   // 256 threads, wave32
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads(); float s = 0.f; for (int i = 0; i < 8; ++i) s += red[i]; __syncthreads(); return s;
}
// Patches of a 3 x H x W image, row-major, each as (channel, y, x) to match the convolution weight's [out][3][14][14].
__global__ void k_patchify(const float *pix, int H, int W, u16 *out) {
  const int p = blockIdx.x, pw = W / kPatch, py = p / pw, px = p % pw;
  for (int i = threadIdx.x; i < PATCH_IN; i += blockDim.x) {
    const int c = i / (kPatch * kPatch), r = i % (kPatch * kPatch), y = r / kPatch, x = r % kPatch;
    out[static_cast<i64>(p) * PATCH_IN + i] = to_h(pix[(static_cast<i64>(c) * H + py * kPatch + y) * W + px * kPatch + x]);
  }
}
// RMSNorm of fp32 rows (bf16 weight): to fp16 (`out16`) or fp32 (`out32`).
__global__ void k_rms(const float *x, int n, const u16 *w, u16 *out16, float *out32, float eps) {
  __shared__ float red[8]; const float *r = x + static_cast<i64>(blockIdx.x) * n; float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += 256) ss += r[i] * r[i];
  const float s = rsqrtf(block_sum(ss, red) / n + eps);
  for (int i = threadIdx.x; i < n; i += 256) { const float v = r[i] * s * bf(w[i]); if (out16) out16[static_cast<i64>(blockIdx.x) * n + i] = to_h(v); else out32[static_cast<i64>(blockIdx.x) * n + i] = v; }
}
// Rotary embedding of q and k (from the fused q, k, v rows) with Pixtral's 2D frequencies, all three out head-major
// ([head][patch][128]) for the attention kernel. Pair (2i, 2i+1)
// of a head turns by row * f[2i] for i < 32 and by column * f[2(i - 32) + 1] for i >= 32, f[j] = theta^(-2j / 128). To fp16.
__global__ void k_rope_split(const float *qkv, int cols, i64 n, u16 *q, u16 *k, u16 *v) {
  const i64 p = blockIdx.x; const int row = static_cast<int>(p / cols), col = static_cast<int>(p % cols); const float *s = qkv + p * 3 * VD;
  const auto at = [&](int c) { return (c / VHD) * n * VHD + p * VHD + c % VHD; };
  for (int t = threadIdx.x; t < VD / 2; t += 256) {
    const int i = t % (VHD / 2), j = i < 32 ? 2 * i : 2 * (i - 32) + 1;
    const float f = powf(ROPE_THETA, -2.f * j / VHD), a = (i < 32 ? row : col) * f, c = cosf(a), sn = sinf(a);
    const float q0 = s[2 * t], q1 = s[2 * t + 1], k0 = s[VD + 2 * t], k1 = s[VD + 2 * t + 1];
    q[at(2 * t)] = to_h(q0 * c - q1 * sn); q[at(2 * t) + 1] = to_h(q0 * sn + q1 * c);
    k[at(2 * t)] = to_h(k0 * c - k1 * sn); k[at(2 * t) + 1] = to_h(k0 * sn + k1 * c);
  }
  for (int t = threadIdx.x; t < VD; t += 256) v[at(t)] = to_h(s[2 * VD + t]);
}
__global__ void k_to_f16(const float *x, i64 n, u16 *out) { for (i64 i = blockIdx.x * 256LL + threadIdx.x; i < n; i += gridDim.x * 256LL) out[i] = to_h(x[i]); }
__global__ void k_to_bf16(const float *x, i64 n, u16 *out) { for (i64 i = blockIdx.x * 256LL + threadIdx.x; i < n; i += gridDim.x * 256LL) out[i] = to_bf(x[i]); }
__global__ void k_add(float *h, const float *y, i64 n) { for (i64 i = blockIdx.x * 256LL + threadIdx.x; i < n; i += gridDim.x * 256LL) h[i] += y[i]; }
// silu(gate) * up / ACT_SCALE from the fused [w1; w3] rows, to fp16.
__global__ void k_swiglu(const float *gu, i64 rows, u16 *out) {
  for (i64 i = blockIdx.x * 256LL + threadIdx.x; i < rows * VFF; i += gridDim.x * 256LL) {
    const i64 r = i / VFF, c = i % VFF; const float g = gu[r * 2 * VFF + c], u = gu[r * 2 * VFF + VFF + c];
    out[i] = to_h(g / (1.f + expf(-g)) * u * (1.f / ACT_SCALE));
  }
}
// F.unfold(kernel 2, stride 2) of the normed patch grid: merged token m gets (channel, ki, kj) at c * 4 + ki * 2 + kj.
__global__ void k_unfold(const u16 *x, int pcols, u16 *out) {
  const int m = blockIdx.x, mcols = pcols / kMerge, my = m / mcols, mx = m % mcols;
  for (int i = threadIdx.x; i < VD * kMerge * kMerge; i += 256) {
    const int c = i / 4, ki = (i / 2) & 1, kj = i & 1;
    out[static_cast<i64>(m) * VD * 4 + i] = x[(static_cast<i64>(my * kMerge + ki) * pcols + mx * kMerge + kj) * VD + c];
  }
}
__global__ void k_gelu_tanh(const float *x, i64 n, u16 *out) {
  for (i64 i = blockIdx.x * 256LL + threadIdx.x; i < n; i += gridDim.x * 256LL) {
    const float v = x[i]; out[i] = to_h(0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))));
  }
}
// Attention of one head over all n patches (q, k, v head-major), for 128 queries a block (16 a wave), without the scores in
// memory: Q K^T and P V with fp16 WMMA (fp32 accumulators), an online softmax in fp32 registers, 32 keys at a time through
// LDS, the next 32 loaded into registers while these are used (a large image's keys come from DRAM). In the WMMA
// layouts (wave32) lanes l and l + 16 both hold row / column l of A / B, and accumulator element i of lane l is row
// 2i + l / 16, column l % 16, so a query's softmax statistics sit in the same element of every accumulator it touches.
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
constexpr int FA_WAVES = 8, FA_Q = 16 * FA_WAVES, FA_K = 32, FA_PAD = 8, FA_LOADS = FA_K * VHD / 8 / (32 * FA_WAVES);   // the pad keeps LDS rows 16-byte aligned and off one bank
__device__ __forceinline__ h16 ld16(const u16 *p) { union { h16 h; uint4 u[2]; } v; v.u[0] = ((const uint4 *)p)[0]; v.u[1] = ((const uint4 *)p)[1]; return v.h; }
__global__ __launch_bounds__(32 * FA_WAVES) void k_flash(const u16 *q, const u16 *k, const u16 *v, int n, float scale, u16 *out) {
  __shared__ __attribute__((aligned(16))) u16 ks[FA_K][VHD + FA_PAD], vt[VHD][FA_K + FA_PAD], ps[FA_WAVES][16][FA_K + FA_PAD];
  const int lane = threadIdx.x & 31, col = lane & 15, half = lane >> 4, wave = threadIdx.x >> 5, h = blockIdx.y;
  const int q0 = blockIdx.x * FA_Q + wave * 16, qr = q0 + col;
  q += (i64)h * n * VHD; k += (i64)h * n * VHD; v += (i64)h * n * VHD;
  h16 qf[VHD / 16];
  for (int g = 0; g < VHD / 16; ++g) qf[g] = qr < n ? ld16(q + (i64)qr * VHD + g * 16) : h16{};
  uint4 kn[FA_LOADS], vn[FA_LOADS];   // the next key block: chunk threadIdx.x + j * blockDim.x of its FA_K x VHD values
  const auto fetch = [&](int base) {
    for (int j = 0; j < FA_LOADS; ++j) {
      const int i = threadIdx.x + j * 32 * FA_WAVES, key = i / (VHD / 8); kn[j] = vn[j] = uint4{0, 0, 0, 0};
      if (base + key < n) { kn[j] = ((const uint4 *)(k + (i64)base * VHD))[i]; vn[j] = ((const uint4 *)(v + (i64)base * VHD))[i]; }
    }
  };
  fetch(0);
  f8 o[VHD / 16]; float m[8], l[8]; const float sl = scale * 1.4426950408889634f;   // scores in log2 units
  for (int t = 0; t < VHD / 16; ++t) o[t] = f8{};
  for (int i = 0; i < 8; ++i) { m[i] = -INFINITY; l[i] = 0.f; }
  for (int base = 0; base < n; base += FA_K) {
    __syncthreads();
    for (int j = 0; j < FA_LOADS; ++j) {
      const int i = threadIdx.x + j * 32 * FA_WAVES, key = i / (VHD / 8), c = (i % (VHD / 8)) * 8;
      *(uint4 *)&ks[key][c] = kn[j]; const u16 *pv = (const u16 *)&vn[j];
      for (int e = 0; e < 8; ++e) vt[c + e][key] = pv[e];
    }
    __syncthreads();
    if (base + FA_K < n) fetch(base + FA_K);
    f8 sc[2];
    for (int t = 0; t < 2; ++t) {
      f8 acc{}; const u16 *kr = &ks[t * 16 + col][0];
      for (int g = 0; g < VHD / 16; ++g) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf[g], ld16(kr + g * 16), acc);
      const bool valid = base + t * 16 + col < n;
      for (int i = 0; i < 8; ++i) sc[t][i] = valid ? acc[i] * sl : -INFINITY;
    }
    for (int i = 0; i < 8; ++i) {
      float mx = fmaxf(sc[0][i], sc[1][i]);
      for (int o2 = 1; o2 < 16; o2 <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o2));
      const float mn = fmaxf(m[i], mx), corr = exp2f(m[i] - mn), p0 = exp2f(sc[0][i] - mn), p1 = exp2f(sc[1][i] - mn);
      float sum = p0 + p1;
      for (int o2 = 1; o2 < 16; o2 <<= 1) sum += __shfl_xor(sum, o2);
      l[i] = l[i] * corr + sum; m[i] = mn;
      for (int t = 0; t < VHD / 16; ++t) o[t][i] *= corr;
      ps[wave][2 * i + half][col] = __half_as_ushort(__float2half_rn(p0)); ps[wave][2 * i + half][16 + col] = __half_as_ushort(__float2half_rn(p1));
    }
    __syncthreads();
    const h16 pa0 = ld16(&ps[wave][col][0]), pa1 = ld16(&ps[wave][col][16]);
    for (int t = 0; t < VHD / 16; ++t) {
      o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, ld16(&vt[t * 16 + col][0]), o[t]);
      o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, ld16(&vt[t * 16 + col][16]), o[t]);
    }
  }
  for (int i = 0; i < 8; ++i) {
    const int row = q0 + 2 * i + half; if (row >= n) continue; const float inv = 1.f / l[i];
    for (int t = 0; t < VHD / 16; ++t) out[(i64)row * VD + h * VHD + t * 16 + col] = to_h(o[t][i] * inv);
  }
}
int Grid(i64 n) { return static_cast<int>(std::min<i64>((n + 255) / 256, 65535)); }

}  // namespace

// Column-major C[m][n] (ldc, fp32) = alpha op(A) op(B), fp16 inputs, `batch` products `stride*` elements apart, as
// hipblasGemmStridedBatchedEx; through hipBLASLt, and through hipBLAS where hipBLASLt has no algorithm. The first product of a
// shape times up to 16 of the heuristic's candidates on its operands and keeps the fastest (NEMOCHONK_VISION_TUNE=0 takes the
// first): on gfx1151 the heuristic's first choice ran the projections and feed-forward products about 4 times slower, and a
// first encode with tuning takes about as long as one without.
class LtGemm {
 public:
  LtGemm() {
    if (const auto st = hipblasLtCreate(&lt_); st != HIPBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "nemochonk vision: no hipBLASLt (%d), using hipBLAS\n", static_cast<int>(st)); lt_ = nullptr; }
    else Check(hipMalloc(&ws_, kWorkspace), "GEMM workspace");
  }
  ~LtGemm() {
    for (auto &[key, p] : plans_) if (p.ok) { (void)hipblasLtMatmulDescDestroy(p.op); for (auto *l : {p.a, p.b, p.c}) (void)hipblasLtMatrixLayoutDestroy(l); }
    if (ws_) (void)hipFree(ws_); if (lt_) (void)hipblasLtDestroy(lt_);
  }
  bool Run(hipStream_t q, bool ta, bool tb, int m, int n, int k, float alpha, const void *A, int lda, i64 sa, const void *B, int ldb, i64 sb,
           float *C, int ldc, i64 sc, int batch) {
    if (!lt_) return false;
    const auto key = std::make_tuple(ta, tb, m, n, k, lda, ldb, ldc, sa, sb, sc, batch);
    auto it = plans_.find(key); if (it == plans_.end()) it = plans_.emplace(key, Plan(ta, tb, m, n, k, lda, ldb, ldc, sa, sb, sc, batch)).first;
    Entry &p = it->second; if (!p.ok) return false; constexpr float zero = 0.f;
    if (!p.tuned && p.candidates.size() > 1) {   // time each candidate on these operands, keep the fastest
      hipEvent_t e0, e1; (void)hipEventCreate(&e0); (void)hipEventCreate(&e1); float best = 1e30f;
      for (const auto &c : p.candidates) {
        if (hipblasLtMatmul(lt_, p.op, &alpha, A, p.a, B, p.b, &zero, C, p.c, C, p.c, &c.algo, ws_, c.workspaceSize, q) != HIPBLAS_STATUS_SUCCESS) continue;
        (void)hipEventRecord(e0, q);
        for (int r = 0; r < 2; ++r) (void)hipblasLtMatmul(lt_, p.op, &alpha, A, p.a, B, p.b, &zero, C, p.c, C, p.c, &c.algo, ws_, c.workspaceSize, q);
        (void)hipEventRecord(e1, q); (void)hipEventSynchronize(e1); float ms = 0; (void)hipEventElapsedTime(&ms, e0, e1);
        if (ms < best) { best = ms; p.algo = c.algo; p.ws = c.workspaceSize; }
      }
      if (std::getenv("NEMOCHONK_VISION_PROFILE")) std::fprintf(stderr, "nemochonk vision: tuned %c%c m=%d n=%d k=%d batch=%d over %zu: %.2f ms\n", ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k, batch, p.candidates.size(), best / 2);
      (void)hipEventDestroy(e0); (void)hipEventDestroy(e1); p.tuned = true;
    }
    return hipblasLtMatmul(lt_, p.op, &alpha, A, p.a, B, p.b, &zero, C, p.c, C, p.c, &p.algo, ws_, p.ws, q) == HIPBLAS_STATUS_SUCCESS;
  }

 private:
  static constexpr std::size_t kWorkspace = std::size_t{64} << 20;
  struct Entry { bool ok{false}, tuned{false}; hipblasLtMatmulDesc_t op{}; hipblasLtMatrixLayout_t a{}, b{}, c{}; hipblasLtMatmulAlgo_t algo{}; std::size_t ws{0};
                 std::vector<hipblasLtMatmulHeuristicResult_t> candidates; };
  Entry Plan(bool ta, bool tb, int m, int n, int k, int lda, int ldb, int ldc, i64 sa, i64 sb, i64 sc, int batch) const {
    Entry e; const hipblasOperation_t opa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, opb = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    if (hipblasLtMatmulDescCreate(&e.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return e;
    hipblasLtMatmulDescSetAttribute(e.op, HIPBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa));
    hipblasLtMatmulDescSetAttribute(e.op, HIPBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb));
    const auto layout = [&](hipblasLtMatrixLayout_t *l, hipDataType t, int rows, int cols, int ld, i64 stride) {
      if (hipblasLtMatrixLayoutCreate(l, t, rows, cols, ld) != HIPBLAS_STATUS_SUCCESS) return false;
      if (batch > 1) {
        const std::int32_t count = batch; const std::int64_t off = stride;
        hipblasLtMatrixLayoutSetAttribute(*l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count));
        hipblasLtMatrixLayoutSetAttribute(*l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &off, sizeof(off));
      }
      return true;
    };
    if (!layout(&e.a, HIP_R_16F, ta ? k : m, ta ? m : k, lda, sa) || !layout(&e.b, HIP_R_16F, tb ? n : k, tb ? k : n, ldb, sb) || !layout(&e.c, HIP_R_32F, m, n, ldc, sc)) return e;
    hipblasLtMatmulPreference_t pref{}; hipblasLtMatmulPreferenceCreate(&pref); const std::size_t cap = kWorkspace;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap, sizeof(cap));
    const char *tune = std::getenv("NEMOCHONK_VISION_TUNE"); const int want = tune && std::string_view(tune) == "0" ? 1 : 16;
    hipblasLtMatmulHeuristicResult_t r[16]{}; int found = 0;
    const auto st = hipblasLtMatmulAlgoGetHeuristic(lt_, e.op, e.a, e.b, e.c, e.c, pref, want, r, &found); hipblasLtMatmulPreferenceDestroy(pref);
    for (int i = 0; st == HIPBLAS_STATUS_SUCCESS && i < found; ++i)
      if (r[i].state == HIPBLAS_STATUS_SUCCESS && r[i].workspaceSize <= kWorkspace) {
        if (!e.ok) { e.algo = r[i].algo; e.ws = r[i].workspaceSize; e.ok = true; }
        e.candidates.push_back(r[i]);
      }
    if (std::getenv("NEMOCHONK_VISION_PROFILE")) std::fprintf(stderr, "nemochonk vision: hipBLASLt %c%c m=%d n=%d k=%d batch=%d: status %d, %d algorithms, %s\n", ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k, batch, static_cast<int>(st), found, e.ok ? "used" : "hipBLAS instead");
    return e;
  }
  hipblasLtHandle_t lt_{}; void *ws_{};
  std::map<std::tuple<bool, bool, int, int, int, int, int, int, i64, i64, i64, int>, Entry> plans_;
};

struct VisionEncoder::Impl {
  hipStream_t q{}; hipblasHandle_t blas{}; std::size_t bytes{0}; std::vector<void *> weights; LtGemm lt;
  u16 *conv{}, *ln_pre{}, *proj_norm{}, *merge{}, *w_in{}, *w_out{};
  struct Layer { u16 *qkv, *wo, *n1, *n2, *ff13, *w2; };
  std::vector<Layer> layers;

  // bf16 tensors, concatenated; as fp16 for matrix products (`half`), as they are for norms.
  u16 *Upload(const Tensor &tensor, const std::vector<std::pair<std::string, std::size_t>> &parts, bool half = true) {
    std::size_t n = 0; for (const auto &[name, count] : parts) n += count;
    void *p{}; Check(hipMalloc(&p, n * 2), "weight memory"); weights.push_back(p); bytes += n * 2; std::size_t at = 0; std::vector<u16> conv;
    for (const auto &[name, count] : parts) {
      const auto *src = reinterpret_cast<const u16 *>(tensor(name, count * 2));
      if (half) {
        conv.resize(count);
        for (std::size_t i = 0; i < count; ++i) { float f; const unsigned u = static_cast<unsigned>(src[i]) << 16; std::memcpy(&f, &u, 4); conv[i] = __half_as_ushort(__float2half_rn(f)); }
        src = conv.data();
      }
      Check(hipMemcpy(static_cast<char *>(p) + at * 2, src, count * 2, hipMemcpyHostToDevice), "upload"); at += count;
    }
    return static_cast<u16 *>(p);
  }
  // out[T][N] (fp32) = alpha x[T][K] W[N][K]^T, both fp16
  void Gemm(const u16 *w, const u16 *x, float *out, int T, int N, int K, float alpha = 1.f) {
    if (lt.Run(q, true, false, N, T, K, alpha, w, K, 0, x, K, 0, out, N, 0, 1)) return;
    constexpr float zero = 0.f;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, T, K, &alpha, w, HIP_R_16F, K, x, HIP_R_16F, K, &zero, out, HIP_R_32F, N, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "GEMM");
  }
  template <class T> struct Buf {   // freed at the end of an encode: a large image needs about 2 GiB of scratch
    T *p{}; explicit Buf(std::size_t n) { Check(hipMalloc(reinterpret_cast<void **>(&p), std::max<std::size_t>(n, 1) * sizeof(T)), "scratch memory"); }
    ~Buf() { (void)hipFree(p); } Buf(const Buf &) = delete;
  };
};

VisionEncoder::VisionEncoder(const Tensor &tensor, hipStream_t stream) : impl_(std::make_unique<Impl>()) {
  auto &m = *impl_; m.q = stream; CheckBlas(hipblasCreate(&m.blas), "create"); CheckBlas(hipblasSetStream(m.blas, stream), "stream");
  const std::string v = "vision_encoder.", t = v + "transformer.layers.";
  m.conv = m.Upload(tensor, {{v + "patch_conv.weight", static_cast<std::size_t>(VD) * PATCH_IN}});
  m.ln_pre = m.Upload(tensor, {{v + "ln_pre.weight", VD}}, false);
  for (int l = 0; l < VL; ++l) {
    const std::string a = t + std::to_string(l) + ".", sq = std::to_string(l); const std::size_t dd = static_cast<std::size_t>(VD) * VD, df = static_cast<std::size_t>(VFF) * VD;
    m.layers.push_back({m.Upload(tensor, {{a + "attention.wq.weight", dd}, {a + "attention.wk.weight", dd}, {a + "attention.wv.weight", dd}}),
                        m.Upload(tensor, {{a + "attention.wo.weight", dd}}), m.Upload(tensor, {{a + "attention_norm.weight", VD}}, false), m.Upload(tensor, {{a + "ffn_norm.weight", VD}}, false),
                        m.Upload(tensor, {{a + "feed_forward.w1.weight", df}, {a + "feed_forward.w3.weight", df}}), m.Upload(tensor, {{a + "feed_forward.w2.weight", df}})});
  }
  m.proj_norm = m.Upload(tensor, {{"pre_mm_projector_norm.weight", VD}}, false);
  m.merge = m.Upload(tensor, {{"patch_merger.merging_layer.weight", static_cast<std::size_t>(VD) * VD * 4}});
  m.w_in = m.Upload(tensor, {{"vision_language_adapter.w_in.weight", static_cast<std::size_t>(OUT) * VD}});
  m.w_out = m.Upload(tensor, {{"vision_language_adapter.w_out.weight", static_cast<std::size_t>(OUT) * OUT}});
}
VisionEncoder::~VisionEncoder() {
  auto &m = *impl_; if (m.q) (void)hipStreamSynchronize(m.q); if (m.blas) (void)hipblasDestroy(m.blas); for (void *p : m.weights) (void)hipFree(p);
}
std::size_t VisionEncoder::weight_bytes() const { return impl_->bytes; }

void VisionEncoder::Encode(const VisionImage &image, std::vector<std::uint16_t> *out) {
  auto &m = *impl_; const int H = image.height(), W = image.width(), prow = H / kPatch, pcol = W / kPatch; const i64 N = static_cast<i64>(prow) * pcol, M = static_cast<i64>(image.embeddings());
  if (image.pixels.size() != static_cast<std::size_t>(3) * H * W || M * kMerge * kMerge != N) throw std::invalid_argument("nemochonk vision: malformed image");
  using F = Impl::Buf<float>; using B = Impl::Buf<u16>;
  // NEMOCHONK_VISION_PROFILE: GPU time per stage, printed after the encode.
  struct Profile {
    hipStream_t q; bool on; std::vector<std::pair<const char *, hipEvent_t>> marks;
    void operator()(const char *stage) { if (!on) return; hipEvent_t e; (void)hipEventCreate(&e); (void)hipEventRecord(e, q); marks.emplace_back(stage, e); }
    ~Profile() {
      if (!on || marks.empty()) return; (void)hipEventSynchronize(marks.back().second); std::map<std::string, float> total;
      for (std::size_t i = 1; i < marks.size(); ++i) { float ms = 0; (void)hipEventElapsedTime(&ms, marks[i - 1].second, marks[i].second); total[marks[i].first] += ms; }
      for (const auto &[k, v] : total) std::fprintf(stderr, "nemochonk vision: %-10s %8.1f ms\n", k.c_str(), v);
      for (auto &[k, e] : marks) (void)hipEventDestroy(e);
    }
  } prof{m.q, std::getenv("NEMOCHONK_VISION_PROFILE") != nullptr, {}};
  prof("start");
  F pix(image.pixels.size()); Check(hipMemcpyAsync(pix.p, image.pixels.data(), image.pixels.size() * 4, hipMemcpyHostToDevice, m.q), "pixels");
  // Matrix products run on a whole number of 1024-patch rows (the rows past N are left unset and unused): hipBLASLt's algorithm
  // is timed per shape, and this bounds a process to 12 sizes of them instead of one per image size.
  const i64 NP = (N + 1023) / 1024 * 1024, MP = NP / (kMerge * kMerge); const int TN = static_cast<int>(NP), TM = static_cast<int>(MP);
  F h(NP * VD), y(NP * VD), big(NP * 2 * VFF); B x(NP * PATCH_IN > NP * VD ? NP * PATCH_IN : NP * VD), qb(NP * VD), kb(NP * VD), vb(NP * VD), act(NP * VFF);
  k_patchify<<<static_cast<int>(N), 256, 0, m.q>>>(pix.p, H, W, x.p);
  m.Gemm(m.conv, x.p, y.p, TN, VD, PATCH_IN);
  k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(y.p, VD, m.ln_pre, nullptr, h.p, VEPS);
  const float scale = 1.f / std::sqrt(static_cast<float>(VHD));
  for (const auto &l : m.layers) {
    k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(h.p, VD, l.n1, x.p, nullptr, VEPS); prof("elementwise");
    m.Gemm(l.qkv, x.p, big.p, TN, 3 * VD, VD); prof("proj");
    k_rope_split<<<static_cast<int>(N), 256, 0, m.q>>>(big.p, pcol, N, qb.p, kb.p, vb.p); prof("elementwise");
    k_flash<<<dim3(static_cast<unsigned>((N + FA_Q - 1) / FA_Q), VH), 32 * FA_WAVES, 0, m.q>>>(qb.p, kb.p, vb.p, static_cast<int>(N), scale, x.p); prof("attention");
    m.Gemm(l.wo, x.p, y.p, TN, VD, VD); prof("proj");
    k_add<<<Grid(N * VD), 256, 0, m.q>>>(h.p, y.p, N * VD); k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(h.p, VD, l.n2, x.p, nullptr, VEPS); prof("elementwise");
    m.Gemm(l.ff13, x.p, big.p, TN, 2 * VFF, VD); prof("ffn");
    k_swiglu<<<Grid(N * VFF), 256, 0, m.q>>>(big.p, N, act.p); prof("elementwise");
    m.Gemm(l.w2, act.p, y.p, TN, VD, VFF, ACT_SCALE); prof("ffn");
    k_add<<<Grid(N * VD), 256, 0, m.q>>>(h.p, y.p, N * VD); prof("elementwise");
  }
  k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(h.p, VD, m.proj_norm, x.p, nullptr, VEPS);
  k_unfold<<<static_cast<int>(M), 256, 0, m.q>>>(x.p, pcol, qb.p);   // M x 8192 bf16 = N x 2048: fits in qb
  m.Gemm(m.merge, qb.p, y.p, TM, VD, VD * 4); k_to_f16<<<Grid(M * VD), 256, 0, m.q>>>(y.p, M * VD, x.p);
  m.Gemm(m.w_in, x.p, big.p, TM, OUT, VD); k_gelu_tanh<<<Grid(M * OUT), 256, 0, m.q>>>(big.p, M * OUT, act.p);
  m.Gemm(m.w_out, act.p, big.p, TM, OUT, OUT); k_to_bf16<<<Grid(M * OUT), 256, 0, m.q>>>(big.p, M * OUT, kb.p);   // MP x 3072 <= NP x 2048
  out->resize(static_cast<std::size_t>(M) * OUT);
  Check(hipMemcpyAsync(out->data(), kb.p, out->size() * 2, hipMemcpyDeviceToHost, m.q), "embeddings"); Check(hipStreamSynchronize(m.q), "vision encode");
}

}  // namespace gufo::models::nemochonk
