// NemoChonk's Pixtral vision encoder. The equations follow Mistral's reference (vLLM's pixtral.py with the Mistral checkpoint
// layout): a 14 x 14 patch convolution, RMSNorm, 30 pre-norm layers with 2D rotary attention over all patches of the image and
// a SwiGLU feed-forward, then the projector norm, the 2 x 2 patch merger (F.unfold order) and the GELU(tanh) adapter.
// Matrix products are fp16 x fp16 -> fp32 with hipBLAS (the bf16 weights converted at load; norm weights stay bf16); the residual
// stream and softmax are fp32. fp16 activations keep this within 7e-4 NMSE of a float32 forward where bf16 ones give 1.3e-2:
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
constexpr std::size_t SCORE_BUDGET = std::size_t{1} << 30;   // bytes of fp32 attention scores at a time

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
__device__ __forceinline__ float block_max(float v, float *red) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads(); float s = red[0]; for (int i = 1; i < 8; ++i) s = fmaxf(s, red[i]); __syncthreads(); return s;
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
// Rotary embedding of q and k (from the fused q, k, v rows) with Pixtral's 2D frequencies. Pair (2i, 2i+1)
// of a head turns by row * f[2i] for i < 32 and by column * f[2(i - 32) + 1] for i >= 32, f[j] = theta^(-2j / 128). To fp16.
__global__ void k_rope_split(const float *qkv, int cols, u16 *q, u16 *k, u16 *v) {
  const i64 p = blockIdx.x; const int row = static_cast<int>(p / cols), col = static_cast<int>(p % cols); const float *s = qkv + p * 3 * VD;
  for (int t = threadIdx.x; t < VD / 2; t += 256) {
    const int i = t % (VHD / 2), j = i < 32 ? 2 * i : 2 * (i - 32) + 1;
    const float f = powf(ROPE_THETA, -2.f * j / VHD), a = (i < 32 ? row : col) * f, c = cosf(a), sn = sinf(a);
    const float q0 = s[2 * t], q1 = s[2 * t + 1], k0 = s[VD + 2 * t], k1 = s[VD + 2 * t + 1];
    q[p * VD + 2 * t] = to_h(q0 * c - q1 * sn); q[p * VD + 2 * t + 1] = to_h(q0 * sn + q1 * c);
    k[p * VD + 2 * t] = to_h(k0 * c - k1 * sn); k[p * VD + 2 * t + 1] = to_h(k0 * sn + k1 * c);
  }
  for (int t = threadIdx.x; t < VD; t += 256) v[p * VD + t] = to_h(s[2 * VD + t]);
}
// Softmax of fp32 score rows (scaled) into fp16 probabilities.
__global__ void k_softmax(const float *s, i64 n, float scale, u16 *p) {
  __shared__ float red[8]; const float *r = s + static_cast<i64>(blockIdx.x) * n; u16 *o = p + static_cast<i64>(blockIdx.x) * n;
  float m = -INFINITY; for (i64 i = threadIdx.x; i < n; i += 256) m = fmaxf(m, r[i]);
  m = block_max(m, red); float sum = 0.f; for (i64 i = threadIdx.x; i < n; i += 256) sum += expf((r[i] - m) * scale);
  const float inv = 1.f / block_sum(sum, red);
  for (i64 i = threadIdx.x; i < n; i += 256) o[i] = to_h(expf((r[i] - m) * scale) * inv);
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
int Grid(i64 n) { return static_cast<int>(std::min<i64>((n + 255) / 256, 65535)); }

}  // namespace

// Column-major C[m][n] (ldc, fp32) = alpha op(A) op(B), fp16 inputs, `batch` products `stride*` elements apart, as
// hipblasGemmStridedBatchedEx; through hipBLASLt, and through hipBLAS where hipBLASLt has no algorithm. The first product of a
// shape times up to 16 of the heuristic's candidates on its operands and keeps the fastest (NEMOCHONK_VISION_TUNE=0 takes the
// first): on gfx1151 the heuristic's first choice ran the projections and feed-forward products about 4 times slower, and a
// first encode with tuning takes about as long as one without (33 x 55 tokens: 8.6 s, then 4.9 s; hipBLAS alone 10.5 s).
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
  F h(N * VD), y(N * VD), big(N * 2 * VFF); B x(N * PATCH_IN > N * VD ? N * PATCH_IN : N * VD), qb(N * VD), kb(N * VD), vb(N * VD), act(N * VFF);
  k_patchify<<<static_cast<int>(N), 256, 0, m.q>>>(pix.p, H, W, x.p);
  m.Gemm(m.conv, x.p, y.p, static_cast<int>(N), VD, PATCH_IN);
  k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(y.p, VD, m.ln_pre, nullptr, h.p, VEPS);
  // Attention scores for `group` heads at a time: N x N fp32 and their bf16 probabilities each.
  const i64 group = std::clamp<i64>(static_cast<i64>(SCORE_BUDGET / (static_cast<std::size_t>(N) * N * 4)), 1, VH);
  F scores(group * N * N); B probs(group * N * N); F attn(N * VD);
  constexpr float one = 1.f, zero = 0.f; const float scale = 1.f / std::sqrt(static_cast<float>(VHD));
  for (const auto &l : m.layers) {
    k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(h.p, VD, l.n1, x.p, nullptr, VEPS); prof("elementwise");
    m.Gemm(l.qkv, x.p, big.p, static_cast<int>(N), 3 * VD, VD); prof("proj");
    k_rope_split<<<static_cast<int>(N), 256, 0, m.q>>>(big.p, pcol, qb.p, kb.p, vb.p); prof("elementwise");
    for (i64 h0 = 0; h0 < VH; h0 += group) {
      const int g = static_cast<int>(std::min<i64>(group, VH - h0));
      // Row-major S_h[q][k] = Q_h K_h^T, which column-major is S^T = K_h^T^T Q_h^T.
      if (!m.lt.Run(m.q, true, false, static_cast<int>(N), static_cast<int>(N), VHD, 1.f, kb.p + h0 * VHD, VD, VHD, qb.p + h0 * VHD, VD, VHD, scores.p, static_cast<int>(N), N * N, g))
        CheckBlas(hipblasGemmStridedBatchedEx(m.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(N), static_cast<int>(N), VHD, &one, kb.p + h0 * VHD, HIP_R_16F, VD, VHD,
                                            qb.p + h0 * VHD, HIP_R_16F, VD, VHD, &zero, scores.p, HIP_R_32F, static_cast<int>(N), N * N, g, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "scores"); prof("scores");
      k_softmax<<<static_cast<int>(g * N), 256, 0, m.q>>>(scores.p, N, scale, probs.p); prof("softmax");
      // Row-major O_h[q][d] = P_h V_h: column-major O^T = V^T P^T.
      // hipBLASLt's kernels for this shape (m = 128) are several times slower than hipBLAS's.
      CheckBlas(hipblasGemmStridedBatchedEx(m.blas, HIPBLAS_OP_N, HIPBLAS_OP_N, VHD, static_cast<int>(N), static_cast<int>(N), &one, vb.p + h0 * VHD, HIP_R_16F, VD, VHD,
                                            probs.p, HIP_R_16F, static_cast<int>(N), N * N, &zero, attn.p + h0 * VHD, HIP_R_32F, VD, VHD, g, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "values"); prof("values");
    }
    k_to_f16<<<Grid(N * VD), 256, 0, m.q>>>(attn.p, N * VD, x.p); prof("elementwise");
    m.Gemm(l.wo, x.p, y.p, static_cast<int>(N), VD, VD); prof("proj");
    k_add<<<Grid(N * VD), 256, 0, m.q>>>(h.p, y.p, N * VD); k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(h.p, VD, l.n2, x.p, nullptr, VEPS); prof("elementwise");
    m.Gemm(l.ff13, x.p, big.p, static_cast<int>(N), 2 * VFF, VD); prof("ffn");
    k_swiglu<<<Grid(N * VFF), 256, 0, m.q>>>(big.p, N, act.p); prof("elementwise");
    m.Gemm(l.w2, act.p, y.p, static_cast<int>(N), VD, VFF, ACT_SCALE); prof("ffn");
    k_add<<<Grid(N * VD), 256, 0, m.q>>>(h.p, y.p, N * VD); prof("elementwise");
  }
  k_rms<<<static_cast<int>(N), 256, 0, m.q>>>(h.p, VD, m.proj_norm, x.p, nullptr, VEPS);
  k_unfold<<<static_cast<int>(M), 256, 0, m.q>>>(x.p, pcol, qb.p);   // M x 8192 bf16 = N x 2048: fits in qb
  m.Gemm(m.merge, qb.p, y.p, static_cast<int>(M), VD, VD * 4); k_to_f16<<<Grid(M * VD), 256, 0, m.q>>>(y.p, M * VD, x.p);
  m.Gemm(m.w_in, x.p, big.p, static_cast<int>(M), OUT, VD); k_gelu_tanh<<<Grid(M * OUT), 256, 0, m.q>>>(big.p, M * OUT, act.p);
  m.Gemm(m.w_out, act.p, big.p, static_cast<int>(M), OUT, OUT); k_to_bf16<<<Grid(M * OUT), 256, 0, m.q>>>(big.p, M * OUT, kb.p);   // M x 3072 <= N x 2048
  out->resize(static_cast<std::size_t>(M) * OUT);
  Check(hipMemcpyAsync(out->data(), kb.p, out->size() * 2, hipMemcpyDeviceToHost, m.q), "embeddings"); Check(hipStreamSynchronize(m.q), "vision encode");
}

}  // namespace gufo::models::nemochonk
