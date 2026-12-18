#include "engine.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gufo/ext/safetensors.hpp>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "kernels.hpp"
#include "vision_encoder.hpp"

namespace gufo::models::nemochonk {
namespace {

constexpr float EPS = 1e-5f, INDEXER_EPS = 1e-6f;
constexpr int SUB = 256;         // queries per attention pass
constexpr int NBLOCKS = 40, NGDP = 32, NMQA = 8, KEYS = 512;   // keys per score block: the context is a multiple
constexpr std::size_t STAGING = std::size_t{256} << 20;

void Check(hipError_t rc, const char *what) { if (rc != hipSuccess) throw std::runtime_error(std::string("nemochonk: ") + what + ": " + hipGetErrorString(rc)); }

void ParallelFor(int n, const std::function<void(int)> &fn) {
  std::atomic<int> next{0}; std::vector<std::thread> pool;
  for (int w = 0; w < std::min(n, 12); ++w) pool.emplace_back([&] { for (int i; (i = next++) < n;) fn(i); });
  for (auto &t : pool) t.join();
}

// The checkpoint's tensors, mapped.
class Files {
 public:
  explicit Files(const std::string &dir) {
    for (const auto &e : std::filesystem::directory_iterator(dir)) if (e.path().extension() == ".safetensors") Open(e.path());
    if (tensors_.empty()) throw std::runtime_error("nemochonk: no safetensors files in " + dir);
  }
  ~Files() { for (const auto &[p, n] : maps_) munmap(p, n); }
  Files(const Files &) = delete;
  bool Has(const std::string &name) const { return tensors_.contains(name); }
  const std::byte *Data(const std::string &name, std::size_t bytes) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end() || it->second.second != bytes) throw std::runtime_error("nemochonk: tensor " + name + " is missing or has another size");
    return it->second.first;
  }
  const u16 *Bf16(const std::string &name, std::size_t n) const { return reinterpret_cast<const u16 *>(Data(name, n * 2)); }
  std::vector<float> Floats(const std::string &name, std::size_t n) const {
    const u16 *p = Bf16(name, n); std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) { const u32 u = (u32)p[i] << 16; std::memcpy(&v[i], &u, 4); }
    return v;
  }

 private:
  void Open(const std::filesystem::path &path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); struct stat st{};
    if (fd < 0 || fstat(fd, &st)) throw std::runtime_error("nemochonk: cannot open " + path.string());
    void *p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("nemochonk: cannot map " + path.string());
    maps_.emplace_back(p, st.st_size); const auto *base = static_cast<const std::byte *>(p);
    const auto header = safetensors::Parse({base, static_cast<std::size_t>(st.st_size)});
    for (const auto &t : header.tensors) tensors_[t.name] = {base + header.payload_offset + t.begin, t.end - t.begin};
  }
  std::vector<std::pair<void *, std::size_t>> maps_;
  std::unordered_map<std::string, std::pair<const std::byte *, std::size_t>> tensors_;
};

struct Moe { Lin gate, up, w1, w2; Mx e1, e2; float *bias; };   // gate: router and down projection; w1, w2: shared experts
struct Mqa { Lin proj, out; u16 *kw, *kb; float *c1, *c2; };
struct Gdp { Lin proj, out; u16 *conv; float *a_log, *dt_bias; };
struct Block { int gdp{-1}, mqa{-1}; bool dense{false}; int moe{-1}; Lin w1, w2; Write attn, ffn; Read mix, shortcut, pre; };

}  // namespace

struct Session {
  u16 *kv[NMQA + 1]; u8 *ik[NMQA + 1]; float *is[NMQA + 1];   // the last one is the drafter's; its row p is for token p with the hidden state of p - 1
  float *gdp; u16 *ring, *hid;                                // hid: hidden states of positions hid_base..
  int pos{0}, hid_base{0}, mtp_pos{0};                        // the drafter's rows are exact below mtp_pos; `tail` are the tokens from there to pos
  std::vector<std::int32_t> tail, drafted;
};

struct Engine::Impl {
  hipStream_t q{}; int ctx{0}, chunk{0}; std::size_t bytes{0}, weights{0}; std::vector<void *> device, pinned;
  std::vector<Block> blocks; std::vector<Gdp> gdp; std::vector<Mqa> mqa; std::vector<Moe> moe;   // the last mqa and moe are the drafter's
  u16 *embed{}, *we{}, *wh{}; Lin head, head4, eagle; Read readout, mtp_mix, mtp_shortcut, mtp_pre, mtp_out;   // head4: the drafter's 4-bit copy of head
  // Scratch, for `chunk` tokens.
  float *S{}; u16 *A{}, *B{}, *F{}, *U0{}, *U1{}, *H{}, *G{}, *O{}, *W{}, *M{}, *MH{}; float *G32{}, *AO{}, *qs{}, *hs{}, *y{}, *r{}, *wt{}, *scores{}, *probs{}, *qw{}, *logits{};
  u8 *qx{}, *h8{}, *qi{}; int *ids{}, *idx{}, *cnt{}, *gcount{}, *gstart{}, *glist{}, *gn{}; int4 *gblocks{};
  int *pid{}, *vid{}; float *host_logits{}; std::byte *staging{};
  u16 *HB{}; int *bv{}, *bid{}, *bid2{};   // batched verification: gathered hidden states, verified tokens, the drafter's inputs
  u16 *erows{}; u8 *euse{};   // image inputs of an Append, laid out as pid (pinned)
  std::unique_ptr<VisionEncoder> vision;
  bool profile{std::getenv("NEMOCHONK_PROFILE") != nullptr}; std::map<std::string, std::pair<double, int>> times; std::chrono::steady_clock::time_point last;

  template <class T> T *Device(std::size_t n) { void *p{}; Check(hipMalloc(&p, n * sizeof(T)), "device memory"); device.push_back(p); bytes += n * sizeof(T); return static_cast<T *>(p); }
  template <class T> T *Pinned(std::size_t n) { void *p{}; Check(hipHostMalloc(&p, n * sizeof(T), 0), "pinned memory"); pinned.push_back(p); return static_cast<T *>(p); }
  void Sync() { Check(hipStreamSynchronize(q), "GPU"); }
  void Mark(const char *what) {   // profile mode: a GPU fault is reported with the stage it happened in
    if (!profile) return; Check(hipStreamSynchronize(q), what); const auto now = std::chrono::steady_clock::now(); auto &t = times[what]; t.first += std::chrono::duration<double, std::milli>(now - last).count(); ++t.second; last = now;
  }

  // ---- Loading ----
  template <class T> T *Upload(const void *src, std::size_t n) { T *p = Device<T>(n); Check(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice), "upload"); return p; }
  struct Part { std::string name; int rows; const u16 *col{nullptr}; };   // an empty name gives zero rows
  Lin Load(const Files &f, int K, const std::vector<Part> &parts) {
    int N = 0; for (const auto &p : parts) N += p.rows; const int stride = K + ROW_GAP; const std::size_t nw = (std::size_t)N * stride, ns = (std::size_t)(N + 31) / 32 * K;
    u8 *w = Device<u8>(nw); u16 *sc = Device<u16>(ns); Check(hipMemset(w, 0, nw), "memset"); Check(hipMemset(sc, 0, ns * 2), "memset");
    int row0 = 0;
    for (const auto &p : parts) {
      if (!p.name.empty()) {
        const u16 *src = f.Bf16(p.name + ".weight", (std::size_t)p.rows * K); const int step = STAGING / (2 * K);
        for (int i = 0; i < p.rows; i += step) {
          const int n = std::min(step, p.rows - i), slice = 256; ParallelFor((n + slice - 1) / slice, [&](int j) { const int a = j * slice, m = std::min(slice, n - a); std::memcpy(staging + (std::size_t)a * K * 2, src + (std::size_t)(i + a) * K, (std::size_t)m * K * 2); });
          k_quant_rows<<<dim3(K / 256, n), 256, 0, q>>>(reinterpret_cast<const u16 *>(staging), p.col, w, sc, row0 + i, K, stride); Sync();
        }
      }
      row0 += p.rows;
    }
    return {w, sc, N, K, stride};
  }
  void LoadExperts(const Files &f, const std::string &l, Moe &m) {
    constexpr int G = 64;   // experts per staging round
    const std::size_t w1 = (std::size_t)EH * LAT / 2, s1 = EH * LAT / 32, st2 = EH / 2 + ROW_GAP, w2 = LAT * st2, s2 = LAT * EH / 32, all = w1 + s1 + w2 + s2;
    u8 *d[4] = {Device<u8>(NE * w1), Device<u8>(NE * s1), Device<u8>(NE * w2), Device<u8>(NE * s2)}; const std::size_t size[4] = {w1, s1, w2, s2}; static_assert(G * (EH * LAT / 2 + EH * LAT / 32 + LAT * (EH / 2 + ROW_GAP) + LAT * EH / 32) <= STAGING);
    const auto group = [](u8 *out, const u8 *in, int N, int kbs) { for (int r = 0; r < N; ++r) for (int k = 0; k < kbs; ++k) out[((std::size_t)(r / 32) * kbs + k) * 32 + (r & 1) * 16 + ((r & 31) >> 1)] = in[(std::size_t)r * kbs + k]; };
    (void)all;
    for (int g = 0; g < NE; g += G) {
      u8 *at[4]; std::size_t off = 0; for (int i = 0; i < 4; ++i) { at[i] = reinterpret_cast<u8 *>(staging) + off; off += G * size[i]; }
      ParallelFor(G, [&](int i) {
        const std::string e = l + "experts." + std::to_string(g + i) + ".";
        std::memcpy(at[0] + i * w1, f.Data(e + "w1.weight", w1), w1); group(at[1] + i * s1, reinterpret_cast<const u8 *>(f.Data(e + "w1.weight_scale", s1)), EH, LAT / 32);
        const auto *src = f.Data(e + "w2.weight", (std::size_t)LAT * EH / 2); for (int r = 0; r < LAT; ++r) std::memcpy(at[2] + i * w2 + r * st2, src + (std::size_t)r * EH / 2, EH / 2);
        group(at[3] + i * s2, reinterpret_cast<const u8 *>(f.Data(e + "w2.weight_scale", s2)), LAT, EH / 32);
      });
      for (int i = 0; i < 4; ++i) Check(hipMemcpyAsync(d[i] + g * size[i], at[i], G * size[i], hipMemcpyHostToDevice, q), "expert upload");
      Sync();
    }
    m.e1 = {d[0], d[1], EH, LAT, LAT / 2}; m.e2 = {d[2], d[3], LAT, EH, (int)st2};
  }
  Moe LoadMoe(const Files &f, const std::string &l) {
    Moe m; m.gate = Load(f, D, {{l + "gate", NE}, {l + "routed_expert_down_proj", LAT}}); m.bias = Upload<float>(f.Data(l + "router_biases", NE * 4), NE);
    m.up = Load(f, LAT, {{l + "routed_expert_up_proj", D, Upload<u16>(f.Bf16(l + "routed_expert_norm.weight", LAT), LAT)}});
    m.w1 = Load(f, D, {{l + "shared_experts.w1", 4096}}); m.w2 = Load(f, 4096, {{l + "shared_experts.w2", D}}); LoadExperts(f, l, m); return m;
  }
  Mqa LoadMqa(const Files &f, const std::string &a) {
    Mqa m; const std::string i = a + "indexer."; const auto w = f.Floats(i + "q_input_norm.weight", D), b = f.Floats(i + "q_input_norm.bias", D), m2 = f.Floats(i + "wq_b.weight", (std::size_t)IH * ID * D);
    std::vector<float> c1(IH * ID), c2(IH * ID); for (int r = 0; r < IH * ID; ++r) { double x = 0, y = 0; for (int k = 0; k < D; ++k) { x += (double)m2[(std::size_t)r * D + k] * w[k]; y += (double)m2[(std::size_t)r * D + k] * b[k]; } c1[r] = x; c2[r] = y; }
    m.c1 = Upload<float>(c1.data(), IH * ID); m.c2 = Upload<float>(c2.data(), IH * ID); m.kw = Upload<u16>(f.Bf16(i + "k_norm.weight", ID), ID); m.kb = Upload<u16>(f.Bf16(i + "k_norm.bias", ID), ID);
    m.proj = Load(f, D, {{a + "wq", QH * HD}, {a + "wk", HD}, {a + "wv", HD}, {i + "wk", ID}, {i + "weights_proj", IH}, {"", 32 - IH}, {i + "wq_b", IH * ID, Upload<u16>(f.Bf16(i + "q_input_norm.weight", D), D)}});
    m.out = Load(f, QH * HD, {{a + "wo", D}}); return m;
  }
  Gdp LoadGdp(const Files &f, const std::string &a) {
    Gdp g; g.proj = Load(f, D, {{a + "wq", GH * KD}, {a + "wk", GH * KD * HP}, {a + "wv", GH * VD * HP}, {a + "wo_gate", GOUT}, {a + "w_decay", GH}, {a + "w_beta", GH * HP}});
    g.out = Load(f, GOUT, {{a + "wo", D, Upload<u16>(f.Bf16(a + "o_norm.weight", GOUT), GOUT)}});
    std::vector<u16> c((std::size_t)QKV * 4); u16 *p = c.data(); for (const auto &[n, rows] : {std::pair{"q", GH * KD}, {"k", GH * KD * HP}, {"v", GH * VD * HP}}) { std::memcpy(p, f.Bf16(a + n + "_conv1d.weight", (std::size_t)rows * 4), (std::size_t)rows * 8); p += (std::size_t)rows * 4; }
    g.conv = Upload<u16>(c.data(), c.size()); g.a_log = Upload<float>(f.Floats(a + "decay.A_log", GH).data(), GH); g.dt_bias = Upload<float>(f.Floats(a + "decay.dt_bias", GH).data(), GH); return g;
  }
  Read LoadRead(const Files &f, const std::string &norm, const std::string &logit) {
    Read r{Upload<u16>(f.Bf16(norm, D), D), nullptr, {1.f, 0.f, 0.f}}; if (!logit.empty()) { const auto v = f.Floats(logit, 3); for (int i = 0; i < 3; ++i) r.mix[i] = 1.f / (1.f + std::exp(-v[i])); } return r;
  }
  Write LoadWrite(const Files &f, const std::string &c) {
    const auto keep = f.Floats(c + ".writer.discount.retention_logit", 3), gain = f.Floats(c + ".writer.write_logit", 3); Write w{};
    for (int i = 0; i < 3; ++i) { w.keep[i] = 1.f - .1f / (1.f + std::exp(keep[i])); w.gain[i] = 2.f / (1.f + std::exp(-gain[i])); } return w;
  }
  void LoadModel(const std::string &dir) {
    const Files f(dir); staging = Pinned<std::byte>(STAGING);
    const std::string_view pattern = kLayerPattern;
    for (int i = 0; i < (int)pattern.size(); ++i) {
      if (pattern[i] != 'M' && pattern[i] != '*') continue;
      const std::string l = "layers." + std::to_string(i) + "."; const char next = i + 1 < (int)pattern.size() ? pattern[i + 1] : ' '; Block b;
      if (pattern[i] == 'M') { b.gdp = gdp.size(); gdp.push_back(LoadGdp(f, l + "attention.")); } else { b.mqa = mqa.size(); mqa.push_back(LoadMqa(f, l + "attention.")); }
      b.attn = LoadWrite(f, l + "attention_connection"); b.mix = LoadRead(f, l + "attention_norm.weight", l + "attention_connection.reader.read_logit"); b.mix.out = A;
      if (next == 'E' || next == '-') {   // experts share their mixer's layer number, a dense layer has its own
        const std::string n = next == 'E' ? l : "layers." + std::to_string(i + 1) + "."; b.ffn = LoadWrite(f, n + "ffn_connection"); b.pre = LoadRead(f, n + "ffn_norm.weight", n + "ffn_connection.reader.read_logit"); b.pre.out = F;
        if (next == 'E') { b.shortcut = LoadRead(f, n + "shortcut_moe_pre_norm.weight", n + "shortcut_moe_reader.read_logit"); b.shortcut.out = B; b.moe = moe.size(); moe.push_back(LoadMoe(f, n)); }
        else { b.dense = true; b.w1 = Load(f, D, {{n + "ffn.ffn.w1", 12288}}); b.w2 = Load(f, 12288, {{n + "ffn.ffn.w2", D}}); }
      }
      blocks.push_back(b);
    }
    if (blocks.size() != NBLOCKS || gdp.size() != NGDP || mqa.size() != NMQA) throw std::runtime_error("nemochonk: unexpected layer pattern");
    readout = LoadRead(f, "norm.weight", "wide_residual_readout.read_logit"); head = Load(f, D, {{"output", VOCAB}});
    { const int stride = D / 2 + ROW_GAP; u8 *w = Device<u8>((std::size_t)VOCAB * stride); u16 *sc = Device<u16>((std::size_t)VOCAB / 32 * D);
      k_requant4<<<dim3(VOCAB, D / 256), 256, 0, q>>>(head, w, sc, stride); Sync(); head4 = {w, sc, VOCAB, D, stride}; }
    const std::string l = "mtp_layers.0."; mqa.push_back(LoadMqa(f, l + "attention.")); moe.push_back(LoadMoe(f, l)); eagle = Load(f, 2 * D, {{"mtp_linear", D}});
    we = Upload<u16>(f.Bf16("mtp_norm_e.weight", D), D); wh = Upload<u16>(f.Bf16("mtp_norm_h.weight", D), D);
    mtp_mix = LoadRead(f, l + "attention_norm.weight", ""); mtp_mix.out = A; mtp_shortcut = LoadRead(f, l + "shortcut_moe_pre_norm.weight", ""); mtp_shortcut.out = B;
    mtp_pre = LoadRead(f, l + "ffn_norm.weight", ""); mtp_pre.out = F; mtp_out = LoadRead(f, "mtp_norm.weight", ""); mtp_out.out = MH;
    embed = Upload<u16>(f.Bf16("tok_embeddings.weight", (std::size_t)VOCAB * D), (std::size_t)VOCAB * D);
    if (const char *v = std::getenv("NEMOCHONK_VISION"); f.Has("vision_encoder.patch_conv.weight") && !(v && std::string_view(v) == "0"))
      vision = std::make_unique<VisionEncoder>([&](const std::string &name, std::size_t n) { return f.Data(name, n); }, q);
    Check(hipHostFree(staging), "free"); std::erase(pinned, static_cast<void *>(staging)); staging = nullptr;
  }
  void Scratch() {
    const std::size_t C = chunk, pairs = C * TOPK, places = pairs + NE * 15, sub = std::min<std::size_t>(C, SUB);
    S = Device<float>(C * 3 * D); A = Device<u16>(C * D); B = Device<u16>(C * D); F = Device<u16>(C * D); U0 = Device<u16>(C * D); U1 = Device<u16>(C * D); H = Device<u16>((C + 1) * D); MH = Device<u16>(C * D);
    G = Device<u16>(C * GIN); G32 = Device<float>(C * PN); O = Device<u16>(C * GOUT); W = Device<u16>(C * 12288); M = Device<u16>(C * 2 * D); AO = Device<float>(C * QH * HD);
    qx = Device<u8>(C * 12288); qs = Device<float>(C * 12288 / 32); h8 = Device<u8>(std::max(places * EH, (std::size_t)BROWS * TOPK * EH * 4)); hs = Device<float>(places * EH / 32); y = Device<float>(pairs * LAT); r = Device<float>(C * LAT); wt = Device<float>(pairs); ids = Device<int>(pairs);
    gcount = Device<int>(NE); gstart = Device<int>(NE); glist = Device<int>(places); gblocks = Device<int4>(NE + pairs / 16 + 1); gn = Device<int>(1);
    qi = Device<u8>(C * IH * ID); qw = Device<float>(C * IH); scores = Device<float>(sub * ctx); idx = Device<int>(sub * SEL); cnt = Device<int>(sub); probs = Device<float>(std::max(sub * SEL * QH, (std::size_t)MAXROWS * MAX_SPLITS * PART));
    logits = Device<float>((std::size_t)BROWS * VOCAB); host_logits = Pinned<float>((std::size_t)BROWS * VOCAB); pid = Pinned<int>(C + MAXROWS); vid = Pinned<int>(MAXROWS);
    HB = Device<u16>((std::size_t)BROWS * D); bv = Pinned<int>(BROWS); bid = Pinned<int>(BROWS); bid2 = Device<int>(BROWS);
    erows = Pinned<u16>((C + MAXROWS) * D); euse = Pinned<u8>(C + MAXROWS);
  }

  // ---- Forward ----
  // `small` (batched decode) keeps the exact small-batch kernels up to BROWS rows, so a session's numbers don't depend on the batch.
  template <int F32, int NORM, int ACT> void Mat(const Lin &m, const void *x, int xs, void *out, int os, bool out32, int T, bool small = false) {
    const int g = m.N / 32;
    const auto vec = [&]<int B>() { k_matvec<B, F32, NORM, ACT><<<g, 256, 0, q>>>(x, xs, m, out, os, out32, T, EPS); };
    if (T <= MAXROWS || (small && T <= BROWS)) switch (T) {
      case 1: return vec.template operator()<1>();
      case 2: return vec.template operator()<2>();
      case 3: return vec.template operator()<3>();
      case 4: return vec.template operator()<4>();
      case 5: case 6: return vec.template operator()<6>();
      case 7: case 8: return vec.template operator()<8>();
      default: return vec.template operator()<BROWS>();
    }
    k_quant<F32><<<T, 256, 0, q>>>(x, xs, m.K, qx, qs, 0, NORM, EPS);
    k_gemm<ACT><<<dim3((m.N + GBM - 1) / GBM, (T + GBN - 1) / GBN), 256, 0, q>>>(qx, qs, m, out, os, out32, T);
  }
  static Lin Rows(Lin m, int first, int n) { m.w += (i64)first * m.stride; m.sc += (i64)first * m.K / 32; m.N = n; return m; }   // first: a multiple of 32
  void Residual(const u16 *u0, const u16 *u1, const Write &w, const Read &a, const Read &b, int T) { k_residual<<<T, 256, 0, q>>>(S, u0, u1, w, a, b, EPS); Mark("residual"); }

  // A session's part of a pass: its T tokens at positions p0.. are rows row0.. of the pass's T tokens.
  struct Seg { Session *s; int row0, T, p0; };
  struct Cache { u16 *kv; u8 *ik; float *is; };
  static Cache CacheOf(Session &s, int i) {   // i == NMQA: the drafter's, whose row p is for token p with the hidden state of p - 1
    return i < NMQA ? Cache{s.kv[i], s.ik[i], s.is[i]} : Cache{s.kv[NMQA] + 2 * HD, s.ik[NMQA] + ID, s.is[NMQA] + 1};
  }

  void RunGdp(const Gdp &g, int i, std::span<const Seg> segs, int T, bool small) {
    Mat<0, 0, 0>(g.proj, A, D, G, GIN, false, T, small); Mark("gdp in");
    GdpSegs gs{}; for (std::size_t j = 0; j < segs.size(); ++j) { Session &s = *segs[j].s; gs.s[j] = {s.ring + (std::size_t)i * RING * QKV, s.gdp + (std::size_t)i * SLOTS * GH * VD * KD, segs[j].row0, segs[j].T, segs[j].p0}; }
    k_gdp<<<dim3(GH, segs.size()), 256, 0, q>>>(G, g.conv, gs, g.a_log, g.dt_bias, O, EPS); Mark("gdp scan");
    Mat<0, 0, 0>(g.out, O, GOUT, U0, D, false, T, small); Mark("gdp out");
  }
  void StoreKeys(const Mqa &a, Cache c, int row0, int T, int p0, bool queries) {
    k_mqa_store<<<T, 256, 0, q>>>(G32 + (i64)row0 * PN, A + (i64)row0 * D, a.kw, a.kb, a.c1, a.c2, c.kv, c.ik, c.is, qi + (i64)row0 * IH * ID, qw + row0 * IH, p0, queries, INDEXER_EPS);
  }
  void RunMqa(const Mqa &a, int layer, std::span<const Seg> segs, int T, bool small) {
    bool any = false; for (const Seg &g : segs) any = any || g.p0 + g.T > SEL;
    Mat<0, 0, 0>(any ? a.proj : Rows(a.proj, 0, PIQ), A, D, G32, PN, true, T, small);
    for (const Seg &g : segs) StoreKeys(a, CacheOf(*g.s, layer), g.row0, g.T, g.p0, g.p0 + g.T > SEL);
    Mark("mqa in");
    for (const Seg &g : segs) {
      const Cache c = CacheOf(*g.s, layer); const bool select = g.p0 + g.T > SEL;
      for (int o = 0; o < g.T; o += SUB) {
        const int n = std::min(SUB, g.T - o), p = g.p0 + o, keys = p + n; const i64 r = g.row0 + o;
        if (select) { k_mqa_score<<<dim3((keys + KEYS - 1) / KEYS, (n + 3) / 4), 256, 0, q>>>(c.ik, c.is, qi + r * IH * ID, qw + r * IH, scores, keys, p, n); Mark("mqa score"); k_mqa_pick<<<n, PICK, 0, q>>>(scores, keys, p, idx, cnt); Mark("mqa pick"); }
        if (n <= MAXROWS) {   // probs holds the partials: MAXROWS * MAX_SPLITS * PART floats
          k_mqa_part<<<dim3((std::min(SEL, keys) + SPLIT - 1) / SPLIT, n), 256, 0, q>>>(G32 + r * PN, c.kv, select ? idx : nullptr, select ? cnt : nullptr, p, probs);
          k_mqa_merge<<<n, 256, 0, q>>>(probs, select ? cnt : nullptr, p, AO + r * QH * HD); Mark("mqa attend");
        } else { k_mqa_attend<<<n, 256, 0, q>>>(G32 + r * PN, c.kv, select ? idx : nullptr, select ? cnt : nullptr, p, probs, AO + r * QH * HD); Mark("mqa attend"); }
      }
    }
    Mat<1, 0, 0>(a.out, AO, QH * HD, U0, D, false, T, small); Mark("mqa out");
  }
  void RunMoe(const Moe &m, int T, bool small) {   // routed experts read B and give U0, shared ones read F and give U1
    const int pairs = T * TOPK, GN = NE + LAT; float *lat = G32 + NE;
    Mat<0, 0, 0>(m.gate, B, D, G32, GN, true, T, small); k_route<<<T, 256, 0, q>>>(G32, GN, m.bias, ids, wt); Mark("route");
    if (T <= MAXROWS || small) { float *h = reinterpret_cast<float *>(h8); k_expert<1><<<dim3(EH / 32, pairs), 256, 0, q>>>(lat, GN, ids, m.e1, h); Mark("experts 1"); k_expert<0><<<dim3(LAT / 32, pairs), 256, 0, q>>>(h, EH, ids, m.e2, y); Mark("experts 2"); }
    else {
      const int places = pairs + NE * 15, nb = std::min(NE + pairs / (16 * TILES), pairs); Check(hipMemsetAsync(gcount, 0, NE * 4, q), "memset"); Check(hipMemsetAsync(glist, 0xff, places * 4, q), "memset");
      k_group_count<<<(pairs + 255) / 256, 256, 0, q>>>(ids, pairs, gcount); k_group_plan<<<1, 32, 0, q>>>(gcount, gstart, gblocks, gn); k_group_place<<<(pairs + 255) / 256, 256, 0, q>>>(ids, pairs, gstart, glist);
      k_quant<1><<<T, 256, 0, q>>>(lat, GN, LAT, qx, qs, 1, 0, EPS); Mark("experts group");
      k_expert_tiles<1><<<dim3(EH / EBM, nb), 256, 0, q>>>(qx, qs, glist, gblocks, gn, m.e1, h8, hs); Mark("experts 1"); k_expert_tiles<0><<<dim3(LAT / EBM, nb), 256, 0, q>>>(h8, hs, glist, gblocks, gn, m.e2, y, nullptr); Mark("experts 2");
    }
    k_expert_sum<<<dim3(LAT / 256, T), 256, 0, q>>>(y, wt, r); Mat<1, 1, 0>(m.up, r, LAT, U0, D, false, T, small); Mark("experts out");
    Mat<0, 0, 1>(m.w1, F, D, W, EH, false, T, small); Mat<0, 0, 0>(m.w2, W, EH, U1, D, false, T, small); Mark("shared experts");
  }
  // The T tokens of `segs`: hidden states (after the final norm) to `hidden`.
  void Run(std::span<const Seg> segs, const int *tokens, int T, u16 *hidden, const u16 *er, const u8 *eu, bool small) {
    const Read none{}; const Write keep{}; readout.out = hidden; last = std::chrono::steady_clock::now();
    k_embed<<<T, 256, 0, q>>>(embed, tokens, er, eu, S); Mark("embed"); Residual(nullptr, nullptr, keep, blocks[0].mix, blocks[0].shortcut, T);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      const Block &b = blocks[i]; const Read &a = i + 1 < blocks.size() ? blocks[i + 1].mix : readout, &c = i + 1 < blocks.size() ? blocks[i + 1].shortcut : none;
      if (b.gdp >= 0) RunGdp(gdp[b.gdp], b.gdp, segs, T, small); else RunMqa(mqa[b.mqa], b.mqa, segs, T, small);
      if (!b.dense && b.moe < 0) { Residual(U0, nullptr, b.attn, a, c, T); continue; }
      Residual(U0, nullptr, b.attn, b.pre, none, T);
      if (b.dense) { Mat<0, 0, 1>(b.w1, F, D, W, 12288, false, T, small); Mat<0, 0, 0>(b.w2, W, 12288, U0, D, false, T, small); Mark("dense"); Residual(U0, nullptr, b.ffn, a, c, T); }
      else { RunMoe(moe[b.moe], T, small); Residual(U0, U1, b.ffn, a, c, T); }
    }
  }
  // T tokens of one session at p0.
  void Run(Session &s, const int *tokens, int T, int p0, u16 *hidden, const u16 *er = nullptr, const u8 *eu = nullptr) {
    const Seg seg{&s, 0, T, p0}; Run({&seg, 1}, tokens, T, hidden, er, eu, false);
  }
  // The drafter's input rows: normed token embeddings with the normed hidden states h (row t: the state before token t).
  void DraftIn(const int *tokens, int T, const u16 *h, const u16 *er, const u8 *eu, bool small) {
    const Write set{{0, 0, 0}, {1, 0, 0}};
    k_mtp_in<<<T, 256, 0, q>>>(embed, tokens, er, eu, h, we, wh, M, EPS); Mat<0, 0, 0>(eagle, M, 2 * D, U0, D, false, T, small); k_residual<<<T, 256, 0, q>>>(S, U0, nullptr, set, mtp_mix, mtp_shortcut, EPS); Mark("draft in");
  }
  // The rest of the drafter: stores its keys and gives the hidden states MH.
  void DraftRest(std::span<const Seg> segs, int T, bool small) {
    const Read none{}; const Write add{{1, 1, 1}, {1, 0, 0}};
    RunMqa(mqa[NMQA], NMQA, segs, T, small); Residual(U0, nullptr, add, mtp_pre, none, T); RunMoe(moe.back(), T, small); Residual(U0, U1, add, mtp_out, none, T);
  }
  // The drafter on tokens at positions first..first + n - 1, h: the hidden state of position first - 1. Stores its keys; with `draft`
  // also gives the hidden states MH and writes the most likely next token.
  void Drafter(Session &s, const int *tokens, int n, int first, const u16 *h, int *draft, const u16 *er = nullptr, const u8 *eu = nullptr) {
    const int p0 = first - 1; DraftIn(tokens, n, h, er, eu, false);
    if (!draft) { const Mqa &a = mqa[NMQA]; Mat<0, 0, 0>(Rows(a.proj, PK, PIW - PK), A, D, G32 + PK, PN, true, n); StoreKeys(a, CacheOf(s, NMQA), 0, n, p0, false); Mark("draft keys"); return; }
    const Seg seg{&s, 0, n, p0}; DraftRest({&seg, 1}, n, false);
    k_matvec4<1><<<VOCAB / 32, 256, 0, q>>>(MH + (i64)(n - 1) * D, D, head4, logits, 1); k_argmax<<<1, 256, 0, q>>>(logits, draft); Mark("draft head");
  }
  // Drafts for several sessions: the last row of each segment proposes a token, written to *out.p[j]. h: one row per token.
  void DraftBatch(std::span<const Seg> segs, const int *tokens, int T, const u16 *h, const IdOut &out) {
    DraftIn(tokens, T, h, nullptr, nullptr, true); DraftRest(segs, T, true);
    RowCopy last{}; for (std::size_t j = 0; j < segs.size(); ++j) { last.src[j] = MH + (i64)(segs[j].row0 + segs[j].T - 1) * D; last.dst[j] = HB + (i64)j * D; }
    const int n = segs.size(); k_copy_rows<<<n, 256, 0, q>>>(last);
    switch (n) {
      case 1: k_matvec4<1><<<VOCAB / 32, 256, 0, q>>>(HB, D, head4, logits, n); break;
      case 2: k_matvec4<2><<<VOCAB / 32, 256, 0, q>>>(HB, D, head4, logits, n); break;
      case 3: k_matvec4<3><<<VOCAB / 32, 256, 0, q>>>(HB, D, head4, logits, n); break;
      default: k_matvec4<BATCH><<<VOCAB / 32, 256, 0, q>>>(HB, D, head4, logits, n);
    }
    k_argmax_rows<<<n, 256, 0, q>>>(logits, out); Mark("draft head");
  }
  void Head(const u16 *hidden, int n, Logits *out, bool small = false) {
    Mat<0, 0, 0>(head, hidden, D, logits, VOCAB, true, n, small); Check(hipMemcpyAsync(host_logits, logits, (std::size_t)n * VOCAB * 4, hipMemcpyDeviceToHost, q), "logits"); Sync(); Mark("head");
    if (out) out->assign(host_logits, host_logits + (std::size_t)n * VOCAB);
  }
  const u16 *HiddenAt(const Session &s, int p) const { return s.hid + (i64)(p - s.hid_base) * D; }
};

Engine::Engine(const std::string &dir, int context, int chunk) : impl_(std::make_unique<Impl>()) {
  auto &m = *impl_; m.ctx = (context + KEYS - 1) / KEYS * KEYS; m.chunk = std::max(chunk, BROWS + 1); Check(hipStreamCreate(&m.q), "stream");
  m.Scratch(); const std::size_t scratch = m.bytes; m.LoadModel(dir); m.weights = m.bytes - scratch;
}
Engine::~Engine() {
  auto &m = *impl_; if (m.q) { (void)hipStreamSynchronize(m.q); (void)hipStreamDestroy(m.q); }
  for (void *p : m.device) (void)hipFree(p); for (void *p : m.pinned) (void)hipHostFree(p);
  for (const auto &[k, v] : m.times) std::fprintf(stderr, "nemochonk: %-16s %9.2f ms %6d calls\n", k.c_str(), v.first, v.second);
}
int Engine::context() const { return impl_->ctx; }
int Engine::chunk() const { return impl_->chunk; }
int Engine::vocab() const { return VOCAB; }
std::size_t Engine::weight_bytes() const { return impl_->weights + (impl_->vision ? impl_->vision->weight_bytes() : 0); }
bool Engine::vision() const { return impl_->vision != nullptr; }
void Engine::EncodeImage(const VisionImage &image, std::vector<std::uint16_t> *rows) {
  if (!impl_->vision) throw std::invalid_argument("nemochonk: the model was loaded without its vision encoder");
  impl_->vision->Encode(image, rows);
}
std::size_t Engine::scratch_bytes() const { return impl_->bytes - impl_->weights; }

namespace {
constexpr std::size_t GdpBytes = (std::size_t)GH * VD * KD * 4, RingBytes = (std::size_t)NGDP * RING * QKV * 2;
}
std::size_t Engine::session_bytes() const { return (std::size_t)(impl_->ctx + 1) * (2 * HD * 2 + ID + 4) * (NMQA + 1) + NGDP * SLOTS * GdpBytes + RingBytes + MAXROWS * D * 2; }
Session *Engine::Create() {
  auto s = std::make_unique<Session>(); const auto get = [](auto *&p, std::size_t n) { void *v{}; Check(hipMalloc(&v, n * sizeof(*p)), "session memory"); p = static_cast<std::remove_reference_t<decltype(p)>>(v); }; const std::size_t rows = impl_->ctx + 1;
  for (int i = 0; i <= NMQA; ++i) { get(s->kv[i], rows * 2 * HD); get(s->ik[i], rows * ID); get(s->is[i], rows); }
  get(s->gdp, NGDP * SLOTS * GdpBytes / 4); get(s->ring, RingBytes / 2); get(s->hid, (std::size_t)MAXROWS * D); return s.release();
}
void Engine::Destroy(Session *s) {
  if (!s) return; (void)hipStreamSynchronize(impl_->q); for (int i = 0; i <= NMQA; ++i) { (void)hipFree(s->kv[i]); (void)hipFree(s->ik[i]); (void)hipFree(s->is[i]); }
  (void)hipFree(s->gdp); (void)hipFree(s->ring); (void)hipFree(s->hid); delete s;
}
void Engine::Reset(Session *s) const { s->pos = s->hid_base = s->mtp_pos = 0; s->tail.clear(); s->drafted.clear(); }
int Engine::Position(const Session *s) const { return s->pos; }

void Engine::Append(Session *s, std::span<const std::int32_t> tokens, Logits *logits, const std::function<void(int, const float *)> &each, const Inputs *inputs) {
  auto &m = *impl_; const int T = tokens.size(), P = s->pos; const std::size_t tail = s->tail.size();
  if (T < 1 || T > m.chunk || P + T > m.ctx) throw std::invalid_argument("nemochonk: bad token count");
  int *ids = m.pid + tail; std::copy(s->tail.begin(), s->tail.end(), m.pid); std::copy(tokens.begin(), tokens.end(), ids);
  const u16 *er = nullptr; const u8 *eu = nullptr;   // this Append's image inputs, at the tokens' offset in pid
  if (inputs) {
    er = m.erows + tail * D; eu = m.euse + tail; std::copy(inputs->use, inputs->use + T, m.euse + tail);
    for (int t = 0; t < T; ++t) if (inputs->use[t]) std::copy(inputs->rows + (std::size_t)t * D, inputs->rows + (std::size_t)(t + 1) * D, m.erows + (tail + t) * D);
  }
  if (tail) m.Drafter(*s, m.pid, tail, s->mtp_pos, m.HiddenAt(*s, s->mtp_pos - 1), nullptr);
  if (P > 0) Check(hipMemcpyDtoDAsync(m.H, const_cast<u16 *>(m.HiddenAt(*s, P - 1)), D * 2, m.q), "copy");
  m.Run(*s, ids, T, P, m.H + D, er, eu);
  const int first = std::max(P, 1), n = P + T - first;
  if (n > 0) m.Drafter(*s, ids + (first - P), n, first, m.H + (i64)(first - P) * D, nullptr, er ? er + (i64)(first - P) * D : nullptr, eu ? eu + (first - P) : nullptr);
  Check(hipMemcpyDtoDAsync(s->hid, m.H + (i64)T * D, D * 2, m.q), "copy");
  s->pos = s->mtp_pos = P + T; s->hid_base = P + T - 1; s->tail.clear();
  if (each) for (int i = 0; i < T; i += MAXROWS) { const int k = std::min(MAXROWS, T - i); m.Head(m.H + (i64)(i + 1) * D, k, nullptr); for (int j = 0; j < k; ++j) each(i + j, m.host_logits + (std::size_t)j * VOCAB); }
  if (logits) m.Head(m.H + (i64)T * D, 1, logits); else m.Sync();
}
std::vector<std::int32_t> Engine::Verify(Session *s, std::int32_t pending, int drafts, Logits *logits) {
  auto &m = *impl_; const int P = s->pos;
  if (P < 1 || drafts < 1 || drafts > kMaxDrafts || P + 1 + drafts > m.ctx) throw std::invalid_argument("nemochonk: bad draft count");
  m.last = std::chrono::steady_clock::now(); std::copy(s->tail.begin(), s->tail.end(), m.pid); m.pid[s->tail.size()] = pending; m.vid[0] = pending; const int n = s->tail.size() + 1;
  m.Drafter(*s, m.pid, n, s->mtp_pos, m.HiddenAt(*s, s->mtp_pos - 1), m.vid + 1);
  for (int i = 2; i <= drafts; ++i) m.Drafter(*s, m.vid + i - 1, 1, P + i - 1, m.MH + (i == 2 ? (i64)(n - 1) * D : 0), m.vid + i);
  m.Run(*s, m.vid, drafts + 1, P, s->hid); s->hid_base = P; m.Head(s->hid, drafts + 1, logits);
  s->drafted.assign(m.vid + 1, m.vid + 1 + drafts); return s->drafted;
}
void Engine::VerifyBatch(std::span<const Verification> v, Logits *logits) {
  auto &m = *impl_; using Seg = Impl::Seg; const int count = v.size(); int rows = 0;
  if (count < 1 || count > kMaxBatch) throw std::invalid_argument("nemochonk: bad batch size");
  std::vector<int> at(count);   // a session's first row in the model's pass
  for (int b = 0; b < count; ++b) {
    const Verification &x = v[b]; const int P = x.session->pos;
    if (P < 1 || x.drafts < 1 || x.drafts > kMaxDrafts || P + 1 + x.drafts > m.ctx || !x.drafted) throw std::invalid_argument("nemochonk: bad draft count");
    for (int c = 0; c < b; ++c) if (v[c].session == x.session) throw std::invalid_argument("nemochonk: a session twice in a batch");
    at[b] = rows; rows += 1 + x.drafts;
  }
  if (rows > BROWS) throw std::invalid_argument("nemochonk: too many rows in a batch");
  m.last = std::chrono::steady_clock::now();
  // The drafter catches up on each session's accepted drafts and proposes the token after `pending`.
  std::vector<Seg> segs; RowCopy h{}; IdOut out{}; std::vector<int> last(count); int n = 0;
  for (int b = 0; b < count; ++b) {
    Session &s = *v[b].session; const int k = s.tail.size() + 1;
    if (n + k > BROWS) throw std::invalid_argument("nemochonk: too many rows in a batch");
    std::copy(s.tail.begin(), s.tail.end(), m.bid + n); m.bid[n + k - 1] = v[b].pending; m.bv[at[b]] = v[b].pending;
    for (int t = 0; t < k; ++t) { h.src[n + t] = m.HiddenAt(s, s.mtp_pos - 1 + t); h.dst[n + t] = m.HB + (i64)(n + t) * D; }
    segs.push_back({&s, n, k, s.mtp_pos - 1}); out.p[b] = m.bv + at[b] + 1; last[b] = n + k - 1; n += k;
  }
  k_copy_rows<<<n, 256, 0, m.q>>>(h); m.DraftBatch(segs, m.bid, n, m.HB, out);
  // Each further draft: one row a session that wants it, after its last draft and from the drafter's state there.
  for (int i = 2; i <= kMaxDrafts; ++i) {
    segs.clear(); h = {}; out = {}; IdSrc ids{}; std::vector<int> row(count, -1); n = 0;
    for (int b = 0; b < count; ++b) {
      if (v[b].drafts < i) continue;
      Session &s = *v[b].session; ids.p[n] = m.bv + at[b] + i - 1; h.src[n] = m.MH + (i64)last[b] * D; h.dst[n] = m.HB + (i64)n * D;
      segs.push_back({&s, n, 1, s.pos + i - 2}); out.p[n] = m.bv + at[b] + i; row[b] = n++;
    }
    if (!n) break;
    k_take_ids<<<1, 32, 0, m.q>>>(ids, m.bid2, n); k_copy_rows<<<n, 256, 0, m.q>>>(h); m.DraftBatch(segs, m.bid2, n, m.HB, out);
    for (int b = 0; b < count; ++b) if (row[b] >= 0) last[b] = row[b];
  }
  // The model on every session's pending token and drafts.
  segs.clear(); h = {};
  for (int b = 0; b < count; ++b) {
    Session &s = *v[b].session; segs.push_back({&s, at[b], 1 + v[b].drafts, s.pos});
    for (int t = 0; t <= v[b].drafts; ++t) { h.src[at[b] + t] = m.H + (i64)(at[b] + t) * D; h.dst[at[b] + t] = s.hid + (i64)t * D; }
  }
  m.Run(segs, m.bv, rows, m.H, nullptr, nullptr, true); k_copy_rows<<<rows, 256, 0, m.q>>>(h); m.Head(m.H, rows, logits, true);
  for (int b = 0; b < count; ++b) {
    Session &s = *v[b].session; s.hid_base = s.pos;
    s.drafted.assign(m.bv + at[b] + 1, m.bv + at[b] + 1 + v[b].drafts); *v[b].drafted = s.drafted;
  }
}
void Engine::Commit(Session *s, int accepted) { s->tail.assign(s->drafted.begin(), s->drafted.begin() + accepted); s->mtp_pos = s->pos + 1; s->pos += 1 + accepted; s->drafted.clear(); }

std::vector<Memory> Engine::Rows(Session *s) const { std::vector<Memory> v; for (int i = 0; i <= NMQA; ++i) { v.push_back({s->kv[i], 2 * HD * 2}); v.push_back({s->ik[i], ID}); v.push_back({s->is[i], 4}); } return v; }
std::vector<Memory> Engine::StateAt(Session *s, int p) const {
  std::vector<Memory> v; for (int i = 0; i < NGDP; ++i) v.push_back({reinterpret_cast<std::byte *>(s->gdp) + ((std::size_t)i * SLOTS + p % SLOTS) * GdpBytes, GdpBytes});
  v.push_back({s->ring, RingBytes}); v.push_back({s->hid + (i64)(s->pos == p ? p - 1 - s->hid_base : 0) * D, D * 2}); return v;
}
void Engine::Restore(Session *s, int p) const { s->pos = s->mtp_pos = p; s->hid_base = p - 1; s->tail.clear(); s->drafted.clear(); }

}  // namespace gufo::models::nemochonk
