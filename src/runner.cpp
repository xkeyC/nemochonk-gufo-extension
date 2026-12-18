// The gufo runner of NemoChonk. The prompt-cache adapter follows the MiMo-V2.6-Flash extension's (MIT, third_party/mimo_v26/LICENSE).
#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "text.hpp"
#include "vision.hpp"
#include "../third_party/inkling2/json.hpp"

namespace gufo::models::nemochonk {
namespace {

using cache::Rows;
using cache::TransferResult;

constexpr std::string_view kModelId = "NemoChonk-Nano-95B-A7B", kStateAbi = "nemochonk-state-v1";
// Bumped whenever the vision encoder's numbers change: cached states hold image tokens' effects.
constexpr std::string_view kVisionAbi = "pixtral-fp16-v1";
constexpr std::uint32_t kDefaultContext = 32768;
constexpr int kChunk = 2048;   // prompt tokens per pass

void Check(hipError_t result) {
  if (result != hipSuccess) throw std::runtime_error(std::string("nemochonk: ") + hipGetErrorString(result));
}
void Log(std::string_view message) { std::fprintf(stderr, "nemochonk: %.*s\n", static_cast<int>(message.size()), message.data()); }

// Cache components: the attention layers' rows of a position; the recurrent state, its convolution inputs and the last hidden
// state, which belong to the frontier; the frontier's logits.
constexpr Rows kChunkRows = 256;
constexpr cache::ComponentId kRowsId{1}, kStateId{2}, kLogitsId{3};
// Pinned RAM-cache backing: payloads take whole 64 KiB pages with per-page metadata, and a tenth of the budget beyond a fixed
// reserve is left to the cache's other memory.
constexpr std::size_t kBackingPage = 65536, kBackingBlockMetadata = 1024,
                      kBackingHeader = 4096, kBackingReserve = 4ULL << 20;
constexpr std::size_t kBatchTransferStreams = 16;

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;
bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier)
      return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

// ---- Images ----
// One decoded and preprocessed image, shared by every prompt that shows it; its embeddings are computed on first use.
struct ImageEntry {
  VisionImage image;
  std::mutex mutex;
  std::vector<std::uint16_t> rows;   // image.embeddings() x Engine::kDim bf16, once encoded
  bool encoded{false};
};
// The images of a prompt and where their spans start. The cache identity of a prefix lists the images it holds, so a cached
// state is reused only for the same images at the same places.
struct ImageContext final : ext::TextPromptContext {
  struct Placed { std::size_t offset; std::shared_ptr<ImageEntry> entry; };
  std::vector<Placed> images;
  void Seal() {
    std::vector<std::uint8_t> id;
    const auto put = [&](std::uint64_t v) { for (int b = 0; b < 8; ++b) id.push_back(static_cast<std::uint8_t>(v >> (8 * b))); };
    for (const auto &p : images) {
      cache_prefixes.push_back({p.offset, id});   // a prefix that ends before this image holds only the ones before it
      put(p.offset); put(static_cast<std::uint64_t>(p.entry->image.rows)); put(static_cast<std::uint64_t>(p.entry->image.cols));
      id.insert(id.end(), p.entry->image.sha256.begin(), p.entry->image.sha256.end());
    }
    cache_identity = std::move(id);
  }
};

class Adapter;

class Slot final : public cache::Slot {
public:
  Slot(Adapter& adapter, cache::MutationGuard& guard);
  ~Slot() override;
  bool IsValid() const noexcept override { return !restoring && !failed; }

  struct Job {
    Slot* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;
    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed)
          owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };
  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  // Runs before an evaluation writes positions [first, end).
  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending)
      throw std::logic_error("NemoChonk slot is not ready for mutation");
    if (first < end)
      guard.BeforeOverwrite(kRowsId, first, end);
  }
  void BeforeRelease() noexcept;

  Adapter& adapter;
  cache::MutationGuard& guard;
  Session* session;
  std::size_t position{0};
  std::vector<float> logits;
  std::optional<std::int32_t> pending_token;   // emitted, not evaluated yet
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
  std::shared_ptr<const ImageContext> images;   // the bound request's, if it has any
};

class Adapter final : public cache::Adapter {
public:
  Adapter(Engine& engine, cache::Identity identity) : engine_(engine), context_(engine.context()), identity_(std::move(identity)) {
    Session* probe = engine_.Create();   // the layout is the same for every session
    std::size_t row = 0;
    for (const auto& m : engine_.Rows(probe)) row += m.bytes;
    for (const auto& m : engine_.StateAt(probe, 0)) state_bytes_ += m.bytes;
    engine_.Destroy(probe);
    descriptors_ = {
        {.id = kRowsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = row,
         .rows_per_chunk = kChunkRows},
        {.id = kStateId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = state_bytes_},
        {.id = kLogitsId,
         .layout_version = 1,
         .kind = cache::ComponentKind::kPrivateState,
         .state_bytes = engine_.vocab() * sizeof(float)},
    };
  }

  std::vector<cache::BackingClass> BackingPlan(std::size_t ram) const override {
    const auto budget = ram > kBackingReserve ? (ram - kBackingReserve) / 10 * 9 : 0;
    const auto blocks = budget > kBackingHeader
                            ? (budget - kBackingHeader) / (kBackingPage + kBackingBlockMetadata)
                            : 0;
    if (!blocks)
      return {};
    return {{kBackingPage, blocks, kBackingHeader + blocks * kBackingBlockMetadata}};
  }
  cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }
  std::span<const cache::ComponentDescriptor> Components() const override { return descriptors_; }
  cache::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<cache::Slot> CreateSlot(cache::MutationGuard& guard) override {
    return std::make_unique<Slot>(*this, guard);
  }
  std::vector<cache::ComponentPosition> Positions(const cache::Slot& slot) const override {
    const auto& state = As(slot);
    if (!state.IsValid())
      throw std::logic_error("cannot query an invalid NemoChonk slot");
    return PositionsAt(state.position);
  }
  std::vector<Rows> PlanPrefill(const cache::Slot& slot, Rows first, Rows end) const override {
    const auto& state = As(slot);
    if (!state.IsValid() || first > end || end > context_)
      throw std::invalid_argument("invalid NemoChonk prefill plan");
    const Rows batch = static_cast<Rows>(engine_.chunk());
    std::vector<Rows> result;
    while (first < end) {
      first += std::min(end - first, batch);
      result.push_back(first);
    }
    return result;
  }
  void BeginRestore(cache::Slot& slot, std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (state.restoring || state.failed || state.pending)
      throw std::logic_error("reset failed restores and settle transfers before BeginRestore");
    if (positions.size() != descriptors_.size())
      throw std::invalid_argument("incomplete NemoChonk restore positions");
    std::vector<cache::ComponentPosition> ordered;
    for (const auto& d : descriptors_) {
      if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
        throw std::invalid_argument("missing or duplicate NemoChonk frontier");
      ordered.push_back(*std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
    }
    const auto n = ordered.front().valid_rows;
    // A frontier at the context end leaves no row to decode: refused, as
    // deepseek41flash's adapter does; the host then prefills instead.
    if (n >= context_)
      throw std::invalid_argument("NemoChonk restore frontier at the context end");
    if (!n || ordered != PositionsAt(n))
      throw std::invalid_argument("inconsistent NemoChonk component frontiers");
    state.guard.BeforeOverwrite(kRowsId, 0, context_);
    state.expected = std::move(ordered);
    state.coverage.assign(descriptors_.size(), {});
    state.logits.assign(static_cast<std::size_t>(engine_.vocab()), 0.0f);
    state.pending_token.reset();
    engine_.Reset(state.session);
    state.restoring = true;
  }
  cache::Completion CapturePrivate(const cache::Slot& slot, cache::ComponentId id,
                                   std::span<std::byte> bytes, cache::Stream& stream) override {
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion CapturePrivatePiece(const cache::Slot& slot, cache::ComponentId id,
                                        std::size_t offset, std::span<std::byte> bytes,
                                        cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid() || state.position == 0 || state.logits.size() != static_cast<std::size_t>(engine_.vocab()))
      throw std::logic_error("cannot capture an empty or invalid NemoChonk slot");
    CheckPiece(id, offset, bytes.size());
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (id == kLogitsId) {
        std::memcpy(bytes.data(), reinterpret_cast<const std::byte*>(state.logits.data()) + offset, bytes.size());
        return;
      }
      ForState(state, state.position, offset, bytes.size(), [&](std::byte* device, std::size_t at, std::size_t n) {
        Check(hipMemcpyAsync(bytes.data() + at, device, n, hipMemcpyDeviceToHost, transfer.Native()));
      });
    });
  }
  cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                std::span<const std::byte> bytes, cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }
  cache::Completion LoadPrivatePiece(cache::Slot& slot, cache::ComponentId id, std::size_t offset,
                                     std::span<const std::byte> bytes, cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("NemoChonk load requires an unfailed restore");
    try {
      CheckPiece(id, offset, bytes.size());
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[id == kStateId ? 1 : 2].emplace_back(offset, offset + bytes.size());
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (id == kLogitsId) {
          std::memcpy(reinterpret_cast<std::byte*>(state.logits.data()) + offset, bytes.data(), bytes.size());
          return;
        }
        ForState(state, state.expected.front().valid_rows, offset, bytes.size(), [&](std::byte* device, std::size_t at, std::size_t n) {
          Check(hipMemcpyAsync(device, bytes.data() + at, n, hipMemcpyHostToDevice, transfer.Native()));
        });
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  cache::Completion CopyRowsOut(const cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
                                std::span<std::byte> bytes, cache::Stream& stream) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (!state.IsValid())
      throw std::logic_error("cannot read an invalid NemoChonk slot");
    const auto row = descriptors_[0].row_bytes;
    if (id != kRowsId || first > end || end > state.position || bytes.size() != (end - first) * row)
      throw std::invalid_argument("invalid NemoChonk row capture");
    return Transfer(state, false, stream, [&](hip::TransferStream& transfer) {
      if (bytes.empty())
        return;
      std::size_t offset = 0;
      for (const auto& part : engine_.Rows(state.session)) {
        Check(hipMemcpy2DAsync(bytes.data() + offset, row, static_cast<const std::byte*>(part.device) + first * part.bytes, part.bytes,
                               part.bytes, end - first, hipMemcpyDeviceToHost, transfer.Native()));
        offset += part.bytes;
      }
    });
  }
  cache::Completion CopyRowsIn(cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
                               std::span<const std::byte> bytes, cache::Stream& stream) override {
    auto& state = As(slot);
    if (!state.restoring || state.failed)
      throw std::logic_error("NemoChonk load requires an unfailed restore");
    try {
      const auto row = descriptors_[0].row_bytes;
      if (id != kRowsId || first > end || end > state.expected[0].valid_rows ||
          bytes.size() != (end - first) * row)
        throw std::invalid_argument("invalid NemoChonk row restore");
      {
        const std::lock_guard lock(state.jobs_mutex);
        state.coverage[0].emplace_back(first * row, end * row);
      }
      return Transfer(state, true, stream, [&](hip::TransferStream& transfer) {
        if (bytes.empty())
          return;
        std::size_t offset = 0;
        for (const auto& part : engine_.Rows(state.session)) {
          Check(hipMemcpy2DAsync(static_cast<std::byte*>(part.device) + first * part.bytes, part.bytes, bytes.data() + offset, row,
                                 part.bytes, end - first, hipMemcpyHostToDevice, transfer.Native()));
          offset += part.bytes;
        }
      });
    } catch (...) {
      state.failed = true;
      throw;
    }
  }
  bool Validate(cache::Slot& slot, std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (!state.restoring)
      throw std::logic_error("NemoChonk validation requires an active restore");
    const auto refuse = [&] {
      state.failed = true;
      return false;
    };
    if (state.failed || state.pending || positions.size() != state.expected.size())
      return refuse();
    for (std::size_t i = 0; i < state.expected.size(); ++i) {
      if (std::ranges::count(positions, state.expected[i]) != 1)
        return refuse();
      const auto& d = descriptors_[i];
      const auto total = d.row_bytes ? state.expected[i].valid_rows * d.row_bytes : d.state_bytes;
      if (!Covered(state.coverage[i], total))
        return refuse();
    }
    state.position = state.expected.front().valid_rows;
    engine_.Restore(state.session, static_cast<int>(state.position));
    state.restoring = false;
    state.coverage.clear();
    state.expected.clear();
    return true;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    Slot* resetting = nullptr;
    try {
      auto& state = As(slot);
      if (state.pending)
        return false;
      resetting = &state;
      state.BeforeRelease();
      state.position = 0;
      engine_.Reset(state.session);
      state.logits.clear();
      state.pending_token.reset();
      state.failed = false;
      state.restoring = false;
      state.expected.clear();
      state.coverage.clear();
      state.guard.AfterReset();
      return true;
    } catch (...) {
      if (resetting)
        resetting->failed = true;
      return false;
    }
  }

  Slot& As(cache::Slot& slot) const {
    auto& state = dynamic_cast<Slot&>(slot);
    if (&state.adapter != this)
      throw std::invalid_argument("slot belongs to another NemoChonk adapter");
    return state;
  }
  const Slot& As(const cache::Slot& slot) const { return As(const_cast<cache::Slot&>(slot)); }
  std::uint32_t Context() const { return context_; }
  Engine& engine() const { return engine_; }

private:
  std::vector<cache::ComponentPosition> PositionsAt(Rows tokens) const {
    return {{kRowsId, tokens}, {kStateId, tokens}, {kLogitsId, tokens}};
  }
  void CheckPiece(cache::ComponentId id, std::size_t offset, std::size_t size) const {
    const std::size_t total = id == kLogitsId ? static_cast<std::size_t>(engine_.vocab()) * sizeof(float) : id == kStateId ? state_bytes_ : 0;
    if ((id != kLogitsId && id != kStateId) || offset > total || size > total - offset)
      throw std::invalid_argument("invalid NemoChonk private piece");
  }
  // Calls fn(device pointer, offset in the piece, bytes) for each range of the state after `position` tokens that the piece covers.
  void ForState(Slot& state, std::size_t position, std::size_t offset, std::size_t size,
                const std::function<void(std::byte*, std::size_t, std::size_t)>& fn) const {
    std::size_t at = 0;
    for (const auto& part : engine_.StateAt(state.session, static_cast<int>(position))) {
      const std::size_t a = std::max(offset, at), b = std::min(offset + size, at + part.bytes);
      if (a < b) fn(static_cast<std::byte*>(part.device) + (a - at), a - offset, b - a);
      at += part.bytes;
    }
  }
  cache::Completion Transfer(Slot& state, bool load, cache::Stream& stream,
                             const std::function<void(hip::TransferStream&)>& submit) {
    auto& hip_stream = dynamic_cast<hip::TransferStream&>(stream);
    auto job = std::make_shared<Slot::Job>();
    job->owner = &state;
    job->load = load;
    auto signal = std::make_unique<Slot::Signal>(job);
    {
      const std::lock_guard lock(state.jobs_mutex);
      std::erase_if(state.jobs, [](const auto& previous) { return previous->Settled(); });
      state.jobs.push_back(job);
    }
    ++state.pending;
    try {
      submit(hip_stream);
      job->completion.emplace(hip_stream.Complete());
    } catch (...) {
      (void)hip_stream.Synchronize();
      job->result = TransferResult::kFailed;
      --state.pending;
      if (load)
        state.failed = true;
      throw;
    }
    return cache::Completion(std::move(signal));
  }

  Engine& engine_;
  std::uint32_t context_;
  cache::Identity identity_;
  std::size_t state_bytes_{0};
  std::vector<cache::ComponentDescriptor> descriptors_;
};

Slot::Slot(Adapter& adapter, cache::MutationGuard& guard) : adapter(adapter), guard(guard), session(adapter.engine().Create()) {}
Slot::~Slot() {
  for (const auto& job : jobs)
    (void)job->Wait();
  BeforeRelease();
  adapter.engine().Destroy(session);
}

void Slot::BeforeRelease() noexcept { guard.BeforeRelease(kRowsId, 0, adapter.Context()); }

sampling::TextSamplingDefaults SamplingDefaults() {
  const sampling::TextSamplingValues v{.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};   // the model card's
  return {v, v, v};
}

class State final : public ext::TextRunnerState {
public:
  State(Adapter& adapter, Slot& slot) : adapter_(&adapter), slot_(&slot) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  Slot& slot() const { return *slot_; }

private:
  Adapter* adapter_;
  Slot* slot_;
};
Slot& SlotOf(const ext::TextRunnerState& state) {
  const auto* s = dynamic_cast<const State*>(&state);
  if (!s) throw std::invalid_argument("not a NemoChonk runner state");
  return s->slot();
}

class Runner final : public ext::HipTextModelRunner {
public:
  Runner(std::unique_ptr<Tokenizer> tokenizer, std::unique_ptr<Engine> engine, std::size_t sessions, int drafts, const std::string& fingerprint)
      : tokenizer_(std::move(tokenizer)), engine_(std::move(engine)), sessions_(sessions), drafts_(drafts) {
    // Sessions one batched step verifies together: the engine's rows bound them (each session's tail of accepted drafts and its
    // new drafts are at most 1 + drafts_ rows). NEMOCHONK_BATCH=0 turns batching off.
    const char* batch = std::getenv("NEMOCHONK_BATCH");
    batch_width_ = drafts_ > 0 && !(batch && std::string_view(batch) == "0") ? std::min<std::size_t>(kMaxBatch, kBatchRows / (1 + drafts_)) : 1;
    const std::string id = "schema=gufo-text-continuation-v2\nmodel_kind=nemochonk\n" +
                           (fingerprint.empty() ? "model_instance=" + std::to_string(reinterpret_cast<std::uintptr_t>(this)) : "artifact_id=" + fingerprint) +
                           "\nstate_abi=" + std::string(kStateAbi) + "\nvision_abi=" + std::string(kVisionAbi) + "\ncontext_tokens=" + std::to_string(engine_->context()) + "\n";
    identity_.assign(id.begin(), id.end());
  }

  std::unique_ptr<ext::ComponentCacheResources> CreateComponentCacheResources(cache::ResourceLedger& ledger, std::size_t) const override {
    return hip::CreateHipComponentCacheResources(std::make_unique<Adapter>(*engine_, identity_), ledger,
                                                 {[] { return ext::HostSnapshotCeilingBytes(); }, [](std::string_view m) { Log(m); },
                                                  [](std::string_view m) { Log(m); }, kBatchTransferStreams + sessions_});
  }
  std::unique_ptr<ext::TextRunnerState> BindComponentState(cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& a = dynamic_cast<Adapter&>(adapter);
    return std::make_unique<State>(a, a.As(slot));
  }
  void ReconcileComponentState(ext::TextRunnerState& state, std::size_t position) const override {
    if (SlotOf(state).position != position) throw std::logic_error("NemoChonk component state position differs");
  }
  std::size_t CheckpointPosition(const ext::TextRunnerState& state) const override { return SlotOf(state).position; }

  ext::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = std::string(kModelId),
            .state_abi = std::string(kStateAbi),
            .max_context = Context(),
            .capabilities = ext::TextRunnerCapabilities{.supports_vision = engine_->vision(), .incremental_prefill = true, .final_token_advance_required = false, .incremental_text_is_exact = true,
                                                        .multi_token_decode = drafts_ > 0, .batched_multi_token_decode = batch_width_ > 1,
                                                        .batched_multi_token_decode_max_width = batch_width_, .prefix_reuse = true},
            .sampling_defaults = SamplingDefaults(),
            .scheduling = {.pass_tokens = static_cast<std::size_t>(engine_->chunk()), .max_layer_groups = 1u, .max_yield_decode_width = 1u}};
  }
  ext::TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free = 0, total = 0; std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free, &total) == hipSuccess) capacity = free;
    return {.resident_weights_bytes = engine_->weight_bytes() + engine_->scratch_bytes(),
            .state_capacity_bytes = capacity,
            .per_request_state_bytes = engine_->session_bytes(),
            .temporary_scratch_bytes = 0,
            // The automatic RAM prompt cache follows the host's budget (half the pinnable memory) as gufo's own runners do;
            // --cache-ram-bytes sets it explicitly, up to the ceiling.
            .retained_snapshot_capacity_bytes = ext::HostSnapshotBudgetBytes(),
            .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
            .requires_device_runtime_lock = true};
  }
  std::vector<ext::TextExecutionPlan> SupportedPlans() const override {
    std::vector<ext::TextExecutionPlan> plans{{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= batch_width_; ++width) plans.push_back({.kind = ext::TextExecutionPlanKind::kBatched, .physical_width = width});
    return plans;
  }

  // ---- Text ----
  std::shared_ptr<const sampling::ConstraintVocabulary> BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(tokenizer_->size(), [this](std::uint32_t id) {
      return sampling::ConstraintVocabulary::Piece{Piece(id), id == kEos};
    });
  }
  std::uint32_t VocabularySize() const override { return static_cast<std::uint32_t>(tokenizer_->size()); }
  std::string ToolDialectId() const override { return std::string(kDialectId); }
  ReasoningTags ReasoningBudgetTags() const override { return {kThinkOpen, kThinkClose, {kThinkClose}}; }
  ReasoningMarkup ReasoningDelimiters() const override { return {std::string(kThinkOpen), std::string(kThinkClose)}; }
  std::vector<ext::TextRunnerToken> Tokenize(std::string_view text) const override { return Convert(tokenizer_->EncodeRaw(text)); }
  std::optional<std::vector<ext::TextRunnerToken>> RenderAndTokenize(const ext::ChatRequest& request) const override { return Convert(RenderChat(*tokenizer_, request)); }
  std::optional<std::string> RenderPrompt(const ext::ChatRequest& request) const override {
    std::string text;
    for (const auto id : Render(request, nullptr)) text += tokenizer_->Piece(id);
    return text;
  }
  std::optional<ext::TextPreparedPrompt> PreparePrompt(const ext::ChatRequest& request) const override {
    std::shared_ptr<ImageContext> context;
    auto tokens = Render(request, &context);
    return ext::TextPreparedPrompt{Convert(tokens), context};
  }
  std::optional<std::size_t> CountPromptTokens(const ext::ChatRequest& request) const override { return Render(request, nullptr).size(); }
  void SetPromptContext(ext::TextRunnerState& state, std::shared_ptr<const ext::TextPromptContext> context) const override {
    auto images = std::dynamic_pointer_cast<const ImageContext>(context);
    if (context && !images) throw std::invalid_argument("model does not support this prompt context");
    SlotOf(state).images = std::move(images);
  }
  std::string Decode(std::span<const ext::TextRunnerToken> tokens) const override {
    std::string text;
    for (const auto t : tokens) text += Piece(t);
    return text;
  }

  // ---- Generation ----
  ext::TextPrefillStep Prefill(ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt, std::size_t offset, std::size_t max_input_tokens) const override {
    auto& slot = SlotOf(state);
    if (offset != slot.position || offset >= prompt.size()) throw std::logic_error("NemoChonk prefill offset does not match its state");
    const std::size_t n = std::min({max_input_tokens, prompt.size() - offset, static_cast<std::size_t>(engine_->chunk())});
    if (offset + n > Context()) throw std::invalid_argument("NemoChonk prompt exceeds the context");
    std::vector<std::int32_t> tokens(n);
    std::ranges::transform(prompt.subspan(offset, n), tokens.begin(), [this](auto t) { return Id(t); });
    Engine::Inputs inputs{};
    std::vector<std::uint16_t> rows;
    std::vector<std::uint8_t> use;
    const bool image_rows = slot.images && ImageInputs(*slot.images, tokens, offset, rows, use, &inputs);
    Evaluate(slot, tokens, image_rows ? &inputs : nullptr);
    return {.consumed_tokens = n, .decode_ready = slot.position == prompt.size()};
  }
  ext::TextDecodeSelection SelectNext(ext::TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& slot = SlotOf(state);
    if (slot.position >= Context()) return {.stop = true, .token = {}, .piece = {}, .logprobs = {}};
    if (slot.logits.empty()) throw std::logic_error("NemoChonk selection without logits");
    const auto token = sampler.Sample(slot.logits);
    const bool stop = state.stop_at_eos() && token == kEos;
    return {.stop = stop, .token = token, .piece = stop ? std::string{} : Piece(token), .logprobs = sampling::CollectLogprobs(slot.logits, token, sampler.config().logprobs)};
  }
  void Advance(ext::TextRunnerState& state, ext::TextRunnerToken token) const override {
    auto& slot = SlotOf(state);
    const std::int32_t t = Id(token);
    if (slot.position >= Context()) throw std::invalid_argument("NemoChonk decode exceeds the context");
    if (slot.pending_token && *slot.pending_token != t) throw std::logic_error("NemoChonk advance differs from the emitted token");
    Evaluate(slot, {&t, 1});
  }
  // Evaluates the last emitted token with the MTP layer's drafts after it and emits a sample per position while the samples equal
  // the drafts. The last sample is left for the next step to evaluate.
  ext::TextDecodeStep DecodeStep(ext::TextRunnerState& state, std::size_t max_tokens, sampling::SamplerState& sampler) const override {
    if (!drafts_) return ext::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    if (max_tokens == 0) return {};
    Member m(state, sampler, max_tokens);
    Begin(m);
    if (!m.drafts) return std::move(m.step);
    const std::lock_guard lock(mutex_);
    Claim(m);
    try {
      m.drafted = engine_->Verify(m.slot.session, m.pending, m.drafts, &rows_);
    } catch (...) {
      Fail(m.slot);
      throw;
    }
    Finish(m, rows_.data());
    return std::move(m.step);
  }
  // As DecodeStep for each request, with one pass of the drafter and of the model for up to batch_width_ requests' drafts.
  std::vector<ext::TextDecodeStep> DecodeBatch(std::span<const ext::TextRunnerDecode> decodes) const override {
    if (batch_width_ < 2 || decodes.size() < 2) return ext::TextModelRunner::DecodeBatch(decodes);
    std::deque<Member> members;   // not moved: each gives its sampler its RNG state back when destroyed
    std::vector<Member*> verify;
    for (const auto& d : decodes) {
      Member& m = members.emplace_back(d.state.get(), d.sampler.get(), d.max_tokens);
      if (d.max_tokens == 0) continue;
      try {
        Begin(m);
        if (m.drafts) verify.push_back(&m);
      } catch (...) {
        m.step = {};
        m.step.failure = std::current_exception();
      }
    }
    if (!verify.empty()) {
      const std::lock_guard lock(mutex_);
      std::vector<Member*> ready;
      for (Member* m : verify) {
        try {
          Claim(*m);
          ready.push_back(m);
        } catch (...) {
          m->step.failure = std::current_exception();
        }
      }
      for (std::size_t first = 0; first < ready.size(); first += batch_width_)
        VerifyGroup(std::span(ready).subspan(first, std::min(batch_width_, ready.size() - first)));
    }
    std::vector<ext::TextDecodeStep> steps;
    steps.reserve(members.size());
    for (Member& m : members) steps.push_back(std::move(m.step));
    return steps;
  }

private:
  // One request's decode step: it samples from a copy of its sampler (the host accepts the emitted tokens into the sampler after the
  // step) and gives only the copy's RNG state back.
  struct Member {
    Member(ext::TextRunnerState& s, sampling::SamplerState& sm, std::size_t max) : state(s), slot(SlotOf(s)), sampler(sm), local(sm), max_tokens(max) {}
    ~Member() { sampler.SetRngState(local.rng_state()); }
    Member(const Member&) = delete;
    ext::TextRunnerState& state;
    Slot& slot;
    sampling::SamplerState& sampler;
    sampling::SamplerState local;
    std::size_t max_tokens;
    ext::TextDecodeStep step;
    std::int32_t token{0}, pending{0};   // the last sample; the token the drafts follow
    int drafts{0};                        // to verify; none when the step ended before the model's pass
    std::vector<std::int32_t> drafted;
  };
  // Samples and emits the token after a row of logits; false when nothing may follow it in this step.
  bool Emit(Member& m, const float* logits) const {
    const std::span<const float> row(logits, tokenizer_->size());
    m.token = static_cast<std::int32_t>(m.local.Sample(row));
    auto lp = sampling::CollectLogprobs(row, static_cast<ext::TextRunnerToken>(m.token), m.sampler.config().logprobs);
    if (m.state.stop_at_eos() && m.token == kEos) {
      m.step.stop = true;
      m.step.terminal_logprobs = std::move(lp);
      return false;
    }
    m.step.selections.push_back({.stop = false, .token = static_cast<ext::TextRunnerToken>(m.token), .piece = Piece(m.token), .logprobs = std::move(lp)});
    m.local.Accept(static_cast<sampling::TokenId>(m.token));
    return m.step.selections.size() < m.max_tokens;
  }
  // Up to the model's pass: emits the sample after the last pass if it is not out yet, and sets the drafts to verify (none when the
  // step is over: a stop, the token limit, or the context's end, whose last token is evaluated alone).
  void Begin(Member& m) const {
    auto& slot = m.slot;
    const auto full = [&] { m.step = {}; m.step.stop = true; };   // the context has no room left
    if (!slot.pending_token) {
      if (slot.position >= Context()) return full();
      if (slot.logits.empty()) throw std::logic_error("NemoChonk selection without logits");
      const bool more = Emit(m, slot.logits.data());
      if (!m.step.stop) slot.pending_token = m.token;
      if (!more) return;
    }
    m.pending = *slot.pending_token;
    const std::size_t room = Context() - slot.position;   // tokens that still fit
    if (room == 0) return full();
    const int n = static_cast<int>(std::min({static_cast<std::size_t>(drafts_), room - 1, m.max_tokens - m.step.selections.size()}));
    if (n == 0) {
      Evaluate(slot, {&m.pending, 1});
      (void)Emit(m, slot.logits.data());
      if (!m.step.stop) slot.pending_token = m.token;
      return;
    }
    m.drafts = n;
  }
  void Claim(Member& m) const { m.slot.BeforeWrite(m.slot.position, m.slot.position + 1 + m.drafts); }
  static void Fail(Slot& slot) {   // the state may be half written
    slot.logits.clear();
    slot.failed = true;
  }
  // After the model's pass: emits a sample per row while the samples equal the drafts. `rows`: the member's 1 + drafts rows.
  void Finish(Member& m, const float* rows) const {
    auto& slot = m.slot;
    const std::size_t vocab = tokenizer_->size();
    ++m.step.draft_rounds;
    m.step.draft_tokens += m.drafts;
    int k = 0;
    slot.pending_token.reset();
    while (true) {
      const bool more = Emit(m, rows + k * vocab);
      if (m.step.stop) break;
      if (k == m.drafts || m.token != m.drafted[k]) { slot.pending_token = m.token; break; }
      ++k;   // the draft was right, and so is its row
      ++m.step.draft_accepted_tokens;
      if (!more) break;
    }
    engine_->Commit(slot.session, k);
    slot.position += 1 + k;
    slot.logits.assign(rows + k * vocab, rows + (k + 1) * vocab);
  }
  // One batched pass for `group` (claimed, under mutex_), then each member's samples, on threads of their own.
  void VerifyGroup(std::span<Member* const> group) const {
    if (group.size() == 1) {
      Member& m = *group[0];
      try {
        m.drafted = engine_->Verify(m.slot.session, m.pending, m.drafts, &rows_);
      } catch (...) {
        Fail(m.slot);
        m.step.failure = std::current_exception();
        return;
      }
      try { Finish(m, rows_.data()); } catch (...) { m.step.failure = std::current_exception(); }
      return;
    }
    std::vector<Engine::Verification> v;
    std::vector<std::size_t> first;   // each member's first row
    std::size_t rows = 0;
    for (Member* m : group) {
      v.push_back({m->slot.session, m->pending, m->drafts, &m->drafted});
      first.push_back(rows);
      rows += 1 + m->drafts;
    }
    try {
      engine_->VerifyBatch(v, &batch_rows_);
    } catch (...) {
      for (Member* m : group) {
        Fail(m->slot);
        m->step.failure = std::current_exception();
      }
      return;
    }
    const std::size_t vocab = tokenizer_->size();
    const auto finish = [&](std::size_t j) {
      Member& m = *group[j];
      try { Finish(m, batch_rows_.data() + first[j] * vocab); } catch (...) { m.step.failure = std::current_exception(); }
      m.step.execution_plan = {.kind = ext::TextExecutionPlanKind::kBatched, .physical_width = group.size()};
    };
    std::vector<std::thread> threads;
    for (std::size_t j = 1; j < group.size(); ++j) threads.emplace_back(finish, j);
    finish(0);
    for (auto& t : threads) t.join();
  }

  std::uint32_t Context() const { return static_cast<std::uint32_t>(engine_->context()); }
  static std::vector<ext::TextRunnerToken> Convert(const std::vector<std::int32_t>& ids) { return {ids.begin(), ids.end()}; }
  std::int32_t Id(ext::TextRunnerToken token) const {
    if (token >= tokenizer_->size()) throw std::invalid_argument("NemoChonk token id out of range");
    return static_cast<std::int32_t>(token);
  }
  // Streamed text of a token: control tokens have none, except those that frame reasoning and calls.
  std::string Piece(ext::TextRunnerToken token) const {
    const auto id = Id(token);
    if (!tokenizer_->IsSpecial(id) || id == kThink || id == kThinkEnd) return std::string(tokenizer_->Piece(id));
    return std::string(id == kCalls ? kCallOpen : id == kArgs ? kCallArgs : std::string_view{});
  }
  // The request's tokens, its images decoded and preprocessed (through the cache of recent images), and the context that
  // places them; `context` null renders without preprocessing (counting and showing a prompt only needs each image's size).
  std::vector<std::int32_t> Render(const ext::ChatRequest& request, std::shared_ptr<ImageContext>* context) const {
    std::vector<std::shared_ptr<ImageEntry>> entries;
    ImageLayout layout;
    for (const auto& message : request.messages)
      for (const auto& image : message.images) {
        if (!engine_->vision()) throw std::invalid_argument("model does not support image input");
        if (!image.bytes) throw std::invalid_argument("NemoChonk: an image without data");
        auto entry = Image(*image.bytes);
        layout.grids.push_back({entry->image.rows, entry->image.cols});
        entries.push_back(std::move(entry));
      }
    if (entries.empty()) return RenderChat(*tokenizer_, request);
    auto tokens = RenderChat(*tokenizer_, request, &layout);
    if (context) {
      auto c = std::make_shared<ImageContext>();
      for (std::size_t i = 0; i < entries.size(); ++i) c->images.push_back({layout.offsets[i], entries[i]});
      c->Seal();
      *context = std::move(c);
    }
    return tokens;
  }
  // The preprocessed image of these bytes, from the cache of the last kImageCache ones (chat clients resend every image of
  // the conversation on each turn).
  static constexpr std::size_t kImageCache = 32;
  std::shared_ptr<ImageEntry> Image(const std::vector<std::uint8_t>& bytes) const {
    const std::string key = crypto::Sha256Hex(bytes);
    {
      const std::lock_guard lock(images_mutex_);
      for (auto it = recent_.begin(); it != recent_.end(); ++it)
        if (it->first == key) { recent_.splice(recent_.begin(), recent_, it); return it->second; }
    }
    auto entry = std::make_shared<ImageEntry>();
    entry->image = PreprocessImage(bytes);
    const std::lock_guard lock(images_mutex_);
    recent_.emplace_front(key, entry);
    if (recent_.size() > kImageCache) recent_.pop_back();
    return entry;
  }
  // Fills `inputs` for the image tokens among `tokens` (at `offset` in the prompt), encoding images on first use. False if the
  // tokens hold no image token.
  bool ImageInputs(const ImageContext& context, std::span<const std::int32_t> tokens, std::size_t offset, std::vector<std::uint16_t>& input_rows,
                   std::vector<std::uint8_t>& input_use, Engine::Inputs* inputs) const {
    const std::size_t end = offset + tokens.size(); bool any = false;
    for (const auto& placed : context.images) {
      const auto& img = placed.entry->image; const std::size_t first = placed.offset, last = first + img.tokens();
      if (last <= offset || first >= end) continue;
      if (!any) { input_rows.assign(tokens.size() * Engine::kDim, 0); input_use.assign(tokens.size(), 0); any = true; }
      {
        const std::lock_guard lock(placed.entry->mutex);
        if (!placed.entry->encoded) {
          const std::lock_guard engine_lock(mutex_);
          engine_->EncodeImage(img, &placed.entry->rows);
          placed.entry->encoded = true;
          if (const char* dir = std::getenv("NEMOCHONK_VISION_DUMP")) Dump(dir, img, placed.entry->rows);
        }
      }
      for (std::size_t p = std::max(first, offset); p < std::min(last, end); ++p) {
        const std::size_t j = p - first, r = j / (img.cols + 1), c = j % (img.cols + 1), t = p - offset;
        if (c >= static_cast<std::size_t>(img.cols) || tokens[t] != kImg) continue;
        const auto* row = placed.entry->rows.data() + (r * img.cols + c) * Engine::kDim;
        std::copy(row, row + Engine::kDim, input_rows.data() + t * Engine::kDim); input_use[t] = 1;
      }
    }
    if (any) *inputs = {input_rows.data(), input_use.data()};
    return any;
  }

  // For checking the encoder against a reference: <sha256>.json (the grid), .pixels (3 x H x W fp32) and .rows (bf16 embeddings).
  static void Dump(const std::filesystem::path& dir, const VisionImage& img, const std::vector<std::uint16_t>& rows) {
    std::string name;
    for (const auto b : img.sha256) { static constexpr char kHex[] = "0123456789abcdef"; name += kHex[b >> 4]; name += kHex[b & 15]; }
    std::ofstream(dir / (name + ".json")) << "{\"rows\": " << img.rows << ", \"cols\": " << img.cols << "}\n";
    std::ofstream(dir / (name + ".pixels"), std::ios::binary).write(reinterpret_cast<const char*>(img.pixels.data()), static_cast<std::streamsize>(img.pixels.size() * 4));
    std::ofstream(dir / (name + ".rows"), std::ios::binary).write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * 2));
    Log("dumped image " + name);
  }

  void Evaluate(Slot& slot, std::span<const std::int32_t> tokens, const Engine::Inputs* inputs = nullptr) const {
    const std::lock_guard lock(mutex_);
    slot.BeforeWrite(slot.position, slot.position + tokens.size());
    slot.pending_token.reset();
    try {
      engine_->Append(slot.session, tokens, &slot.logits, {}, inputs);
    } catch (...) {   // the state may be half written
      slot.logits.clear();
      slot.failed = true;
      throw;
    }
    slot.position += tokens.size();
  }

  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<Engine> engine_;
  std::size_t sessions_;
  int drafts_;
  std::size_t batch_width_{1};
  cache::Identity identity_;
  mutable std::mutex mutex_;
  mutable Engine::Logits rows_, batch_rows_;
  mutable std::mutex images_mutex_;
  mutable std::list<std::pair<std::string, std::shared_ptr<ImageEntry>>> recent_;
};

}  // namespace

// An identity of the checkpoint that survives the process, for the disk cache (gufo leaves the fingerprint to runners, and
// its helpers hash GGUF files only): sha256 of each safetensors file's name, size and JSON header, in name order, then of
// params.json and tekken.json. The headers hold every tensor's name, type, shape and offsets, so another checkpoint differs;
// reading them is cheap where hashing ~63 GB of weights would take minutes at each start.
std::string CheckpointIdentity(const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> files;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    if (e.is_regular_file() && e.path().extension() == ".safetensors") files.push_back(e.path());
  std::ranges::sort(files);
  if (files.empty()) throw std::runtime_error("no safetensors files to fingerprint");
  crypto::Sha256Hasher h;
  const auto add = [&](std::string_view s) { h.Update(std::span(reinterpret_cast<const std::uint8_t*>(s.data()), s.size())); };
  for (const auto& f : files) {
    std::ifstream in(f, std::ios::binary); std::uint64_t n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 8) || n > (std::uint64_t{100} << 20)) throw std::runtime_error("bad safetensors header in " + f.string());
    std::string header(n, '\0'); in.read(header.data(), static_cast<std::streamsize>(n));
    add(f.filename().string()); add("\n" + std::to_string(std::filesystem::file_size(f)) + "\n"); add(header);
  }
  for (const char* name : {"params.json", "tekken.json"}) {
    std::ifstream in(dir / name, std::ios::binary); add(name); add(std::string{std::istreambuf_iterator<char>(in), {}});
  }
  return h.FinishHex();
}

bool Probe(std::string_view model_root) {
  std::error_code ec;
  const std::filesystem::path dir(model_root);
  if (!std::filesystem::is_regular_file(dir / "params.json", ec) || !std::filesystem::is_regular_file(dir / "tekken.json", ec)) return false;
  std::ifstream in(dir / "params.json");
  ::nemochonk_text::json::Value params;
  if (!::nemochonk_text::json::Parse(std::string{std::istreambuf_iterator<char>(in), {}}, &params)) return false;
  const auto is = [&](const char* key, std::string_view value) { const auto* v = params.Find(key); return v && v->str() == value; };
  return is("hybrid_layer_pattern", kLayerPattern) && is("dim", "3072") && is("vocab_size", "262144");
}

std::shared_ptr<ext::TextModelRunner> CreateRunner(const ext::TextRunnerOptions& options, std::string* error) {
  try {
    const auto& spec = options.speculative;
    if (spec.backend != ext::TextSpeculativeBackend::kDisabled && spec.backend != ext::TextSpeculativeBackend::kMtp) throw std::invalid_argument("it drafts only with its MTP layer (--speculative mtp or off)");
    if (options.session_count == 0) throw std::invalid_argument("at least one session is needed");
    const int drafts = spec.backend == ext::TextSpeculativeBackend::kMtp ? std::clamp(static_cast<int>(spec.max_draft_tokens), 1, kMaxDrafts) : 0;
    auto tokenizer = std::make_unique<Tokenizer>((std::filesystem::path(options.model_path) / "tekken.json").string());
    auto engine = std::make_unique<Engine>(options.model_path, static_cast<int>(options.max_context ? options.max_context : kDefaultContext), kChunk);
    if (static_cast<std::size_t>(engine->vocab()) != tokenizer->size()) throw std::runtime_error("the tokenizer and the model differ in size");
    std::string fingerprint = options.disk_cache.model_artifact_fingerprint;
    if (fingerprint.empty() && !options.disk_cache.directory.empty()) fingerprint = "safetensors-headers:" + CheckpointIdentity(options.model_path);
    return std::make_shared<Runner>(std::move(tokenizer), std::move(engine), options.session_count, drafts, fingerprint);
  } catch (const std::exception& e) {
    if (error) *error = std::string("NemoChonk: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::nemochonk
