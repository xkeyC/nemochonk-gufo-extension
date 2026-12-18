// NemoChonk (Mistral 5 Nano) on one gfx1151 GPU: weights, sessions and forward passes. One engine per process; callers serialize calls.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "vision.hpp"

namespace gufo::models::nemochonk {

// Mixers: M gated DeltaProduct, * sparse MQA. Feed-forward: E latent mixture of experts, - dense.
inline constexpr std::string_view kLayerPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int kMaxDrafts = 3;   // the depth the MTP layer was trained for
inline constexpr int kServeDrafts = 2;  // fastest at 128-12000 tokens of context in the 2026-12-17 bench (3 drafts was 1-7% slower)
// Batched verification: sessions a call, and their rows (1 + drafts each) in all.
inline constexpr int kMaxBatch = 4, kBatchRows = 12;

struct Session;
struct Memory { void *device; std::size_t bytes; };

class Engine {
 public:
  Engine(const std::string &dir, int context, int chunk);   // throws std::runtime_error
  ~Engine();
  Engine(const Engine &) = delete;

  int context() const; int chunk() const; int vocab() const;
  static constexpr int kDim = 3072;
  // The vision encoder, loaded when the checkpoint has one (and NEMOCHONK_VISION is not 0).
  bool vision() const;
  // The embeddings of an image's [IMG] tokens: image.embeddings() rows of kDim bf16 values.
  void EncodeImage(const VisionImage &image, std::vector<std::uint16_t> *rows);
  std::size_t weight_bytes() const; std::size_t scratch_bytes() const; std::size_t session_bytes() const;

  Session *Create(); void Destroy(Session *);
  // Empties the session.
  void Reset(Session *) const;
  int Position(const Session *) const;

  // Appends up to chunk() tokens; returns the logits after the last one. `each`, if given, gets every token's logits (tests).
  // Image inputs of an Append: a token whose `use` byte is set takes its row of `rows` (kDim bf16 values a token) in place of
  // its token embedding, in the text model and in the MTP layer alike.
  struct Inputs { const std::uint16_t *rows; const std::uint8_t *use; };
  using Logits = std::vector<float>;
  void Append(Session *, std::span<const std::int32_t> tokens, Logits *logits, const std::function<void(int, const float *)> &each = {},
              const Inputs *inputs = nullptr);
  // Drafts up to `drafts` tokens after `pending` and evaluates them all. `logits` gets 1 + drafts rows; returns the drafts.
  std::vector<std::int32_t> Verify(Session *, std::int32_t pending, int drafts, Logits *logits);
  // Verify for several sessions at once: each pass of the drafter and the model runs once for all of them, so the weights are
  // read once. A session's rows and drafts are the same as its own Verify's. `logits` gets every session's 1 + drafts rows, in order.
  struct Verification { Session *session; std::int32_t pending; int drafts; std::vector<std::int32_t> *drafted; };
  void VerifyBatch(std::span<const Verification>, Logits *logits);
  // Keeps `pending` and the first `accepted` drafts of the last Verify.
  void Commit(Session *, int accepted);

  // Prompt cache: arrays with one row of `bytes` per position, and the rest of the state after `position` tokens, which is either
  // the session's position or, in an empty session, the one that Restore will set once everything is loaded.
  std::vector<Memory> Rows(Session *) const;
  std::vector<Memory> StateAt(Session *, int position) const;
  void Restore(Session *, int position) const;

 private:
  struct Impl; std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk
