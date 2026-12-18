// NemoChonk's Pixtral vision encoder on the GPU: 30 ViT layers, the 2 x 2 patch merger and the adapter into the text model.
#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vision.hpp"

namespace gufo::models::nemochonk {

class VisionEncoder {
 public:
  // A checkpoint tensor's bytes, which must have exactly `bytes` of them (throws otherwise).
  using Tensor = std::function<const std::byte *(const std::string &name, std::size_t bytes)>;
  VisionEncoder(const Tensor &tensor, hipStream_t stream);   // uploads the bf16 weights; throws std::runtime_error
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder &) = delete;

  // The embeddings of the image's [IMG] tokens in prompt order: image.embeddings() rows of `kDim` bf16 values.
  void Encode(const VisionImage &image, std::vector<std::uint16_t> *out);
  std::size_t weight_bytes() const;
  static constexpr int kDim = 3072;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk
