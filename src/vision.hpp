// NemoChonk's image input: mistral_common's preprocessing on the host and the Pixtral prompt layout.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::nemochonk {

// tekken.json "image": 14 px patches, 2 x 2 of them merged into one token, at most 1540 px on a side.
inline constexpr int kPatch = 14, kMerge = 2, kTokenPx = kPatch * kMerge, kMaxImagePx = 1540;

// One image ready for the encoder: `pixels` holds 3 planes (R, G, B) of height x width floats, normalized with the CLIP mean
// and deviation, where width = cols * 28 and height = rows * 28. The prompt shows it as `rows` lines of `cols` [IMG] tokens,
// each line ended by [IMG_BREAK] and the last by [IMG_END].
struct VisionImage {
  int rows{0}, cols{0};
  std::vector<float> pixels;
  std::array<std::uint8_t, 32> sha256{};   // of the encoded bytes the client sent
  int width() const { return cols * kTokenPx; }
  int height() const { return rows * kTokenPx; }
  std::size_t tokens() const { return static_cast<std::size_t>(rows) * (cols + 1); }   // the prompt span, breaks included
  std::size_t embeddings() const { return static_cast<std::size_t>(rows) * cols; }    // [IMG] tokens
};

// Decodes an encoded image (PNG, JPEG, WebP, ...) and preprocesses it as mistral_common does: alpha over white, a size that keeps
// the aspect ratio within kMaxImagePx (halves rounded to even), rounded up to whole tokens, OpenCV's INTER_CUBIC resize, then
// normalization. Throws std::invalid_argument for bytes that are not an image.
VisionImage PreprocessImage(std::span<const std::uint8_t> bytes);

// The token grid of a width x height image (what PreprocessImage would give, without resizing).
std::array<int, 2> ImageGrid(int width, int height);

}  // namespace gufo::models::nemochonk
