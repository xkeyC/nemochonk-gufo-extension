// mistral_common's image preprocessing (mistral_common/tokens/tokenizers/image.py, transform_image): the size rule and
// cv2.resize(INTER_CUBIC) on float32 RGB, ported as llama.cpp's mtmd_image_f32::resize_bicubic_opencv (MIT) does.
#include "vision.hpp"

#include <algorithm>
#include <cmath>
#include <gufo/ext/crypto.hpp>
#include <stdexcept>
#include <string>

#include <gufo/ext/image.hpp>

namespace gufo::models::nemochonk {
namespace {

constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

// Python's round(): halves go to the even neighbour.
int RoundHalfEven(double x) { return static_cast<int>(std::nearbyint(x)); }   // the default rounding mode is to nearest even

struct Tap { int idx[4]; float w[4]; };
std::vector<Tap> Taps(int in, int out) {
  std::vector<Tap> taps(out); const double scale = static_cast<double>(in) / out; constexpr float a = -0.75f;
  for (int i = 0; i < out; ++i) {
    const float pos = static_cast<float>((i + 0.5) * scale - 0.5); const int base = static_cast<int>(std::floor(pos));
    const float x = pos - base, y = 1.f - x; auto &t = taps[i];
    for (int j = 0; j < 4; ++j) t.idx[j] = std::clamp(base + j - 1, 0, in - 1);
    t.w[0] = a * x * y * y; t.w[1] = ((a + 2) * x - (a + 3)) * x * x + 1; t.w[2] = ((a + 2) * y - (a + 3)) * y * y + 1; t.w[3] = 1 - t.w[0] - t.w[1] - t.w[2];
  }
  return taps;
}

}  // namespace

std::array<int, 2> ImageGrid(int width, int height) {
  if (width <= 0 || height <= 0) throw std::invalid_argument("an image needs a positive size");
  double w = width, h = height; const double ratio = std::max(w / kMaxImagePx, h / kMaxImagePx);
  if (ratio > 1) { w = RoundHalfEven(w / ratio); h = RoundHalfEven(h / ratio); }
  const int iw = std::max(1, static_cast<int>(w)), ih = std::max(1, static_cast<int>(h));
  return {(ih - 1) / kTokenPx + 1, (iw - 1) / kTokenPx + 1};   // rows, cols
}

VisionImage PreprocessImage(std::span<const std::uint8_t> bytes) {
  core::RgbaImage src;
  try { src = core::DecodeImageRgba(bytes); } catch (const std::exception &e) { throw std::invalid_argument(std::string("cannot decode an image: ") + e.what()); }
  const int sw = static_cast<int>(src.width), sh = static_cast<int>(src.height);
  VisionImage out; const auto [rows, cols] = ImageGrid(sw, sh); out.rows = rows; out.cols = cols;
  const std::string hex = crypto::Sha256Hex(bytes);
  for (std::size_t i = 0; i < 32; ++i) out.sha256[i] = static_cast<std::uint8_t>(std::stoi(hex.substr(2 * i, 2), nullptr, 16));

  // Alpha over white, as mistral_common's _convert_to_rgb, in 0..255.
  std::vector<float> rgb(static_cast<std::size_t>(sw) * sh * 3);
  for (std::size_t p = 0; p < static_cast<std::size_t>(sw) * sh; ++p) {
    const float a = src.rgba[p * 4 + 3] / 255.f;
    for (int c = 0; c < 3; ++c) rgb[p * 3 + c] = std::round(src.rgba[p * 4 + c] * a + 255.f * (1.f - a));
  }
  const int w = out.width(), h = out.height(); const auto tx = Taps(sw, w), ty = Taps(sh, h);
  out.pixels.assign(static_cast<std::size_t>(3) * w * h, 0.f); const std::size_t plane = static_cast<std::size_t>(w) * h;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float v[3] = {};
      for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) {
        const float *px = &rgb[(static_cast<std::size_t>(ty[y].idx[j]) * sw + tx[x].idx[i]) * 3]; const float wt = tx[x].w[i] * ty[y].w[j];
        for (int c = 0; c < 3; ++c) v[c] += px[c] * wt;
      }
      for (int c = 0; c < 3; ++c) out.pixels[c * plane + static_cast<std::size_t>(y) * w + x] = (v[c] / 255.f - kMean[c]) / kStd[c];
    }
  }
  return out;
}

}  // namespace gufo::models::nemochonk
