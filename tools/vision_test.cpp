// Runs only the vision encoder, for checking it against tools/check_vision.py without loading the text model:
//   vision_test <safetensors shard with the vision tensors> <stem>
// reads <stem>.json ({"rows": R, "cols": C}) and <stem>.pixels (3 x 28R x 28C fp32), writes <stem>.rows (bf16).
// Build: hipcc -std=c++20 -O2 --offload-arch=gfx1151 -I src tools/vision_test.cpp src/vision.hip -lhipblas -o vision_test
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "vision_encoder.hpp"

using namespace gufo::models::nemochonk;

int main(int argc, char **argv) {
  if (argc != 3) { std::fprintf(stderr, "usage: vision_test <shard> <stem>\n"); return 2; }
  const int fd = open(argv[1], O_RDONLY); struct stat st {}; fstat(fd, &st);
  const auto *base = static_cast<const char *>(mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0));
  std::uint64_t n; std::memcpy(&n, base, 8); const std::string header(base + 8, n); const char *data = base + 8 + n;
  const auto tensor = [&](const std::string &name, std::size_t bytes) -> const std::byte * {
    const auto at = header.find("\"" + name + "\""); if (at == std::string::npos) throw std::runtime_error("no tensor " + name);
    const auto end = header.find('}', at); const auto entry = header.substr(at, end - at);
    if (entry.find("\"BF16\"") == std::string::npos) throw std::runtime_error(name + " is not bf16");
    const auto off = entry.find("data_offsets"); unsigned long long a, b;
    if (std::sscanf(entry.c_str() + entry.find('[', off), "[%llu,%llu]", &a, &b) != 2 || b - a != bytes) throw std::runtime_error("bad size for " + name);
    return reinterpret_cast<const std::byte *>(data + a);
  };
  hipStream_t q; hipStreamCreate(&q);
  auto t0 = std::chrono::steady_clock::now();
  VisionEncoder enc(tensor, q);
  std::fprintf(stderr, "loaded %.2f GB in %.1f s\n", enc.weight_bytes() / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  const std::string stem = argv[2]; std::ifstream js(stem + ".json"); const std::string j((std::istreambuf_iterator<char>(js)), {});
  VisionImage img; std::sscanf(j.c_str() + j.find("\"rows\""), "\"rows\": %d", &img.rows); std::sscanf(j.c_str() + j.find("\"cols\""), "\"cols\": %d", &img.cols);
  img.pixels.resize(static_cast<std::size_t>(3) * img.width() * img.height());
  std::ifstream(stem + ".pixels", std::ios::binary).read(reinterpret_cast<char *>(img.pixels.data()), img.pixels.size() * 4);
  std::vector<std::uint16_t> rows;
  for (int i = 0; i < 2; ++i) {
    t0 = std::chrono::steady_clock::now(); enc.Encode(img, &rows);
    std::fprintf(stderr, "%d x %d tokens encoded in %.3f s\n", img.rows, img.cols, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::ofstream(stem + ".rows", std::ios::binary).write(reinterpret_cast<const char *>(rows.data()), rows.size() * 2);
}
