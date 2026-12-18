// NemoChonk's text front end: the tekken tokenizer, the V15 chat format and the tool-call dialect.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::nemochonk {

// Control tokens of the chat format.
enum Token : std::int32_t {
  kBos = 1, kEos = 2, kInst = 3, kInstEnd = 4, kTools = 5, kToolsEnd = 6, kResults = 7, kResultsEnd = 8, kCalls = 9, kImg = 10, kImgBreak = 12, kImgEnd = 13,
  kSystem = 17, kSystemEnd = 18, kArgs = 32, kThink = 34, kThinkEnd = 35, kSettings = 36, kSettingsEnd = 37,
};
// gufo's tool markers must contain '<', so the two control tokens of a call are streamed under other names.
inline constexpr std::string_view kCallOpen = "<[TOOL_CALLS]>", kCallArgs = "<[ARGS]>", kThinkOpen = "[THINK]", kThinkClose = "[/THINK]";
inline constexpr std::string_view kDialectId = "nemochonk";

class Tokenizer {
 public:
  explicit Tokenizer(const std::string &tekken_json);   // throws std::runtime_error
  // Plain text: spellings of control tokens stay text.
  void Encode(std::string_view text, std::vector<std::int32_t> *out) const;
  // Raw prompts: spellings of control tokens become those tokens.
  std::vector<std::int32_t> EncodeRaw(std::string_view text) const;
  std::string_view Piece(std::int32_t id) const { return pieces_.at(id); }
  std::size_t size() const { return pieces_.size(); }
  bool IsSpecial(std::int32_t id) const { return id < specials_; }

 private:
  std::vector<std::string> pieces_;
  std::unordered_map<std::string_view, std::int32_t> ids_;
  std::unordered_map<std::string_view, std::int32_t> special_ids_;
  std::int32_t specials_{0}; std::size_t longest_special_{0};
};

// The images of a chat request: the token grid (rows, cols) of each one in message order, given; and where each one's span of
// rows x (cols + 1) tokens starts in the prompt, filled in by RenderChat.
struct ImageLayout {
  std::vector<std::array<int, 2>> grids;
  std::vector<std::size_t> offsets;
};
// The prompt of a chat request. Throws std::invalid_argument for one the format has no place for, or for images without `images`.
std::vector<std::int32_t> RenderChat(const Tokenizer &tokenizer, const ext::ChatRequest &request, ImageLayout *images = nullptr);
ext::ToolDialect MakeToolDialect();

}  // namespace gufo::models::nemochonk
