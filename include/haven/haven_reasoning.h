#pragma once

#include <algorithm>
#include <cstring>
#include <string>

namespace haven {

// ============================================================================
// Gemma 4 Native Channel/Thought Reasoning Parser
// ============================================================================
// Parses Gemma 4's official reasoning wire format:
//   <|channel>thought\n...internal thoughts...<channel|>...visible answer...
//
// Supports BOTH:
//   1. Zero-latency incremental token streaming (SSE `delta.reasoning_content`
//      vs `delta.content`), holding back ONLY partial tag prefixes.
//   2. Non-streaming one-shot splitting (`message.reasoning_content` + `message.content`).
// ============================================================================
class Gemma4ReasoningParser {
public:
    enum class State {
        START,       // Before any non-tag output (watching for <|channel>thought)
        IN_THOUGHT,  // Inside thought channel (watching for <channel|>)
        IN_CONTENT   // Inside final visible assistant content
    };

    static constexpr const char* kOpenPrefix = "<|channel>thought";
    static constexpr const char* kCloseTag   = "<channel|>";

    void reset() {
        state_ = State::START;
        pending_.clear();
        strip_leading_ws_after_open_ = false;
        strip_leading_ws_after_close_ = false;
    }

    State state() const { return state_; }

    // Feeds a newly decoded text piece and appends any ready deltas into
    // `out_reasoning` and/or `out_content`.
    void feed(const std::string& piece, std::string& out_reasoning, std::string& out_content) {
        if (piece.empty()) return;
        pending_ += piece;

        while (!pending_.empty()) {
            if (state_ == State::START) {
                const size_t open_len = std::strlen(kOpenPrefix);
                if (pending_.size() < open_len) {
                    // If pending_ is a strict prefix of kOpenPrefix, wait for more tokens
                    if (std::strncmp(kOpenPrefix, pending_.c_str(), pending_.size()) == 0) {
                        return;
                    }
                    // Not a thought header -> transition straight to visible content
                    state_ = State::IN_CONTENT;
                    out_content += pending_;
                    pending_.clear();
                    return;
                }
                if (pending_.compare(0, open_len, kOpenPrefix) == 0) {
                    pending_.erase(0, open_len);
                    state_ = State::IN_THOUGHT;
                    strip_leading_ws_after_open_ = true;
                    continue;
                }
                // Doesn't start with thought header -> visible content
                state_ = State::IN_CONTENT;
                out_content += pending_;
                pending_.clear();
                return;
            }

            if (state_ == State::IN_THOUGHT) {
                if (strip_leading_ws_after_open_) {
                    // Strip the single delimiter newline immediately after `<|channel>thought`
                    if (!pending_.empty() && pending_[0] == '\r') {
                        pending_.erase(0, 1);
                        if (pending_.empty()) return;
                    }
                    if (!pending_.empty() && pending_[0] == '\n') {
                        pending_.erase(0, 1);
                    }
                    strip_leading_ws_after_open_ = false;
                    if (pending_.empty()) return;
                }

                const size_t close_pos = pending_.find(kCloseTag);
                if (close_pos != std::string::npos) {
                    if (close_pos > 0) {
                        out_reasoning.append(pending_, 0, close_pos);
                    }
                    pending_.erase(0, close_pos + std::strlen(kCloseTag));
                    state_ = State::IN_CONTENT;
                    strip_leading_ws_after_close_ = true;
                    continue;
                }

                // Hold back ONLY an exact trailing prefix of `<channel|>`
                const size_t hold = trailing_prefix_len(pending_, kCloseTag);
                const size_t emit_len = pending_.size() - hold;
                if (emit_len > 0) {
                    out_reasoning.append(pending_, 0, emit_len);
                    pending_.erase(0, emit_len);
                }
                return;
            }

            // State::IN_CONTENT
            if (strip_leading_ws_after_close_) {
                while (!pending_.empty() && (pending_[0] == '\n' || pending_[0] == '\r')) {
                    pending_.erase(0, 1);
                }
                if (pending_.empty()) return;
                strip_leading_ws_after_close_ = false;
            }
            out_content += pending_;
            pending_.clear();
            return;
        }
    }

    // Flushes any buffered partial prefix when generation ends.
    void flush(std::string& out_reasoning, std::string& out_content) {
        if (pending_.empty()) return;
        if (state_ == State::IN_THOUGHT) {
            out_reasoning += pending_;
        } else {
            out_content += pending_;
        }
        pending_.clear();
    }

    // One-shot non-streaming split helper.
    static void split(const std::string& raw, std::string& out_reasoning, std::string& out_content) {
        out_reasoning.clear();
        out_content.clear();
        Gemma4ReasoningParser parser;
        parser.feed(raw, out_reasoning, out_content);
        parser.flush(out_reasoning, out_content);
    }

private:
    static size_t trailing_prefix_len(const std::string& s, const char* tag) {
        const size_t tlen = std::strlen(tag);
        const size_t max_check = std::min(s.size(), tlen - 1);
        for (size_t k = max_check; k > 0; --k) {
            if (s.compare(s.size() - k, k, tag, k) == 0) {
                return k;
            }
        }
        return 0;
    }

    State state_ = State::START;
    std::string pending_;
    bool strip_leading_ws_after_open_ = false;
    bool strip_leading_ws_after_close_ = false;
};

} // namespace haven
