// t5_tokenizer.h - T5/SentencePiece tokenizer wrapper
// Copyright (C) 2025 Advanced Micro Devices, Inc.

#pragma once

#include <string>
#include <vector>
#include <memory>

namespace sentencepiece { class SentencePieceProcessor; }

namespace sd_npu {

// Wraps the SentencePiece model used by T5-XXL in FLUX and SD3.
// Encodes a string into token IDs padded/truncated to max_length.
// The T5 tokenizer appends EOS (id=1) at the end of each sequence.
class T5Tokenizer {
public:
    // Load from tokenizer_2/spiece.model (FLUX) or tokenizer_3/spiece.model (SD3).
    // Throws std::runtime_error if the model cannot be loaded.
    explicit T5Tokenizer(const std::string& spiece_model_path);
    ~T5Tokenizer();

    // Encode text → token IDs, padded with 0 to max_length.
    // If the text encodes to more than max_length tokens, it is truncated
    // (keeping the EOS token at the end).
    std::vector<int64_t> encode(const std::string& text, int max_length) const;

    // Vocabulary size
    int vocab_size() const;

private:
    std::unique_ptr<sentencepiece::SentencePieceProcessor> sp_;
};

class OnnxModel;
std::vector<float> run_t5_encoder(OnnxModel& model, const T5Tokenizer& tokenizer,
                                  const std::string& text, int length);

} // namespace sd_npu
