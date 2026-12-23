// t5_tokenizer.cpp - T5/SentencePiece tokenizer wrapper
// Copyright (C) 2025 Advanced Micro Devices, Inc.

#include "t5_tokenizer.h"
#include "onnx_model.h"
#include <sentencepiece_processor.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <algorithm>

namespace sd_npu {

T5Tokenizer::T5Tokenizer(const std::string& spiece_model_path) {
    sp_ = std::make_unique<sentencepiece::SentencePieceProcessor>();
    auto status = sp_->Load(spiece_model_path);
    if (!status.ok()) {
        throw std::runtime_error(
            "T5Tokenizer: failed to load SentencePiece model from '" +
            spiece_model_path + "': " + status.ToString());
    }
    if (sp_->eos_id() != 1 || sp_->pad_id() != 0)
        throw std::runtime_error("Unexpected T5 EOS or padding id");
    std::cout << "T5 tokenizer: " << spiece_model_path << " vocab=" << vocab_size()
              << " eos=1 pad=0" << std::endl;
}

T5Tokenizer::~T5Tokenizer() = default;

std::vector<int64_t> T5Tokenizer::encode(const std::string& text, int max_length) const {
    std::vector<int> ids;
    if (max_length <= 0 || !sp_->Encode(text, &ids).ok())
        throw std::runtime_error("Invalid T5 sequence length or encoding failure");

    // T5 appends EOS (id=1). SentencePiece should add it automatically, but
    // ensure it's present for compatibility with the ONNX model.
    const int eos_id = sp_->eos_id();  // typically 1
    if (ids.empty() || ids.back() != eos_id) {
        ids.push_back(eos_id);
    }

    // Truncate to max_length, keeping EOS at the end
    if (static_cast<int>(ids.size()) > max_length) {
        ids.resize(static_cast<size_t>(max_length) - 1);
        ids.push_back(eos_id);
    }

    // Pad to max_length with 0
    std::vector<int64_t> result(static_cast<size_t>(max_length), 0);
    for (size_t i = 0; i < ids.size(); i++) {
        result[i] = static_cast<int64_t>(ids[i]);
    }
    return result;
}

int T5Tokenizer::vocab_size() const {
    return sp_->GetPieceSize();
}

std::vector<float> run_t5_encoder(OnnxModel& model, const T5Tokenizer& tokenizer,
                                  const std::string& text, int length) {
    const auto& names = model.get_output_names();
    auto output = std::find(names.begin(), names.end(), "encoder_outputs");
    if (output == names.end()) output = std::find(names.begin(), names.end(), "last_hidden_state");
    if (output == names.end() || model.get_input_names() != std::vector<std::string>{"input_ids"})
        throw std::runtime_error("Unsupported T5 ONNX inputs/outputs");
    auto ids = tokenizer.encode(text, length);
    const int64_t shape[] = {1, length};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int32_t> ids32;
    std::vector<Ort::Value> inputs;
    if (model.get_input_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        ids32.assign(ids.begin(), ids.end());
        inputs.push_back(Ort::Value::CreateTensor<int32_t>(mem, ids32.data(), ids32.size(), shape, 2));
    } else if (model.get_input_type(0) == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), shape, 2));
    } else {
        throw std::runtime_error("Unsupported T5 token type");
    }
    auto out = model.run(inputs, {"input_ids"}, {output->c_str()});
    auto info = out.at(0).GetTensorTypeAndShapeInfo();
    if (info.GetShape() != std::vector<int64_t>{1, length, 4096})
        throw std::runtime_error("Expected T5 output [1, sequence, 4096]");
    std::vector<float> values(info.GetElementCount());
    bool fp16 = info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    if (fp16) {
        const auto* src = out[0].GetTensorData<Ort::Float16_t>();
        std::transform(src, src + values.size(), values.begin(), [](auto x) { return x.ToFloat(); });
    } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::copy_n(out[0].GetTensorData<float>(), values.size(), values.begin());
    } else {
        throw std::runtime_error("Unsupported T5 hidden state type");
    }
    double energy = 0;
    uint64_t signature = 14695981039346656037ULL;
    for (float v : values) {
        energy += double(v) * v;
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        signature = (signature ^ bits) * 1099511628211ULL;
    }
    if (!std::isfinite(energy) || energy == 0)
        throw std::runtime_error("Non-finite or blank T5 output");
    uint64_t token_hash = 14695981039346656037ULL;
    for (auto id : ids) token_hash = (token_hash ^ id) * 1099511628211ULL;
    std::cout << "T5 output " << *output << (fp16 ? " fp16" : " fp32") << " [1," << length
              << ",4096] tokens=" << token_hash << " rms=" << std::sqrt(energy / values.size())
              << " signature=" << signature << std::endl;
    return values;
}

} // namespace sd_npu
