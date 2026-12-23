// sd3_text_encoder.cpp - SD3/SD3.5 text encoder implementation
// Copyright (C) 2025 Advanced Micro Devices, Inc.

#include "variants/sd3_text_encoder.h"
#include <iostream>
#include <algorithm>

namespace sd_npu {

namespace {

// Create a [batch, seq] input_ids tensor using the element type expected by model
Ort::Value make_token_tensor(
    Ort::MemoryInfo&            mem,
    const std::vector<int64_t>& i64_tokens,
    std::vector<int32_t>&       i32_scratch,
    const std::vector<int64_t>& shape,
    OnnxModel*                  model,
    size_t                      input_idx = 0)
{
    if (model->get_input_type(input_idx) == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        i32_scratch.resize(i64_tokens.size());
        std::transform(i64_tokens.begin(), i64_tokens.end(), i32_scratch.begin(),
                       [](int64_t v) { return static_cast<int32_t>(v); });
        return Ort::Value::CreateTensor<int32_t>(
            mem, i32_scratch.data(), i32_scratch.size(),
            shape.data(), shape.size());
    }
    return Ort::Value::CreateTensor<int64_t>(
        mem, const_cast<int64_t*>(i64_tokens.data()), i64_tokens.size(),
        shape.data(), shape.size());
}

// Convert an Ort::Value (float16 or float32) to a flat float32 vector
std::vector<float> tensor_to_float32(Ort::Value& tensor, size_t count)
{
    std::vector<float> result(count);
    auto etype = tensor.GetTensorTypeAndShapeInfo().GetElementType();
    if (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        auto* fp16 = tensor.GetTensorMutableData<Ort::Float16_t>();
        for (size_t i = 0; i < count; i++)
            result[i] = fp16[i].ToFloat();
    } else {
        float* fp32 = tensor.GetTensorMutableData<float>();
        std::copy(fp32, fp32 + count, result.begin());
    }
    return result;
}

} // anonymous namespace


SD3TextEncoder::SD3TextEncoder(
    std::map<ComponentType, std::unique_ptr<OnnxModel>>& components,
    CLIPTokenizer& tokenizer,
    CLIPTokenizer& tokenizer_2,
    std::unique_ptr<T5Tokenizer> tokenizer_3)
    : components_(components),
      tokenizer_(tokenizer),
      tokenizer_2_(tokenizer_2),
      tokenizer_3_(std::move(tokenizer_3)) {

    read_transformer_dims();
    if (total_seq_len_ <= 77 || embed_dim_ != 4096)
        throw std::runtime_error("Invalid SD3 transformer conditioning shape");
}

void SD3TextEncoder::read_transformer_dims() {
    if (!components_.count(ComponentType::TRANSFORMER)) return;
    auto& tmodel = components_[ComponentType::TRANSFORMER];
    auto& names = tmodel->get_input_names();
    for (size_t i = 0; i < names.size(); i++) {
        if (names[i] == "encoder_hidden_states") {
            auto shape = tmodel->get_input_shape(i);
            if (shape.size() >= 3) {
                if (shape[1] > 0) total_seq_len_ = (int)shape[1];
                if (shape[2] > 0) embed_dim_ = (int)shape[2];
            }
        }
    }
}

void SD3TextEncoder::encode_clip_pair(
    const std::string& text,
    std::vector<float>& clip_hidden,
    std::vector<float>& clip_pooled) {

    const int clip_seq = 77, d1 = 768, d2 = 1280;
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> shape = {1, clip_seq};

    // CLIP-L
    auto& te1 = components_[ComponentType::TEXT_ENCODER];
    auto& te1_names = te1->get_output_names();
    std::string clip_l_hidden_name = te1_names[te1_names.size() - 2];
    std::string clip_l_pooled_name = te1_names.size() > 1 ? te1_names[1] : te1_names[0];
    for (auto& n : te1_names) { if (n == "pooler_output") { clip_l_pooled_name = n; break; } }

    auto tokens_1_i64 = tokenizer_.encode(text, clip_seq);
    std::vector<int32_t> tok1_buf;
    std::vector<Ort::Value> te1_in;
    te1_in.push_back(make_token_tensor(mem, tokens_1_i64, tok1_buf, shape, te1.get()));
    std::vector<const char*> in1  = {"input_ids"};
    std::vector<const char*> out1 = {clip_l_hidden_name.c_str(), clip_l_pooled_name.c_str()};
    auto te1_out = te1->run(te1_in, in1, out1);
    auto h1 = tensor_to_float32(te1_out[0], clip_seq * d1);
    auto p1 = tensor_to_float32(te1_out[1], d1);

    // CLIP-G
    auto& te2 = components_[ComponentType::TEXT_ENCODER_2];
    auto& te2_names = te2->get_output_names();
    std::string clip_g_hidden_name = te2_names[te2_names.size() - 2];
    std::string clip_g_pooled_name = te2_names[0];

    auto tokens_2_i64 = tokenizer_2_.encode(text, clip_seq);
    std::vector<int32_t> tok2_buf;
    std::vector<Ort::Value> te2_in;
    te2_in.push_back(make_token_tensor(mem, tokens_2_i64, tok2_buf, shape, te2.get()));
    std::vector<const char*> in2  = {"input_ids"};
    std::vector<const char*> out2 = {clip_g_hidden_name.c_str(), clip_g_pooled_name.c_str()};
    auto te2_out = te2->run(te2_in, in2, out2);
    auto h2 = tensor_to_float32(te2_out[0], clip_seq * d2);
    auto p2 = tensor_to_float32(te2_out[1], d2);

    // Concat hidden: [77, 768] + [77, 1280] → [77, 2048]
    clip_hidden.resize(clip_seq * (d1 + d2));
    for (int t = 0; t < clip_seq; t++) {
        std::copy(h1.data() + t*d1, h1.data() + (t+1)*d1,
                  clip_hidden.data() + t*(d1+d2));
        std::copy(h2.data() + t*d2, h2.data() + (t+1)*d2,
                  clip_hidden.data() + t*(d1+d2) + d1);
    }

    // Concat pooled: [768] + [1280] → [2048]
    clip_pooled.resize(d1 + d2);
    std::copy(p1.begin(), p1.end(), clip_pooled.begin());
    std::copy(p2.begin(), p2.end(), clip_pooled.begin() + d1);
}

TextEncoderOutput SD3TextEncoder::encode(
    const std::string& prompt,
    const std::string& neg) {

    std::cout << "SD3: Encoding prompt with CLIP-L + CLIP-G + T5 text encoders..." << std::endl;

    const int clip_seq = 77;
    const int total_seq = total_seq_len_;
    const int embed_dim = embed_dim_;
    const int t5_seq = total_seq - clip_seq;

    // Encode positive and negative prompts with CLIP
    std::vector<float> pos_clip_h, pos_clip_p, neg_clip_h, neg_clip_p;
    encode_clip_pair(prompt, pos_clip_h, pos_clip_p);
    encode_clip_pair(neg.empty() ? "" : neg, neg_clip_h, neg_clip_p);

    std::cout << "  CLIP-L + CLIP-G done." << std::endl;

    // Encode with T5
    if (!tokenizer_3_) throw std::runtime_error("Missing SD3 T5 tokenizer");
    auto& model = *components_.at(ComponentType::TEXT_ENCODER_3);
    auto pos_t5_h = run_t5_encoder(model, *tokenizer_3_, prompt, t5_seq);
    auto neg_t5_h = run_t5_encoder(model, *tokenizer_3_, neg, t5_seq);

    std::cout << "  Building final embeddings..." << std::endl;
    std::cout << "  total_seq_len=" << total_seq << " embed_dim=" << embed_dim
              << " clip_seq=" << clip_seq << " t5_seq=" << t5_seq << std::endl;

    // Build final embeddings: CLIP [77, 2048] → [77, 4096], then append T5 [t5_seq, 4096]
    auto build_final = [&](const std::vector<float>& clip_hidden,
                           const std::vector<float>& t5_hidden) -> std::vector<float> {
        std::vector<float> result(total_seq * embed_dim, 0.0f);
        
        // Copy CLIP embeddings [77, 2048] into first 2048 dims of [77, 4096]
        for (int t = 0; t < clip_seq; t++) {
            std::copy(clip_hidden.data() + t * 2048,
                      clip_hidden.data() + (t + 1) * 2048,
                      result.data() + t * embed_dim);
        }
        
        // Copy T5 embeddings [t5_seq, 4096]
        std::copy(t5_hidden.begin(), t5_hidden.end(),
                  result.data() + clip_seq * embed_dim);
        
        return result;
    };

    auto pos_embeds = build_final(pos_clip_h, pos_t5_h);
    auto neg_embeds = build_final(neg_clip_h, neg_t5_h);

    TextEncoderOutput result;
    // Embeddings: [2, total_seq, embed_dim]
    result.embeddings.resize(2 * total_seq * embed_dim);
    std::copy(neg_embeds.begin(), neg_embeds.end(), result.embeddings.begin());
    std::copy(pos_embeds.begin(), pos_embeds.end(),
              result.embeddings.begin() + total_seq * embed_dim);

    // Pooled: [2, 2048]
    result.pooled_embeddings.resize(2 * 2048);
    std::copy(neg_clip_p.begin(), neg_clip_p.end(), result.pooled_embeddings.begin());
    std::copy(pos_clip_p.begin(), pos_clip_p.end(), result.pooled_embeddings.begin() + 2048);

    std::cout << "  prompt_embeds: [2, " << total_seq << ", " << embed_dim
              << "]  pooled: [2, 2048]" << std::endl;
    return result;
}

} // namespace sd_npu
