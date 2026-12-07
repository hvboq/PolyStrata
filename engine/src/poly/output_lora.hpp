// src/poly/output_lora.hpp - Host-side GGUF v3 loader for Qwen4 output-head LoRA (`output.weight`).
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/fp16.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

struct OutputLoraWeights {
    int rank = 0;
    float scale = 1.0f;
    std::vector<float> a, b;
};

namespace detail {

inline std::vector<float> lora_decode(const strata::GgufFile& g, const strata::TensorInfo& t, uint64_t n) {
    if (n > (std::numeric_limits<size_t>::max)() / sizeof(float))
        throw std::runtime_error("output LoRA: tensor '" + t.name + "' exceeds host memory");
    const uint8_t* src = g.tensor_data(t);
    std::vector<float> out((size_t) n);
    for (size_t i = 0; i < out.size(); ++i) {
        float v = 0.0f;
        if (t.type == 1u || t.type == 30u) {   // F16 / BF16
            uint16_t h = 0;
            std::memcpy(&h, src + i * 2u, 2u);
            const uint16_t mask = (t.type == 1u) ? 0x7C00u : 0x7F80u;
            if ((h & mask) == mask) throw std::runtime_error("output LoRA: non-finite factor in '" + t.name + "'");
            v = (t.type == 1u) ? strata::quant::fp16_to_fp32(h) : strata::quant::f32_from_bits((uint32_t) h << 16);
        } else {   // F32
            uint32_t u = 0;
            std::memcpy(&u, src + i * 4u, 4u);
            if ((u & 0x7F800000u) == 0x7F800000u)
                throw std::runtime_error("output LoRA: non-finite factor in '" + t.name + "'");
            v = strata::quant::f32_from_bits(u);
        }
        if (!std::isfinite(v)) throw std::runtime_error("output LoRA: non-finite factor in '" + t.name + "'");
        out[i] = v;
    }
    return out;
}

}  // namespace detail

inline OutputLoraWeights load_output_lora(const std::string& path, int n_embd, int n_vocab) {
    static_assert(std::endian::native == std::endian::little, "output_lora.hpp requires little-endian host");
    if (path.empty() || n_embd <= 0 || n_vocab <= 0)
        throw std::runtime_error("output LoRA: invalid path or model dimensions");

    // Precheck 24-byte GGUF header via strata::Cursor before GgufFile::parse() reserves n_tensors.
    {
        std::ifstream in(path, std::ios::binary);
        uint8_t hdr[24]{};
        if (!in || !in.read(reinterpret_cast<char*>(hdr), sizeof(hdr)))
            throw std::runtime_error("output LoRA: cannot read GGUF header from '" + path + "'");
        in.seekg(0, std::ios::end);
        const std::streamoff end_pos = in.tellg();
        if (end_pos < 24) throw std::runtime_error("output LoRA: truncated file '" + path + "'");
        strata::Cursor c(hdr, sizeof(hdr));
        if (c.read<uint32_t>() != 0x46554747u) throw std::runtime_error("output LoRA: bad GGUF magic");
        if (c.read<uint32_t>() != 3u) throw std::runtime_error("output LoRA: requires little-endian GGUF v3");
        if (c.read<uint64_t>() != 2u) throw std::runtime_error("output LoRA: expected exactly 2 tensors");
        if (c.read<uint64_t>() > (uint64_t) (end_pos - 24) / 12u)
            throw std::runtime_error("output LoRA: GGUF metadata count exceeds file size");
    }

    strata::GgufFile g(path);
    auto req_str = [&](const char* key) -> const std::string& {
        const strata::MetaValue* v = g.get(key);
        if (!v || v->type != strata::MetaType::STRING)
            throw std::runtime_error(std::string("output LoRA: missing or non-string metadata '") + key + "'");
        return v->s;
    };
    auto meta_i64 = [&](const strata::MetaValue& v, const char* key) -> int64_t {
        if (!strata::meta_is_int_type(v.type) ||
            (v.type == strata::MetaType::U64 && v.u > (uint64_t) (std::numeric_limits<int64_t>::max)()))
            throw std::runtime_error(std::string("output LoRA: invalid integer metadata '") + key + "'");
        return (int64_t) v.u;
    };

    if (const auto* sc = g.get("split.count"); sc && meta_i64(*sc, "split.count") != 1)
        throw std::runtime_error("output LoRA: split GGUF files are not supported");
    if (const auto* sn = g.get("split.no"); sn && meta_i64(*sn, "split.no") != 0)
        throw std::runtime_error("output LoRA: split GGUF files are not supported");
    if (const auto* al = g.get("general.alignment")) {
        const int64_t a = meta_i64(*al, "general.alignment");
        if (a <= 0 || (uint64_t) a > (uint64_t(1) << 20) || ((uint64_t) a & ((uint64_t) a - 1u)) != 0u)
            throw std::runtime_error("output LoRA: invalid general.alignment");
    }
    if (g.data_start() < 24u || g.data_start() > g.file_size() || (g.data_start() % g.alignment()) != 0u)
        throw std::runtime_error("output LoRA: invalid GGUF data section");
    if (req_str("general.type") != "adapter" || req_str("adapter.type") != "lora" ||
        req_str("general.architecture") != "qwen4exp")
        throw std::runtime_error("output LoRA: requires general.type=adapter, adapter.type=lora, general.architecture=qwen4exp");

    const strata::TensorInfo* ta = g.find("output.weight.lora_a");
    const strata::TensorInfo* tb = g.find("output.weight.lora_b");
    if (g.tensors().size() != 2u || !ta || !tb)
        throw std::runtime_error("output LoRA: file must contain only output.weight.lora_a and output.weight.lora_b");
    if (ta->shape.size() != 2u || tb->shape.size() != 2u || ta->shape[0] != (uint64_t) n_embd ||
        tb->shape[1] != (uint64_t) n_vocab || ta->shape[1] == 0u || ta->shape[1] != tb->shape[0] ||
        ta->shape[1] > (uint64_t) (std::numeric_limits<int>::max)())
        throw std::runtime_error("output LoRA: invalid lora_a [n_embd,rank] or lora_b [rank,n_vocab] shape");
    const int rank = (int) ta->shape[1];

    float scale = 1.0f;
    if (const strata::MetaValue* ak = g.get("adapter.lora.alpha")) {
        if (ak->type != strata::MetaType::F32) throw std::runtime_error("output LoRA: adapter.lora.alpha must be F32");
        const float alpha = (float) ak->f;
        if (!std::isfinite(alpha) || alpha < 0.0f) throw std::runtime_error("output LoRA: invalid adapter.lora.alpha");
        if (alpha > 0.0f) {
            scale = alpha / (float) rank;
            if (!std::isfinite(scale) || scale <= 0.0f)
                throw std::runtime_error("output LoRA: invalid scale from adapter.lora.alpha");
        }
    }

    const uint64_t room = g.file_size() - g.data_start();
    auto check_t = [&](const strata::TensorInfo& t) -> uint64_t {
        if (t.type != 0u && t.type != 1u && t.type != 30u)
            throw std::runtime_error("output LoRA: unsupported tensor type '" + std::string(t.type_name()) + "'");
        const uint64_t bytes = strata::tensor_payload_bytes(t);
        if (bytes == 0u || t.offset > room || bytes > room - t.offset)
            throw std::runtime_error("output LoRA: tensor '" + t.name + "' out of file bounds");
        if (t.offset % g.alignment() != 0u)
            throw std::runtime_error("output LoRA: tensor '" + t.name + "' has an unaligned offset");
        return bytes;
    };
    const uint64_t ba = check_t(*ta), bb = check_t(*tb);
    if (!(ta->offset + ba <= tb->offset || tb->offset + bb <= ta->offset))
        throw std::runtime_error("output LoRA: tensor payloads overlap");

    return OutputLoraWeights{rank, scale, detail::lora_decode(g, *ta, (uint64_t) n_embd * (uint64_t) rank),
                             detail::lora_decode(g, *tb, (uint64_t) rank * (uint64_t) n_vocab)};
}

}  // namespace strata::poly
