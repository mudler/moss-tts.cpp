// Unit test (no weights) for parse_stage_context_durations: the per-module
// attention windows of MOSS-Audio-Tokenizer-v2 come from each module's kwargs
// "context_duration", not the global causal_transformer_context_duration.
// Regression: a flat 10 s window made encode diverge from the reference after
// ~1 s of audio and decode drift after ~2 s.
#include "audio_tokenizer.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;
static void expect(const std::vector<double>& got, const std::vector<double>& want, const char* what) {
    bool ok = got.size() == want.size();
    for (size_t i = 0; ok && i < got.size(); ++i) ok = std::fabs(got[i] - want[i]) < 1e-9;
    if (!ok) {
        ++fails;
        std::fprintf(stderr, "FAIL %s: got [", what);
        for (double v : got) std::fprintf(stderr, " %g", v);
        std::fprintf(stderr, " ] want [");
        for (double v : want) std::fprintf(stderr, " %g", v);
        std::fprintf(stderr, " ]\n");
    }
}

int main() {
    // Verbatim encoder_kwargs / decoder_kwargs of OpenMOSS-Team/MOSS-Audio-Tokenizer-v2
    // (config.json), as convert_audio_tokenizer_nano_to_gguf.py stores them.
    const std::string enc = "[{\"module_type\": \"PatchedPretransform\", \"patch_size\": 240}, {\"module_type\": \"Transformer\", \"input_dimension\": 240, \"output_dimension\": 384, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 1.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 768, \"output_dimension\": 384, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 2.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 768, \"output_dimension\": 384, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 4.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 768, \"output_dimension\": 384, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 8.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 768, \"output_dimension\": 640, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 10.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 1280, \"output_dimension\": 768, \"d_model\": 1280, \"num_heads\": 20, \"num_layers\": 32, \"dim_feedforward\": 5120, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 10.0}]";
    const std::string dec = "[{\"module_type\": \"Transformer\", \"input_dimension\": 768, \"output_dimension\": 1280, \"d_model\": 1280, \"num_heads\": 20, \"num_layers\": 32, \"dim_feedforward\": 5120, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 10.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 640, \"output_dimension\": 768, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 10.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 384, \"output_dimension\": 768, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 8.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 384, \"output_dimension\": 768, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 4.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 384, \"output_dimension\": 768, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 2.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 2}, {\"module_type\": \"Transformer\", \"input_dimension\": 384, \"output_dimension\": 240, \"d_model\": 768, \"num_heads\": 12, \"num_layers\": 12, \"dim_feedforward\": 3072, \"causal\": true, \"norm\": \"layer_norm\", \"positional_embedding\": \"rope\", \"max_period\": 10000, \"gating\": \"none\", \"layer_scale\": 0.01, \"conv_layout\": true, \"context_duration\": 1.0}, {\"module_type\": \"PatchedPretransform\", \"patch_size\": 240}]";
    // Patch modules have no context_duration -> fallback (unused for patches).
    expect(moss::parse_stage_context_durations(enc, 10.0),
           {10, 1, 10, 2, 10, 4, 10, 8, 10, 10, 10, 10}, "v2 encoder");
    expect(moss::parse_stage_context_durations(dec, 10.0),
           {10, 10, 10, 10, 8, 10, 4, 10, 2, 10, 1, 10}, "v2 decoder");

    // No context_duration anywhere -> global fallback for every module.
    expect(moss::parse_stage_context_durations(
               "[{\"module_type\": \"PatchedPretransform\", \"patch_size\": 240},"
               " {\"module_type\": \"Transformer\", \"d_model\": 768}]", 7.5),
           {7.5, 7.5}, "fallback");
    // Braces inside strings must not split objects.
    expect(moss::parse_stage_context_durations(
               "[{\"note\": \"a {weird} \\\"value\\\"\", \"context_duration\": 2.5}]", 10.0),
           {2.5}, "braces in strings");
    // Missing / empty kwargs -> empty (caller falls back to the global window).
    expect(moss::parse_stage_context_durations("", 10.0), {}, "empty");

    if (fails) return 1;
    std::printf("parse_stage_context_durations OK\n");
    return 0;
}
