// Unit test (no weights) for the reference-clip preparation used by voice
// cloning with the stereo MOSS-Audio-Tokenizer-v2 (Local v1.5):
//   * to_codec_layout: mono -> interleaved L=R stereo, stereo kept, >2 channels
//     truncated, per-channel resampling (never mixes L/R), mono downmix.
//   * first_codebooks: keep the first n_vq of every frame's codes.
// Regression: LocalTTS fed a mono downmix to the interleaved stereo encoder
// (heard as 2x speed) and spliced all 32 codes/frame into 12-wide rows.
#include "audio_io.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { ++fails; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); } } while (0)

int main() {
    // mono -> stereo duplicate, same rate
    {
        std::vector<float> mono = {0.1f, 0.2f, 0.3f};
        auto st = moss::to_codec_layout(mono, 1, 48000, 48000, 2);
        CHECK(st.size() == 6);
        CHECK(st[0] == 0.1f && st[1] == 0.1f && st[4] == 0.3f && st[5] == 0.3f);
    }
    // stereo kept as-is (not downmixed)
    {
        std::vector<float> lr = {1, -1, 2, -2};
        auto st = moss::to_codec_layout(lr, 2, 48000, 48000, 2);
        CHECK(st == lr);
    }
    // 3 channels -> first two
    {
        std::vector<float> x = {1, 2, 3, 4, 5, 6};
        auto st = moss::to_codec_layout(x, 3, 48000, 48000, 2);
        CHECK((st == std::vector<float>{1, 2, 4, 5}));
    }
    // resampling is per channel: a constant L and a constant R stay separate,
    // and the duration is preserved (24 kHz -> 48 kHz doubles the frame count)
    {
        std::vector<float> lr;
        for (int i = 0; i < 100; ++i) { lr.push_back(0.5f); lr.push_back(-0.25f); }
        auto st = moss::to_codec_layout(lr, 2, 24000, 48000, 2);
        CHECK(st.size() == 400);
        bool sep = true;
        for (size_t f = 0; f < st.size() / 2; ++f)
            sep = sep && std::fabs(st[2 * f] - 0.5f) < 1e-6f && std::fabs(st[2 * f + 1] + 0.25f) < 1e-6f;
        CHECK(sep);
    }
    // mono codec: channels averaged
    {
        std::vector<float> lr = {1, 3, -2, 0};
        auto m = moss::to_codec_layout(lr, 2, 48000, 48000, 1);
        CHECK((m == std::vector<float>{2, -1}));
    }
    // first_codebooks: 3 frames x 4 codes -> first 2 per frame
    {
        std::vector<int32_t> codes = {10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33};
        auto k = moss::first_codebooks(codes, 3, 4, 2);
        CHECK((k == std::vector<int32_t>{10, 11, 20, 21, 30, 31}));
        CHECK(moss::first_codebooks(codes, 3, 4, 5).empty());   // keep > nq
        CHECK(moss::first_codebooks(codes, 4, 4, 2).empty());   // too few codes
    }
    if (fails) return 1;
    std::printf("codec reference layout OK\n");
    return 0;
}
