// Codec WAV I/O layout (issue: CLI encode/decode/reconstruct treated the
// stereo MOSS-Audio-Tokenizer-v2 as mono: input downmixed, then read by the
// interleaved encoder as L/R pairs; output written as 1-channel at 2x length).
//
// Part 1 (no weights): load_wav_for_codec keeps stereo interleaved, duplicates
// mono to L=R, downmixes for mono codecs, resamples per channel.
// Part 2 (env-gated, MOSS_CODEC_V2 = real v2 codec gguf): Codec::channels()==2
// and a reconstruct round trip of a stereo file with distinct L/R tones keeps
// the length, each channel's own tone dominant, and the pitch (no 2x shift).
#include "audio_io.hpp"
#include "moss_tts.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { ++fails; std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); } } while (0)

// Goertzel power of channel `ch` (of 2, interleaved) at frequency f.
static double tone_power(const std::vector<float>& x, int ch, double f, int sr) {
    const size_t n = x.size() / 2;
    const double w = 2 * M_PI * f / sr, c = 2 * std::cos(w);
    double s1 = 0, s2 = 0;
    for (size_t i = 0; i < n; ++i) { const double s = x[2 * i + ch] + c * s1 - s2; s2 = s1; s1 = s; }
    return s1 * s1 + s2 * s2 - c * s1 * s2;
}

int main() {
    const int sr = 24000, frames = 2400;  // 0.1 s at 24 kHz
    std::vector<float> st(frames * 2), mono(frames);
    for (int i = 0; i < frames; ++i) {
        st[2 * i + 0] = 0.4f;    // constant L
        st[2 * i + 1] = -0.2f;   // constant R
        mono[i] = 0.3f;
    }
    const char* sp = "/tmp/moss_codec_layout_stereo.wav";
    const char* mp = "/tmp/moss_codec_layout_mono.wav";
    if (!moss::save_wav(sp, st, sr, 2) || !moss::save_wav(mp, mono, sr, 1)) return 77;

    std::vector<float> pcm;
    // stereo file -> stereo codec @48k: interleaved, L/R kept, 2x frames
    CHECK(moss::load_wav_for_codec(sp, 48000, 2, &pcm));
    CHECK(pcm.size() == (size_t)frames * 2 * 2);
    bool ok = true;
    for (size_t f = 0; f < pcm.size() / 2; ++f)
        ok = ok && std::fabs(pcm[2 * f] - 0.4f) < 1e-3f && std::fabs(pcm[2 * f + 1] + 0.2f) < 1e-3f;
    CHECK(ok);
    // mono file -> stereo codec: duplicated L=R
    CHECK(moss::load_wav_for_codec(mp, 48000, 2, &pcm));
    CHECK(pcm.size() == (size_t)frames * 2 * 2);
    CHECK(std::fabs(pcm[0] - pcm[1]) < 1e-6f && std::fabs(pcm[0] - 0.3f) < 1e-3f);
    // stereo file -> mono codec: averaged
    CHECK(moss::load_wav_for_codec(sp, 24000, 1, &pcm));
    CHECK(pcm.size() == (size_t)frames && std::fabs(pcm[0] - 0.1f) < 1e-3f);

    // ---- Part 2: real v2 codec round trip (optional) ----
    const char* cv = std::getenv("MOSS_CODEC_V2");
    if (cv) {
        moss::Codec codec;
        CHECK(codec.load(cv));
        CHECK(codec.channels() == 2);
        const int csr = codec.sample_rate(), n = csr * 2;  // 2 s, whole frames at 3840
        std::vector<float> in(n * 2);
        for (int i = 0; i < n; ++i) {
            const double t = (double)i / csr;
            const double env = 0.5 * (1 + std::sin(2 * M_PI * 2.0 * t));
            in[2 * i + 0] = (float)(0.2 * env * std::sin(2 * M_PI * 220.0 * t));   // L: 220 Hz
            in[2 * i + 1] = (float)(0.2 * (1 - env) * std::sin(2 * M_PI * 330.0 * t)); // R: 330 Hz, opposite envelope
        }
        const char* rp = "/tmp/moss_codec_layout_v2_in.wav";
        CHECK(moss::save_wav(rp, in, csr, 2));
        std::vector<float> x, y;
        CHECK(moss::load_wav_for_codec(rp, csr, codec.channels(), &x));
        CHECK(codec.reconstruct(x, &y));
        std::printf("v2 reconstruct: in %zu samples, out %zu samples\n", x.size(), y.size());
        CHECK(y.size() == x.size());
        if (y.size() == x.size()) {
            // L carries 220 Hz, R carries 330 Hz: each output channel must keep its
            // own tone dominant (a mono/half-speed path would merge or shift them).
            const double l220 = tone_power(y, 0, 220, csr), l330 = tone_power(y, 0, 330, csr);
            const double r220 = tone_power(y, 1, 220, csr), r330 = tone_power(y, 1, 330, csr);
            const double l_db = 10 * std::log10(l220 / (l330 + 1e-20));
            const double r_db = 10 * std::log10(r330 / (r220 + 1e-20));
            // The codec itself bleeds pure tones across channels (the reference
            // PyTorch codec gives +1.6 / +2.9 dB on this exact signal), so only
            // require each channel's own tone to lead.
            std::printf("v2 reconstruct: L 220/330 Hz = %+.1f dB, R 330/220 Hz = %+.1f dB\n", l_db, r_db);
            CHECK(l_db > 0.5 && r_db > 0.5);
            // No 2x pitch shift (what the old mono-into-interleaved path produced).
            const double l440 = tone_power(y, 0, 440, csr), r660 = tone_power(y, 1, 660, csr);
            std::printf("v2 reconstruct: L 220/440 Hz = %+.1f dB, R 330/660 Hz = %+.1f dB\n",
                        10 * std::log10(l220 / (l440 + 1e-20)), 10 * std::log10(r330 / (r660 + 1e-20)));
            CHECK(l220 > 10 * l440 && r330 > 10 * r660);
        }
    }
    if (fails) return 1;
    std::printf("codec wav layout OK%s\n", cv ? " (incl. v2 round trip)" : "");
    return 0;
}
