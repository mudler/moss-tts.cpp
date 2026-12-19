#ifndef MOSS_AUDIO_IO_HPP
#define MOSS_AUDIO_IO_HPP
#include <cstdint>
#include <string>
#include <vector>
namespace moss {
// Load a WAV as mono float32 in [-1,1]. Stereo is downmixed by averaging.
bool load_wav(const std::string& path, std::vector<float>* out, int* sample_rate);
// Save mono float32 as 16-bit PCM WAV.
bool save_wav(const std::string& path, const std::vector<float>& pcm, int sample_rate);
// Save interleaved float32 (L,R,L,R...) as 16-bit PCM WAV; n_channels in {1,2}.
bool save_wav(const std::string& path, const std::vector<float>& pcm, int sample_rate, int n_channels);
// Load a WAV keeping channels interleaved (no downmix). *n_channels = file channel count.
bool load_wav_stereo(const std::string& path, std::vector<float>* interleaved, int* sample_rate, int* n_channels);
// RMS-based loudness normalization to target dBFS (gain clamped to +/-3 dB), in place.
void loudness_normalize(std::vector<float>& pcm, float target_dbfs = -20.0f);
// Linear-interpolation resampler.
std::vector<float> resample_linear(const std::vector<float>& in, int in_sr, int out_sr);
// Lay out a clip for a codec's encode(): deinterleave `in_channels`, resample
// each channel to `out_sr`, then emit `out_channels` interleaved channels
// (out_channels==2: mono is duplicated to L=R, channels beyond 2 are dropped;
// out_channels==1: channels are averaged). Matches the upstream processor's
// reference preparation for the stereo MOSS-Audio-Tokenizer-v2 (channel
// interleave), whose encode() consumes INTERLEAVED L/R samples.
std::vector<float> to_codec_layout(const std::vector<float>& interleaved, int in_channels,
                                   int in_sr, int out_sr, int out_channels);
// Load a WAV for a codec: any channel count / rate in, `codec_channels`
// interleaved at `codec_sr` out (see to_codec_layout). For the stereo v2
// codec this keeps L/R (mono is duplicated) instead of downmixing.
bool load_wav_for_codec(const std::string& path, int codec_sr, int codec_channels,
                        std::vector<float>* pcm);
// Keep the first `keep` codebooks of frame-major codes holding `nq` per frame
// (codec encode() returns every codebook; a model reads rows of its own n_vq).
std::vector<int32_t> first_codebooks(const std::vector<int32_t>& codes, int n_frames,
                                     int nq, int keep);
}  // namespace moss
#endif
