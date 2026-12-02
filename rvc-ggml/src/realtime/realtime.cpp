// realtime.cpp — streaming wrapper around the offline pipeline (see realtime.h).

#include "realtime/realtime.h"

#include "engine.h"
#include "rvc/retrieval.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>

namespace rvc {
    namespace realtime {

        namespace {
            constexpr int64_t kWindow = 160;      // 10 ms per frame @16k
            constexpr int64_t kTokenStride = 320; // HuBERT frame stride @16k
            constexpr int kMaxContextMs = 2000;
            constexpr int kMaxCrossfadeMs = 100;
        }  // namespace

        struct RealtimeConverter::Impl {
            std::unique_ptr<GgmlDevice> device;
            GgufModel hubert_model;
            GgufModel rmvpe_model;
            GgufModel voice_model;
            std::unique_ptr<RetrievalIndex> index;
            std::unique_ptr<RvcPipeline> pipeline;

            ConvertOptions opt;
            int sr_out = 0;
            int64_t ctx_in = 0;  // context samples @16k
            int64_t fade = 0;    // cross-fade samples @sr_out

            std::vector<float> history;      // recent input tail (<= ctx_in)
            std::vector<float> tail;         // cross-fade tail held from the last chunk
            int64_t consumed_in = 0;         // cumulative new input samples
            int64_t produced_out = 0;        // cumulative produced output samples
            int64_t pad_events = 0;          // resync pads (diagnostics)
            std::mutex mutex;

            void load(const RealtimeConfig& config) {
                std::lock_guard<std::mutex> lock(mutex);
                if (config.voice_path.empty()) {
                    throw std::runtime_error("realtime: voice model path is required");
                }
                device = std::make_unique<GgmlDevice>(config.device_id);
                hubert_model.load(config.hubert_path, device->backend());
                rmvpe_model.load(config.rmvpe_path, device->backend());
                voice_model.load(config.voice_path, device->backend());

                opt = config.opt;
                opt.verbose = config.verbose;
                opt.noise_dir.clear();
                opt.f0_inject = false;

                index.reset();
                if (!config.index_path.empty() && opt.index_rate != 0.0f) {
                    index = std::make_unique<RetrievalIndex>();
                    index->load(config.index_path, device->backend());
                    opt.index = index.get();
                }
                else {
                    opt.index = nullptr;
                }

                // PipelineConfig: the streaming layer does its own context padding and
                // cross-fading, so the pipeline must not pad/trim (x_pad = 0).
                PipelineConfig pcfg;
                pcfg.x_pad = 0;
                pcfg.x_query = 6;
                pcfg.x_center = 38;
                pcfg.x_max = 41;

                pipeline = std::make_unique<RvcPipeline>(hubert_model, rmvpe_model, voice_model,
                    device->backend());
                sr_out = pipeline->voice_config().sample_rate;
                if (sr_out <= 0) {
                    throw std::runtime_error("realtime: voice model has no output sample rate");
                }
                ctx_in = static_cast<int64_t>(std::clamp(config.context_ms, 0, kMaxContextMs)) * 16000 / 1000;
                fade = static_cast<int64_t>(std::clamp(config.crossfade_ms, 0, kMaxCrossfadeMs)) * sr_out / 1000;
                reset_locked();
                Logger::info("realtime: ready (sr_out=" + std::to_string(sr_out) +
                    ", context=" + std::to_string(ctx_in / 16) + " ms, crossfade=" +
                    std::to_string(fade * 1000 / sr_out) + " ms)");
            }

            void reset_locked() {
                history.clear();
                tail.clear();
                consumed_in = 0;
                produced_out = 0;
                pad_events = 0;
            }

            void process(const float* input, std::size_t samples, std::vector<float>& out) {
                out.clear();
                if (pipeline == nullptr || input == nullptr || samples == 0) {
                    return;
                }
                std::lock_guard<std::mutex> lock(mutex);

                // 1) chunk + context
                std::vector<float> audio;
                audio.reserve(history.size() + samples);
                audio.insert(audio.end(), history.begin(), history.end());
                audio.insert(audio.end(), input, input + samples);
                const int64_t ctx = static_cast<int64_t>(history.size());

                consumed_in += static_cast<int64_t>(samples);
                if (ctx_in > 0) {
                    const int64_t keep = std::min<int64_t>(ctx_in, static_cast<int64_t>(audio.size()));
                    history.assign(audio.end() - keep, audio.end());
                }

                // Too short for the model to produce anything useful.
                if (static_cast<int64_t>(audio.size()) < kWindow * 2) {
                    return;
                }

                ConvertResult res = pipeline->convert(audio, opt);
                std::vector<float> f;
                f.reserve(res.pcm.size());
                for (int16_t s : res.pcm) {
                    f.push_back(static_cast<float>(s) / 32768.0f);
                }

                // 2) drop the output produced for the context
                if (ctx > 0 && sr_out > 0 && !f.empty()) {
                    const int64_t drop = std::min<int64_t>(ctx * sr_out / 16000, static_cast<int64_t>(f.size()));
                    f.erase(f.begin(), f.begin() + drop);
                }
                if (f.empty()) {
                    return;
                }

                // 3) resync: the model output is quantised to 20 ms tokens, so keep the
                //    exact number of samples the stream owes (a sub-20 ms pad is rare).
                const int64_t target = consumed_in * sr_out / 16000;
                int64_t want = target - produced_out;
                if (want < 0) {
                    want = 0;
                }
                if (static_cast<int64_t>(f.size()) > want) {
                    f.resize(static_cast<std::size_t>(want));
                }
                else if (static_cast<int64_t>(f.size()) < want) {
                    ++pad_events;
                    f.resize(static_cast<std::size_t>(want), f.back());
                }
                if (f.empty()) {
                    return;
                }
                produced_out += static_cast<int64_t>(f.size());

                // 4) cross-fade the head with the tail held from the previous chunk
                if (fade > 0 && !tail.empty()) {
                    const std::size_t m = std::min<std::size_t>(
                        static_cast<std::size_t>(fade), std::min(f.size(), tail.size()));
                    for (std::size_t i = 0; i < m; ++i) {
                        const float w = static_cast<float>(i) / static_cast<float>(m);
                        f[i] = f[i] * w + tail[i] * (1.0f - w);
                    }
                }
                tail.clear();

                // 5) hold back a tail for the next cross-fade
                if (fade > 0 && static_cast<int64_t>(f.size()) > fade) {
                    tail.assign(f.end() - fade, f.end());
                    f.resize(f.size() - static_cast<std::size_t>(fade));
                }

                out = std::move(f);
            }
        };

        RealtimeConverter::RealtimeConverter() : impl_(std::make_unique<Impl>()) {}

        RealtimeConverter::~RealtimeConverter() = default;

        void RealtimeConverter::load(const RealtimeConfig& config) {
            impl_->load(config);
        }

        bool RealtimeConverter::loaded() const {
            return impl_->pipeline != nullptr;
        }

        int RealtimeConverter::output_sample_rate() const {
            return impl_->sr_out;
        }

        void RealtimeConverter::process(const float* input, std::size_t samples,
            std::vector<float>& out) {
            impl_->process(input, samples, out);
        }

        void RealtimeConverter::reset() {
            std::lock_guard<std::mutex> lock(impl_->mutex);
            impl_->reset_locked();
        }

    }  // namespace realtime
}  // namespace rvc
