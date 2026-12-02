// realtime.h — stateful streaming wrapper around the offline RVC pipeline.
//
// The offline pipeline (RvcPipeline) converts a whole buffer at once. For
// real-time use we feed it fixed-size chunks and stitch the results:
//
//   chunk (16 kHz mono)
//      -> prepend `context` of recent input (reflection over the history tail)
//      -> pipeline.convert()            (cfg.x_pad = 0, no extra padding)
//      -> drop the output that belongs to the context
//      -> cross-fade with the tail held back from the previous chunk
//      -> resync to the exact expected cumulative length (the model output is
//         quantised to 10 ms frames, which would otherwise drift)
//
// Everything (models, backend, retrieval index, stream state) is kept alive
// between chunks, so a chunk costs one inference pass and no reloading.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "rvc/pipeline.h"

namespace rvc {
    namespace realtime {

        struct RealtimeConfig {
            // Model paths (GGUF). voice_path is required; the others fall back to
            // nothing (features/f0 are required for a real conversion).
            std::string voice_path;
            std::string hubert_path;
            std::string rmvpe_path;
            std::string index_path;

            int device_id = 99;  // ggml device: >=0 GPU (falls back to CPU), 99 = CPU

            // Standard RVC conversion parameters (pitch, retrieval, protect, ...).
            rvc::ConvertOptions opt;

            // Streaming parameters.
            int context_ms = 500;    // recent input fed along with each chunk (0..2000)
            int crossfade_ms = 20;   // output cross-fade between chunks (0..100)

            bool verbose = false;
        };

        class RealtimeConverter {
        public:
            RealtimeConverter();
            ~RealtimeConverter();
            RealtimeConverter(const RealtimeConverter&) = delete;
            RealtimeConverter& operator=(const RealtimeConverter&) = delete;

            // Loads every model; throws std::runtime_error on failure.
            void load(const RealtimeConfig& config);

            bool loaded() const;

            // 16 kHz mono float in, voice-model sample rate mono float out.
            int input_sample_rate() const { return 16000; }
            int output_sample_rate() const;

            // Converts one chunk; `out` is cleared and filled with the produced
            // audio ready for playback (mono float, output_sample_rate).
            void process(const float* input, std::size_t samples, std::vector<float>& out);

            // Drops stream state (context / cross-fade tail / counters).
            void reset();

        private:
            struct Impl;
            std::unique_ptr<Impl> impl_;
        };

    }  // namespace realtime
}  // namespace rvc
