#ifndef TTSDLBASED_H
#define TTSDLBASED_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float energy_ratio;
    int speaker_id;
    float f0_ratio;
    float speed_ratio;
} TTSConfig;

/* Opaque: the inference backend  */
typedef struct TTSContext TTSContext;

/*
 * Loads a text-to-mel model and a vocoder model, both in ONNX format.
 */
TTSContext* tts_initialize(const char* text2mel_model_path,
                        const char* vocoder_model_path,
                        const char* processor_path,
                        const char* lang);

void tts_configure(TTSContext* ctx, const TTSConfig* config);

int tts_generate_audio(TTSContext* ctx,
                      const char* text,
                      float** audio_out,
                      size_t* audio_length,
                      const char* lang);

void tts_cleanup(TTSContext* ctx);

#ifdef __cplusplus
}
#endif

#endif
