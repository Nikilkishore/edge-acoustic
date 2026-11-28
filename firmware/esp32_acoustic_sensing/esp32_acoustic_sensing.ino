/*
 * Edge Acoustic Sensing — ESP32 Inference Firmware (Clip-Level Aggregated Prediction)
 *
 * Toggle mode:
 *   #define USE_I2S_MIC 0  -> Wokwi simulation using exported real test_vectors.h
 *   #define USE_I2S_MIC 1  -> Physical ESP32 + INMP441 I2S MEMS microphone
 */

#define USE_I2S_MIC 0

#include <Arduino.h>
#include <cmath>
#include <cstring>
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model.h"
#include "test_vectors.h"

#if USE_I2S_MIC
#include <driver/i2s.h>
#define I2S_WS   25
#define I2S_SD   33
#define I2S_SCK  26
#define I2S_PORT I2S_NUM_0
#endif

constexpr int kLedPin = 2;  // Onboard ESP32 alert LED
constexpr float kAlertThreshold = 0.75f;
constexpr int kWindowsPerClip = 4;  // Aggregate 4 x 1.0s windows into one clip prediction
constexpr int kTensorArenaSize = 64 * 1024;  // 64 KB SRAM arena for INT8 CNN
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

int clip_class_idx = 0;

void setup() {
  Serial.begin(115200);
  pinMode(kLedPin, OUTPUT);
  digitalWrite(kLedPin, LOW);

  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  model = tflite::GetModel(pest_cnn_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: TFLite schema version mismatch!");
    while (true) delay(1000);
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors() failed! Increase kTensorArenaSize.");
    while (true) delay(1000);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

#if USE_I2S_MIC
  const i2s_config_t i2s_config = {
      .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
      .sample_rate = 16000,
      .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
      .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
      .communication_format = I2S_COMM_FORMAT_STAND_I2S,
      .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
      .dma_buf_count = 4,
      .dma_buf_len = 512,
      .use_apll = false,
  };
  const i2s_pin_config_t pin_config = {
      .bck_io_num = I2S_SCK,
      .ws_io_num = I2S_WS,
      .data_out_num = I2S_PIN_NO_CHANGE,
      .data_in_num = I2S_SD,
  };
  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  Serial.println("Edge Acoustic Sensing Ready [INMP441 I2S Clip-Level Mode]");
#else
  Serial.println("Edge Acoustic Sensing Ready [Wokwi Clip-Level Mode]");
#endif
}

void loop() {
  float sum_probs[kNumClasses] = {0.0f};
  unsigned long total_ms = 0;

#if !USE_I2S_MIC
  const int target_vec = clip_class_idx % kNumTestVectors;
  clip_class_idx++;
#endif

  // Run inference across kWindowsPerClip windows and aggregate probabilities
  for (int w = 0; w < kWindowsPerClip; w++) {
#if USE_I2S_MIC
    int32_t i2s_samples[512];
    size_t bytes_read = 0;
    i2s_read(I2S_PORT, i2s_samples, sizeof(i2s_samples), &bytes_read, portMAX_DELAY);
    // TODO: Compute 40x32 Log-Mel Spectrogram via esp-dsp and quantize into input->data.int8
    for (int i = 0; i < kInputElements; i++) {
      input->data.int8[i] = kTestSpectrograms[0][i];
    }
#else
    for (int i = 0; i < kInputElements; i++) {
      input->data.int8[i] = kTestSpectrograms[target_vec][i];
    }
#endif

    const unsigned long t_start = millis();
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("ERROR: Invoke() failed!");
      delay(2000);
      return;
    }
    total_ms += (millis() - t_start);

    for (int c = 0; c < kNumClasses; c++) {
      const float prob = (output->data.int8[c] - kOutputZeroPoint) * kOutputScale;
      sum_probs[c] += (prob > 0.0f) ? prob : 0.0f;
    }
  }

  // Average & normalize probabilities across the entire clip
  float prob_sum = 0.0f;
  float avg_probs[kNumClasses] = {0.0f};
  for (int c = 0; c < kNumClasses; c++) {
    avg_probs[c] = sum_probs[c] / kWindowsPerClip;
    prob_sum += avg_probs[c];
  }

  int best_idx = 0;
  float best_prob = -1.0f;
  float entropy = 0.0f;
  for (int c = 0; c < kNumClasses; c++) {
    if (prob_sum > 0.0f) {
      avg_probs[c] /= prob_sum;
    }
    if (avg_probs[c] > 1e-6f) {
      entropy -= avg_probs[c] * logf(avg_probs[c]);
    }
    if (avg_probs[c] > best_prob) {
      best_prob = avg_probs[c];
      best_idx = c;
    }
  }
  const float norm_entropy = entropy / logf(static_cast<float>(kNumClasses));
  const bool is_background = (strcmp(kClassNames[best_idx], "background") == 0);
  const bool is_unknown = (!is_background) && (best_prob < kAlertThreshold || norm_entropy > 0.45f);

#if !USE_I2S_MIC
  Serial.printf("\n=== Clip Analysis (%d windows, Expected: %s) ===\n",
                kWindowsPerClip, kTestExpectedLabels[target_vec]);
#else
  Serial.printf("\n=== Clip Analysis (%d windows) ===\n", kWindowsPerClip);
#endif
  if (is_unknown) {
    Serial.printf("Prediction: unknown_insect (Top: %s %.2f%% | Entropy: %.2f) | Inference: %lu ms\n",
                  kClassNames[best_idx], best_prob * 100.0f, norm_entropy, total_ms);
  } else {
    Serial.printf("Prediction: %s (%.2f%% | Entropy: %.2f) | Total Inference: %lu ms\n",
                  kClassNames[best_idx], best_prob * 100.0f, norm_entropy, total_ms);
  }
  for (int c = 0; c < kNumClasses; c++) {
    Serial.printf("  %-26s : %.2f%%\n", kClassNames[c], avg_probs[c] * 100.0f);
  }

  // Trigger LED alert for both known pests and unknown insects (but not background)
  if (!is_background && (best_prob >= kAlertThreshold || is_unknown)) {
    digitalWrite(kLedPin, HIGH);
    Serial.println(is_unknown ? ">>> ALERT: Unknown Insect Detected! <<<" : ">>> ALERT: Agricultural Pest Detected! <<<");
  } else {
    digitalWrite(kLedPin, LOW);
  }

  delay(3000);
}
