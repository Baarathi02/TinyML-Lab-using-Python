/*
  Lab 8 - Voice Controlled LED (ESP32 runs the int8 KWS model)

  Expected files in the Arduino sketch folder:
    kws_esp32/
      kws_esp32.ino
      model_data.h

  Laptop sends: ASCII "KWS1" followed by 1960 raw int8 feature bytes.
  The feature extraction and quantization are performed by laptop_kws.py.
*/

#include <Arduino.h>
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

#include "model_data.h"

// ESP32-WROOM-32 DevKit onboard LED is commonly GPIO 2.
// If your board uses a different LED pin, change this value.
constexpr int LED_PIN = 2;
constexpr uint32_t SERIAL_BAUD = 921600;

// Change to 0.90 for the second threshold experiment, then upload again.
float THRESHOLD = 0.70f;
constexpr uint32_t COOLDOWN_MS = 1200;

// The model is small; increase this if AllocateTensors() fails.
constexpr int kTensorArenaSize = 80 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Register the operators used by this CNN.
tflite::MicroMutableOpResolver<5> resolver;

uint8_t featureBuffer[kFeatureBytes];
int featureCount = 0;
uint8_t magicMatched = 0;

uint32_t lastActionMs = 0;
int lastLatchedKeyword = -1;

static bool readFeaturePacket() {
  // Packet format: "KWS1" + kFeatureBytes bytes.
  while (Serial.available()) {
    uint8_t b = (uint8_t)Serial.read();

    if (featureCount == 0) {
      const char magic[] = "KWS1";
      if (b == (uint8_t)magic[magicMatched]) {
        magicMatched++;
        if (magicMatched == 4) {
          magicMatched = 0;
          featureCount = 1; // packet body starts at featureBuffer[0]
        }
      } else {
        magicMatched = (b == 'K') ? 1 : 0;
      }
      continue;
    }

    // featureCount is 1..kFeatureBytes+1 to distinguish packet state.
    featureBuffer[featureCount - 1] = b;
    featureCount++;

    if (featureCount > kFeatureBytes) {
      featureCount = 0;
      return true;
    }
  }
  return false;
}

static void runInference() {
  // Input is [1, 49, 40, 1] int8. The laptop has already applied the
  // exact notebook feature function and input quantization.
  if (input->bytes != kFeatureBytes) {
    Serial.println("ERROR: input tensor size does not match feature packet");
    return;
  }

  memcpy(input->data.int8, featureBuffer, kFeatureBytes);

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("ERROR: Invoke() failed");
    return;
  }

  int bestIndex = 0;
  int8_t bestValue = output->data.int8[0];
  for (int i = 1; i < kNumLabels; ++i) {
    if (output->data.int8[i] > bestValue) {
      bestValue = output->data.int8[i];
      bestIndex = i;
    }
  }

  // Convert quantized output to probability-like softmax score.
  float confidence =
      (static_cast<int>(bestValue) - kOutputZeroPoint) * kOutputScale;

  Serial.print("Prediction: ");
  Serial.print(kLabels[bestIndex]);
  Serial.print(" | confidence: ");
  Serial.println(confidence, 3);

  const uint32_t now = millis();

  // Only "on" (index 2) and "off" (index 3) can change the LED.
  if (bestIndex == 2 || bestIndex == 3) {
    if (confidence >= THRESHOLD &&
        bestIndex != lastLatchedKeyword &&
        (now - lastActionMs >= COOLDOWN_MS || lastActionMs == 0)) {

      if (bestIndex == 2) {
        digitalWrite(LED_PIN, HIGH);
        Serial.println("LED_ACTION: ON");
      } else {
        digitalWrite(LED_PIN, LOW);
        Serial.println("LED_ACTION: OFF");
      }

      lastActionMs = now;
      lastLatchedKeyword = bestIndex;
    } else if (confidence < THRESHOLD) {
      Serial.println("Action ignored: below threshold");
    } else if (bestIndex == lastLatchedKeyword) {
      Serial.println("Action ignored: waiting for a different class");
    } else {
      Serial.println("Action ignored: cooldown");
    }
  } else {
    // Silence or unknown rearms the same keyword for the next utterance.
    lastLatchedKeyword = -1;
  }
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  Serial.begin(SERIAL_BAUD);
  delay(1500);

  Serial.println();
  Serial.println("ESP32 Keyword Spotting - Lab 8");
  Serial.print("Threshold: ");
  Serial.println(THRESHOLD, 2);

  model = tflite::GetModel(model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("ERROR: model schema version mismatch");
    while (true) delay(1000);
  }

  if (resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddMaxPool2D() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk) {
    Serial.println("ERROR: operator registration failed");
    while (true) delay(1000);
  }

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors failed; increase tensor arena");
    while (true) delay(1000);
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.print("Input bytes: ");
  Serial.println(input->bytes);
  Serial.print("Output bytes: ");
  Serial.println(output->bytes);
  Serial.print("arena_used: ");
  Serial.println(interpreter->arena_used_bytes());

  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      input->bytes != kFeatureBytes || output->bytes != kNumLabels) {
    Serial.println("ERROR: unexpected model tensor type/shape");
    while (true) delay(1000);
  }

  Serial.println("READY: start laptop_kws.py");
}

void loop() {
  if (readFeaturePacket()) {
    runInference();
  }
}
