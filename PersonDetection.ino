#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "esp_heap_caps.h"
#include "model_data.h"

// ---------------- Configuration ----------------

#define LED_PIN 2
#define LED_ON HIGH
#define LED_OFF LOW

#define BAUD_RATE 921600

constexpr int IMAGE_WIDTH = 96;
constexpr int IMAGE_HEIGHT = 96;
constexpr int IMAGE_SIZE = 96 * 96;

constexpr int PERSON_INDEX = 1;
constexpr int NO_PERSON_INDEX = 0;

constexpr float THRESHOLD = 0.50f;

// Tensor arena reserved in RAM
constexpr int ARENA_SIZE = 120 * 1024;

// ---------------- Global variables ----------------

uint8_t* tensor_arena = nullptr;

const tflite::Model* model = nullptr;

tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

bool modelReady = false;

unsigned long lastResultTime = 0;

// ---------------- Error handler ----------------

void reportError(const char* message) {

  digitalWrite(LED_PIN, LED_OFF);

  Serial.print("ERROR,");
  Serial.println(message);
}

// ---------------- Setup ----------------

void setup() {

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LED_OFF);

  Serial.setRxBufferSize(16384);
  Serial.begin(BAUD_RATE);
  Serial.setTimeout(2000);

  delay(1000);

  Serial.println("BOOT,ESP32 Person Detection");

  static tflite::MicroErrorReporter error_reporter;

  // Load model from flash memory
  model = tflite::GetModel(g_model_data);

  if (model->version() != TFLITE_SCHEMA_VERSION) {
    reportError("Model schema mismatch");
    return;
  }

  // Allocate tensor arena in RAM
  tensor_arena = (uint8_t*) heap_caps_malloc(
    ARENA_SIZE,
    MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT
  );

  if (tensor_arena == nullptr) {
    reportError("Tensor arena allocation failed");
    return;
  }

  // Register required model operations
  static tflite::MicroMutableOpResolver<5> resolver;

  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();

  // Create TensorFlow Lite Micro interpreter
  static tflite::MicroInterpreter static_interpreter(
    model,
    resolver,
    tensor_arena,
    ARENA_SIZE,
    &error_reporter
  );

  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    reportError("AllocateTensors failed");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  // Validate model input
  if (
    input->type != kTfLiteInt8 ||
    input->bytes != IMAGE_SIZE ||
    input->dims->size != 4 ||
    input->dims->data[0] != 1 ||
    input->dims->data[1] != 96 ||
    input->dims->data[2] != 96 ||
    input->dims->data[3] != 1
  ) {
    reportError("Invalid model input");
    return;
  }

  // Validate model output
  if (
    output->type != kTfLiteInt8 ||
    output->bytes != 2
  ) {
    reportError("Invalid model output");
    return;
  }

  modelReady = true;

  Serial.println("MODEL_LOADED");

  Serial.printf(
    "MODEL_SIZE,%u\n",
    g_model_data_len
  );

  Serial.printf(
    "ARENA_ALLOCATED,%u\n",
    ARENA_SIZE
  );

  Serial.printf(
    "ARENA_USED,%u\n",
    (unsigned int) interpreter->arena_used_bytes()
  );

  Serial.printf(
    "FREE_HEAP,%u\n",
    ESP.getFreeHeap()
  );

  Serial.println("READY");
}

// ---------------- Main loop ----------------

void loop() {

  if (!modelReady) {
    digitalWrite(LED_PIN, LED_OFF);
    delay(100);
    return;
  }

  // Switch off LED when camera communication stops
  if (millis() - lastResultTime > 5000) {
    digitalWrite(LED_PIN, LED_OFF);
  }

  if (Serial.available() == 0) {
    delay(1);
    return;
  }

  // Wait for the frame start marker
  int command = Serial.read();

  if (command != 'F') {
    return;
  }

  // Receive exactly 9216 grayscale bytes
  size_t received = Serial.readBytes(
    reinterpret_cast<char*>(input->data.int8),
    IMAGE_SIZE
  );

  if (received != IMAGE_SIZE) {

    reportError("Incomplete frame");

    // Require a reset after a broken frame
    modelReady = false;
    return;
  }

  // Convert uint8 pixels (0..255)
  // into int8 pixels (-128..127)
  for (int i = 0; i < IMAGE_SIZE; i++) {

    uint8_t pixel =
      static_cast<uint8_t>(input->data.int8[i]);

    input->data.int8[i] =
      static_cast<int8_t>((int)pixel - 128);
  }

  // Measure inference time
  unsigned long startTime = micros();

  TfLiteStatus status = interpreter->Invoke();

  unsigned long elapsed = micros() - startTime;

  if (status != kTfLiteOk) {
    reportError("Inference failed");
    return;
  }

  float inferenceTime = elapsed / 1000.0f;

  // Dequantize model output
  float personScore =
    (output->data.int8[PERSON_INDEX] -
     output->params.zero_point) *
     output->params.scale;

  float noPersonScore =
    (output->data.int8[NO_PERSON_INDEX] -
     output->params.zero_point) *
     output->params.scale;

  bool personDetected = personScore >= THRESHOLD;

  // LED control is performed entirely on ESP32
  if (personDetected) {
    digitalWrite(LED_PIN, LED_ON);
  } else {
    digitalWrite(LED_PIN, LED_OFF);
  }

  lastResultTime = millis();

  // Return result to laptop
  Serial.printf(
    "RESULT,%.4f,%.4f,%d,%.2f\n",
    personScore,
    noPersonScore,
    personDetected ? 1 : 0,
    inferenceTime
  );

  delay(1);
}