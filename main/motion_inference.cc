#include "motion_inference.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

namespace {
const tflite::Model *s_model = nullptr;
tflite::MicroInterpreter *s_interpreter = nullptr;
TfLiteTensor *s_input = nullptr;
TfLiteTensor *s_output = nullptr;

/* Sized for this model's 5 ops (Reshape, Conv2D, MaxPool2D, FullyConnected,
 * Softmax) plus headroom for its small activation tensors. */
constexpr int kTensorArenaSize = 40 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

bool motion_inference_init(void)
{
    s_model = tflite::GetModel(g_model);
    if (s_model->version() != TFLITE_SCHEMA_VERSION) {
        MicroPrintf("Model schema version %lu != supported %d", s_model->version(), TFLITE_SCHEMA_VERSION);
        return false;
    }

    /* Ops actually present in the (re)trained model — TF's Conv1D->TFLite
     * lowering can add dynamic-shape ops (EXPAND_DIMS/SHAPE/STRIDED_SLICE/
     * PACK) on top of the core Reshape/Conv2D/MaxPool2D/FC/Softmax chain,
     * depending on the TensorFlow version used to train it. */
    static tflite::MicroMutableOpResolver<9> resolver;
    resolver.AddReshape();
    resolver.AddConv2D();
    resolver.AddMaxPool2D();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddExpandDims();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();

    static tflite::MicroInterpreter static_interpreter(s_model, resolver, tensor_arena, kTensorArenaSize);
    s_interpreter = &static_interpreter;

    if (s_interpreter->AllocateTensors() != kTfLiteOk) {
        MicroPrintf("AllocateTensors() failed (arena too small?)");
        return false;
    }

    s_input = s_interpreter->input(0);
    s_output = s_interpreter->output(0);
    return true;
}

int motion_inference_run(const motion_sample_t *window, int window_len)
{
    if (s_interpreter == nullptr || window_len != MODEL_WINDOW_LEN) {
        return -1;
    }

    const float in_scale = s_input->params.scale;
    const int in_zero_point = s_input->params.zero_point;
    int8_t *in_data = s_input->data.int8;

    for (int i = 0; i < window_len; ++i) {
        float ax = window[i].ax / MODEL_INPUT_DIVISOR;
        float ay = window[i].ay / MODEL_INPUT_DIVISOR;
        float az = window[i].az / MODEL_INPUT_DIVISOR;
        float gx = window[i].gx / MODEL_INPUT_DIVISOR;
        float gy = window[i].gy / MODEL_INPUT_DIVISOR;
        float gz = window[i].gz / MODEL_INPUT_DIVISOR;
        int base = i * MODEL_NUM_CHANNELS;
        in_data[base + 0] = (int8_t)(ax / in_scale + in_zero_point);
        in_data[base + 1] = (int8_t)(ay / in_scale + in_zero_point);
        in_data[base + 2] = (int8_t)(az / in_scale + in_zero_point);
        in_data[base + 3] = (int8_t)(gx / in_scale + in_zero_point);
        in_data[base + 4] = (int8_t)(gy / in_scale + in_zero_point);
        in_data[base + 5] = (int8_t)(gz / in_scale + in_zero_point);
    }

    if (s_interpreter->Invoke() != kTfLiteOk) {
        MicroPrintf("Invoke() failed");
        return -1;
    }

    /* Same output tensor scale/zero-point for every class, so argmax over
     * raw int8 scores equals argmax over dequantized probabilities. */
    int best_idx = 0;
    int8_t best_val = s_output->data.int8[0];
    for (int i = 1; i < MODEL_NUM_CLASSES; ++i) {
        int8_t v = s_output->data.int8[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}
