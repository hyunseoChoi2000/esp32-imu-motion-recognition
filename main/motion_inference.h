#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One raw MPU6050 sample: accelerometer + gyroscope, as read directly from
 * the sensor's 16-bit registers (no unit conversion — the model was trained
 * on raw counts divided by MODEL_INPUT_DIVISOR). */
typedef struct {
    int16_t ax, ay, az;
    int16_t gx, gy, gz;
} motion_sample_t;

/* Sets up the TFLM interpreter. Must be called once before motion_inference_run().
 * Returns false if the model/interpreter failed to initialize. */
bool motion_inference_init(void);

/* Runs inference on a window of exactly MODEL_WINDOW_LEN samples.
 * Returns the predicted class index (0..MODEL_NUM_CLASSES-1), or -1 on error. */
int motion_inference_run(const motion_sample_t *window, int window_len);

#ifdef __cplusplus
}
#endif
