// 생성: 2026-09-11T17:59:30+09:00
// build_model.py 가 생성한 파일 — 직접 수정하지 말 것
// 펌웨어와의 계약: 클래스 순서·입력 크기·정규화 제수가 여기서 고정된다
#ifndef MODEL_DATA_H_
#define MODEL_DATA_H_

#define MODEL_NUM_CLASSES   5
#define MODEL_WINDOW_LEN    50
#define MODEL_NUM_CHANNELS  6
#define MODEL_SAMPLE_RATE   50
#define MODEL_INPUT_DIVISOR 32768.0f

// 모델 출력 인덱스 순서 그대로. 입력 채널 순서는 ax, ay, az, gx, gy, gz
// (포인터까지 const 로 두어, 이 헤더만 include 하고 쓰지 않는 파일에서 unused 경고가 나지 않게 함)
static const char *const MODEL_CLASS_NAMES[] = {
    "down", "idle", "left", "right", "up"
};

extern const unsigned char g_model[];
extern const unsigned int  g_model_len;

#endif  // MODEL_DATA_H_
