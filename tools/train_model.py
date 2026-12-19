#!/usr/bin/env python3
"""IMU 제스처 분류 모델 학습 스크립트.

data/ 아래 <label>_NN.csv 파일들(imu_collector.py로 수집한 것)을 읽어서
Conv1D 기반 소형 신경망을 학습하고, INT8 양자화된 TFLite 모델을
main/data_model/model_data.cc / model_data.h로 내보냅니다.

실행:
    tools/.venv/bin/python tools/train_model.py --data data --out main/data_model
"""
import argparse
import re
from pathlib import Path

import numpy as np
import tensorflow as tf

WINDOW_LEN = 50
NUM_CHANNELS = 6
SAMPLE_RATE = 50
INPUT_DIVISOR = 32768.0
COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]  # _us는 무시


def load_csv(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        header = f.readline().strip().split(",")
        col_idx = [header.index(c) for c in COLUMNS]
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != len(header):
                continue
            rows.append([float(parts[i]) for i in col_idx])
    return np.array(rows, dtype=np.float32)


def to_windows(samples: np.ndarray, stride: int = 10) -> list:
    """가변 길이 녹화를 고정 길이(WINDOW_LEN) 윈도우 여러 개로 자름.
    길이가 부족하면 마지막 샘플을 반복해서 채움."""
    n = len(samples)
    if n == 0:
        return []
    if n < WINDOW_LEN:
        pad = np.repeat(samples[-1:], WINDOW_LEN - n, axis=0)
        return [np.concatenate([samples, pad], axis=0)]
    windows = []
    start = 0
    while start + WINDOW_LEN <= n:
        windows.append(samples[start:start + WINDOW_LEN])
        start += stride
    return windows


def load_dataset(data_dir: Path):
    pattern = re.compile(r"^(.*)_(\d+)$")
    X, y, labels_seen = [], [], set()
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"'{data_dir}'에 csv 파일이 없습니다.")
    for f in files:
        m = pattern.match(f.stem)
        label = m.group(1) if m else f.stem
        labels_seen.add(label)
        raw = load_csv(f)
        for w in to_windows(raw):
            X.append(w / INPUT_DIVISOR)
            y.append(label)
    class_names = sorted(labels_seen)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    X = np.stack(X).astype(np.float32)
    y = np.array([class_to_idx[label] for label in y], dtype=np.int32)
    print(f"클래스: {class_names}")
    for c in class_names:
        print(f"  {c}: {np.sum(y == class_to_idx[c])}개 윈도우")
    return X, y, class_names


def build_model(num_classes: int) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW_LEN, NUM_CHANNELS)),
        tf.keras.layers.Conv1D(8, 5, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])


def quantize_to_tflite(model: tf.keras.Model, X_train: np.ndarray) -> bytes:
    def representative_dataset():
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)
        for i in idx:
            yield [X_train[i:i + 1]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def write_model_data(tflite_bytes: bytes, class_names: list, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    header_path = out_dir / "model_data.h"
    src_path = out_dir / "model_data.cc"

    names_c = ", ".join(f'"{c}"' for c in class_names)
    header_path.write_text(f"""// tools/train_model.py 가 생성한 파일 — 직접 수정하지 말 것
// 펌웨어와의 계약: 클래스 순서·입력 크기·정규화 제수가 여기서 고정된다
#ifndef MODEL_DATA_H_
#define MODEL_DATA_H_

#define MODEL_NUM_CLASSES   {len(class_names)}
#define MODEL_WINDOW_LEN    {WINDOW_LEN}
#define MODEL_NUM_CHANNELS  {NUM_CHANNELS}
#define MODEL_SAMPLE_RATE   {SAMPLE_RATE}
#define MODEL_INPUT_DIVISOR {INPUT_DIVISOR}f

// 모델 출력 인덱스 순서 그대로. 입력 채널 순서는 ax, ay, az, gx, gy, gz
static const char *const MODEL_CLASS_NAMES[] = {{
    {names_c}
}};

extern const unsigned char g_model[];
extern const unsigned int  g_model_len;

#endif  // MODEL_DATA_H_
""")

    lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[i:i + 12]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    body = "\n".join(lines)
    src_path.write_text(f"""// tools/train_model.py 가 생성한 파일
#include "model_data.h"

alignas(16) const unsigned char g_model[] = {{
{body}
}};
const unsigned int g_model_len = {len(tflite_bytes)};
""")
    print(f"저장됨: {header_path}")
    print(f"저장됨: {src_path} ({len(tflite_bytes)} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("main/data_model"))
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    X, y, class_names = load_dataset(args.data)

    n = len(X)
    idx = np.random.default_rng(0).permutation(n)
    split = max(1, int(n * 0.85))
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = (X[val_idx], y[val_idx]) if len(val_idx) else (X_train, y_train)

    model = build_model(len(class_names))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=16, verbose=2)

    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"검증 정확도: {acc:.2f}")

    tflite_bytes = quantize_to_tflite(model, X_train)
    write_model_data(tflite_bytes, class_names, args.out)


if __name__ == "__main__":
    main()
