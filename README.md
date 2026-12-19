# ESP32 IMU 동작 인식 (TinyML)

ESP32-S3 보드에 MPU6050 관성 센서(IMU)를 연결하고, 보드 위에서 직접 돌아가는 작은 신경망(TensorFlow Lite Micro)으로 **손동작 5가지(위·아래·왼쪽·오른쪽·정지)를 실시간 인식**하는 프로젝트입니다.
인식 결과에 따라 보드의 RGB LED 색이 바뀌고, 동시에 SHT2x 온습도 센서 값을 Wi-Fi 웹 페이지로 보여줍니다.

<p align="center">
  <img src="docs/hardware.jpg" width="480" alt="브레드보드 위 ESP32-S3-DevKitC-1과 MPU-6050 센서 연결">
  <br><em>브레드보드에 직접 구성한 하드웨어 — ESP32-S3-DevKitC-1 + MPU-6050 (I2C)</em>
</p>


## 주요 기능

| 기능 | 내용 |
|---|---|
| 동작 인식 | MPU6050 가속도·자이로 6축 데이터를 50Hz로 읽어, 50샘플(1초) 단위로 INT8 양자화 모델 추론 |
| 결과 표시 | 클래스별 LED 색상 — up: 초록, down: 빨강, left: 파랑, right: 노랑, idle: 흐린 흰색 |
| 온습도 모니터 | SHT2x 센서를 I2C로 읽고 CRC-8로 데이터 검증 |
| 웹 서버 | Wi-Fi 연결 후 `http://esp32-sensor.local/` 에서 온습도 실시간 확인 (mDNS, `/data` JSON API) |
| 시간 동기화 | NTP로 시각 동기화 (KST) |
| 데이터 수집 도구 | 시리얼로 들어오는 IMU 데이터를 라벨별 CSV로 저장하는 GUI 프로그램 (Python/Tkinter) |
| 모델 학습 도구 | CSV → Conv1D 모델 학습 → INT8 TFLite 변환 → 펌웨어용 C 배열 생성까지 자동화 |

## 개발 과정

ESP32를 처음 다뤄 보며, 5일 동안 기능을 한 단계씩 쌓아 올려 최종 프로젝트를 완성했습니다.

| 단계 | 내용 |
|---|---|
| 1. 첫 실행 | Hello World 예제로 개발 환경 구성, 보드 플래시·시리얼 모니터 확인 |
| 2. 센서 연결 | I2C로 SHT20 온습도 센서 연결, 측정값 읽기 |
| 3. 네트워크 | Wi-Fi 연결, NTP 시간 동기화 |
| 4. 웹 서버 | 보드에 웹 서버를 올려 브라우저에서 데이터 확인 |
| 5. 동작 인식 | MPU-6050 데이터 수집 → TinyML 모델 배포, 앞 단계 기능과 통합 |

## 시스템 구성

```
[MPU6050] --I2C--┐                         ┌--> RGB LED (인식 결과)
                 ├--> ESP32-S3 (FreeRTOS) --┤
[SHT2x]  --I2C--┘    · motion_task  (추론)  └--> Wi-Fi 웹 서버 (온습도)
                     · sht2x_task   (측정)
                     · web_server_task
```

- 센서별로 **I2C 버스를 따로** 두고, 기능마다 FreeRTOS 태스크를 나눠 동시에 동작
- 온습도 값은 길이 1짜리 큐를 "우편함"처럼 써서 측정 태스크와 웹 서버가 최신 값만 주고받음

## 머신러닝 파이프라인

1. **데이터 수집** — `tools/imu_collector.py`
   보드가 시리얼로 보내는 `timestamp_us,ax,ay,az,gx,gy,gz` 줄을 받아 동작별 CSV로 저장 (`data/`)
2. **학습 및 변환** — `tools/train_model.py`
   - 1초(50샘플) 윈도우로 자르기 (stride 10)
   - 모델: `Conv1D(8) → MaxPool → Conv1D(16) → MaxPool → Dense(16) → Dense(5, softmax)`
   - 대표 데이터셋으로 **INT8 전체 양자화** → `main/data_model/model_data.cc` 자동 생성
3. **보드 위 추론** — `main/motion_inference.cc`
   TFLM 인터프리터 + 40KB 텐서 아레나, 입력 정규화·양자화 후 argmax로 클래스 결정

## 폴더 구조

```
main/
  i2c_basic_example_main.c   # 센서, 태스크, Wi-Fi/웹 서버, LED
  motion_inference.cc/.h     # TFLite Micro 추론
  data_model/                # 학습된 모델 (C 배열)
  Kconfig.projbuild          # 핀, Wi-Fi 등 menuconfig 설정 항목
tools/
  imu_collector.py           # IMU 데이터 수집 GUI
  train_model.py             # 모델 학습 + INT8 변환
data/                        # 수집한 동작 데이터 (CSV)
partitions.csv               # 16MB 플래시용 파티션 (앱 4MB)
```

## 빌드 방법

ESP-IDF 환경이 필요합니다.

```bash
idf.py set-target esp32s3
idf.py menuconfig      # Example Configuration에서 Wi-Fi SSID/비밀번호, 핀 번호 설정
idf.py -p <PORT> flash monitor
```

모델 다시 학습하기:

```bash
pip install numpy tensorflow pyserial
python tools/train_model.py --data data --out main/data_model
```

## 기술 스택

ESP32-S3 · ESP-IDF · FreeRTOS · I2C · TensorFlow Lite Micro · Python · TensorFlow/Keras · Wi-Fi/HTTP · mDNS · NTP

## 진행 방식

**개인 프로젝트**로 하드웨어 연결, 펌웨어 개발, 데이터 수집 도구 개발을 진행했습니다.
동작 인식 모델은 실습에서 제공된 학습 파이프라인으로 학습된 모델을 받아 보드에 배포·연동했습니다.

## 배운 점

**1. 처음 해 본 하드웨어 작업, 로그를 읽으며 하나씩 해결**
브레드보드 위에 칩과 센서를 직접 연결하고, 노트북에서 작성한 코드를 보드에 올려(플래시) 실제로 동작하는지 확인하는 과정이 모두 처음이었습니다. 문제가 생길 때마다 터미널 출력과 오류 로그를 근거로 AI 도구에 질문하며 원인을 찾아 수정했고, 이를 통해 **로그를 읽고 문제를 좁혀 가는 디버깅 방법**을 익혔습니다.

**2. 개발 환경 정리의 중요성**
프로젝트 도중 실행 파일과 빌드 결과물이 정리되지 않아 빌드와 실행이 원활하지 않았고, 이를 해결하는 데 상당한 시간이 걸렸습니다. 코드만큼이나 **실행 환경을 체계적으로 구성하고 관리하는 것**이 중요하다는 것을 배웠습니다.

**3. 직접 모은 센서 데이터, 예외 상황이 성능을 바꾼다**
수집 도구로 동작 감지 센서의 값을 직접 모았습니다. 강사님의 조언을 듣고, 평범한 움직임만 넣은 경우와 일부러 흔드는 등 예외적인 움직임까지 포함한 경우를 다양한 센서값으로 직접 비교해 보니 성능에 차이가 있었습니다. 실제 사용 환경의 다양한 움직임을 데이터에 담아야 모델이 안정적으로 동작한다는 것을 배웠습니다.

**4. 모델과 펌웨어 사이의 약속**
클래스 순서, 입력 길이(50샘플), 정규화 값이 `model_data.h`에 고정되어 있어, 펌웨어가 센서 값을 모델이 학습한 형식과 정확히 같게 넣어 주어야 했습니다. 학습 쪽과 보드 쪽의 입력 형식이 조금만 달라도 인식이 틀어질 수 있다는 것을 알게 되었습니다.

**5. FreeRTOS로 여러 작업 동시에 처리하기**
센서 측정, 동작 인식, 웹 서버를 각각의 태스크로 나누어 동시에 실행했습니다. 작업을 태스크로 분리하면 하나가 느려져도 다른 기능이 멈추지 않는다는 것을 경험했습니다.
