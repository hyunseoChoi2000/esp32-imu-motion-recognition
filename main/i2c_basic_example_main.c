/*
 * SPDX-FileCopyrightText: 2024 Espressif Systems (Shanghai) CO LTD
 * SPDX-License-Identifier: Unlicense OR CC0-1.0
 */
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"
#include "esp_log.h"
#include "driver/i2c_master.h"
#include "nvs_flash.h"
#include "esp_netif.h"
#include "esp_event.h"
#include "esp_wifi.h"
#include "esp_timer.h"
#include "esp_http_server.h"
#include "esp_netif_sntp.h"
#include "mdns.h"
#include "led_strip.h"
#include "motion_inference.h"
#include "model_data.h"

static const char *TAG = "SHT2X";
static const char *WEB_TAG = "WEBSRV";
static const char *MOTION_TAG = "MOTION";
#define SHT2X_ADDR 0x40
#define SHT2X_TEMP_CMD 0xF3
#define SHT2X_HUM_CMD 0xF5
#define TIMEOUT_MS 1000
#define WIFI_CONNECTED_BIT BIT0
#define MDNS_HOSTNAME "esp32-sensor"
#define MPU6050_PWR_MGMT_1 0x6B
#define MPU6050_ACCEL_XOUT_H 0x3B
#define MPU6050_SAMPLE_PERIOD_MS (1000 / MODEL_SAMPLE_RATE)

typedef struct {
    i2c_master_bus_handle_t bus;
    i2c_master_dev_handle_t dev;
} sht2x_task_ctx_t;

typedef struct {
    i2c_master_dev_handle_t dev;
    led_strip_handle_t led;
} motion_task_ctx_t;

typedef struct {
    float temperature;
    float humidity;
    bool valid;
} sensor_reading_t;

/* Length-1 "mailbox" queue: sht2x_task overwrites it with the latest reading,
 * HTTP handlers peek it (without consuming) to read the current value. */
static QueueHandle_t s_sensor_queue;

/* CRC-8: polynomial x^8 + x^5 + x^4 + 1, initial value 0.
 * Validate the received bytes before clearing the two status bits. */
static uint8_t sht2x_crc(const uint8_t *data)
{
    uint8_t crc = 0;
    for (int i = 0; i < 2; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x31) : (uint8_t)(crc << 1);
        }
    }
    return crc;
}

static esp_err_t sht2x_measure(i2c_master_dev_handle_t dev, uint8_t command, float *value)
{
    esp_err_t err = i2c_master_transmit(dev, &command, 1, TIMEOUT_MS);
    if (err != ESP_OK) {
        return err;
    }
    /* No-hold mode: STOP after the command, then wait for conversion.
     * 100 ms covers both default-resolution conversions (85/29 ms max).
     * An extra tick ensures the delay is not shortened by tick alignment. */
    vTaskDelay(pdMS_TO_TICKS(100) + 1);
    uint8_t data[3];
    err = i2c_master_receive(dev, data, sizeof(data), TIMEOUT_MS);
    if (err != ESP_OK) {
        return err;
    }
    if (sht2x_crc(data) != data[2]) {
        return ESP_ERR_INVALID_CRC;
    }
    uint16_t raw = ((uint16_t)data[0] << 8 | data[1]) & 0xFFFC;
    if (command == SHT2X_TEMP_CMD) {
        *value = -46.85f + 175.72f * raw / 65536.0f;
    } else {
        *value = -6.0f + 125.0f * raw / 65536.0f;
        if (*value < 0.0f) *value = 0.0f;
        if (*value > 100.0f) *value = 100.0f;
    }
    return ESP_OK;
}

/* Diagnostic helper: probes every valid 7-bit I2C address and logs which
 * ones ACK. Useful for confirming wiring/address when a device won't init. */
static void i2c_bus_scan(i2c_master_bus_handle_t bus)
{
    ESP_LOGI(TAG, "I2C scan starting...");
    for (uint8_t addr = 0x03; addr <= 0x77; ++addr) {
        if (i2c_master_probe(bus, addr, 50) == ESP_OK) {
            ESP_LOGI(TAG, "I2C scan: found device at 0x%02X", addr);
        }
    }
    ESP_LOGI(TAG, "I2C scan done");
}

static void sht2x_task(void *pvParameters)
{
    i2c_master_bus_handle_t bus = ((sht2x_task_ctx_t *)pvParameters)->bus;
    i2c_master_dev_handle_t dev = ((sht2x_task_ctx_t *)pvParameters)->dev;

    while (1) {
        esp_err_t err = i2c_master_probe(bus, SHT2X_ADDR, 100);
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "No response at 0x40 (%s). Check power, GND, SDA/SCL and pull-ups.", esp_err_to_name(err));
            vTaskDelay(pdMS_TO_TICKS(2000));
            continue;
        }
        float temperature, humidity;
        err = sht2x_measure(dev, SHT2X_TEMP_CMD, &temperature);
        if (err == ESP_OK) {
            err = sht2x_measure(dev, SHT2X_HUM_CMD, &humidity);
        }
        if (err == ESP_OK) {
            ESP_LOGI(TAG, "Temperature: %.2f C, Humidity: %.2f %%RH", temperature, humidity);
            sensor_reading_t reading = { .temperature = temperature, .humidity = humidity, .valid = true };
            xQueueOverwrite(s_sensor_queue, &reading);
        } else {
            ESP_LOGE(TAG, "Measurement failed: %s; retrying", esp_err_to_name(err));
        }
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
}

static esp_err_t mpu6050_init(i2c_master_dev_handle_t dev)
{
    /* PWR_MGMT_1 = 0x00 wakes the chip up (it boots in sleep mode). */
    uint8_t cmd[2] = { MPU6050_PWR_MGMT_1, 0x00 };
    return i2c_master_transmit(dev, cmd, sizeof(cmd), TIMEOUT_MS);
}

static esp_err_t mpu6050_read(i2c_master_dev_handle_t dev, motion_sample_t *sample)
{
    uint8_t reg = MPU6050_ACCEL_XOUT_H;
    uint8_t raw[14];
    /* 14 bytes starting at ACCEL_XOUT_H: accel XYZ, temp, gyro XYZ, all big-endian. */
    esp_err_t err = i2c_master_transmit_receive(dev, &reg, 1, raw, sizeof(raw), TIMEOUT_MS);
    if (err != ESP_OK) {
        return err;
    }
    sample->ax = (int16_t)((raw[0] << 8) | raw[1]);
    sample->ay = (int16_t)((raw[2] << 8) | raw[3]);
    sample->az = (int16_t)((raw[4] << 8) | raw[5]);
    /* raw[6..7] is temperature; skipped, the model doesn't use it. */
    sample->gx = (int16_t)((raw[8] << 8) | raw[9]);
    sample->gy = (int16_t)((raw[10] << 8) | raw[11]);
    sample->gz = (int16_t)((raw[12] << 8) | raw[13]);
    return ESP_OK;
}

/* Class -> LED color. Adjust freely; this mapping is just a readable default. */
static void set_led_for_class(led_strip_handle_t led, int class_idx)
{
    uint8_t r = 0, g = 0, b = 0;
    switch (class_idx) {
        case 0: r = 255; break;              /* down  -> red */
        case 1: r = 8; g = 8; b = 8; break;   /* idle  -> dim white */
        case 2: b = 255; break;               /* left  -> blue */
        case 3: r = 255; g = 255; break;      /* right -> yellow */
        case 4: g = 255; break;               /* up    -> green */
        default: break;
    }
    led_strip_set_pixel(led, 0, r, g, b);
    led_strip_refresh(led);
}

static void motion_task(void *pvParameters)
{
    motion_task_ctx_t *ctx = (motion_task_ctx_t *)pvParameters;

    if (mpu6050_init(ctx->dev) != ESP_OK) {
        ESP_LOGE(MOTION_TAG, "MPU6050 init failed; check wiring/address");
        vTaskDelete(NULL);
        return;
    }
    if (!motion_inference_init()) {
        ESP_LOGE(MOTION_TAG, "TFLM init failed");
        vTaskDelete(NULL);
        return;
    }
    ESP_LOGI(MOTION_TAG, "MPU6050 + model ready (%d classes, %d-sample window @ %dHz)",
             MODEL_NUM_CLASSES, MODEL_WINDOW_LEN, MODEL_SAMPLE_RATE);

    static motion_sample_t window[MODEL_WINDOW_LEN];
    int idx = 0;

    while (1) {
        motion_sample_t sample;
        if (mpu6050_read(ctx->dev, &sample) == ESP_OK) {
            /* Plain (non-ESP_LOG) CSV line for the host-side data collector tool:
             * timestamp_us,ax,ay,az,gx,gy,gz — always streamed, harmless to leave on. */
            printf("%lld,%d,%d,%d,%d,%d,%d\n", (long long)esp_timer_get_time(),
                   sample.ax, sample.ay, sample.az, sample.gx, sample.gy, sample.gz);
            window[idx++] = sample;
            if (idx >= MODEL_WINDOW_LEN) {
                idx = 0;
                int class_idx = motion_inference_run(window, MODEL_WINDOW_LEN);
                if (class_idx >= 0) {
                    ESP_LOGI(MOTION_TAG, "Predicted: %s", MODEL_CLASS_NAMES[class_idx]);
                    set_led_for_class(ctx->led, class_idx);
                }
            }
        } else {
            ESP_LOGE(MOTION_TAG, "MPU6050 read failed; retrying");
        }
        vTaskDelay(pdMS_TO_TICKS(MPU6050_SAMPLE_PERIOD_MS));
    }
}

static esp_err_t root_get_handler(httpd_req_t *req)
{
    static const char html[] =
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
        "<title>SHT2x Monitor</title>"
        "<style>body{font-family:sans-serif;text-align:center;margin-top:15vh}"
        "div{font-size:3em;margin:0.2em}</style></head><body>"
        "<div><span id=\"t\">--</span> &deg;C</div>"
        "<div><span id=\"h\">--</span> %RH</div>"
        "<script>"
        "async function update(){"
        "try{const r=await fetch('/data');const d=await r.json();"
        "document.getElementById('t').textContent=d.valid?d.temperature.toFixed(2):'--';"
        "document.getElementById('h').textContent=d.valid?d.humidity.toFixed(2):'--';"
        "}catch(e){}}"
        "update();setInterval(update,2000);"
        "</script></body></html>";
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, html, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t data_get_handler(httpd_req_t *req)
{
    sensor_reading_t reading = { 0 };
    xQueuePeek(s_sensor_queue, &reading, 0);

    char buf[96];
    int len = snprintf(buf, sizeof(buf), "{\"temperature\":%.2f,\"humidity\":%.2f,\"valid\":%s}",
                        reading.temperature, reading.humidity, reading.valid ? "true" : "false");
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, buf, len);
}

static void wifi_event_handler(void *arg, esp_event_base_t event_base, int32_t event_id, void *event_data)
{
    EventGroupHandle_t wifi_event_group = (EventGroupHandle_t)arg;
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *event = (wifi_event_sta_disconnected_t *)event_data;
        ESP_LOGW(WEB_TAG, "WiFi disconnected (reason=%d); retrying", event->reason);
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(WEB_TAG, "Got IP: " IPSTR, IP2STR(&event->ip_info.ip));
        xEventGroupSetBits(wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

/* Blocks up to 10s for an NTP sync. On failure (no internet, NTP server
 * unreachable, etc.) logs a warning and returns so the caller can continue
 * without a valid clock rather than getting stuck. */
static void sync_time(void)
{
    ESP_LOGI(WEB_TAG, "Starting NTP time sync...");
    esp_sntp_config_t config = ESP_NETIF_SNTP_DEFAULT_CONFIG("pool.ntp.org");
    esp_err_t err = esp_netif_sntp_init(&config);
    if (err != ESP_OK) {
        ESP_LOGW(WEB_TAG, "NTP init failed: %s", esp_err_to_name(err));
        return;
    }

    err = esp_netif_sntp_sync_wait(pdMS_TO_TICKS(10000));
    if (err != ESP_OK) {
        ESP_LOGW(WEB_TAG, "NTP sync failed or timed out (%s); system clock may be wrong", esp_err_to_name(err));
        return;
    }

    setenv("TZ", "KST-9", 1);
    tzset();
    time_t now = time(NULL);
    struct tm timeinfo;
    localtime_r(&now, &timeinfo);
    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &timeinfo);
    ESP_LOGI(WEB_TAG, "Time synced: %s (KST)", buf);
}

/* One-shot setup task: connects WiFi and starts the HTTP server, then exits.
 * httpd_start() spawns its own worker task to serve requests afterwards. */
static void web_server_task(void *pvParameters)
{
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    EventGroupHandle_t wifi_event_group = xEventGroupCreate();
    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, wifi_event_group));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, wifi_event_group));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid = CONFIG_WIFI_SSID,
            .password = CONFIG_WIFI_PASSWORD,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(WEB_TAG, "Connecting to WiFi SSID: %s", CONFIG_WIFI_SSID);
    xEventGroupWaitBits(wifi_event_group, WIFI_CONNECTED_BIT, pdFALSE, pdTRUE, portMAX_DELAY);

    sync_time();

    ESP_ERROR_CHECK(mdns_init());
    ESP_ERROR_CHECK(mdns_hostname_set(MDNS_HOSTNAME));
    ESP_ERROR_CHECK(mdns_instance_name_set("SHT2x Temperature/Humidity Monitor"));
    ESP_ERROR_CHECK(mdns_service_add(NULL, "_http", "_tcp", 80, NULL, 0));
    ESP_LOGI(WEB_TAG, "mDNS started: http://%s.local/", MDNS_HOSTNAME);

    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    httpd_handle_t server = NULL;
    ESP_ERROR_CHECK(httpd_start(&server, &config));

    httpd_uri_t root_uri = { .uri = "/", .method = HTTP_GET, .handler = root_get_handler };
    httpd_uri_t data_uri = { .uri = "/data", .method = HTTP_GET, .handler = data_get_handler };
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &root_uri));
    ESP_ERROR_CHECK(httpd_register_uri_handler(server, &data_uri));

    ESP_LOGI(WEB_TAG, "Web server started");
    vTaskDelete(NULL);
}

void app_main(void)
{
    static sht2x_task_ctx_t ctx;
    s_sensor_queue = xQueueCreate(1, sizeof(sensor_reading_t));
    i2c_master_bus_config_t bus_config = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = CONFIG_I2C_MASTER_SDA,
        .scl_io_num = CONFIG_I2C_MASTER_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_config, &ctx.bus));
    i2c_device_config_t dev_config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = SHT2X_ADDR,
        .scl_speed_hz = CONFIG_I2C_MASTER_FREQUENCY,
    };
    ESP_ERROR_CHECK(i2c_master_bus_add_device(ctx.bus, &dev_config, &ctx.dev));
    ESP_LOGI(TAG, "SHT2x: SDA=%d SCL=%d address=0x40 frequency=%d Hz",
             CONFIG_I2C_MASTER_SDA, CONFIG_I2C_MASTER_SCL, CONFIG_I2C_MASTER_FREQUENCY);
    vTaskDelay(pdMS_TO_TICKS(50) + 1);

    i2c_bus_scan(ctx.bus);

    /* MPU6050 lives on its own I2C bus/port (separate SDA/SCL pins from the
     * SHT2x's) since that's how it's physically wired. */
    i2c_master_bus_handle_t mpu6050_bus;
    i2c_master_bus_config_t mpu6050_bus_config = {
        .i2c_port = I2C_NUM_1,
        .sda_io_num = CONFIG_MPU6050_SDA_GPIO,
        .scl_io_num = CONFIG_MPU6050_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    ESP_ERROR_CHECK(i2c_new_master_bus(&mpu6050_bus_config, &mpu6050_bus));
    ESP_LOGI(MOTION_TAG, "MPU6050 bus: SDA=%d SCL=%d", CONFIG_MPU6050_SDA_GPIO, CONFIG_MPU6050_SCL_GPIO);
    i2c_bus_scan(mpu6050_bus);

    static motion_task_ctx_t motion_ctx;
    i2c_device_config_t mpu6050_config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = CONFIG_MPU6050_ADDR,
        .scl_speed_hz = CONFIG_I2C_MASTER_FREQUENCY,
    };
    ESP_ERROR_CHECK(i2c_master_bus_add_device(mpu6050_bus, &mpu6050_config, &motion_ctx.dev));

    led_strip_config_t led_config = {
        .strip_gpio_num = CONFIG_RGB_LED_GPIO,
        .max_leds = 1,
    };
    led_strip_rmt_config_t rmt_config = {
        .resolution_hz = 10 * 1000 * 1000,
    };
    ESP_ERROR_CHECK(led_strip_new_rmt_device(&led_config, &rmt_config, &motion_ctx.led));
    led_strip_clear(motion_ctx.led);

    xTaskCreate(sht2x_task, "sht2x_task", 4096, &ctx, 5, NULL);
    xTaskCreate(web_server_task, "web_server_task", 6144, NULL, 5, NULL);
    xTaskCreate(motion_task, "motion_task", 8192, &motion_ctx, 5, NULL);
}
