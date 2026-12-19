idf_component_register(SRCS "i2c_basic_example_main.c" "motion_inference.cc" "data_model/model_data.cc"
                       INCLUDE_DIRS "." "data_model"
                       PRIV_REQUIRES esp_driver_i2c esp_wifi esp_event esp_netif nvs_flash esp_http_server mdns esp_timer)
