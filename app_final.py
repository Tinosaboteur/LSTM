import pandas as pd
import numpy as np
import pickle
import os
import json
import requests
from datetime import datetime, timedelta
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

# --- CẤU HÌNH ---
MODEL_FILENAME = "weather_model_v6.h5"
SCALER_FILENAME = "scaler_v6.pkl"
PORT = 5000

# Cấu hình Model
N_PAST = 24
TRAIN_COLS = [
    'temp', 'feelslike', 'precip', 'windspeed', 'visibility',
    'surface_pressure', 'cloudcover', 'rh', 'dewpoint',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
]

app = Flask(__name__)
model = None
scaler = None

# --- CUSTOM LAYER ---
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)
    def build(self, input_shape):
        self.W = self.add_weight(name='att_w', shape=(input_shape[-1], input_shape[-1]), initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight(name='att_b', shape=(input_shape[-1],), initializer='zeros', trainable=True)
        self.u = self.add_weight(name='att_u', shape=(input_shape[-1], 1), initializer='glorot_uniform', trainable=True)
        super(Attention, self).build(input_shape)
    def call(self, x):
        u_it = K.tanh(K.dot(x, self.W) + self.b)
        att = K.softmax(K.squeeze(K.dot(u_it, self.u), -1))
        return K.sum(x * K.expand_dims(att, -1), axis=1)
    def compute_output_shape(self, input_shape): return (input_shape[0], input_shape[-1])
    def get_config(self): return super(Attention, self).get_config()

# --- HÀM TÍNH TOÁN ---
def calculate_feels_like(temp_c, rh, wind_speed_kmh):
    temp_f = temp_c * 9/5 + 32
    wind_speed_mph = wind_speed_kmh / 1.60934
    cond_heat = (temp_f >= 80) & (rh >= 40)
    cond_chill = (temp_f <= 50) & (wind_speed_mph > 3)
    hi = -42.379 + 2.049*temp_f + 10.143*rh - 0.224*temp_f*rh - 6.837e-3*temp_f**2 - 5.481e-2*rh**2 + 1.228e-3*temp_f**2*rh + 8.528e-4*temp_f*rh**2 - 1.99e-6*temp_f**2*rh**2
    hi_c = (hi - 32) * 5/9
    wc = 35.74 + 0.6215*temp_f - 35.75*(wind_speed_mph**0.16) + 0.4275*temp_f*(wind_speed_mph**0.16)
    wc_c = (wc - 32) * 5/9
    return np.select([cond_heat, cond_chill], [hi_c, wc_c], default=temp_c)

def calculate_visibility(temp_c, dewpoint_c):
    spread = temp_c - dewpoint_c
    return np.select([spread < 1.0, spread < 2.5], [0.5, 2.0], default=10.0)

def prepare_input_data(df):
    df['feelslike'] = calculate_feels_like(df['temperature_2m'], df['relativehumidity_2m'], df['windspeed_10m'])
    df['visibility'] = calculate_visibility(df['temperature_2m'], df['dewpoint_2m'])

    df = df.rename(columns={
        'temperature_2m': 'temp', 'precipitation': 'precip',
        'windspeed_10m': 'windspeed', 'relativehumidity_2m': 'rh',
        'dewpoint_2m': 'dewpoint', 'cloud_cover': 'cloudcover', 'cloudcover': 'cloudcover'
    })

    df['precip'] = np.log1p(df['precip'])

    df.index = pd.to_datetime(df.index)
    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)

    df_input = df[TRAIN_COLS].tail(N_PAST)
    if len(df_input) < N_PAST: raise ValueError(f"Thiếu dữ liệu: {len(df_input)}/{N_PAST}")
    return df_input

def get_weather_icon(precip_mm, cloudcover, hour, windspeed, visibility, uv_index):
    is_day = 6 <= hour < 18
    if precip_mm > 0.2: return 'rain'
    if visibility < 2.0: return 'fog'
    if windspeed > 30: return 'wind'
    if uv_index >= 7 and is_day: return 'high-uv' 
    if cloudcover > 70: return 'cloudy'
    if cloudcover > 30: return 'partly-cloudy-day' if is_day else 'partly-cloudy-night'
    return 'clear-day' if is_day else 'clear-night'

# --- KHỞI TẠO ---
def initialize_app():
    global model, scaler
    print("--- Đang khởi tạo Weather AI Service (v6 + OpenMeteo UV) ---")
    if os.path.exists(SCALER_FILENAME):
        with open(SCALER_FILENAME, 'rb') as f: scaler = pickle.load(f)
        print("✅ Đã load Scaler v6.")
    if os.path.exists(MODEL_FILENAME):
        model = load_model(MODEL_FILENAME, custom_objects={'Attention': Attention, 'rain_weighted_loss': 'mse'})
        print("✅ Đã load Model v6.")

# --- API ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        locations = data.get('locations', [])
        if not locations and 'lat' in data: locations = [{'lat': data['lat'], 'lon': data['lon']}]

        results = []
        for loc in locations:
            lat, lon = float(loc['lat']), float(loc['lon'])

            # 1. Gọi OpenMeteo: Lấy thêm uv_index
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude": lat, "longitude": lon,
                # Thêm uv_index vào request
                "hourly": "temperature_2m,relativehumidity_2m,dewpoint_2m,precipitation,windspeed_10m,surface_pressure,cloud_cover,uv_index",
                "past_days": 2, "forecast_days": 1, "timezone": "Asia/Ho_Chi_Minh"
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            meteo_data = resp.json()

            # Tạo DataFrame gốc chứa cả quá khứ và tương lai (có UV)
            df_full = pd.DataFrame(meteo_data['hourly'])
            df_full['time'] = pd.to_datetime(df_full['time'])
            df_full = df_full.set_index('time')

            # Tách dữ liệu quá khứ để đưa vào AI Model
            now = pd.Timestamp.now(tz='Asia/Ho_Chi_Minh').tz_localize(None)
            df_past = df_full[df_full.index <= now].sort_index()

            # 2. AI Model Dự báo (Temp, Rain, Wind...)
            input_df = prepare_input_data(df_past)
            input_scaled = scaler.transform(input_df).reshape(1, N_PAST, len(TRAIN_COLS))
            pred_scaled = model.predict(input_scaled, verbose=0)[0]

            dummy = np.zeros((5, len(TRAIN_COLS)))
            dummy[:, [0, 1, 2, 3, 4]] = pred_scaled
            pred_inverse = scaler.inverse_transform(dummy)

            forecast_hours = []
            current_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

            for i in range(5):
                timestamp = current_hour + timedelta(hours=i)

                # --- LẤY UV TỪ OPENMETEO ---
                # Tìm trong df_full giá trị uv_index tại thời điểm timestamp
                try:
                    # Dùng asof để tìm thời điểm gần nhất nếu không khớp chính xác (phòng hờ)
                    # Nhưng thường OpenMeteo trả về đúng từng giờ
                    uv_val = df_full.loc[timestamp]['uv_index']
                    # Xử lý trường hợp NaN
                    if pd.isna(uv_val): uv_val = 0.0
                except KeyError:
                    uv_val = 0.0 # Fallback nếu không tìm thấy giờ đó

                # --- LẤY CÁC CHỈ SỐ TỪ AI MODEL ---
                raw_precip_log = pred_inverse[i, 2]
                raw_precip_mm = np.expm1(raw_precip_log)
                precip_val = max(0, raw_precip_mm)

                precipprob = 0
                if precip_val > 1.0: precipprob = 90
                elif precip_val > 0.5: precipprob = 70
                elif precip_val > 0.2: precipprob = 50
                elif precip_val > 0.05: precipprob = 30

                temp = round(pred_inverse[i, 0], 1)
                feelslike = round(pred_inverse[i, 1], 1)
                wind = round(pred_inverse[i, 3], 1)
                vis = round(pred_inverse[i, 4], 1)

                last_cloud = input_df['cloudcover'].iloc[-1]

                # Truyền thêm uv_val vào hàm icon
                icon = get_weather_icon(precip_val, last_cloud, timestamp.hour, wind, vis, uv_val)

                forecast_hours.append({
                    "datetime": timestamp.strftime('%H:%M:%S'),
                    "temp": temp, "feelslike": feelslike,
                    "precip": round(precip_val, 2), "precipprob": precipprob,
                    "windspeed": wind, "visibility": vis,
                    "uvindex": round(float(uv_val), 1), # Giá trị UV từ OpenMeteo
                    "icon": icon
                })

            results.append({"location": f"{lat},{lon}", "forecast": {"days": [{"hours": forecast_hours}]}})

        if len(results) == 1 and 'lat' in data: return jsonify(results[0]['forecast'])
        return jsonify(results)

    except Exception as e:
        app.logger.error(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    initialize_app()
    app.run(host='0.0.0.0', port=PORT)
