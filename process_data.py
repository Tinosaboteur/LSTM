import pandas as pd
import numpy as np
import os
import glob
import pickle
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

# --- CẤU HÌNH ---
INPUT_DIR = 'data_chunks_168'
OUTPUT_DIR = 'processed_data'
SCALER_PATH = 'scaler_v6.pkl' # Đổi tên version
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_COLS = [
    'temp', 'feelslike', 'precip', 'windspeed', 'visibility',
    'surface_pressure', 'cloudcover', 'rh', 'dewpoint',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
]

# --- HÀM TÍNH TOÁN ---
def calculate_feels_like_vectorized(temp_c, rh, wind_speed_kmh):
    temp_f = temp_c * 9/5 + 32
    wind_speed_mph = wind_speed_kmh / 1.60934
    cond_heat_index = (temp_f >= 80) & (rh >= 40)
    cond_wind_chill = (temp_f <= 50) & (wind_speed_mph > 3)

    hi = -42.379 + 2.04901523*temp_f + 10.14333127*rh - 0.22475541*temp_f*rh - \
         6.83783e-3*temp_f**2 - 5.481717e-2*rh**2 + 1.22874e-3*temp_f**2*rh + \
         8.5282e-4*temp_f*rh**2 - 1.99e-6*temp_f**2*rh**2
    hi_c = (hi - 32) * 5/9

    wc = 35.74 + 0.6215*temp_f - 35.75*(wind_speed_mph**0.16) + 0.4275*temp_f*(wind_speed_mph**0.16)
    wc_c = (wc - 32) * 5/9

    return np.select([cond_heat_index, cond_wind_chill], [hi_c, wc_c], default=temp_c)

def calculate_visibility_vectorized(temp_c, dewpoint_c):
    spread = temp_c - dewpoint_c
    return np.select([spread < 1.0, spread < 2.5], [0.5, 2.0], default=10.0)

def add_time_features(df):
    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
    return df

def main():
    files = glob.glob(os.path.join(INPUT_DIR, "*.parquet"))
    if not files:
        print("Không tìm thấy file dữ liệu .parquet nào!")
        return

    print(f"Tìm thấy {len(files)} file. Đang tính toán Scaler (v6)...")

    # BƯỚC 1: Fit Scaler
    sample_files = np.random.choice(files, size=min(len(files), 30), replace=False)
    sample_data = []

    for f in tqdm(sample_files, desc="Đọc mẫu"):
        df = pd.read_parquet(f)
        df['feelslike'] = calculate_feels_like_vectorized(df['temp'], df['rh'], df['windspeed'])
        df['visibility'] = calculate_visibility_vectorized(df['temp'], df['dewpoint'])

        # --- QUAN TRỌNG: Log Transform cho Mưa ---
        # np.log1p(x) = log(x + 1). Giúp phân phối mưa "đẹp" hơn cho AI học
        df['precip'] = np.log1p(df['precip'])

        df = add_time_features(df)
        df = df[TRAIN_COLS]
        sample_data.append(df)

    full_sample = pd.concat(sample_data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(full_sample)

    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Đã lưu Scaler tại {SCALER_PATH}")
    del full_sample, sample_data

    # BƯỚC 2: Transform và lưu
    print("Đang xử lý và lưu dữ liệu (Log-Transformed Precip)...")
    for f in tqdm(files, desc="Processing"):
        try:
            df = pd.read_parquet(f)
            df['feelslike'] = calculate_feels_like_vectorized(df['temp'], df['rh'], df['windspeed'])
            df['visibility'] = calculate_visibility_vectorized(df['temp'], df['dewpoint'])

            # --- QUAN TRỌNG: Log Transform ---
            df['precip'] = np.log1p(df['precip'])

            df = add_time_features(df)
            df_train = df[TRAIN_COLS]
            data_scaled = scaler.transform(df_train)

            basename = os.path.basename(f).replace('.parquet', '.npy')
            np.save(os.path.join(OUTPUT_DIR, basename), data_scaled.astype(np.float32))

        except Exception as e:
            print(f"Lỗi file {f}: {e}")

    print("\n✅ Xử lý xong! Dữ liệu mưa đã được Log-Transform.")

if __name__ == "__main__":
    main()
