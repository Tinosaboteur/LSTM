import numpy as np
import os
import glob
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Bidirectional, Layer
import tensorflow.keras.backend as K
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import Sequence
import pickle

# --- CẤU HÌNH ---
DATA_DIR = 'processed_data'
MODEL_SAVE_PATH = 'weather_model_v6.h5' # Version 6
SCALER_PATH = 'scaler_v6.pkl'

N_PAST = 24
N_FUTURE = 5
BATCH_SIZE = 64
EPOCHS = 35 # Tăng epoch vì bài toán khó hơn
LEARNING_RATE = 0.001

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(f"Chưa chạy process_data.py (v6)!")

with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

FEATURE_NAMES = list(scaler.feature_names_in_)
N_FEATURES = len(FEATURE_NAMES)

TARGET_INDICES = [
    FEATURE_NAMES.index('temp'),
    FEATURE_NAMES.index('feelslike'),
    FEATURE_NAMES.index('precip'), # Index quan trọng
    FEATURE_NAMES.index('windspeed'),
    FEATURE_NAMES.index('visibility')
]
N_TARGETS = len(TARGET_INDICES)
PRECIP_TARGET_IDX = 2 # Vị trí của precip trong mảng output (0:temp, 1:feels, 2:precip...)

# --- CUSTOM LOSS FUNCTION (VŨ KHÍ BÍ MẬT) ---
def rain_weighted_loss(y_true, y_pred):
    """
    Hàm loss tùy chỉnh: Phạt nặng lỗi dự báo mưa.
    """
    # 1. Tính Huber Loss cơ bản cho tất cả các chỉ số
    huber = tf.keras.losses.Huber(delta=1.0)
    base_loss = huber(y_true, y_pred)

    # 2. Trích xuất dữ liệu mưa (Cột index 2)
    # y_true shape: (batch, time, features)
    precip_true = y_true[:, :, PRECIP_TARGET_IDX]
    precip_pred = y_pred[:, :, PRECIP_TARGET_IDX]

    # 3. Tạo mặt nạ (Mask) cho những lúc trời mưa thực tế
    # Vì dữ liệu đã log-transform và scale, giá trị > 0.01 coi như là có mưa
    is_raining = tf.cast(precip_true > 0.01, tf.float32)

    # 4. Tính lỗi riêng cho mưa (Mean Squared Error)
    precip_error = tf.square(precip_true - precip_pred)

    # 5. Trọng số phạt: Nếu có mưa, nhân lỗi lên 10 lần
    # Nếu không mưa, giữ nguyên lỗi (nhân 1)
    weighted_precip_error = precip_error * (1.0 + is_raining * 9.0)

    # Tổng hợp loss
    return base_loss + tf.reduce_mean(weighted_precip_error)

# --- LỚP ATTENTION ---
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

# --- DATA GENERATOR ---
class WeatherDataGenerator(Sequence):
    def __init__(self, file_list, n_past, n_future, batch_size, target_indices, shuffle=True):
        self.file_list = file_list
        self.n_past = n_past
        self.n_future = n_future
        self.batch_size = batch_size
        self.target_indices = target_indices
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(len(self.file_list) * 10)

    def __getitem__(self, index):
        # Chiến lược lấy mẫu thông minh hơn: Ưu tiên file có mưa
        # (Ở đây giữ đơn giản ngẫu nhiên vì đã có Weighted Loss xử lý)
        file_idx = np.random.randint(0, len(self.file_list))
        file_path = self.file_list[file_idx]

        try:
            data = np.load(file_path)
            max_idx = len(data) - self.n_past - self.n_future
            if max_idx <= 0: return self.__getitem__(0) # Retry

            start_indices = np.random.randint(0, max_idx, size=self.batch_size)
            X, y = [], []

            for start_i in start_indices:
                X.append(data[start_i : start_i + self.n_past])
                target = data[start_i + self.n_past : start_i + self.n_past + self.n_future]
                y.append(target[:, self.target_indices])

            return np.array(X), np.array(y)
        except:
            return self.__getitem__(0) # Retry nếu lỗi file

    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self.file_list)

# --- MODEL ---
def build_model(input_shape, output_steps, output_features):
    inputs = Input(shape=input_shape)

    # Tăng độ sâu và Dropout để tránh học vẹt nhiễu
    x = Bidirectional(LSTM(128, return_sequences=True))(inputs)
    x = Dropout(0.4)(x) # Tăng dropout

    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.4)(x)

    att = Attention()(x)

    x = Dense(128, activation='relu')(att)
    x = Dropout(0.3)(x)

    x = Dense(output_steps * output_features)(x)
    outputs = tf.keras.layers.Reshape((output_steps, output_features))(x)

    model = Model(inputs=inputs, outputs=outputs)

    # Sử dụng hàm loss tùy chỉnh
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss=rain_weighted_loss,
                  metrics=['mae'])
    return model

def main():
    all_files = glob.glob(os.path.join(DATA_DIR, "*.npy"))
    np.random.shuffle(all_files)
    split_idx = int(len(all_files) * 0.9)
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]

    print(f"Training v6 (Rain Optimized) trên {len(train_files)} điểm.")

    train_gen = WeatherDataGenerator(train_files, N_PAST, N_FUTURE, BATCH_SIZE, TARGET_INDICES)
    val_gen = WeatherDataGenerator(val_files, N_PAST, N_FUTURE, BATCH_SIZE, TARGET_INDICES)

    model = build_model((N_PAST, N_FEATURES), N_FUTURE, N_TARGETS)

    checkpoint = ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_loss', save_best_only=True, mode='min', verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop, reduce_lr]
    )
    print("Training hoàn tất.")

if __name__ == "__main__":
    main()
