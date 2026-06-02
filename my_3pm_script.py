import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, LSTM, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ஆட்டோமேஷனில் டிரைவ் தேவைப்படாது என்பதால் கோப்புப் பாதை உள்ளூர் பாதையாக மாற்றப்பட்டுள்ளது
sheet_path = "Dear_Draw_3PMResults.csv"
model_dir = "AI_Models"

if not os.path.exists(sheet_path):
    print(f"⚠️ '{sheet_path}' கோப்பு தற்போதைய ஃபோல்டரில் இல்லை!")
else:
    df = pd.read_csv(sheet_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    df["Number_Str"] = df["Number"].astype(str).str.zfill(3)
    df["Digit_1"] = df["Number_Str"].str[0].astype(int)
    df["Digit_2"] = df["Number_Str"].str[1].astype(int)
    df["Digit_3"] = df["Number_Str"].str[2].astype(int)

    df["Sum_of_Digits"] = df["Digit_1"] + df["Digit_2"] + df["Digit_3"]
    df["Day_of_Week"] = df["Date"].dt.dayofweek
    df["Day_of_Month"] = df["Date"].dt.day
    df["Month"] = df["Date"].dt.month

    WINDOW_SIZE = 5

    def prep_lstm_3pm(df_in, col):
        X, y = [], []
        d_cat = tf.keras.utils.to_categorical(df_in[col].values, num_classes=10)
        w = (df_in["Day_of_Week"].values / 6.0).reshape(-1, 1)
        m = (df_in["Day_of_Month"].values / 31.0).reshape(-1, 1)
        s = (df_in["Sum_of_Digits"].values / 27.0).reshape(-1, 1)
        feat = np.hstack([d_cat, w, m, s])
        for i in range(len(df_in) - WINDOW_SIZE):
            X.append(feat[i : i + WINDOW_SIZE])
            y.append(d_cat[i + WINDOW_SIZE])
        return np.array(X), np.array(y), feat

    def prep_cnn_3pm(df_in, col):
        X, y = [], []
        d_cat = tf.keras.utils.to_categorical(df_in[col].values, num_classes=10)
        for i in range(len(df_in) - WINDOW_SIZE):
            X.append(d_cat[i : i + WINDOW_SIZE])
            y.append(d_cat[i + WINDOW_SIZE])
        return np.array(X), np.array(y)

    def build_fresh_lstm_13():
        m = Sequential([
            Input(shape=(WINDOW_SIZE, 13)),
            LSTM(128, return_sequences=True),
            Dropout(0.3),
            LSTM(64),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(10, activation='softmax'),
        ])
        m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.002), loss='categorical_crossentropy')
        return m

    def build_fresh_cnn():
        m = Sequential([
            Input(shape=(WINDOW_SIZE, 10)),
            Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            MaxPooling1D(pool_size=2, padding='same'),
            Flatten(),
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(10, activation='softmax'),
        ])
        m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.002), loss='categorical_crossentropy')
        return m

    reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=3, min_lr=0.0001)
    early_stop = EarlyStopping(monitor='loss', patience=6, restore_best_weights=True)

    lstm_preds, cnn_preds = {}, {}
    for d_name in ["Digit_1", "Digit_2", "Digit_3"]:
        X_l, y_l, feat = prep_lstm_3pm(df, d_name)
        lstm_m = build_fresh_lstm_13()
        lstm_m.fit(X_l, y_l, epochs=80, batch_size=4, callbacks=[reduce_lr, early_stop], verbose=0)
        lstm_preds[d_name] = lstm_m.predict(feat[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, 13), verbose=0)

        X_c, y_c = prep_cnn_3pm(df, d_name)
        cnn_m = build_fresh_cnn()
        cnn_m.fit(X_c, y_c, epochs=80, batch_size=4, callbacks=[reduce_lr, early_stop], verbose=0)
        last_c = tf.keras.utils.to_categorical(df[d_name].values[-WINDOW_SIZE:], num_classes=10).reshape(1, WINDOW_SIZE, 10)
        cnn_preds[d_name] = cnn_m.predict(last_c, verbose=0)

    os.makedirs(model_dir, exist_ok=True)
    lstm_m.save(os.path.join(model_dir, 'my_best_3pm_model.keras'))
    cnn_m.save(os.path.join(model_dir, 'my_best_3pm_cnn_model.keras'))

    d1_l, d2_l, d3_l = np.argmax(lstm_preds["Digit_1"]), np.argmax(lstm_preds["Digit_2"]), np.argmax(lstm_preds["Digit_3"])
    d1_c, d2_c, d3_c = np.argmax(cnn_preds["Digit_1"]), np.argmax(cnn_preds["Digit_2"]), np.argmax(cnn_preds["Digit_3"])

    file_out = "Daily_Automated_3PM_Report_2026-06-02.txt"
    with open(file_out, "w", encoding="utf-8") as f:
        f.write("=" * 65 + "\n")
        f.write("🎯 புதிய நாளுக்கான 3PM தானியங்கி கணிப்பு அறிக்கை (2026-06-02)\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"1. Multivariate LSTM (நாட்காட்டி மாடல்) கணிப்பு: {d1_l}{d2_l}{d3_l}\n")
        f.write(f"2. Spatial 1D CNN (வடிவ அல்காரிதம்) கணிப்பு    : {d1_c}{d2_c}{d3_c}\n\n")
        f.write("-" * 65 + "\n🎯 1D CNN நிகழ்தகவு அட்டவணை (%):\n" + "-" * 65 + "\n")
        for i in range(10):
            v1 = np.ravel(cnn_preds["Digit_1"])[i] * 100
            v2 = np.ravel(cnn_preds["Digit_2"])[i] * 100
            v3 = np.ravel(cnn_preds["Digit_3"])[i] * 100
            f.write(f"{i:<15}{v1:<15.2f}{v2:<15.2f}{v3:<15.2f}\n")
    print("🎉 'my_3pm_script.py' வெற்றிகரமாக உருவாக்கப்பட்டது!")
