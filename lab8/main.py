import os
import time
import warnings
from abc import ABC, abstractmethod
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

from scipy.optimize import minimize_scalar
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import tensorflow as tf

Sequential = tf.keras.models.Sequential
Input = tf.keras.layers.Input
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout
EarlyStopping = tf.keras.callbacks.EarlyStopping

np.random.seed(42)
tf.random.set_seed(42)


class NbuExchangeLoader:
    """Завантаження динаміки офіційного курсу гривні до долара США (USD/UAH)."""

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.source_description = ""

    def load_usd_uah(self, days_back: int = 730, local_csv_or_xlsx: str = "usd_uah_custom.xlsx") -> pd.Series:
        try:
            series = self._fetch_nbu_api(days_back=days_back)
            self.source_description = f"Офіційний курс НБУ (USD/UAH) за останні {days_back} днів"
            self._save_raw_excel(series)
            return series
        except Exception as exc:
            print(f"[WARN] Не вдалося підключитися до API НБУ ({exc}).")

        if os.path.exists(local_csv_or_xlsx):
            try:
                series = self._load_local_file(local_csv_or_xlsx)
                self.source_description = f"Локальний файл курсу USD/UAH: {local_csv_or_xlsx}"
                return series
            except Exception as exc:
                print(f"[WARN] Помилка читання локального файлу ({exc}).")

        series = self._generate_offline_usd_uah(n_points=365)
        self.source_description = "Автономний модельний ряд курсу USD/UAH (офлайн-режим)"
        self._save_raw_excel(series)
        return series

    @staticmethod
    def _fetch_nbu_api(days_back: int = 730) -> pd.Series:
        end_dt = datetime.today()
        start_dt = end_dt - timedelta(days=days_back)
        url = (
            "https://bank.gov.ua/NBU_Exchange/exchange_site"
            f"?start={start_dt.strftime('%Y%m%d')}&end={end_dt.strftime('%Y%m%d')}"
            "&valcode=usd&sort=exchangedate&order=asc&json"
        )
        resp = requests.get(url, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        if not data:
            raise ValueError("API НБУ повернуло порожній масив.")

        df = pd.DataFrame(data)
        df["exchangedate"] = pd.to_datetime(df["exchangedate"], format="%d.%m.%Y")
        df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
        df = df.dropna(subset=["exchangedate", "rate"]).sort_values("exchangedate")

        series = df.set_index("exchangedate")["rate"].asfreq("D").ffill().bfill()
        series.name = "USD_UAH"
        return series

    @staticmethod
    def _load_local_file(filepath: str) -> pd.Series:
        df = pd.read_excel(filepath) if filepath.endswith((".xls", ".xlsx")) else pd.read_csv(filepath)
        df = df.dropna(how="all")
        date_col = df.columns[0]
        rate_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[rate_col] = pd.to_numeric(df[rate_col], errors="coerce")
        df = df.dropna(subset=[date_col, rate_col]).sort_values(date_col)
        series = df.set_index(date_col)[rate_col].asfreq("D").ffill().bfill()
        series.name = "USD_UAH"
        return series

    @staticmethod
    def _generate_offline_usd_uah(n_points: int = 365) -> pd.Series:
        t = np.arange(n_points)
        base = 38.5 + 0.008 * t + 0.45 * np.sin(2 * np.pi * t / 60.0) + 0.15 * np.cos(2 * np.pi * t / 14.0)
        noise = np.random.normal(0, 0.08, size=n_points)
        y = base + noise
        for idx in (55, 145, 240, 310):
            if idx < n_points:
                y[idx] += np.random.choice([-1, 1]) * 0.95
        idx = pd.date_range(end=datetime.today().date(), periods=n_points, freq="D")
        return pd.Series(y, index=idx, name="USD_UAH")

    def _save_raw_excel(self, series: pd.Series):
        raw_path = os.path.join(self.output_dir, "nbu_usd_uah_raw.xlsx")
        df_out = pd.DataFrame({"Дата": series.index, "Курс_USD_UAH": series.values})
        df_out.to_excel(raw_path, index=False)


class StatisticalAndAnomalyProcessor:
    """Блоки 2-3 структурної схеми: характеристики потоку та виявлення АВ (2 з 3)."""

    @staticmethod
    def compute_stats(values: np.ndarray) -> dict:
        return {
            "Мат_сподівання_M": float(np.mean(values)),
            "Дисперсія_D": float(np.var(values, ddof=1)),
            "СКО_SD": float(np.std(values, ddof=1)),
            "Мін_курс": float(np.min(values)),
            "Макс_курс": float(np.max(values)),
        }

    @staticmethod
    def clean_anomalies_2of3(series: pd.Series, z_thresh: float = 2.8) -> tuple:
        y = series.values.astype(float)
        n = len(y)
        t = np.arange(n)

        win = max(5, min(15, n // 15))
        s = pd.Series(y)
        roll_med = s.rolling(win, center=True, min_periods=1).median().values
        roll_std = s.rolling(win, center=True, min_periods=1).std().fillna(0).values
        diff_std = max(float(np.std(np.diff(y))), 1e-6)
        flag_sw = np.abs(y - roll_med) > (z_thresh * np.maximum(roll_std, diff_std * 0.8))

        lin_coef = np.polyfit(t, y, 1)
        detrended = y - np.polyval(lin_coef, t)
        med = np.median(detrended)
        mad = max(1.4826 * float(np.median(np.abs(detrended - med))), 1e-6)
        flag_med = np.abs(detrended - med) > (z_thresh * mad)

        quad_coef = np.polyfit(t, y, 2)
        res_lsm = y - np.polyval(quad_coef, t)
        std_lsm = max(float(np.std(res_lsm)), 1e-6)
        flag_lsm = np.abs(res_lsm - np.mean(res_lsm)) > (z_thresh * std_lsm)

        votes = flag_sw.astype(int) + flag_med.astype(int) + flag_lsm.astype(int)
        anomaly_mask = votes >= 2
        n_anom = int(np.sum(anomaly_mask))
        anom_ratio = n_anom / max(1, n)

        strategy = (
            "Відкидання АВ (<=10%) з інтерполяцією для збереження добової сітки"
            if anom_ratio <= 0.10
            else "Відновлення АВ (>10%) інтерполяцією"
        )

        cleaned = series.copy()
        if n_anom > 0:
            cleaned.iloc[anomaly_mask] = np.nan
            cleaned = cleaned.interpolate(method="linear").ffill().bfill()

        report = {
            "Усього_точок": n,
            "sliding_wind_АВ": int(np.sum(flag_sw)),
            "medium_АВ": int(np.sum(flag_med)),
            "LSM_АВ": int(np.sum(flag_lsm)),
            "Підсумок_АВ_2з3": n_anom,
            "Частка_АВ_%": round(anom_ratio * 100.0, 2),
            "Стратегія": strategy,
        }
        return cleaned, anomaly_mask, report


class BaseTimeSeriesModel(ABC):
    def __init__(self, name: str, model_class: str):
        self.name = name
        self.model_class = model_class
        self.exec_time = 0.0

    @abstractmethod
    def fit(self, train_series: pd.Series):
        pass

    @abstractmethod
    def predict(self, steps: int) -> np.ndarray:
        pass


class StatisticalLearningModel(BaseTimeSeriesModel):
    """Клас 1: Статистичне навчання (Holt-Winters із демпфованим трендом)."""

    def __init__(self, seasonal_periods: int = 7):
        super().__init__(name="Holt-Winters", model_class="1. Статистичне навчання")
        self.seasonal_periods = seasonal_periods
        self.fitted_model = None
        self.last_val = 0.0

    def fit(self, train_series: pd.Series):
        t0 = time.perf_counter()
        y = train_series.values.astype(float)
        self.last_val = float(y[-1])
        use_seasonal = self.seasonal_periods >= 2 and len(y) >= 2 * self.seasonal_periods + 2

        try:
            model = ExponentialSmoothing(
                y,
                trend="add",
                damped_trend=True,
                seasonal="add" if use_seasonal else None,
                seasonal_periods=self.seasonal_periods if use_seasonal else None,
                initialization_method="estimated",
            )
            self.fitted_model = model.fit(optimized=True)
        except Exception:
            model = ExponentialSmoothing(y, trend="add", seasonal=None, initialization_method="estimated")
            self.fitted_model = model.fit(optimized=True)

        self.exec_time = time.perf_counter() - t0

    def predict(self, steps: int) -> np.ndarray:
        t0 = time.perf_counter()
        pred = np.asarray(self.fitted_model.forecast(steps), dtype=float) if self.fitted_model else np.full(steps, self.last_val)
        self.exec_time += time.perf_counter() - t0
        return pred


class ApproximationModel(BaseTimeSeriesModel):

    def __init__(self):
        super().__init__(name="МНК+Трансцендентна", model_class="2. Апроксимація")
        self.best_degree = 1
        self.poly_coeffs = None
        self.omega = 0.0
        self.a0 = 0.0
        self.b0 = 0.0
        self.n_train = 0

    @staticmethod
    def _delta(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sum(np.abs(y_true - y_pred)) / max(1, len(y_true) - 1))

    @staticmethod
    def _d2_norm(vals: np.ndarray) -> float:
        if len(vals) < 3:
            return 0.0
        return float(np.sqrt(np.mean(np.diff(vals, n=2) ** 2)))

    def _fit_transcendental(self, t: np.ndarray, residuals: np.ndarray):
        n = len(residuals)
        fft_vals = np.abs(np.fft.rfft(residuals - np.mean(residuals)))
        freqs = np.fft.rfftfreq(n, d=1.0)
        if len(fft_vals) > 1:
            peak_idx = int(np.argmax(fft_vals[1:]) + 1)
            w_init = max(2.0 * np.pi * freqs[peak_idx], 2.0 * np.pi / max(10, n))
        else:
            w_init = 2.0 * np.pi / max(10, n)

        low_b = max(1e-3, w_init * 0.5)
        high_b = max(low_b + 1e-3, min(np.pi, w_init * 1.5))

        def mse_for_omega(w):
            X = np.column_stack([np.cos(w * t), np.sin(w * t)])
            coef, _, _, _ = np.linalg.lstsq(X, residuals, rcond=None)
            return float(np.mean((residuals - X @ coef) ** 2))

        opt = minimize_scalar(mse_for_omega, bounds=(low_b, high_b), method="bounded")
        self.omega = float(opt.x)
        X_opt = np.column_stack([np.cos(self.omega * t), np.sin(self.omega * t)])
        coef, _, _, _ = np.linalg.lstsq(X_opt, residuals, rcond=None)
        self.a0, self.b0 = float(coef[0]), float(coef[1])

    def fit(self, train_series: pd.Series):
        t0 = time.perf_counter()
        y = train_series.values.astype(float)
        n = len(y)
        self.n_train = n

        val_len = max(7, int(n * 0.15))
        n_sub = n - val_len
        t_sub = np.arange(n_sub) / max(1, n)
        t_val = np.arange(n_sub, n) / max(1, n)
        y_sub, y_val = y[:n_sub], y[n_sub:]

        candidates = []
        for deg in (1, 2, 3, 4):
            coef = np.polyfit(t_sub, y_sub, deg)
            pred_sub = np.polyval(coef, t_sub)
            pred_val = np.polyval(coef, t_val)
            candidates.append({
                "deg": deg,
                "delta": self._delta(y_val, pred_val),
                "r2": float(r2_score(y_sub, pred_sub)),
                "d2": self._d2_norm(np.concatenate([pred_sub, pred_val])),
            })

        cand_df = pd.DataFrame(candidates)
        cand_df["r_delta"] = cand_df["delta"].rank(ascending=True)
        cand_df["r_r2"] = cand_df["r2"].rank(ascending=False)
        cand_df["r_d2"] = cand_df["d2"].rank(ascending=True)
        cand_df["votes_top2"] = (
            (cand_df["r_delta"] <= 2).astype(int)
            + (cand_df["r_r2"] <= 2).astype(int)
            + (cand_df["r_d2"] <= 2).astype(int)
        )
        cand_df["rank_sum"] = cand_df["r_delta"] + cand_df["r_r2"] + cand_df["r_d2"]
        best = cand_df.sort_values(["votes_top2", "rank_sum"], ascending=[False, True]).iloc[0]
        self.best_degree = int(best["deg"])

        t_norm = np.arange(n) / max(1, n)
        self.poly_coeffs = np.polyfit(t_norm, y, self.best_degree)
        residuals = y - np.polyval(self.poly_coeffs, t_norm)
        self._fit_transcendental(np.arange(n, dtype=float), residuals)
        self.exec_time = time.perf_counter() - t0

    def predict(self, steps: int) -> np.ndarray:
        t0 = time.perf_counter()
        t_idx = np.arange(self.n_train, self.n_train + steps, dtype=float)
        t_norm = t_idx / max(1, self.n_train)
        poly_pred = np.polyval(self.poly_coeffs, t_norm)
        trans_pred = self.a0 * np.cos(self.omega * t_idx) + self.b0 * np.sin(self.omega * t_idx)
        self.exec_time += time.perf_counter() - t0
        return poly_pred + trans_pred


class DeepLearningLSTMModel(BaseTimeSeriesModel):
    """Клас 3: Глибинне навчання (рекурентна мережа LSTM на TensorFlow/Keras)."""

    def __init__(self, window_size: int = 14, epochs: int = 60, batch_size: int = 16):
        super().__init__(name="LSTM (Keras)", model_class="3. Глибинне навчання")
        self.default_window = window_size
        self.window_size = window_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.last_window_scaled = None

    def fit(self, train_series: pd.Series):
        t0 = time.perf_counter()
        y = train_series.values.astype(float).reshape(-1, 1)
        self.window_size = min(self.default_window, max(3, len(y) // 5))
        y_scaled = self.scaler.fit_transform(y).flatten()

        X, target = [], []
        for i in range(self.window_size, len(y_scaled)):
            X.append(y_scaled[i - self.window_size:i])
            target.append(y_scaled[i])

        X = np.array(X).reshape(-1, self.window_size, 1)
        target = np.array(target)
        self.last_window_scaled = y_scaled[-self.window_size:].copy()

        tf.keras.backend.clear_session()
        model = Sequential([
            Input(shape=(self.window_size, 1)),
            LSTM(32, activation="tanh"),
            Dropout(0.1),
            Dense(16, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.005), loss="mse")
        early_stop = EarlyStopping(monitor="loss", patience=8, restore_best_weights=True)
        model.fit(
            X, target,
            epochs=self.epochs,
            batch_size=min(self.batch_size, max(1, len(X))),
            verbose=0,
            callbacks=[early_stop],
        )
        self.model = model
        self.exec_time = time.perf_counter() - t0

    def predict(self, steps: int) -> np.ndarray:
        t0 = time.perf_counter()
        curr = self.last_window_scaled.copy()
        preds_scaled = []
        for _ in range(steps):
            val = float(self.model.predict(curr.reshape(1, self.window_size, 1), verbose=0)[0, 0])
            preds_scaled.append(val)
            curr = np.append(curr[1:], val)
        preds = self.scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
        self.exec_time += time.perf_counter() - t0
        return preds


class NonlinearCompromiseEvaluator:
    def __init__(self, alpha=None, softmax_beta: float = 6.0):
        self.alpha = alpha or {
            "Delta": 0.20,
            "RMSE": 0.25,
            "MAPE_%": 0.20,
            "R2": 0.15,
            "DW": 0.10,
            "Time_s": 0.10,
        }
        self.softmax_beta = softmax_beta

    @staticmethod
    def durbin_watson(residuals: np.ndarray) -> float:
        denom = float(np.sum(residuals ** 2))
        return 2.0 if denom < 1e-12 else float(np.sum(np.diff(residuals) ** 2)) / denom

    def evaluate_single(self, y_true: np.ndarray, y_pred: np.ndarray, name: str, model_class: str, exec_time: float) -> dict:
        res = y_true - y_pred
        delta = float(np.sum(np.abs(res)) / max(1, len(y_true) - 1))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
        mape = float(np.mean(np.abs(res) / denom) * 100.0)
        r2 = float(r2_score(y_true, y_pred))
        dw = self.durbin_watson(res)

        return {
            "Модель": name,
            "Клас": model_class,
            "Delta_грн": delta,
            "RMSE_грн": rmse,
            "MAE_грн": mae,
            "MAPE_%": mape,
            "R2": r2,
            "DW": dw,
            "Time_s": float(exec_time),
        }

    def compute_nsc_scores(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        eps = 1e-9
        df = pd.DataFrame()
        df["Модель"] = raw_df["Модель"]
        df["Клас"] = raw_df["Клас"]

        for col, key in [("Delta_грн", "Delta"), ("RMSE_грн", "RMSE"), ("MAPE_%", "MAPE_%"), ("Time_s", "Time_s")]:
            min_v = raw_df[col].min()
            df[f"Loss_{key}"] = 0.90 * (1.0 - (min_v + eps) / (raw_df[col] + eps))

        df["Loss_R2"] = 0.90 * (1.0 - np.clip(raw_df["R2"], 0.0, 1.0))
        df["Loss_DW"] = 0.90 * np.clip(np.abs(raw_df["DW"] - 2.0) / 2.0, 0.0, 1.0)

        j_nsc = (
            self.alpha["Delta"] / (1.0 - df["Loss_Delta"])
            + self.alpha["RMSE"] / (1.0 - df["Loss_RMSE"])
            + self.alpha["MAPE_%"] / (1.0 - df["Loss_MAPE_%"])
            + self.alpha["R2"] / (1.0 - df["Loss_R2"])
            + self.alpha["DW"] / (1.0 - df["Loss_DW"])
            + self.alpha["Time_s"] / (1.0 - df["Loss_Time_s"])
        )
        df["J_NSC"] = j_nsc
        df["Q_int"] = 1.0 / j_nsc

        q = df["Q_int"]
        exp_q = np.exp(self.softmax_beta * (q - q.max()))
        df["Ensemble_Weight"] = exp_q / np.sum(exp_q)
        return df.sort_values("Q_int", ascending=False).reset_index(drop=True)

    @staticmethod
    def build_ensemble_forecast(forecasts_dict: dict, scores_df: pd.DataFrame) -> np.ndarray:
        ens = None
        for _, row in scores_df.iterrows():
            w = float(row["Ensemble_Weight"])
            p = forecasts_dict[row["Модель"]]
            ens = w * p if ens is None else ens + w * p
        return ens


class ReportExporter:
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def plot_statistical_summary(self, raw_s: pd.Series, clean_s: pd.Series, anom_mask: np.ndarray, anom_rep: dict) -> str:
        st_raw = StatisticalAndAnomalyProcessor.compute_stats(raw_s.values)
        st_cln = StatisticalAndAnomalyProcessor.compute_stats(clean_s.values)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        axes[0].plot(raw_s.index, raw_s.values, color="#34495e", label="Курс НБУ (вхідний)")
        if np.any(anom_mask):
            axes[0].scatter(raw_s.index[anom_mask], raw_s.values[anom_mask], color="red", s=35, zorder=5, label="АВ (2 з 3)")
        axes[0].plot(clean_s.index, clean_s.values, color="#27ae60", alpha=0.85, linewidth=1.3, label="Очищений курс")
        axes[0].set_title("Динаміка курсу USD/UAH та очищення АВ")
        axes[0].set_ylabel("Грн за 1 USD")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        axes[1].hist(raw_s.values, bins=22, color="#5d6d7e", edgecolor="black", alpha=0.85)
        axes[1].set_title(
            f"Розподіл до очищення\nM={st_raw['Мат_сподівання_M']:.3f}, D={st_raw['Дисперсія_D']:.3f}, SD={st_raw['СКО_SD']:.3f}",
            fontsize=9.5,
        )
        axes[1].set_xlabel("Курс, грн/USD")
        axes[1].grid(True, alpha=0.3)

        axes[2].hist(clean_s.values, bins=22, color="#2e86c1", edgecolor="black", alpha=0.85)
        axes[2].set_title(
            f"Розподіл після очищення ({anom_rep['Підсумок_АВ_2з3']} АВ)\n"
            f"M={st_cln['Мат_сподівання_M']:.3f}, D={st_cln['Дисперсія_D']:.3f}, SD={st_cln['СКО_SD']:.3f}",
            fontsize=9.5,
        )
        axes[2].set_xlabel("Курс, грн/USD")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "fig0_usd_uah_stats_anomalies.png")
        plt.savefig(path, dpi=180)
        plt.close(fig)
        return path

    def plot_forecasts(self, train: pd.Series, test_df: pd.DataFrame, future_df: pd.DataFrame, desc: str) -> str:
        fig, ax = plt.subplots(figsize=(13, 6))
        tail = train.iloc[-min(150, len(train)):]
        ax.plot(tail.index, tail.values, label="Історичний курс USD/UAH (Train)", color="#2c3e50", linewidth=2)
        ax.plot(test_df.index, test_df["Факт_USD_UAH"], label="Факт НБУ (Test)", color="black", linewidth=2.5)

        styles = [
            ("Holt-Winters", "#e67e22", "--"),
            ("МНК+Трансцендентна", "#2980b9", "-."),
            ("LSTM (Keras)", "#8e44ad", ":"),
            ("Інтегрований ансамбль", "#27ae60", "-"),
        ]
        for col, color, ls in styles:
            if col in test_df.columns:
                ax.plot(test_df.index, test_df[col], label=col, color=color, linestyle=ls, linewidth=1.9)
            if col in future_df.columns:
                ax.plot(future_df.index, future_df[col], color=color, linestyle=ls, linewidth=1.8, alpha=0.85)

        ax.axvline(test_df.index[0], color="gray", linestyle="--", alpha=0.6, label="Межа Train / Test")
        ax.axvline(future_df.index[0], color="red", linestyle=":", alpha=0.7, label="Прогноз на 30 днів")
        ax.set_title(f"Прогнозування курсу USD/UAH 3 класами алгоритмів та ансамблем\n({desc})", fontsize=11.5)
        ax.set_xlabel("Дата")
        ax.set_ylabel("Курс, грн / USD")
        ax.legend(loc="best", fontsize=8.5, ncol=2)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        path = os.path.join(self.output_dir, "fig1_usd_uah_forecasts.png")
        plt.savefig(path, dpi=180)
        plt.close(fig)
        return path

    def plot_nsc_evaluation(self, scores_df: pd.DataFrame) -> str:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        loss_cols = ["Loss_Delta", "Loss_RMSE", "Loss_MAPE_%", "Loss_R2", "Loss_DW", "Loss_Time_s"]
        labels = ["Delta", "RMSE", "MAPE", "1-R2", "DW", "Time"]
        x = np.arange(len(labels))
        width = 0.25

        for idx, (_, row) in enumerate(scores_df.iterrows()):
            ax1.bar(x + (idx - 1) * width, [row[c] for c in loss_cols], width=width, label=row["Модель"])

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, 1.0)
        ax1.set_title("Нормовані втрати факторів (0 — найкраще)")
        ax1.legend(fontsize=8)
        ax1.grid(True, axis="y", alpha=0.3)

        colors = ["#27ae60", "#2980b9", "#e67e22"]
        bars = ax2.barh(scores_df["Модель"], scores_df["Q_int"], color=colors[:len(scores_df)])
        ax2.set_xlim(0, 1.05)
        ax2.invert_yaxis()
        ax2.set_title("Інтегрована оцінка Q_int (Нелінійна схема компромісів)")
        ax2.set_xlabel("Q_int = 1 / J_NSC (чим вище, тим краще)")
        ax2.grid(True, axis="x", alpha=0.3)
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center")

        plt.tight_layout()
        path = os.path.join(self.output_dir, "fig2_usd_uah_nsc_scores.png")
        plt.savefig(path, dpi=180)
        plt.close(fig)
        return path

    def plot_residuals(self, test_df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        for col in ("Holt-Winters", "МНК+Трансцендентна", "LSTM (Keras)", "Інтегрований ансамбль"):
            if col in test_df.columns:
                ax.plot(test_df.index, test_df["Факт_USD_UAH"] - test_df[col], marker="o", markersize=2.5, label=col)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
        ax.set_title("Залишки прогнозування курсу USD/UAH на тестовій вибірці")
        ax.set_xlabel("Дата")
        ax.set_ylabel("Похибка (Факт - Прогноз), грн")
        ax.legend(loc="best", fontsize=8.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        path = os.path.join(self.output_dir, "fig3_usd_uah_residuals.png")
        plt.savefig(path, dpi=180)
        plt.close(fig)
        return path

    def save_excel(self, stats_df: pd.DataFrame, test_df: pd.DataFrame, raw_df: pd.DataFrame, scores_df: pd.DataFrame, future_df: pd.DataFrame) -> str:
        path = os.path.join(self.output_dir, "usd_uah_lab8_results.xlsx")
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            stats_df.to_excel(writer, sheet_name="Stats_and_Anomalies", index=False)
            test_df.to_excel(writer, sheet_name="Test_Comparison")
            raw_df.to_excel(writer, sheet_name="Raw_Factors", index=False)
            scores_df.to_excel(writer, sheet_name="NSC_Integrated_Scores", index=False)
            future_df.to_excel(writer, sheet_name="Future_Forecast_30d")
        return path


def run_pipeline():
    print("=" * 80)
    print("ЛАБОРАТОРНА РОБОТА № 8")
    print("=" * 80)

    loader = NbuExchangeLoader(output_dir="outputs")
    raw_series = loader.load_usd_uah(days_back=730)
    print(f"Джерело даних : {loader.source_description}")
    print(f"Період        : {raw_series.index[0].date()} -> {raw_series.index[-1].date()} ({len(raw_series)} діб)")

    clean_series, anom_mask, anom_rep = StatisticalAndAnomalyProcessor.clean_anomalies_2of3(raw_series)
    st_raw = StatisticalAndAnomalyProcessor.compute_stats(raw_series.values)
    st_cln = StatisticalAndAnomalyProcessor.compute_stats(clean_series.values)

    print("\n--- БЛОКИ 2-3. СТАТИСТИКА КУРСУ USD/UAH ТА ОЧИЩЕННЯ АВ ('2 З 3') ---")
    print(f"До очищення    : M={st_raw['Мат_сподівання_M']:.4f}, D={st_raw['Дисперсія_D']:.4f}, SD={st_raw['СКО_SD']:.4f}")
    print(f"Після очищення : M={st_cln['Мат_сподівання_M']:.4f}, D={st_cln['Дисперсія_D']:.4f}, SD={st_cln['СКО_SD']:.4f}")
    print(f"Аномалії (2з3) : {anom_rep['Підсумок_АВ_2з3']} ({anom_rep['Частка_АВ_%']}%) | {anom_rep['Стратегія']}")

    n_test = max(14, int(len(clean_series) * 0.15))
    train = clean_series.iloc[:-n_test].copy()
    test = clean_series.iloc[-n_test:].copy()

    approx_model = ApproximationModel()
    models = [
        StatisticalLearningModel(seasonal_periods=7),
        approx_model,
        DeepLearningLSTMModel(window_size=14, epochs=60, batch_size=16),
    ]

    evaluator = NonlinearCompromiseEvaluator()
    test_forecasts = {}
    raw_metrics = []

    print("\n--- БЛОКИ 4-6. НАВЧАННЯ ТРЬОХ КЛАСІВ МОДЕЛЕЙ ---")
    for model in models:
        model.fit(train)
        pred = model.predict(steps=len(test))
        test_forecasts[model.name] = pred
        raw_metrics.append(evaluator.evaluate_single(test.values, pred, model.name, model.model_class, model.exec_time))
        extra = f" (d*={approx_model.best_degree}, w={approx_model.omega:.4f})" if model is approx_model else ""
        print(f"  -> {model.model_class:26s} | {model.name}{extra} | час={model.exec_time:.3f} с")

    raw_df = pd.DataFrame(raw_metrics)
    scores_df = evaluator.compute_nsc_scores(raw_df)
    ensemble_test_pred = evaluator.build_ensemble_forecast(test_forecasts, scores_df)
    ens_metrics = evaluator.evaluate_single(
        test.values, ensemble_test_pred, "Інтегрований ансамбль", "Інтеграція 3-х класів", float(raw_df["Time_s"].sum())
    )
    raw_full_df = pd.concat([raw_df, pd.DataFrame([ens_metrics])], ignore_index=True)

    print("\n--- ПЕРВИННІ ФАКТОРИ НА ТЕСТОВІЙ ВИБІРЦІ ---")
    print(raw_full_df.to_string(index=False))

    print("\n--- ІНТЕГРОВАНА ОЦІНКА ЗА НЕЛІНІЙНОЮ СХЕМОЮ КОМПРОМІСІВ ---")
    print(scores_df[["Модель", "Клас", "J_NSC", "Q_int", "Ensemble_Weight"]].to_string(index=False))

    future_steps = 30
    future_idx = pd.date_range(start=clean_series.index[-1] + timedelta(days=1), periods=future_steps, freq="D")
    future_forecasts = {}
    for model in models:
        model.fit(clean_series)
        future_forecasts[model.name] = model.predict(steps=future_steps)
    future_forecasts["Інтегрований ансамбль"] = evaluator.build_ensemble_forecast(future_forecasts, scores_df)

    stats_df = pd.DataFrame([
        {"Потік": "Вхідний курс НБУ", **st_raw, **anom_rep},
        {"Потік": "Курс після очищення АВ", **st_cln, **anom_rep},
    ])
    test_df = pd.DataFrame({"Факт_USD_UAH": test.values}, index=test.index)
    for k, v in test_forecasts.items():
        test_df[k] = v
    test_df["Інтегрований ансамбль"] = ensemble_test_pred
    future_df = pd.DataFrame(future_forecasts, index=future_idx)

    exporter = ReportExporter(output_dir="outputs")
    f0 = exporter.plot_statistical_summary(raw_series, clean_series, anom_mask, anom_rep)
    f1 = exporter.plot_forecasts(train, test_df, future_df, loader.source_description)
    f2 = exporter.plot_nsc_evaluation(scores_df)
    f3 = exporter.plot_residuals(test_df)
    xlsx = exporter.save_excel(stats_df, test_df, raw_full_df, scores_df, future_df)

    print("\n" + "=" * 80)
    print(f"НАЙКРАЩА МОДЕЛЬ ЗА Q_int : {scores_df.iloc[0]['Модель']} (Q_int={scores_df.iloc[0]['Q_int']:.4f})")
    print(f"Прогноз ансамблю (+30 дн): {future_df['Інтегрований ансамбль'].iloc[-1]:.4f} грн/USD (на {future_idx[-1].date()})")
    print(f"Таблиці Excel            : {xlsx}")
    print(f"Графіки                  : {f0}, {f1}, {f2}, {f3}")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline()