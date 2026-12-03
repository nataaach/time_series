import os
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

try:
    from hts import HTSRegressor
    HAS_SCIKIT_HTS = True
except Exception as e:
    HAS_SCIKIT_HTS = False
    print(f"[INFO] scikit-hts недоступний ({e}). "
          f"Використовується вбудована реалізація (statsmodels + матрична реконсиляція S*G).")

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
WORK_DIR = Path.cwd()
OUTPUT_DIR = str(BASE_DIR / "outputs")

TARGET_FILENAME = "2_dataset_POPULATION_BIRTH.xlsx"
TEST_YEARS = 4     
FUTURE_HORIZON = 3   


def find_dataset_file(filename: str) -> str:
    direct_candidates = [
        BASE_DIR / filename,
        WORK_DIR / filename,
        BASE_DIR / "data" / filename,
        WORK_DIR / "data" / filename,
        BASE_DIR.parent / filename,
    ]
    for p in direct_candidates:
        if p.is_file() and not p.name.startswith("~$"):
            return str(p)

    search_roots = [BASE_DIR]
    if WORK_DIR != BASE_DIR and WORK_DIR != Path.home() and WORK_DIR.parent != WORK_DIR:
        search_roots.append(WORK_DIR)

    for root in search_roots:
        for pattern in (filename, "*POPULATION_BIRTH*.xlsx"):
            matches = [
                p for p in root.rglob(pattern)
                if p.is_file() and not p.name.startswith("~$")
            ]
            if matches:
                return str(matches[0])

    raise FileNotFoundError(
        f"Файл '{filename}' не знайдено!\n"
        f"Шукали в: {BASE_DIR} та {WORK_DIR}.\n"
        f"Покладіть '{filename}' в одну папку з цим скриптом."
    )

MACRO_REGION_MAP = {
    "Волинська": "Макрорегіон_Захід",
    "Закарпатська": "Макрорегіон_Захід",
    "Івано-Франківська": "Макрорегіон_Захід",
    "Львівська": "Макрорегіон_Захід",
    "Рівненська": "Макрорегіон_Захід",
    "Тернопільська": "Макрорегіон_Захід",
    "Хмельницька": "Макрорегіон_Захід",
    "Чернівецька": "Макрорегіон_Захід",
    "Житомирська": "Макрорегіон_Північ",
    "Київська": "Макрорегіон_Північ",
    "Сумська": "Макрорегіон_Північ",
    "Чернігівська": "Макрорегіон_Північ",
    "м. Київ": "Макрорегіон_Північ",
    "м.Київ": "Макрорегіон_Північ",
    "Вінницька": "Макрорегіон_Центр",
    "Кіровоградська": "Макрорегіон_Центр",
    "Полтавська": "Макрорегіон_Центр",
    "Черкаська": "Макрорегіон_Центр",
    "Дніпропетровська": "Макрорегіон_Схід",
    "Донецька": "Макрорегіон_Схід",
    "Запорізька": "Макрорегіон_Схід",
    "Луганська": "Макрорегіон_Схід",
    "Харківська": "Макрорегіон_Схід",
    "Миколаївська": "Макрорегіон_Південь",
    "Одеська": "Макрорегіон_Південь",
    "Херсонська": "Макрорегіон_Південь",
    "Автономна Республіка Крим": "Макрорегіон_Південь",
    "м. Севастополь": "Макрорегіон_Південь",
    "м.Севастополь": "Макрорегіон_Південь",
}


def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    trans = str.maketrans("aceiopxyACEIOPXY", "асеіорхуАСЕІОРХУ")
    return s.translate(trans)

def load_and_parse_birth_dataset(filepath: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[int]]:
    print(f"[1/6] Пряме зчитування файлу: {filepath}")
    raw_df = pd.read_excel(filepath, sheet_name=0, engine="openpyxl")

    new_cols = []
    year_cols = []
    for c in raw_df.columns:
        c_str = str(c).strip()
        if re.fullmatch(r"\d{4}", c_str):
            new_cols.append(c_str)
            year_cols.append(c_str)
        else:
            new_cols.append(normalize_text(c_str))
    raw_df.columns = new_cols

    if not year_cols:
        raise ValueError("У файлі не знайдено річних стовпців формату YYYY (напр. 1989..2022).")

    years = sorted([int(y) for y in year_cols])
    year_cols = [str(y) for y in years]

    filter_rules = {
        "Показник": "Кількість живонароджених",
        "Вік": "Усього",
        "Вік матері": "Усього",
        "Вік батька": "Усього",
        "Стать": "Усього",
        "Сімейний стан": "Не застосовується",
        "Місяць реєстрації події": "Загалом",
        "Громадянство матері": "Усього",
        "Громадянство батька": "Усього",
        "Періодичність": "Річна",
    }

    df_filt = raw_df.copy()
    for col, val in filter_rules.items():
        if col in df_filt.columns:
            mask = df_filt[col].astype(str).apply(normalize_text) == normalize_text(val)
            if mask.any():
                df_filt = df_filt[mask]

    for yc in year_cols:
        df_filt[yc] = pd.to_numeric(df_filt[yc], errors="coerce")

    df_filt["Територіальний розріз"] = df_filt["Територіальний розріз"].astype(str).str.strip()
    df_filt["non_na"] = df_filt[year_cols].notna().sum(axis=1)

    df_total_loc = df_filt[
        df_filt["Тип місцевості"].astype(str).apply(normalize_text) == normalize_text("Загалом")
    ].copy()
    df_total_loc = (
        df_total_loc.sort_values("non_na", ascending=False)
        .drop_duplicates(subset=["Територіальний розріз"])
        .drop(columns=["non_na"])
    )

    df_urban_rural = df_filt[
        df_filt["Тип місцевості"].astype(str).apply(normalize_text).isin(
            [normalize_text("Міська"), normalize_text("Сільська")]
        )
    ].copy()
    if not df_urban_rural.empty:
        df_urban_rural["_loc_norm"] = df_urban_rural["Тип місцевості"].astype(str).apply(normalize_text)
        df_urban_rural = (
            df_urban_rural.sort_values("non_na", ascending=False)
            .drop_duplicates(subset=["Територіальний розріз", "_loc_norm"])
            .drop(columns=["non_na", "_loc_norm"])
        )

    print(f"    Унікальних територій знайдено: {df_total_loc['Територіальний розріз'].nunique()}")
    print(f"    Роки в таблиці: {years[0]}–{years[-1]} ({len(years)} років)")
    return df_total_loc, df_urban_rural, years

def preprocess_and_eda(
    df_total_loc: pd.DataFrame,
    df_urban_rural: pd.DataFrame,
    years: List[int]
) -> Tuple[pd.DataFrame, Dict[str, List[str]], pd.DataFrame, Dict[str, List[str]], str]:
    print("[2/6] Попередній аналіз даних (EDA) та препроцесинг ...")
    year_cols = [str(y) for y in years]

    ts_wide = df_total_loc.set_index("Територіальний розріз")[year_cols].T
    ts_wide.index = pd.to_datetime([f"{y}-01-01" for y in years])
    ts_wide.index.freq = "YS"
    ts_wide = ts_wide.sort_index().dropna(how="all")

    if "Україна" in ts_wide.columns:
        ts_wide = ts_wide.loc[ts_wide["Україна"].notna()]

    missing_counts = ts_wide.isna().sum()
    dropped_regions = missing_counts[missing_counts > 3].index.tolist()
    if dropped_regions:
        print(f"    [EDA] Виключено території з критичними пропусками (>3 років): {dropped_regions}")
        ts_wide = ts_wide.drop(columns=dropped_regions)

    for col in ts_wide.columns:
        if ts_wide[col].isna().any():
            ts_wide[col] = ts_wide[col].interpolate(method="linear", limit_direction="both")

    regions = [c for c in ts_wide.columns if c != "Україна"]
    if not regions:
        raise ValueError(
            "У файлі не знайдено регіональних рядків (областей) після фільтрації! "
            "Перевірте, чи використовуєте ви повний файл 2_dataset_POPULATION_BIRTH.xlsx."
        )

    region_sum = ts_wide[regions].sum(axis=1)
    if "Україна" in ts_wide.columns:
        diff_pct = ((ts_wide["Україна"] - region_sum).abs() / np.maximum(ts_wide["Україна"], 1) * 100).mean()
        print(f"    [EDA] Середня різниця між рядком 'Україна' та сумою {len(regions)} регіонів: {diff_pct:.2f}%")
        print("    [EDA] Вузол 'total' сформовано як точну суму регіонів для 100% ієрархічної узгодженості.")

    eda_stats = pd.DataFrame({
        "Середнє": ts_wide.mean(),
        "Ст. відхилення": ts_wide.std(),
        "Мін": ts_wide.min(),
        "Макс": ts_wide.max(),
        f"Рік_{ts_wide.index.year[0]}": ts_wide.iloc[0],
        f"Рік_{ts_wide.index.year[-1]}": ts_wide.iloc[-1],
        "Зміна_%": (ts_wide.iloc[-1] - ts_wide.iloc[0]) / np.maximum(ts_wide.iloc[0], 1) * 100,
    }).round(2)
    eda_stats.to_csv(os.path.join(OUTPUT_DIR, "eda_summary.csv"), encoding="utf-8-sig")

    df_2lvl = ts_wide[regions].copy()
    df_2lvl["total"] = df_2lvl[regions].sum(axis=1)
    hierarchy_2lvl = {"total": regions}

    use_urban_rural_3lvl = False
    if not df_urban_rural.empty:
        ur_regions = set(df_urban_rural["Територіальний розріз"].unique())
        if set(regions).issubset(ur_regions):
            ur_piv = df_urban_rural.copy()
            ur_piv["node"] = (
                ur_piv["Територіальний розріз"].astype(str).str.strip()
                + "__"
                + ur_piv["Тип місцевості"].astype(str).apply(normalize_text)
            )
            ur_ts = ur_piv.set_index("node")[year_cols].T
            ur_ts.index = pd.to_datetime([f"{y}-01-01" for y in years])
            ur_ts = ur_ts.loc[ts_wide.index]

            expected_nodes = []
            h3_ur = {"total": regions}
            valid_ur = True
            for r in regions:
                c_urb = f"{r}__{normalize_text('Міська')}"
                c_rur = f"{r}__{normalize_text('Сільська')}"
                if c_urb in ur_ts.columns and c_rur in ur_ts.columns:
                    if ur_ts[c_urb].isna().sum() <= 3 and ur_ts[c_rur].isna().sum() <= 3:
                        h3_ur[r] = [c_urb, c_rur]
                        expected_nodes.extend([c_urb, c_rur])
                    else:
                        valid_ur = False
                        break
                else:
                    valid_ur = False
                    break

            if valid_ur and len(expected_nodes) == 2 * len(regions):
                use_urban_rural_3lvl = True
                df_3lvl = ur_ts[expected_nodes].interpolate(method="linear", limit_direction="both").copy()
                for r in regions:
                    df_3lvl[r] = df_3lvl[h3_ur[r]].sum(axis=1)
                df_3lvl["total"] = df_3lvl[regions].sum(axis=1)
                hierarchy_3lvl = h3_ur
                three_lvl_desc = "Україна (total) -> Області -> Тип місцевості (Міська / Сільська)"

    if not use_urban_rural_3lvl:
        df_3lvl = ts_wide[regions].copy()
        macro_groups: Dict[str, List[str]] = {}
        for r in regions:
            macro = MACRO_REGION_MAP.get(r, "Макрорегіон_Інші")
            macro_groups.setdefault(macro, []).append(r)

        for macro, child_regs in macro_groups.items():
            df_3lvl[macro] = df_3lvl[child_regs].sum(axis=1)
        df_3lvl["total"] = df_3lvl[list(macro_groups.keys())].sum(axis=1)

        hierarchy_3lvl = {"total": list(macro_groups.keys())}
        hierarchy_3lvl.update(macro_groups)
        three_lvl_desc = "Україна (total) -> Макрорегіони -> Області"

    print(f"    2-рівнева ієрархія: total -> {len(regions)} регіонів.")
    print(f"    3-рівнева ієрархія (Middle-Out): {three_lvl_desc}")
    return df_2lvl, hierarchy_2lvl, df_3lvl, hierarchy_3lvl, three_lvl_desc

def base_forecast_series(series: pd.Series, horizon: int) -> np.ndarray:
    """Прогнозує один ряд за допомогою ETS (Holt's damped trend)."""
    y = series.astype(float).values
    if len(y) < 4 or np.allclose(y, 0):
        return np.maximum(np.repeat(y[-1] if len(y) else 0.0, horizon), 0.0)
    try:
        model = ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)
        fc = fit.forecast(horizon)
    except Exception:
        k = min(5, len(y))
        x = np.arange(k)
        slope, intercept = np.polyfit(x, y[-k:], 1)
        fc = intercept + slope * np.arange(k, k + horizon)
    return np.maximum(fc, 0.0)


def build_summing_matrix(
    hierarchy: Dict[str, List[str]], all_nodes: List[str], bottom_nodes: List[str]
) -> np.ndarray:
    node_to_idx = {node: i for i, node in enumerate(all_nodes)}
    S = np.zeros((len(all_nodes), len(bottom_nodes)))

    def get_leaves(node: str) -> List[str]:
        if node not in hierarchy:
            return [node]
        leaves = []
        for ch in hierarchy[node]:
            leaves.extend(get_leaves(ch))
        return leaves

    for b_idx, b_node in enumerate(bottom_nodes):
        S[node_to_idx[b_node], b_idx] = 1.0

    for node in all_nodes:
        if node in hierarchy:
            r_idx = node_to_idx[node]
            for lf in get_leaves(node):
                S[r_idx, bottom_nodes.index(lf)] = 1.0
    return S


def run_hts_or_fallback(
    train_df: pd.DataFrame,
    hierarchy: Dict[str, List[str]],
    horizon: int,
    method: str,
) -> pd.DataFrame:
    future_index = pd.date_range(
        start=train_df.index[-1] + pd.offsets.YearBegin(1),
        periods=horizon,
        freq="YS",
    )

    if HAS_SCIKIT_HTS:
        try:
            clf = HTSRegressor(model="holt_winters", revision_method=method, n_jobs=1)
            model = clf.fit(train_df, hierarchy)
            preds = model.predict(steps_ahead=horizon)
            fc_df = preds.iloc[-horizon:].copy()
            fc_df.index = future_index
            return fc_df[train_df.columns].clip(lower=0.0)
        except Exception as e:
            print(f"    [WARN] scikit-hts ({method}): {e}. Використовується матричний fallback.")

    bottom_nodes = [c for c in train_df.columns if c not in hierarchy]
    all_nodes = list(train_df.columns)
    S = build_summing_matrix(hierarchy, all_nodes, bottom_nodes)

    base_fc = pd.DataFrame(index=future_index, columns=all_nodes, dtype=float)
    for col in all_nodes:
        base_fc[col] = base_forecast_series(train_df[col], horizon)

    if method == "BU":
        b_hat = base_fc[bottom_nodes].values.T
        y_tilde = (S @ b_hat).T
        return pd.DataFrame(y_tilde, index=future_index, columns=all_nodes)

    elif method in ("AHP", "TD"):
        props = train_df[bottom_nodes].div(train_df["total"], axis=0).mean(axis=0).values
        s_props = props.sum()
        props = props / s_props if s_props > 0 else np.ones(len(bottom_nodes)) / len(bottom_nodes)
        tot_hat = base_fc["total"].values
        b_tilde = np.outer(tot_hat, props).T
        y_tilde = (S @ b_tilde).T
        return pd.DataFrame(y_tilde, index=future_index, columns=all_nodes)

    elif method in ("OLS", "WLSS"):
        if method == "OLS":
            W_inv = np.eye(len(all_nodes))
        else:
            w = S.sum(axis=1)
            W_inv = np.diag(1.0 / np.maximum(w, 1.0))

        G = np.linalg.pinv(S.T @ W_inv @ S) @ S.T @ W_inv
        y_hat = base_fc[all_nodes].values.T
        y_tilde = (S @ G @ y_hat).T
        return pd.DataFrame(y_tilde, index=future_index, columns=all_nodes).clip(lower=0.0)

    else:
        raise ValueError(f"Невідомий метод: {method}")


def middle_out_forecast(
    train_3lvl: pd.DataFrame,
    hierarchy_3lvl: Dict[str, List[str]],
    horizon: int,
) -> pd.DataFrame:
    """Middle-Out на 3-рівневій ієрархії: прогноз середнього рівня -> вгору (сума) та вниз (AHP)."""
    future_index = pd.date_range(
        start=train_3lvl.index[-1] + pd.offsets.YearBegin(1),
        periods=horizon,
        freq="YS",
    )
    middle_nodes = hierarchy_3lvl["total"]
    out_df = pd.DataFrame(index=future_index, columns=train_3lvl.columns, dtype=float)

    for m_node in middle_nodes:
        m_fc = base_forecast_series(train_3lvl[m_node], horizon)
        out_df[m_node] = m_fc

        children = hierarchy_3lvl.get(m_node, [])
        if children:
            denom = train_3lvl[m_node].replace(0, np.nan)
            props = train_3lvl[children].div(denom, axis=0).mean(axis=0).fillna(0.0).values
            s_props = props.sum()
            props = props / s_props if s_props > 0 else np.ones(len(children)) / len(children)
            for idx, ch in enumerate(children):
                out_df[ch] = m_fc * props[idx]

    out_df["total"] = out_df[middle_nodes].sum(axis=1)
    return out_df.clip(lower=0.0)


def compute_metrics(y_true: pd.DataFrame, y_pred: pd.DataFrame, nodes: List[str], method_name: str) -> dict:
    yt_tot = y_true["total"].values
    yp_tot = y_pred["total"].values
    mae_tot = mean_absolute_error(yt_tot, yp_tot)
    rmse_tot = np.sqrt(mean_squared_error(yt_tot, yp_tot))
    mape_tot = np.mean(np.abs((yt_tot - yp_tot) / np.maximum(yt_tot, 1.0))) * 100

    maes, rmses, mapes = [], [], []
    for n in nodes:
        if n in y_true.columns and n in y_pred.columns:
            yt = y_true[n].values
            yp = y_pred[n].values
            maes.append(mean_absolute_error(yt, yp))
            rmses.append(np.sqrt(mean_squared_error(yt, yp)))
            mapes.append(np.mean(np.abs((yt - yp) / np.maximum(yt, 1.0))) * 100)

    return {
        "Метод": method_name,
        "Total_MAE": round(mae_tot, 1),
        "Total_RMSE": round(rmse_tot, 1),
        "Total_MAPE_%": round(mape_tot, 2),
        "Regions_Mean_MAE": round(float(np.mean(maes)), 1),
        "Regions_Mean_RMSE": round(float(np.mean(rmses)), 1),
        "Regions_Mean_MAPE_%": round(float(np.mean(mapes)), 2),
    }


def make_visualizations(
    df_2lvl: pd.DataFrame,
    train_2lvl: pd.DataFrame,
    test_2lvl: pd.DataFrame,
    test_preds: Dict[str, pd.DataFrame],
    future_preds: Dict[str, pd.DataFrame],
    metrics_df: pd.DataFrame,
    regions: List[str],
):
    plt.rcParams.update({
        "figure.dpi": 140,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.unicode_minus": False,
    })
    colors = {
        "Bottom-Up": "#1f77b4",
        "Top-Down (AHP)": "#ff7f0e",
        "Middle-Out (3-lvl)": "#2ca02c",
        "Reconciliation (OLS)": "#d62728",
        "Reconciliation (WLSS)": "#9467bd",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(df_2lvl.index.year, df_2lvl["total"] / 1000, marker="o", lw=2, color="#1f77b4")
    if 2014 in df_2lvl.index.year:
        axes[0].axvline(2014, color="red", ls="--", alpha=0.7, label="2014 (зміна охоплення)")
        axes[0].legend()
    axes[0].set_title("Динаміка народжуваності: Україна (тис. осіб)")
    axes[0].set_xlabel("Рік")
    axes[0].set_ylabel("Кількість живонароджених, тис.")

    top_regs = df_2lvl[regions].mean().sort_values(ascending=False).head(5).index.tolist()
    for r in top_regs:
        axes[1].plot(df_2lvl.index.year, df_2lvl[r] / 1000, marker=".", lw=1.8, label=r)
    axes[1].set_title("Динаміка народжуваності: ТОП-5 регіонів (тис. осіб)")
    axes[1].set_xlabel("Рік")
    axes[1].set_ylabel("Кількість живонароджених, тис.")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_eda_ukraine_regions.png"))
    plt.close()

    plt.figure(figsize=(11, 5.5))
    recent_train = train_2lvl.iloc[-8:]
    plt.plot(recent_train.index.year, recent_train["total"] / 1000, "k-", lw=2, label="Train (факт)")
    plt.plot(test_2lvl.index.year, test_2lvl["total"] / 1000, "ko-", lw=2.5, label="Test (факт)")
    for m_name, pred_df in test_preds.items():
        plt.plot(
            pred_df.index.year,
            pred_df["total"] / 1000,
            marker="s",
            ls="--",
            lw=1.8,
            color=colors.get(m_name),
            label=m_name,
        )
    plt.title("Порівняння ієрархічних методів (Україна, тестовий відрізок)")
    plt.xlabel("Рік")
    plt.ylabel("Кількість живонароджених, тис. осіб")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig2_test_comparison_ukraine.png"))
    plt.close()

    sample_regs = top_regs[:min(4, len(top_regs))]
    if sample_regs:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for ax, reg in zip(axes.flat, sample_regs):
            ax.plot(recent_train.index.year, recent_train[reg], "k-", lw=1.8, label="Train")
            ax.plot(test_2lvl.index.year, test_2lvl[reg], "ko-", lw=2, label="Test (факт)")
            for m_name, pred_df in test_preds.items():
                if reg in pred_df.columns:
                    ax.plot(
                        pred_df.index.year,
                        pred_df[reg],
                        ls="--",
                        marker="^",
                        lw=1.5,
                        color=colors.get(m_name),
                        label=m_name,
                    )
            ax.set_title(f"Регіон: {reg}")
            ax.set_xlabel("Рік")
            ax.set_ylabel("Осіб")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        plt.savefig(os.path.join(OUTPUT_DIR, "fig3_test_regions_grid.png"))
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(metrics_df))
    w = 0.35
    axes[0].bar(x - w / 2, metrics_df["Total_MAPE_%"], width=w, label="Країна (Total)", color="#1f77b4")
    axes[0].bar(x + w / 2, metrics_df["Regions_Mean_MAPE_%"], width=w, label="Середнє по областях", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_df["Метод"], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("MAPE (%)")
    axes[0].set_title("Порівняння точності методів за MAPE")
    axes[0].legend()

    axes[1].bar(x, metrics_df["Total_RMSE"] / 1000, width=0.5, label="Країна (тис.)", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics_df["Метод"], rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("RMSE (тис. осіб)")
    axes[1].set_title("Похибка на рівні країни за RMSE")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig4_metrics_comparison.png"))
    plt.close()

    plt.figure(figsize=(11, 5.5))
    hist_tail = df_2lvl.iloc[-10:]
    plt.plot(hist_tail.index.year, hist_tail["total"] / 1000, "ko-", lw=2.2, label="Історія")
    for m_name, f_df in future_preds.items():
        yrs = [hist_tail.index.year[-1]] + list(f_df.index.year)
        vals = [hist_tail["total"].iloc[-1] / 1000] + list(f_df["total"].values / 1000)
        plt.plot(yrs, vals, marker="D", ls="--", lw=1.8, color=colors.get(m_name), label=f"Прогноз: {m_name}")
    f_start = future_preds["Bottom-Up"].index.year[0]
    f_end = future_preds["Bottom-Up"].index.year[-1]
    plt.title(f"Прогноз динаміки народжуваності в Україні на {f_start}–{f_end} рр.")
    plt.xlabel("Рік")
    plt.ylabel("Кількість живонароджених, тис. осіб")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig5_future_forecast_2023_2025.png"))
    plt.close()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_file = find_dataset_file(TARGET_FILENAME)

    df_total_loc, df_urban_rural, years = load_and_parse_birth_dataset(data_file)
    df_2lvl, h_2lvl, df_3lvl, h_3lvl, _ = preprocess_and_eda(
        df_total_loc, df_urban_rural, years
    )
    regions = h_2lvl["total"]

    train_2lvl = df_2lvl.iloc[:-TEST_YEARS]
    test_2lvl = df_2lvl.iloc[-TEST_YEARS:]
    train_3lvl = df_3lvl.iloc[:-TEST_YEARS]

    print(f"[3/6] Валідація: Train = {train_2lvl.index.year[0]}–{train_2lvl.index.year[-1]}, "
          f"Test = {test_2lvl.index.year[0]}–{test_2lvl.index.year[-1]}")

    test_preds = {
        "Bottom-Up": run_hts_or_fallback(train_2lvl, h_2lvl, TEST_YEARS, "BU"),
        "Top-Down (AHP)": run_hts_or_fallback(train_2lvl, h_2lvl, TEST_YEARS, "AHP"),
        "Middle-Out (3-lvl)": middle_out_forecast(train_3lvl, h_3lvl, TEST_YEARS),
        "Reconciliation (OLS)": run_hts_or_fallback(train_2lvl, h_2lvl, TEST_YEARS, "OLS"),
        "Reconciliation (WLSS)": run_hts_or_fallback(train_2lvl, h_2lvl, TEST_YEARS, "WLSS"),
    }

    print("[4/6] Оцінка точності моделей ...")
    metrics_rows = [
        compute_metrics(test_2lvl, pred_df, regions, m_name)
        for m_name, pred_df in test_preds.items()
    ]
    metrics_df = pd.DataFrame(metrics_rows).sort_values("Regions_Mean_MAPE_%")
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "metrics_by_method.csv"), index=False, encoding="utf-8-sig")

    print("\n=== ТАБЛИЦЯ МЕТРИК НА ТЕСТОВОМУ ВІДРІЗКУ ===")
    print(metrics_df.to_string(index=False))
    print(f"\n>>> Найкращий метод за середнім регіональним MAPE: {metrics_df.iloc[0]['Метод']}")

    print(f"\n[5/6] Прогноз динаміки на наступні {FUTURE_HORIZON} роки ...")
    future_preds = {
        "Bottom-Up": run_hts_or_fallback(df_2lvl, h_2lvl, FUTURE_HORIZON, "BU"),
        "Top-Down (AHP)": run_hts_or_fallback(df_2lvl, h_2lvl, FUTURE_HORIZON, "AHP"),
        "Middle-Out (3-lvl)": middle_out_forecast(df_3lvl, h_3lvl, FUTURE_HORIZON),
        "Reconciliation (OLS)": run_hts_or_fallback(df_2lvl, h_2lvl, FUTURE_HORIZON, "OLS"),
        "Reconciliation (WLSS)": run_hts_or_fallback(df_2lvl, h_2lvl, FUTURE_HORIZON, "WLSS"),
    }

    excel_out = os.path.join(OUTPUT_DIR, "forecast_2023_2025.xlsx")
    with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Metrics_Comparison", index=False)
        for m_name, f_df in future_preds.items():
            sheet = re.sub(r"[\\/*?:\[\]]", "_", m_name)[:31]
            out_tbl = f_df[["total"] + regions].T.round(0)
            out_tbl.columns = [str(y) for y in f_df.index.year]
            out_tbl.index.name = "Територія"
            out_tbl.to_excel(writer, sheet_name=sheet)

    print("\n=== ПРОГНОЗ ПО УКРАЇНІ (TOTAL), ОСІБ ===")
    summary_total = pd.DataFrame({
        m_name: f_df["total"].round(0).astype(int)
        for m_name, f_df in future_preds.items()
    })
    summary_total.index = summary_total.index.year
    print(summary_total.to_string())

    print("\n[6/6] Побудова та збереження графіків ...")
    make_visualizations(
        df_2lvl, train_2lvl, test_2lvl, test_preds, future_preds, metrics_df, regions
    )
    print(f" Усі файли збережено в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()