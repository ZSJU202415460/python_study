# -*- coding: utf-8 -*-
"""
家用热水器用户行为分析与事件识别
四段架构：
- programmer_1: 阈值寻优（几何 K 指标 + 可视化）
- programmer_2: 事件切分
- programmer_3: 事件级特征工程（时长/频率/用量/波动；候选筛选；可生成弱标签）
- programmer_4: 模型训练与评估（使用外部已划分好的 train/test 特征数据：train_neural_network_data.xlsx 与 test_neural_network_data.xlsx）

本版本说明：
1. programmer_1 ~ programmer_3 保持原样（不改动你的事件切分与弱标签流程，仍可执行做演示）
2. programmer_4 已改为直接读取 data/train_neural_network_data.xlsx 与 data/test_neural_network_data.xlsx
   - 不再随机划分训练/验证/测试
   - 不再生成 validation_set.xlsx
   - 仍然输出模型报告、性能指标、ROC、特征重要性等，与原输出风格保持一致
3. 所有新产生的文件仍写入 tmp/ 目录
4. 交互菜单第 4 项改为“使用外部 train/test 直接训练与评估”

注意：
外部 train/test 文件已经是“事件级特征 + 强标签”，与你在 programmer_3 生成的 sj_final.xlsx（弱标签）逻辑无冲突，可并列对比。
"""

from pathlib import Path
from typing import Optional, Tuple, List
import re
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, roc_curve, auc,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
import joblib

# ----------------------------
# 全局路径设置
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TMP_DIR = BASE_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

# 原始流程使用
INPUT_FILE = DATA_DIR / "water_heater.xlsx"
POINT_WITH_EVENT_FILE = TMP_DIR / "point_with_event.xlsx"
PROGRAMMER_1_EVENTS_FILE = TMP_DIR / "events_programmer1.xlsx"
EVENT_FEATURE_FILE = TMP_DIR / "sj_final.xlsx"

# 外部（强标签）训练文件
EXTERNAL_TRAIN_FILE = DATA_DIR / "train_neural_network_data.xlsx"
EXTERNAL_TEST_FILE = DATA_DIR / "test_neural_network_data.xlsx"

# 输出文件
MODEL_FILE = TMP_DIR / "water_heater_mlp.joblib"
SCALER_FILE = TMP_DIR / "standard_scaler.joblib"
REPORT_XLSX = TMP_DIR / "model_report.xlsx"
THRESHOLD_CURVE_XLSX = TMP_DIR / "threshold_curve.xlsx"
THRESHOLD_CURVE_PNG = TMP_DIR / "threshold_curve.png"
THRESHOLD_TXT = TMP_DIR / "selected_threshold.txt"
COMBINED_ROC_PNG = TMP_DIR / "combined_roc_curve.png"
FEATURE_IMPORTANCE_PNG = TMP_DIR / "feature_importance.png"
CONFUSION_MATRIX_PNG = TMP_DIR / "confusion_matrix.png"
METADATA_JSON = TMP_DIR / "model_external_metadata.json"

# ----------------------------
# 通用工具函数
# ----------------------------
def read_excel_any(p: Path) -> pd.DataFrame:
    if not p.exists():
        raise FileNotFoundError(f"未找到文件：{p}")
    return pd.read_excel(p)

def to_datetime_safely(s: pd.Series) -> pd.Series:
    try:
        out = pd.to_datetime(s, format="%Y%m%d%H%M%S")
        if out.isna().mean() < 0.5:
            return out
    except Exception:
        pass
    return pd.to_datetime(s, errors="coerce")

def ensure_columns(df: pd.DataFrame, cols: List[str]):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"缺少必要列：{missing}；现有列：{list(df.columns)}")

def estimate_send_interval_seconds(df: pd.DataFrame, time_col: str = "发生时间") -> float:
    s = df.sort_values(time_col)[time_col].diff().dropna().dt.total_seconds()
    if s.empty:
        return 12.0
    med = float(np.median(s.values))
    return float(np.clip(med, 1.0, 120.0))

def adjust_boundaries(t_first: pd.Timestamp, t_last: pd.Timestamp, send_interval_seconds: float) -> Tuple[pd.Timestamp, pd.Timestamp]:
    half = pd.Timedelta(seconds=send_interval_seconds / 2.0)
    return t_first - half, t_last + half

def integrate_series(flow: pd.Series, times: pd.Series) -> float:
    if len(flow) <= 1:
        return 0.0
    dt_min = (times.diff().dt.total_seconds() / 60.0).fillna(0.0)
    total = float(np.sum(flow.values * dt_min.values))
    return max(total, 0.0)

def classification_report_to_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    report = classification_report(y_true, y_pred, output_dict=True)
    df = pd.DataFrame(report).T
    df = df.rename(columns={"precision": "precision", "recall": "recall",
                            "F1-score": "F1-score", "f1-score": "F1-score", "support": "support"})
    order = [idx for idx in ["0", "1", "accuracy", "macro avg", "weighted avg"] if idx in df.index]
    df = df.loc[order]
    return df

def input_float(prompt_text: str, default: Optional[float]) -> float:
    s = input(f"{prompt_text}（默认 {default}）：").strip()
    if s == "":
        if default is None:
            raise ValueError("该参数必须输入数值。")
        return float(default)
    try:
        return float(s)
    except ValueError:
        print("输入无效，使用默认值。")
        return float(default if default is not None else 0.0)

# ----------------------------
# programmer_1: 阈值寻优
# ----------------------------
def _event_count_by_threshold(df_pos_sorted: pd.DataFrame, t_minutes: float) -> int:
    gaps = df_pos_sorted["发生时间"].diff()
    return int((gaps > pd.Timedelta(minutes=t_minutes)).sum() + 1)

def _compute_counts_curve(df_pos_sorted: pd.DataFrame, t_min=1.0, t_max=10.0, step=0.25) -> pd.DataFrame:
    grid = np.arange(t_min, t_max + 1e-9, step)
    counts = [_event_count_by_threshold(df_pos_sorted, t) for t in grid]
    return pd.DataFrame({"阈值": grid, "事件数": counts})

def _slope(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    (x1, y1), (x2, y2) = p1, p2
    return (y1 - y2) / (x1 - x2) if x1 != x2 else 0.0

def _geometric_K(df_curve: pd.DataFrame, i: int) -> float:
    K_points = []
    xA, yA = df_curve.iloc[i]["阈值"], df_curve.iloc[i]["事件数"]
    for j in range(1, 5):
        if i + j >= len(df_curve):
            break
        xB, yB = df_curve.iloc[i + j]["阈值"], df_curve.iloc[i + j]["事件数"]
        K_points.append(abs(_slope((xA, yA), (xB, yB))))
    return np.mean(K_points) if K_points else np.inf

def programmer_1(t_min: float = 1.0, t_max: float = 10.0, step: float = 0.25, expert_floor: float = 4.0) -> float:
    print("=" * 60)
    print("开始阈值寻优过程")
    print("=" * 60)
    df = read_excel_any(INPUT_FILE)
    ensure_columns(df, ["发生时间", "水流量"])
    df["发生时间"] = to_datetime_safely(df["发生时间"])
    df = df.sort_values("发生时间")
    df_pos = df[df["水流量"] > 0].copy()

    print(f"   - 总记录数: {len(df)}")
    print(f"   - 水流量>0的记录数: {len(df_pos)}")
    print(f"   - 水流量=0的记录数: {len(df[df['水流量'] == 0])}")
    print(f"   - 数据时间范围: {df_pos['发生时间'].min()} 到 {df_pos['发生时间'].max()}")

    if df_pos.empty:
        raise ValueError("水流量>0的记录为空，无法寻优。")

    curve = _compute_counts_curve(df_pos, t_min=t_min, t_max=t_max, step=step)
    Ks = [_geometric_K(curve, i) for i in range(len(curve))]
    curve["K"] = Ks

    cand = curve[curve["K"] < 1.0]
    if not cand.empty:
        best = cand.sort_values(["K", "阈值"]).iloc[0]
        ts = float(best["阈值"])
    else:
        best = curve.sort_values("K").iloc[0]
        ts = float(best["阈值"]) if best["K"] < 5.0 else float(expert_floor)

    gaps = df_pos["发生时间"].diff()
    df_pos["事件编号"] = (gaps > pd.Timedelta(minutes=ts)).cumsum().astype(int) + 1
    PROGRAMMER_1_EVENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_pos.to_excel(PROGRAMMER_1_EVENTS_FILE, index=False)

    curve.to_excel(THRESHOLD_CURVE_XLSX, index=False)
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    line_count, = ax1.plot(curve["阈值"], curve["事件数"], "-o", ms=3, color="#1f77b4", label="事件数")
    ax1.set_xlabel("阈值（分钟）")
    ax1.set_ylabel("事件数", color="#1f77b4")
    ax2 = ax1.twinx()
    line_k, = ax2.plot(curve["阈值"], curve["K"], "--", color="#d62728", label="K（几何斜率均值）")
    ax2.set_ylabel("K（几何斜率均值）")
    ax1.axvline(ts, color="g", linestyle=":", linewidth=1.5)
    proxy_vline = Line2D([0], [0], color="g", linestyle=":", linewidth=1.5, label=f"选定阈值 {ts:.2f} min")
    handles = [line_count, line_k, proxy_vline]
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="best")
    plt.title("阈值与事件数关系（含 K 指标）")
    plt.tight_layout()
    plt.savefig(THRESHOLD_CURVE_PNG, dpi=150)
    plt.close(fig)
    THRESHOLD_TXT.write_text(f"{ts}\n", encoding="utf-8")
    print(f"最优阈值: {ts:.2f} 分钟，结果已保存。")
    return ts

# ----------------------------
# programmer_2: 事件切分
# ----------------------------
def programmer_2() -> float:
    print("=" * 60)
    print("开始事件划分过程")
    print("=" * 60)
    if THRESHOLD_TXT.exists():
        try:
            threshold_minutes = float(THRESHOLD_TXT.read_text().strip())
        except Exception:
            threshold_minutes = 4.0
    else:
        threshold_minutes = 4.0

    df = read_excel_any(INPUT_FILE)
    ensure_columns(df, ["发生时间", "水流量"])
    df["发生时间"] = to_datetime_safely(df["发生时间"])
    na_count = df["发生时间"].isna().sum()
    if na_count / len(df) > 0.1:
        raise ValueError("发生时间列大量无法解析。")
    df = df.sort_values("发生时间")

    gaps = df["发生时间"].diff()
    df["事件编号"] = (gaps > pd.Timedelta(minutes=threshold_minutes)).cumsum().astype(int) + 1

    POINT_WITH_EVENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(POINT_WITH_EVENT_FILE, index=False)
    print(f"事件切分完成，事件数={df['事件编号'].nunique()}，输出：{POINT_WITH_EVENT_FILE}")
    return threshold_minutes

# ----------------------------
# programmer_3: 事件级特征工程 + 弱标签
# ----------------------------
FEATURE_COLUMNS_11 = [
    "洗涤时间点", "总用水时长", "总停顿时长", "停顿次数", "平均停顿时长",
    "用水时长", "用水时长/总用水时长", "总用水量", "平均水流量",
    "水流量波动", "停顿时长波动"
]

def _calculate_pause_metrics(group: pd.DataFrame, send_interval: float) -> dict:
    pauses = []
    in_pause = False
    pause_start = None
    for i in range(len(group) - 1):
        current_flow = group["水流量"].iloc[i]
        next_flow = group["水流量"].iloc[i + 1]
        if not in_pause and current_flow > 0 and next_flow == 0:
            in_pause = True
            pause_start = group["发生时间"].iloc[i + 1] - pd.Timedelta(seconds=send_interval / 2)
        elif in_pause and current_flow == 0 and next_flow > 0:
            in_pause = False
            pause_end = group["发生时间"].iloc[i] + pd.Timedelta(seconds=send_interval / 2)
            pause_duration = (pause_end - pause_start).total_seconds()
            pauses.append(pause_duration)
    pause_count = len(pauses)
    total_pause_duration = sum(pauses) if pauses else 0
    avg_pause_duration = total_pause_duration / pause_count if pause_count > 0 else 0
    pause_variation = 0
    if pause_count > 1 and total_pause_duration > 0:
        variance_sum = sum((p - avg_pause_duration) ** 2 * p for p in pauses)
        pause_variation = variance_sum / total_pause_duration
    return {
        "pause_count": pause_count,
        "total_pause_duration": total_pause_duration,
        "avg_pause_duration": avg_pause_duration,
        "pause_variation": pause_variation
    }

def _calculate_water_metrics(group: pd.DataFrame, send_interval: float) -> dict:
    total_volume = 0.0
    total_water_time = 0.0
    flow_squares = 0.0
    for i in range(len(group) - 1):
        current_flow = group["水流量"].iloc[i]
        time_interval = (group["发生时间"].iloc[i + 1] - group["发生时间"].iloc[i]).total_seconds() / 60.0
        if current_flow > 0:
            total_volume += current_flow * time_interval
            total_water_time += time_interval * 60
    if len(group) > 0 and group["水流量"].iloc[-1] > 0:
        last_interval = send_interval / 60.0
        total_volume += group["水流量"].iloc[-1] * last_interval
        total_water_time += send_interval
    avg_flow = total_volume / (total_water_time / 60) if total_water_time > 0 else 0
    for i in range(len(group) - 1):
        current_flow = group["水流量"].iloc[i]
        if current_flow > 0:
            time_interval = (group["发生时间"].iloc[i + 1] - group["发生时间"].iloc[i]).total_seconds()
            flow_diff = current_flow - avg_flow
            flow_squares += (flow_diff ** 2) * time_interval
    flow_variation = flow_squares / total_water_time if total_water_time > 0 else 0
    pause_data = _calculate_pause_metrics(group, send_interval)
    ratio = total_water_time / (total_water_time + pause_data["total_pause_duration"]) if total_water_time > 0 else 0
    return {
        "total_volume": total_volume,
        "water_use_duration": total_water_time,
        "water_use_ratio": ratio,
        "avg_flow": avg_flow,
        "flow_variation": flow_variation
    }

def _build_event_features(df_events: pd.DataFrame) -> pd.DataFrame:
    send_interval = estimate_send_interval_seconds(df_events)
    half_interval = pd.Timedelta(seconds=send_interval / 2)
    rows = []
    for eid, g in df_events.groupby("事件编号"):
        g = g.sort_values("发生时间")
        start_time = g["发生时间"].iloc[0] - half_interval
        end_time = g["发生时间"].iloc[-1] + half_interval
        wash_hour = start_time.hour
        total_duration = (end_time - start_time).total_seconds()
        water_data = _calculate_water_metrics(g, send_interval)
        pause_data = _calculate_pause_metrics(g, send_interval)
        rows.append({
            "事件编号": eid,
            "洗涤时间点": wash_hour,
            "总用水时长": total_duration,
            "总停顿时长": pause_data["total_pause_duration"],
            "停顿次数": pause_data["pause_count"],
            "平均停顿时长": pause_data["avg_pause_duration"],
            "用水时长": water_data["water_use_duration"],
            "用水时长/总用水时长": water_data["water_use_ratio"],
            "总用水量": water_data["total_volume"],
            "平均水流量": water_data["avg_flow"],
            "水流量波动": water_data["flow_variation"],
            "停顿时长波动": pause_data["pause_variation"],
            "事件开始时间": start_time,
            "事件结束时间": end_time
        })
    return pd.DataFrame(rows)

def _identify_bathing_events(features: pd.DataFrame) -> pd.DataFrame:
    cond = (
        (features["总用水量"] > 5) &
        (features["用水时长"] > 100) &
        (features["总用水时长"] > 120)
    )
    return features[cond].copy()

def programmer_3(generate_weak_label: bool = True):
    print("=" * 60)
    print("洗澡事件识别（特征工程）")
    print("=" * 60)
    if not POINT_WITH_EVENT_FILE.exists():
        print("未找到点级事件文件，请先运行 programmer_2。")
        return
    df_events = pd.read_excel(POINT_WITH_EVENT_FILE)
    ensure_columns(df_events, ["发生时间", "水流量", "事件编号"])
    df_events["发生时间"] = to_datetime_safely(df_events["发生时间"])
    df_events = df_events.sort_values(["事件编号", "发生时间"])
    features = _build_event_features(df_events)
    candidates = _identify_bathing_events(features)
    if generate_weak_label:
        features["洗澡标签"] = features["事件编号"].isin(candidates["事件编号"]).astype(int)
    features.to_excel(EVENT_FEATURE_FILE, index=False)
    candidates.to_excel(TMP_DIR / "bathing_events.xlsx", index=False)
    print(f"特征已生成：{EVENT_FEATURE_FILE}；候选洗澡事件数={len(candidates)}")

# ----------------------------
# programmer_4: 使用外部 train/test 直接训练与评估
# ----------------------------

# 外部文件列名映射（事件特征 11 列 + 标签）
EXTERNAL_RENAME_MAP = {
    "热水事件": "事件编号",
    "开始时间（begin_time）": "事件开始时间",
    "根据日志判断是否为洗浴（1表示是，0表示否）": "洗澡标签",
    "洗浴时间点": "洗涤时间点",
    "总用水时长（w_time）": "总用水时长",
    "总停顿时长（w_pause_time）": "总停顿时长",
    "平均停顿时长（avg_pause_time）": "平均停顿时长",
    "停顿次数（pause）": "停顿次数",
    "用水时长（use_water_time）": "用水时长",
    "用水/总时长（use_water_rate）": "用水时长/总用水时长",
    "总用水量（w_water）": "总用水量",
    "平均水流量（water_rate）": "平均水流量",
    "水流量波动（flow_volatility）": "水流量波动",
    "停顿时长波动（pause_volatility）": "停顿时长波动"
}
# 时间 / 时长列（可能是秒，需要转换为分钟）
DURATION_COLUMNS_NEED_MINUTES = ["总用水时长", "总停顿时长", "平均停顿时长", "用水时长"]

LABEL_CANDIDATES_EXTERNAL = [
    "洗澡标签", "洗浴标签", "标签",
    "根据日志判断是否为洗浴（1表示是，0表示否）",
    "bathing_label", "label", "is_bathing", "y"
]

def _find_label_col_external(df: pd.DataFrame) -> str:
    for c in LABEL_CANDIDATES_EXTERNAL:
        if c in df.columns:
            return c
    # 模糊匹配
    pattern = re.compile(r"(浴|标|label|target|^y$)")
    fuzzy = [c for c in df.columns if pattern.search(str(c))]
    if len(fuzzy) == 1:
        return fuzzy[0]
    raise ValueError("外部数据未找到标签列。列名：" + ", ".join(df.columns))

def _load_external_dataset(path: Path) -> pd.DataFrame:
    df = read_excel_any(path)
    # 重命名
    rename_map = {c: EXTERNAL_RENAME_MAP[c] for c in df.columns if c in EXTERNAL_RENAME_MAP}
    df = df.rename(columns=rename_map)
    # 标签列统一 '洗澡标签'
    label_col = _find_label_col_external(df)
    if label_col != "洗澡标签":
        df = df.rename(columns={label_col: "洗澡标签"})
    # 事件开始时间
    if "事件开始时间" in df.columns:
        df["事件开始时间"] = to_datetime_safely(df["事件开始时间"])
    # 秒 -> 分钟转换（启发式：均值 > 300 判定为秒）
    for col in DURATION_COLUMNS_NEED_MINUTES:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce")
            if series.dropna().mean() > 300:
                df[col] = series / 60.0
    return df

def _plot_combined_roc_external(train_y, train_prob, test_y, test_prob, out_png: Path):
    fpr_tr, tpr_tr, _ = roc_curve(train_y, train_prob)
    fpr_te, tpr_te, _ = roc_curve(test_y, test_prob)
    auc_tr = auc(fpr_tr, tpr_tr)
    auc_te = auc(fpr_te, tpr_te)
    plt.figure(figsize=(9, 6))
    plt.plot(fpr_tr, tpr_tr, label=f"训练集 AUC={auc_tr:.3f}", lw=2)
    plt.plot(fpr_te, tpr_te, label=f"测试集 AUC={auc_te:.3f}", lw=2, color="red")
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel("假正率 (FPR)")
    plt.ylabel("真正率 (TPR)")
    plt.title("洗浴事件识别ROC曲线（外部train/test）")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()
    return auc_tr, auc_te

def _plot_confusion_matrix(cm: np.ndarray, out_path: Path):
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha='center', va='center', color='black')
    plt.xticks([0, 1], ["预测0", "预测1"])
    plt.yticks([0, 1], ["真实0", "真实1"])
    plt.xlabel("预测")
    plt.ylabel("真实")
    plt.title("测试集混淆矩阵 (阈值=0.5)")
    plt.colorbar(shrink=0.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

def _get_feature_importance(model, feature_names):
    if hasattr(model, 'coefs_') and model.coefs_ is not None:
        importance = np.abs(model.coefs_[0]).sum(axis=1)
    else:
        importance = np.ones(len(feature_names)) / len(feature_names)
    importance = importance / importance.sum()
    importance_df = pd.DataFrame({"特征": feature_names, "重要性": importance}).sort_values("重要性", ascending=False)
    return importance_df

def _plot_feature_importance(importance_df: pd.DataFrame, out_path: Path):
    plt.figure(figsize=(9, 6))
    y_pos = np.arange(len(importance_df))
    plt.barh(y_pos, importance_df["重要性"], color="skyblue")
    plt.yticks(y_pos, importance_df["特征"])
    plt.gca().invert_yaxis()
    plt.xlabel("重要性（归一化）")
    plt.title("特征重要性（MLP 第一层权重近似）")
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

def programmer_4():
    """
    使用外部 train/test 特征数据直接训练与评估（不再内部划分）。
    外部文件：
        data/train_neural_network_data.xlsx
        data/test_neural_network_data.xlsx
    """
    print("=" * 60)
    print("开始模型训练与评估（外部 train/test 数据）")
    print("=" * 60)

    # 1. 读取训练与测试特征数据
    print("1. 读取外部特征数据...")
    if not EXTERNAL_TRAIN_FILE.exists() or not EXTERNAL_TEST_FILE.exists():
        print("错误：外部 train/test 数据文件不存在，请确认路径。")
        return
    df_train_raw = _load_external_dataset(EXTERNAL_TRAIN_FILE)
    df_test_raw = _load_external_dataset(EXTERNAL_TEST_FILE)
    print(f"   - 训练集样本数: {len(df_train_raw)}")
    print(f"   - 测试集样本数: {len(df_test_raw)}")

    # 2. 数据检查
    print("\n2. 数据列检查与清洗...")
    feature_map_needed = {
        "洗涤时间点": "洗涤时间点",
        "总用水时长": "总用水时长",
        "总停顿时长": "总停顿时长",
        "停顿次数": "停顿次数",
        "平均停顿时长": "平均停顿时长",
        "用水时长": "用水时长",
        "用水时长/总用水时长": "用水时长/总用水时长",
        "总用水量": "总用水量",
        "平均水流量": "平均水流量",
        "水流量波动": "水流量波动",
        "停顿时长波动": "停顿时长波动"
    }
    for col in feature_map_needed:
        if col not in df_train_raw.columns or col not in df_test_raw.columns:
            raise KeyError(f"缺少特征列：{col}")

    if "洗澡标签" not in df_train_raw.columns or "洗澡标签" not in df_test_raw.columns:
        raise KeyError("未找到‘洗澡标签’列。")

    # 3. 构建特征矩阵
    print("\n3. 构建训练/测试特征矩阵...")
    feature_cols = list(feature_map_needed.keys())
    X_train = df_train_raw[feature_cols].astype(float).values
    y_train = df_train_raw["洗澡标签"].astype(int).values
    X_test = df_test_raw[feature_cols].astype(float).values
    y_test = df_test_raw["洗澡标签"].astype(int).values
    print(f"   - 使用特征数: {len(feature_cols)}")
    print(f"   - 训练集类别分布: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"   - 测试集类别分布: {dict(zip(*np.unique(y_test, return_counts=True)))}")

    # 4. 标准化
    print("\n4. 数据标准化（训练集拟合）...")
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 5. 训练模型
    print("\n5. 训练BP神经网络模型...")
    model = MLPClassifier(
        hidden_layer_sizes=(17, 10),
        activation='relu',
        solver='lbfgs',
        max_iter=300,
        random_state=42,
        alpha=0.001
    )
    model.fit(X_train_s, y_train)
    print(f"   - 迭代次数: {getattr(model, 'n_iter_', 'NA')}")
    print(f"   - 最终损失: {getattr(model, 'loss_', 0):.4f}")

    # 6. 性能评估（默认阈值 0.5）
    print("\n6. 模型性能评估 (threshold=0.5)...")
    y_train_prob = model.predict_proba(X_train_s)[:, 1]
    y_test_prob = model.predict_proba(X_test_s)[:, 1]
    y_train_pred = (y_train_prob >= 0.5).astype(int)
    y_test_pred = (y_test_prob >= 0.5).astype(int)

    train_metrics = {
        "accuracy": accuracy_score(y_train, y_train_pred),
        "precision": precision_score(y_train, y_train_pred, zero_division=0),
        "recall": recall_score(y_train, y_train_pred, zero_division=0),
        "f1": f1_score(y_train, y_train_pred, zero_division=0),
        "auc": roc_auc_score(y_train, y_train_prob)
    }
    test_metrics = {
        "accuracy": accuracy_score(y_test, y_test_pred),
        "precision": precision_score(y_test, y_test_pred, zero_division=0),
        "recall": recall_score(y_test, y_test_pred, zero_division=0),
        "f1": f1_score(y_test, y_test_pred, zero_division=0),
        "auc": roc_auc_score(y_test, y_test_prob)
    }

    print("  数据集   ACC     Precision  Recall   F1       AUC")
    print(f"  训练集  {train_metrics['accuracy']:.4f}  {train_metrics['precision']:.4f}   "
          f"{train_metrics['recall']:.4f}  {train_metrics['f1']:.4f}  {train_metrics['auc']:.4f}")
    print(f"  测试集  {test_metrics['accuracy']:.4f}  {test_metrics['precision']:.4f}   "
          f"{test_metrics['recall']:.4f}  {test_metrics['f1']:.4f}  {test_metrics['auc']:.4f}")

    # 7. 生成评估报告
    print("\n7. 生成评估报告...")
    with pd.ExcelWriter(REPORT_XLSX) as wr:
        # 性能对比
        pd.DataFrame({
            "数据集": ["训练集", "测试集"],
            "准确率": [train_metrics["accuracy"], test_metrics["accuracy"]],
            "精确率": [train_metrics["precision"], test_metrics["precision"]],
            "召回率": [train_metrics["recall"], test_metrics["recall"]],
            "F1分数": [train_metrics["f1"], test_metrics["f1"]],
            "AUC": [train_metrics["auc"], test_metrics["auc"]]
        }).to_excel(wr, sheet_name="性能对比", index=False)

        # 分类报告
        pd.DataFrame(classification_report(y_test, y_test_pred, output_dict=True)).T.\
            to_excel(wr, sheet_name="测试集分类报告")

        # 预测明细
        pd.DataFrame({
            "数据集": ["训练集"] * len(y_train) + ["测试集"] * len(y_test),
            "真实标签": np.concatenate([y_train, y_test]),
            "预测标签": np.concatenate([y_train_pred, y_test_pred]),
            "预测概率": np.concatenate([y_train_prob, y_test_prob])
        }).to_excel(wr, sheet_name="预测明细", index=False)

        # 特征列
        pd.DataFrame({"使用特征列": feature_cols}).to_excel(wr, sheet_name="特征列", index=False)

    # 8. 保存模型与标准化器
    print("\n8. 保存模型和标准化器...")
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

    # 9. 可视化（ROC + 混淆矩阵 + 特征重要性）
    print("\n9. 生成可视化图表...")
    auc_train, auc_test = _plot_combined_roc_external(y_train, y_train_prob, y_test, y_test_prob, COMBINED_ROC_PNG)
    cm = confusion_matrix(y_test, y_test_pred)
    _plot_confusion_matrix(cm, CONFUSION_MATRIX_PNG)
    importance_df = _get_feature_importance(model, feature_cols)
    _plot_feature_importance(importance_df, FEATURE_IMPORTANCE_PNG)

    # 10. 结果汇总与元数据
    print("\n10. 结果汇总")
    overfit_gap = train_metrics["accuracy"] - test_metrics["accuracy"]
    if overfit_gap > 0.1:
        overfit_msg = f"⚠️  可能过拟合（训练-测试 ACC 差={overfit_gap:.3f}）"
    else:
        overfit_msg = f"✓ 泛化良好（训练-测试 ACC 差={overfit_gap:.3f}）"
    print(overfit_msg)

    meta = {
        "train_file": str(EXTERNAL_TRAIN_FILE),
        "test_file": str(EXTERNAL_TEST_FILE),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "class_dist_train": {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "class_dist_test": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "features": feature_cols,
        "metrics_train": train_metrics,
        "metrics_test": test_metrics,
        "overfit_gap_accuracy": overfit_gap
    }
    METADATA_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("模型训练与评估完成！（外部数据模式）")
    print("=" * 60)
    print("关键指标（测试集）:")
    print(f"  - 准确率: {test_metrics['accuracy']:.4f}")
    print(f"  - 精确率: {test_metrics['precision']:.4f}")
    print(f"  - 召回率: {test_metrics['recall']:.4f}")
    print(f"  - F1分数: {test_metrics['f1']:.4f}")
    print(f"  - AUC: {test_metrics['auc']:.4f}")
    print(overfit_msg)
    print("\n生成的文件:")
    print(f"  - 模型: {MODEL_FILE}")
    print(f"  - 标准化器: {SCALER_FILE}")
    print(f"  - 报告: {REPORT_XLSX}")
    print(f"  - ROC: {COMBINED_ROC_PNG}")
    print(f"  - 混淆矩阵: {CONFUSION_MATRIX_PNG}")
    print(f"  - 特征重要性: {FEATURE_IMPORTANCE_PNG}")
    print(f"  - 元数据: {METADATA_JSON}")
    print("=" * 60)

# ----------------------------
# 控制台交互菜单
# ----------------------------
def main_menu():
    try:
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

    while True:
        print("\n" + "=" * 60)
        print("家用热水器用户行为分析与事件识别系统")
        print("=" * 60)
        print("1 - 阈值寻优（几何K指标）")
        print("2 - 事件切分（基于阈值划分）")
        print("3 - 洗澡事件识别（事件级特征 + 弱标签）")
        print("4 - 模型训练与评估（使用外部train/test特征）")
        print("5 - 一键全流程（1→2→3→4）")
        print("0 - 退出")
        print("=" * 60)
        choice = input("请输入选择 (0/1/2/3/4/5): ").strip()

        try:
            if choice == '0':
                print("程序已退出。")
                break
            elif choice == '1':
                programmer_1()
            elif choice == '2':
                programmer_2()
            elif choice == '3':
                programmer_3()
            elif choice == '4':
                print("\n使用外部 train/test 数据进行训练与评估...")
                programmer_4()
            elif choice == '5':
                print("执行全流程（内部事件流程 + 外部模型训练）...")
                programmer_1()
                programmer_2()
                programmer_3()
                programmer_4()
            else:
                print("无效选择，请重新输入。")
        except Exception as e:
            print(f"执行出错：{e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main_menu()
