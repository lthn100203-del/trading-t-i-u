from __future__ import annotations

import io
import itertools
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Tối ưu Danh mục ATR + MACD",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_NAME = "HOSE_2020_2023.csv"
DEFAULT_CSV_PATH = APP_DIR / DEFAULT_CSV_NAME

METHOD_LABELS = {
    "score_weight": "Score Weight (theo notebook)",
    "max_sharpe": "Max Sharpe Ratio (SLSQP)",
    "min_variance": "Minimum Variance (Ledoit-Wolf)",
    "equal": "Equal Weight (đối chứng)",
}

FREQ_LABELS = {
    "M": "Hàng tháng (theo notebook)",
    "Q": "Hàng quý",
    "Y": "Hàng năm",
}

DATE_FORMAT_OPTIONS = {
    "%m/%d/%Y (HOSE CSV)": "%m/%d/%Y",
    "%Y-%m-%d (ISO)": "%Y-%m-%d",
    "%d/%m/%Y (VN)": "%d/%m/%Y",
    "Tự động nhận diện": "auto",
}

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.14), rgba(37, 99, 235, 0.06));
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin: 0 0 0.65rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        border: 1px solid rgba(59, 130, 246, 0.35);
        background: rgba(59, 130, 246, 0.12);
    }
    .badge-warn {
        border-color: rgba(245, 158, 11, 0.45);
        background: rgba(245, 158, 11, 0.15);
    }
    .badge-ok {
        border-color: rgba(16, 185, 129, 0.45);
        background: rgba(16, 185, 129, 0.14);
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
    }
    .check-card {
        border-radius: 10px;
        padding: 0.65rem 0.85rem;
        margin-bottom: 0.45rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(148, 163, 184, 0.07);
        font-size: 0.88rem;
    }
    .check-pass {
        border-color: rgba(16, 185, 129, 0.42);
        background: rgba(16, 185, 129, 0.10);
    }
    .check-fail {
        border-color: rgba(239, 68, 68, 0.45);
        background: rgba(239, 68, 68, 0.10);
    }
    .small-note {
        font-size: 0.82rem;
        opacity: 0.78;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    atr_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_min_pct: float = 0.01
    atr_max_pct: float = 0.10
    weight_atr: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


@dataclass
class MarketData:
    data: pd.DataFrame
    closes: pd.DataFrame
    opens: pd.DataFrame
    highs: Optional[pd.DataFrame]
    lows: Optional[pd.DataFrame]
    volumes: Optional[pd.DataFrame]
    returns: pd.DataFrame
    dates: pd.DatetimeIndex
    vnindex_close: Optional[pd.Series]
    zero_vol_count: int
    has_ohlc: bool
    source_label: str
    is_demo: bool


# ---------------------------------------------------------------------------
# Data Loading & Validation
# ---------------------------------------------------------------------------
def make_demo() -> pd.DataFrame:
    """Synthetic dataset matching the original notebook's DEMO_MODE."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 16)]
    market = rng.normal(0.00025, 0.009, len(dates))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates)) / 65 + j) * 0.0012
        r = market + phase + rng.normal(0.0002, 0.009 + j * 0.0004, len(dates))
        close = (15 + j) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates)))
        frames.append(
            pd.DataFrame(
                {"date": dates, "ticker": ticker, "Open": op, "Close": close}
            )
        )
    return pd.concat(frames, ignore_index=True)


def _parse_dates(series: pd.Series, date_format: str) -> pd.Series:
    if date_format != "auto":
        return pd.to_datetime(series, format=date_format, errors="raise")
    last_err: Optional[Exception] = None
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return pd.to_datetime(series, format=fmt, errors="raise")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    try:
        return pd.to_datetime(series, errors="raise")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "Không nhận diện được định dạng cột `date`. Hãy chọn định dạng thủ công "
            f"(chi tiết: {last_err or exc})."
        ) from exc


def prepare_data(
    raw: pd.DataFrame,
    date_format: str,
    adjusted: bool = True,
    use_ohlc: bool = False,
    exclude_vnindex: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series], bool]:
    df = raw.copy()
    # Drop trailing empty CSV columns (e.g. `Unnamed: 11`)
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed:")]]
    df.columns = df.columns.astype(str).str.strip().str.lower()

    op_col, cl_col = ("adj_open", "adj_close") if adjusted else ("open", "close")
    hi_col, lo_col = ("adj_high", "adj_low") if adjusted else ("high", "low")

    required = ["date", "ticker", op_col, cl_col]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"Thiếu cột bắt buộc: {sorted(missing)}. "
            "Nếu file không có giá điều chỉnh, hãy tắt tùy chọn 'Sử dụng giá điều chỉnh'."
        )

    cols = list(required)
    rename_map = {op_col: "Open", cl_col: "Close"}

    has_ohlc = hi_col in df.columns and lo_col in df.columns
    if has_ohlc and use_ohlc:
        cols.extend([hi_col, lo_col])
        rename_map[hi_col] = "High"
        rename_map[lo_col] = "Low"

    if "volume" in df.columns:
        cols.append("volume")
        rename_map["volume"] = "Volume"

    df = df[cols].rename(columns=rename_map)

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Khối lượng (volume) bị thiếu hoặc âm.")

    df["date"] = _parse_dates(df["date"], date_format)
    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Dữ liệu bị thiếu ngày hoặc mã cổ phiếu (ticker).")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Có mã cổ phiếu (ticker) rỗng.")

    price_cols = ["Open", "Close"] + (["High", "Low"] if "High" in df.columns else [])
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá {col} bị thiếu hoặc không hợp lệ (<= 0).")

    if df.duplicated(["date", "ticker"]).any():
        raise ValueError("Có dòng ngày/ticker bị trùng nhau; cần kiểm tra lại nguồn CSV.")

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Extract VNINDEX benchmark series if present in the dataset
    vnindex_close: Optional[pd.Series] = None
    if (df["ticker"] == "VNINDEX").any():
        vni = df.loc[df["ticker"] == "VNINDEX", ["date", "Close"]].set_index("date")["Close"]
        vnindex_close = vni.sort_index()
        if exclude_vnindex:
            df = df.loc[df["ticker"] != "VNINDEX"].reset_index(drop=True)

    return df, vnindex_close, has_ohlc


@st.cache_data(show_spinner=False)
def load_market_data(
    source_mode: str,
    file_bytes: Optional[bytes],
    file_name: str,
    date_format: str,
    adjusted: bool,
    use_ohlc: bool,
    exclude_vnindex: bool,
) -> MarketData:
    if source_mode == "demo":
        data = make_demo()
        vnindex_close = None
        has_ohlc = False
        label = "Dữ liệu giả định (DEMO)"
        is_demo = True
    elif source_mode == "local":
        raw = pd.read_csv(DEFAULT_CSV_PATH, encoding="utf-8-sig", low_memory=False)
        data, vnindex_close, has_ohlc = prepare_data(
            raw, date_format, adjusted, use_ohlc, exclude_vnindex
        )
        label = DEFAULT_CSV_NAME
        is_demo = False
    else:
        if file_bytes is None:
            raise ValueError("Vui lòng tải lên một file CSV giá cổ phiếu.")
        raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
        data, vnindex_close, has_ohlc = prepare_data(
            raw, date_format, adjusted, use_ohlc, exclude_vnindex
        )
        label = file_name or "CSV đã tải lên"
        is_demo = False

    closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
    opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
    highs = (
        data.pivot(index="date", columns="ticker", values="High").reindex_like(closes)
        if "High" in data.columns
        else None
    )
    lows = (
        data.pivot(index="date", columns="ticker", values="Low").reindex_like(closes)
        if "Low" in data.columns
        else None
    )
    volumes = (
        data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
        if "Volume" in data.columns
        else None
    )
    zero_vol_count = int(volumes.eq(0).sum().sum()) if volumes is not None else 0
    returns = closes.pct_change(fill_method=None)

    return MarketData(
        data=data,
        closes=closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
        returns=returns,
        dates=closes.index,
        vnindex_close=vnindex_close,
        zero_vol_count=zero_vol_count,
        has_ohlc=has_ohlc,
        source_label=label,
        is_demo=is_demo,
    )


def parse_membership(file_bytes: bytes) -> Dict[pd.Timestamp, set]:
    raw_members = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    raw_members.columns = raw_members.columns.astype(str).str.strip().str.lower()
    if not {"date", "ticker"}.issubset(raw_members.columns):
        raise ValueError("File lịch sử thành viên cần có cột `date` và `ticker`.")
    raw_members["date"] = pd.to_datetime(raw_members["date"], errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


def allowed_at(
    day: pd.Timestamp,
    membership: Optional[Dict[pd.Timestamp, set]],
    all_tickers: pd.Index,
) -> set:
    if membership is None:
        return set(all_tickers)
    known = [d for d in membership if d <= day]
    return membership[max(known)] if known else set()


# ---------------------------------------------------------------------------
# Quantitative Engine (Indicators, Selection, Optimization, Backtest)
# ---------------------------------------------------------------------------
def compute_indicators(
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    highs: Optional[pd.DataFrame],
    lows: Optional[pd.DataFrame],
    cfg: Config,
    use_ohlc: bool = False,
) -> Dict[str, pd.DataFrame]:
    if not (0 < cfg.macd_fast < cfg.macd_slow and cfg.atr_period > 0 and cfg.macd_signal > 0):
        raise ValueError("Chu kỳ chỉ báo ATR/MACD không hợp lệ.")

    # Match notebook convention unless user explicitly enables true High/Low OHLC ATR
    if use_ohlc and highs is not None and lows is not None:
        high_p = highs
        low_p = lows
    else:
        high_p = closes.combine(opens, np.maximum)
        low_p = closes.combine(opens, np.minimum)

    prev_close = closes.shift(1)
    tr1 = high_p - low_p
    tr2 = (high_p - prev_close).abs()
    tr3 = (low_p - prev_close).abs()
    tr = tr1.combine(tr2, np.maximum).combine(tr3, np.maximum)

    atr = tr.ewm(alpha=1 / cfg.atr_period, adjust=False, min_periods=cfg.atr_period).mean()
    atr_pct = atr / closes

    fast = closes.ewm(span=cfg.macd_fast, adjust=False, min_periods=cfg.macd_fast).mean()
    slow = closes.ewm(span=cfg.macd_slow, adjust=False, min_periods=cfg.macd_slow).mean()
    macd = fast - slow
    signal = macd.ewm(span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal).mean()
    hist = macd - signal

    return {
        "atr": atr,
        "atr_pct": atr_pct,
        "macd": macd,
        "signal": signal,
        "hist": hist,
        "hist_norm": hist / closes,
    }


def select_stocks(
    day: pd.Timestamp,
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: Config,
    ind: Dict[str, pd.DataFrame],
    allowed_set: set,
) -> pd.DataFrame:
    if cfg.top_n < 1 or not (0 <= cfg.weight_atr <= 1):
        raise ValueError("Top N phải >= 1; trọng số ATR thuộc [0, 1].")

    frame = pd.DataFrame(
        {
            "atr_pct": ind["atr_pct"].loc[day],
            "hist": ind["hist"].loc[day],
            "hist_norm": ind["hist_norm"].loc[day],
            "close": closes.loc[day],
        }
    )

    past = returns.loc[:day].tail(cfg.lookback)
    enough = (
        past.notna().all()
        if len(past) == cfg.lookback
        else pd.Series(False, index=closes.columns)
    )

    frame = frame.loc[frame.index.isin(allowed_set)]
    frame = frame.loc[
        frame["atr_pct"].between(cfg.atr_min_pct, cfg.atr_max_pct)
        & frame["hist"].gt(0)
        & frame["close"].notna()
        & enough.reindex(frame.index, fill_value=False)
    ].copy()

    if frame.empty:
        return frame.rename_axis("ticker").reset_index()

    frame["rank_atr"] = frame["atr_pct"].rank(pct=True)
    frame["rank_macd"] = frame["hist_norm"].rank(pct=True)
    frame["score"] = cfg.weight_atr * frame["rank_atr"] + (1.0 - cfg.weight_atr) * frame["rank_macd"]
    frame = frame.rename_axis("ticker").reset_index()
    return frame.sort_values(["score", "ticker"], ascending=[False, True]).head(cfg.top_n)


def _solve_min_variance(
    cov_s: np.ndarray,
    invested: float,
    max_weight: float,
    n: int,
    initial: np.ndarray,
) -> np.ndarray:
    if np.isclose(invested, n * max_weight):
        return initial.copy()
    sol = minimize(
        lambda w: float(w @ cov_s @ w),
        initial,
        jac=lambda w: 2.0 * cov_s @ w,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: float(w.sum() - invested),
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        return initial.copy()
    w = np.clip(sol.x, 0.0, max_weight)
    if w.sum() > 1.0:
        w = w * (invested / w.sum())
    return w


def optimize_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    returns: pd.DataFrame,
    cfg: Config,
    method: str = "score_weight",
    risk_free_annual: float = 0.0,
) -> pd.Series:
    names = selected["ticker"].tolist()
    if not 0 < cfg.max_weight <= 1:
        raise ValueError("max_weight phải thuộc (0, 1].")
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)

    if method == "equal" or n == 1:
        return pd.Series(initial, index=names)

    if method == "score_weight":
        scores = selected.set_index("ticker")["score"]
        if scores.max() <= 0:
            return pd.Series(initial, index=names)
        # Exact notebook logic: highest score receives max_weight, scale down if sum > 1
        w = (scores / scores.max()) * cfg.max_weight
        if w.sum() > 1.0:
            w = w / w.sum()
        return w

    if method not in ("min_variance", "max_sharpe"):
        raise ValueError(f"Phương pháp phân bổ không được hỗ trợ: {method}")

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        raise ValueError("Thiếu dữ liệu lịch sử để ước lượng ma trận hiệp phương sai.")

    r_np = r.to_numpy()
    cov_daily = LedoitWolf().fit(r_np).covariance_
    scale = max(float(np.trace(cov_daily) / n), 1e-12)
    cov_s = cov_daily / scale

    if method == "min_variance":
        w = _solve_min_variance(cov_s, invested, cfg.max_weight, n, initial)
        return pd.Series(w, index=names)

    # Max Sharpe Ratio optimization (SLSQP with Ledoit-Wolf shrinkage covariance)
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0
    excess_mu = r_np.mean(axis=0) - rf_daily
    if np.max(excess_mu) <= 0:
        # All selected stocks have non-positive historical excess return: fall back to min variance
        w = _solve_min_variance(cov_s, invested, cfg.max_weight, n, initial)
        return pd.Series(w, index=names)

    mu_s = excess_mu / np.sqrt(scale)
    allow_cash = n * cfg.max_weight <= 1.0 + 1e-9

    def neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(max(float(w @ cov_s @ w), 1e-16))
        sr = float(w @ mu_s) / vol
        if allow_cash:
            # Tiny tie-break encourages full feasible utilization along flat Sharpe rays
            return -sr - 1e-5 * float(w.sum())
        return -sr

    if allow_cash:
        min_invest = min(0.05, invested)
        constraints = [
            {"type": "ineq", "fun": lambda w: float(invested - w.sum())},
            {"type": "ineq", "fun": lambda w: float(w.sum() - min_invest)},
        ]
    else:
        constraints = [
            {
                "type": "eq",
                "fun": lambda w: float(w.sum() - invested),
                "jac": lambda w: np.ones(n),
            }
        ]

    sol = minimize(
        neg_sharpe,
        initial,
        method="SLSQP",
        bounds=[(0.0, cfg.max_weight)] * n,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 600},
    )

    if not sol.success or not np.isfinite(sol.x).all():
        w = _solve_min_variance(cov_s, invested, cfg.max_weight, n, initial)
    else:
        w = np.clip(sol.x, 0.0, cfg.max_weight)
        if w.sum() > invested + 1e-7:
            w = w * (invested / w.sum())
    return pd.Series(w, index=names)


def build_rebalance_schedule(dates: pd.DatetimeIndex, freq: str = "M") -> Dict[pd.Timestamp, pd.Timestamp]:
    period_ends = dates.to_series().groupby(dates.to_period(freq)).last()
    schedule: Dict[pd.Timestamp, pd.Timestamp] = {}
    for t in period_ends:
        pos = dates.get_loc(t)
        if isinstance(pos, (int, np.integer)) and int(pos) + 1 < len(dates):
            schedule[dates[int(pos) + 1]] = t
    return schedule


def portfolio_backtest(
    md: MarketData,
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    schedule: Dict[pd.Timestamp, pd.Timestamp],
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    method: str = "score_weight",
    membership: Optional[Dict[pd.Timestamp, set]] = None,
    ind_cache: Optional[Dict[tuple, Dict[str, pd.DataFrame]]] = None,
    use_ohlc: bool = False,
    keep_details: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 <= cost_rate < 1:
        raise ValueError("Phí giao dịch phải nằm trong [0, 1).")

    key = (cfg.atr_period, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal, use_ohlc)
    if ind_cache is not None and key in ind_cache:
        ind = ind_cache[key]
    else:
        ind = compute_indicators(md.closes, md.opens, md.highs, md.lows, cfg, use_ohlc=use_ohlc)
        if ind_cache is not None:
            ind_cache[key] = ind

    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily: List[dict] = []
    rebals: List[dict] = []
    trades: List[dict] = []

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    period = md.dates[(md.dates >= start_ts) & (md.dates <= end_ts)]
    if not len(period):
        raise ValueError("Kỳ đánh giá rỗng.")

    for day in period:
        day_cost = 0.0
        blocked = bool(
            day in schedule
            and md.volumes is not None
            and len(holdings) > 0
            and md.volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
        )

        if day in schedule and not blocked:
            signal_day = schedule[day]
            allowed_set = allowed_at(signal_day, membership, md.closes.columns)
            selected = select_stocks(signal_day, md.closes, md.returns, cfg, ind, allowed_set)
            weights = optimize_weights(
                signal_day, selected, md.returns, cfg, method=method, risk_free_annual=risk_free_annual
            )

            op = md.opens.loc[day]
            if len(holdings) > 0 and op.reindex(holdings.index).isna().any():
                raise ValueError(f"Thiếu giá Open của mã đang giữ tại {day.date()}; kiểm tra dữ liệu.")

            unavailable = op.reindex(weights.index).isna()
            if md.volumes is not None:
                unavailable |= md.volumes.loc[day].reindex(weights.index).fillna(0).le(0)
            missing_buy = weights.index[unavailable]
            if len(missing_buy):
                weights = weights.copy()
                weights.loc[missing_buy] = 0.0

            all_names = holdings.index.union(weights.index)
            old_value = holdings.reindex(all_names, fill_value=0.0) * op.reindex(all_names).fillna(0.0)
            w = weights.reindex(all_names, fill_value=0.0)
            before = cash + float(old_value.sum())
            if before <= 0:
                raise RuntimeError("Equity không dương.")

            if cost_rate > 0:
                def balance(net: float) -> float:
                    return float(net + cost_rate * np.abs(net * w - old_value).sum() - before)

                b0 = balance(0.0)
                b1 = balance(before)
                if b0 == 0.0:
                    net = 0.0
                elif b1 == 0.0:
                    net = before
                else:
                    net = float(brentq(balance, 0.0, before))
            else:
                net = before

            target = net * w
            trade_values = target - old_value
            day_cost = float(cost_rate * trade_values.abs().sum())
            cash = before - day_cost - float(target.sum())
            if cash < -1e-5:
                raise RuntimeError("Tiền mặt bị âm sau khi khớp lệnh.")
            cash = max(float(cash), 0.0)

            active = target[target > 1e-9]
            holdings = active / op.reindex(active.index)

            if keep_details:
                scores = (
                    selected.set_index("ticker")["score"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                atr_map = (
                    selected.set_index("ticker")["atr_pct"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                hist_map = (
                    selected.set_index("ticker")["hist_norm"]
                    if not selected.empty
                    else pd.Series(dtype=float)
                )
                cash_w = float(cash / net) if net > 0 else 1.0
                for ticker in all_names:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": ticker,
                            "score": float(scores[ticker]) if ticker in scores.index else np.nan,
                            "atr_pct": float(atr_map[ticker]) if ticker in atr_map.index else np.nan,
                            "hist_norm": float(hist_map[ticker]) if ticker in hist_map.index else np.nan,
                            "prior_weight": float(old_value[ticker] / before),
                            "target_weight": float(w[ticker]),
                            "method": method,
                            "cash_weight": cash_w,
                            "unfilled_buy": bool(ticker in missing_buy),
                        }
                    )
                    if abs(float(trade_values[ticker])) > 1e-9:
                        tv = float(trade_values[ticker])
                        reb_price = float(op[ticker])
                        trades.append(
                            {
                                "date": day,
                                "signal_date": signal_day,
                                "ticker": ticker,
                                "side": "BUY" if tv > 0 else "SELL",
                                "value": abs(tv),
                                "open_price": reb_price,
                                "quantity": abs(tv) / reb_price,
                                "cost": abs(tv) * cost_rate,
                                "method": method,
                            }
                        )
                if not len(all_names):
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": "CASH",
                            "score": np.nan,
                            "atr_pct": np.nan,
                            "hist_norm": np.nan,
                            "prior_weight": 0.0,
                            "target_weight": 1.0,
                            "method": method,
                            "cash_weight": 1.0,
                            "unfilled_buy": False,
                        }
                    )
            turnover = float(trade_values.abs().sum() / before)
        else:
            turnover = 0.0
            if blocked and keep_details:
                rebals.append(
                    {
                        "signal_date": schedule[day],
                        "execution_date": day,
                        "ticker": "BLOCKED",
                        "score": np.nan,
                        "atr_pct": np.nan,
                        "hist_norm": np.nan,
                        "prior_weight": np.nan,
                        "target_weight": np.nan,
                        "method": method,
                        "cash_weight": np.nan,
                        "unfilled_buy": False,
                        "reason": "Held stock volume = 0; rebalance skipped",
                    }
                )

        marks = md.closes.loc[day].reindex(holdings.index)
        if len(holdings) > 0 and marks.isna().any():
            raise ValueError(f"Thiếu giá Close của mã đang giữ tại {day.date()}; kiểm tra dữ liệu.")
        equity = cash + float((holdings * marks).sum()) if len(holdings) > 0 else cash
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": int(len(holdings)),
                "blocked_rebalance": blocked,
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change()
    curve.iloc[0, curve.columns.get_loc("return")] = curve["equity"].iloc[0] / initial_cash - 1.0
    peak = curve["equity"].cummax().clip(lower=initial_cash)
    curve["drawdown"] = curve["equity"] / peak - 1.0
    return curve, pd.DataFrame(rebals), pd.DataFrame(trades)


def compute_metrics(
    curve: pd.DataFrame, initial_cash: float, risk_free_annual: float
) -> Dict[str, float]:
    r = curve["return"]
    rf_daily = (1.0 + risk_free_annual) ** (1.0 / 252.0) - 1.0
    excess = r - rf_daily
    sigma = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(np.sqrt(252.0) * excess.mean() / sigma) if sigma > 0 else np.nan
    total = float(curve["equity"].iloc[-1] / initial_cash - 1.0)
    cagr = (1.0 + total) ** (252.0 / len(curve)) - 1.0 if total > -1.0 and len(curve) > 0 else np.nan
    return {
        "Return": total,
        "CAGR": float(cagr),
        "Volatility": float(sigma * np.sqrt(252.0)),
        "Sharpe": sharpe,
        "MaxDrawdown": float(curve["drawdown"].min()),
        "TotalCost": float(curve["cost"].sum()),
        "TotalTurnover": float(curve["turnover"].sum()),
        "AvgHoldings": float(curve["holdings"].mean()),
        "InvestedDays": int(curve["holdings"].gt(0).sum()),
        "BlockedRebalances": int(curve["blocked_rebalance"].sum()),
    }


def compute_benchmark_curve(
    series: pd.Series, start: pd.Timestamp, end: pd.Timestamp, initial_cash: float
) -> Optional[pd.DataFrame]:
    sub = series.loc[(series.index >= start) & (series.index <= end)].dropna()
    if len(sub) < 2:
        return None
    equity = initial_cash * (sub / sub.iloc[0])
    peak = equity.cummax().clip(lower=initial_cash)
    ret = equity.pct_change().fillna(0.0)
    return pd.DataFrame(
        {
            "equity": equity,
            "cash": 0.0,
            "cost": 0.0,
            "turnover": 0.0,
            "holdings": 1,
            "blocked_rebalance": False,
            "return": ret,
            "drawdown": equity / peak - 1.0,
        },
        index=sub.index,
    )


def generate_configs(
    base: Config,
    run_grid: bool,
    atr_periods: Tuple[int, ...],
    macd_tuples: Tuple[Tuple[int, int, int], ...],
    weight_atrs: Tuple[float, ...],
    max_weights: Tuple[float, ...],
    lookbacks: Tuple[int, ...],
) -> List[Config]:
    configs = [base]
    if run_grid:
        for atr_p, (mf, ms, msig), w_atr, mw, lb in itertools.product(
            atr_periods, macd_tuples, weight_atrs, max_weights, lookbacks
        ):
            if mf >= ms:
                continue
            cand = replace(
                base,
                atr_period=atr_p,
                macd_fast=mf,
                macd_slow=ms,
                macd_signal=msig,
                weight_atr=w_atr,
                max_weight=mw,
                lookback=lb,
            )
            if cand != base:
                configs.append(cand)
    return configs


def run_integrity_checks(
    test_start: pd.Timestamp,
    best_cfg: Config,
    test_curve: pd.DataFrame,
    test_rebals: pd.DataFrame,
    train_trades: pd.DataFrame,
    test_trades: pd.DataFrame,
    equal_trades: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
) -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []

    c1 = bool(test_curve.index.min() >= test_start)
    checks.append(("Không rò rỉ dữ liệu ngoài kỳ Test", c1, f"Ngày đầu Test: {test_curve.index.min().date()}"))

    c2 = bool((test_curve["cash"] >= -1e-6).all())
    checks.append(("Tiền mặt không âm xuyên suốt Test", c2, f"Min cash: {test_curve['cash'].min():,.2f}"))

    c3 = bool((test_curve["holdings"] <= best_cfg.top_n).all())
    checks.append((f"Số mã nắm giữ tối đa ≤ {best_cfg.top_n}", c3, f"Max holdings: {int(test_curve['holdings'].max())}"))

    if not test_rebals.empty:
        c4 = bool((test_rebals["signal_date"] < test_rebals["execution_date"]).all())
        checks.append(("Ngày tín hiệu luôn trước ngày khớp lệnh (T < T+1)", c4, "Đảm bảo không look-ahead bias"))

        noncash = test_rebals[~test_rebals["ticker"].isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            c5 = bool((noncash["target_weight"] <= best_cfg.max_weight + 1e-6).all())
            checks.append(
                (
                    f"Không mã nào vượt trần tỷ trọng {best_cfg.max_weight * 100:.1f}%",
                    c5,
                    f"Max weight thực tế: {noncash['target_weight'].max() * 100:.2f}%",
                )
            )
            max_err = max(
                abs(float(g["target_weight"].sum() + g["cash_weight"].iloc[0] - 1.0))
                for _, g in noncash.groupby("execution_date")
            )
            c6 = max_err < 1e-6
            checks.append(("Tổng tỷ trọng cổ phiếu + tiền mặt = 100%", c6, f"Sai số lớn nhất: {max_err:.2e}"))

    if volumes is not None:
        all_ok = True
        total_trades = 0
        for log in (train_trades, test_trades, equal_trades):
            if not log.empty:
                total_trades += len(log)
                if not all(volumes.at[row.date, row.ticker] > 0 for row in log.itertuples()):
                    all_ok = False
        checks.append(("Không khớp lệnh vào phiên volume = 0", all_ok, f"Đã kiểm tra {total_trades:,} lệnh"))
    else:
        checks.append(("Kiểm tra volume = 0", True, "Bỏ qua (dữ liệu không có cột volume)"))

    return checks


@st.cache_data(show_spinner=False)
def execute_pipeline(
    source_mode: str,
    file_bytes: Optional[bytes],
    file_name: str,
    date_format: str,
    adjusted: bool,
    use_ohlc: bool,
    exclude_vnindex: bool,
    membership_bytes: Optional[bytes],
    base_cfg: Config,
    method: str,
    rebal_freq: str,
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    test_months: int,
    run_grid: bool,
    atr_periods: Tuple[int, ...],
    macd_tuples: Tuple[Tuple[int, int, int], ...],
    weight_atrs: Tuple[float, ...],
    max_weights: Tuple[float, ...],
    lookbacks: Tuple[int, ...],
) -> dict:
    md = load_market_data(
        source_mode, file_bytes, file_name, date_format, adjusted, use_ohlc, exclude_vnindex
    )
    membership = parse_membership(membership_bytes) if membership_bytes else None

    all_lbs = [base_cfg.lookback] + (list(lookbacks) if run_grid else [])
    warmup = max(252, max(all_lbs) + 1)
    if len(md.dates) < warmup + 126:
        raise ValueError(
            f"Dữ liệu quá ngắn ({len(md.dates)} phiên). Cần tối thiểu {warmup + 126} phiên để warm-up và kiểm định."
        )

    evaluation_dates = md.dates[warmup:]
    months = evaluation_dates.to_period("M").unique()
    split = len(months) - test_months
    if split < 2:
        split = 2

    train_start = evaluation_dates[0]
    train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split - 1]][-1]
    test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split]][0]
    test_end = evaluation_dates[-1]

    schedule = build_rebalance_schedule(md.dates, freq=rebal_freq)
    ind_cache: Dict[tuple, Dict[str, pd.DataFrame]] = {}

    configs = generate_configs(
        base_cfg, run_grid, atr_periods, macd_tuples, weight_atrs, max_weights, lookbacks
    )

    search_rows = []
    best_cfg: Optional[Config] = None
    best_score = -np.inf

    for cfg in configs:
        curve, _, _ = portfolio_backtest(
            md,
            cfg,
            train_start,
            train_end,
            schedule,
            initial_cash,
            cost_rate,
            risk_free_annual,
            method=method,
            membership=membership,
            ind_cache=ind_cache,
            use_ohlc=use_ohlc,
            keep_details=False,
        )
        m = compute_metrics(curve, initial_cash, risk_free_annual)
        obj = m["Sharpe"] if m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]) else -np.inf
        search_rows.append({**asdict(cfg), **m, "objective": obj})
        if obj > best_score:
            best_cfg, best_score = cfg, obj

    grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False).reset_index(drop=True)
    if best_cfg is None:
        raise RuntimeError(
            "Không có cấu hình nào có Sharpe hợp lệ trên tập Training. "
            "Hãy thử nới rộng ngưỡng ATR hoặc đổi phương pháp phân bổ."
        )

    train_curve, train_rebals, train_trades = portfolio_backtest(
        md, best_cfg, train_start, train_end, schedule, initial_cash, cost_rate, risk_free_annual,
        method=method, membership=membership, ind_cache=ind_cache, use_ohlc=use_ohlc, keep_details=True,
    )
    test_curve, test_rebals, test_trades = portfolio_backtest(
        md, best_cfg, test_start, test_end, schedule, initial_cash, cost_rate, risk_free_annual,
        method=method, membership=membership, ind_cache=ind_cache, use_ohlc=use_ohlc, keep_details=True,
    )
    equal_curve, equal_rebals, equal_trades = portfolio_backtest(
        md, best_cfg, test_start, test_end, schedule, initial_cash, cost_rate, risk_free_annual,
        method="equal", membership=membership, ind_cache=ind_cache, use_ohlc=use_ohlc, keep_details=True,
    )

    summary_dict = {
        f"Training ({METHOD_LABELS[method].split(' (')[0]})": compute_metrics(train_curve, initial_cash, risk_free_annual),
        f"Test ({METHOD_LABELS[method].split(' (')[0]})": compute_metrics(test_curve, initial_cash, risk_free_annual),
        "Test (Equal Weight)": compute_metrics(equal_curve, initial_cash, risk_free_annual),
    }

    vnindex_curve = None
    if md.vnindex_close is not None:
        vnindex_curve = compute_benchmark_curve(md.vnindex_close, test_start, test_end, initial_cash)
        if vnindex_curve is not None:
            summary_dict["Test (VNINDEX B&H)"] = compute_metrics(vnindex_curve, initial_cash, risk_free_annual)

    summary = pd.DataFrame(summary_dict).T

    # Compare all 4 allocation methods on the exact latest signal date
    method_comparison = pd.DataFrame()
    completed_test = test_rebals.loc[test_rebals["ticker"] != "BLOCKED"] if not test_rebals.empty else pd.DataFrame()
    if not completed_test.empty:
        last_exec = completed_test["execution_date"].max()
        last_sig = completed_test.loc[completed_test["execution_date"] == last_exec, "signal_date"].iloc[0]
        best_ind = ind_cache[(best_cfg.atr_period, best_cfg.macd_fast, best_cfg.macd_slow, best_cfg.macd_signal, use_ohlc)]
        sel_last = select_stocks(
            last_sig, md.closes, md.returns, best_cfg, best_ind, allowed_at(last_sig, membership, md.closes.columns)
        )
        if not sel_last.empty:
            comp = sel_last[["ticker", "score", "atr_pct", "hist_norm"]].set_index("ticker")
            for m_key in ("score_weight", "max_sharpe", "min_variance", "equal"):
                w_m = optimize_weights(
                    last_sig, sel_last, md.returns, best_cfg, method=m_key, risk_free_annual=risk_free_annual
                )
                comp[METHOD_LABELS[m_key].split(" (")[0]] = w_m.reindex(comp.index).fillna(0.0)
            method_comparison = comp.reset_index()

    checks = run_integrity_checks(
        test_start, best_cfg, test_curve, test_rebals, train_trades, test_trades, equal_trades, md.volumes
    )

    best_ind_key = (best_cfg.atr_period, best_cfg.macd_fast, best_cfg.macd_slow, best_cfg.macd_signal, use_ohlc)

    return {
        "best_cfg": best_cfg,
        "warmup": warmup,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "membership_used": membership is not None,
        "grid_results": grid_results,
        "summary": summary,
        "train_curve": train_curve,
        "test_curve": test_curve,
        "equal_curve": equal_curve,
        "vnindex_curve": vnindex_curve,
        "train_rebals": train_rebals,
        "train_trades": train_trades,
        "test_rebals": test_rebals,
        "test_trades": test_trades,
        "equal_rebals": equal_rebals,
        "equal_trades": equal_trades,
        "method_comparison": method_comparison,
        "checks": checks,
        "best_ind": ind_cache[best_ind_key],
    }


def build_excel_bytes(res: dict, md: MarketData, settings: dict) -> bytes:
    buf = io.BytesIO()
    config_table = pd.DataFrame(
        [
            {
                **asdict(res["best_cfg"]),
                "demo": md.is_demo,
                "source": md.source_label,
                "method": settings["method"],
                "rebalance_freq": settings["rebal_freq"],
                "use_ohlc_atr": settings["use_ohlc"],
                "exclude_vnindex": settings["exclude_vnindex"],
                "initial_cash": settings["initial_cash"],
                "cost_rate": settings["cost_rate"],
                "risk_free": settings["risk_free_annual"],
                "train_start": res["train_start"],
                "train_end": res["train_end"],
                "test_start": res["test_start"],
                "test_end": res["test_end"],
                "membership_history": res["membership_used"],
            }
        ]
    )
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        res["summary"].replace([np.inf, -np.inf], np.nan).to_excel(writer, sheet_name="Summary")
        config_table.to_excel(writer, sheet_name="Config", index=False)
        res["grid_results"].replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        res["train_curve"].to_excel(writer, sheet_name="Train_Equity")
        res["test_curve"].to_excel(writer, sheet_name="Test_Equity")
        res["equal_curve"].to_excel(writer, sheet_name="Equal_Equity")
        res["test_rebals"].to_excel(writer, sheet_name="Test_Weights", index=False)
        res["test_trades"].to_excel(writer, sheet_name="Test_Trades", index=False)
        res["train_rebals"].to_excel(writer, sheet_name="Train_Weights", index=False)
        res["train_trades"].to_excel(writer, sheet_name="Train_Trades", index=False)
        res["equal_rebals"].to_excel(writer, sheet_name="Equal_Weights", index=False)
        res["equal_trades"].to_excel(writer, sheet_name="Equal_Trades", index=False)
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Cấu hình mô hình")

    # 1. Data Source
    st.markdown("### 1. Nguồn dữ liệu")
    source_options = []
    if DEFAULT_CSV_PATH.exists():
        source_options.append(("local", f"Dữ liệu có sẵn ({DEFAULT_CSV_NAME})"))
    source_options.append(("upload", "Tải lên file CSV riêng"))
    source_options.append(("demo", "Dữ liệu giả định (DEMO)"))

    source_keys = [k for k, _ in source_options]
    source_mode = st.radio(
        "Chọn nguồn dữ liệu",
        options=source_keys,
        format_func=lambda k: dict(source_options)[k],
        label_visibility="collapsed",
    )

    uploaded_csv = None
    if source_mode == "upload":
        uploaded_csv = st.file_uploader("Tải lên CSV giá cổ phiếu", type=["csv"])

    if source_mode == "local":
        default_fmt_idx = 0
    elif source_mode == "upload":
        default_fmt_idx = 3
    else:
        default_fmt_idx = 1

    date_fmt_label = st.selectbox(
        "Định dạng cột ngày (`date`)",
        options=list(DATE_FORMAT_OPTIONS.keys()),
        index=default_fmt_idx,
    )
    date_format = DATE_FORMAT_OPTIONS[date_fmt_label]

    use_adjusted = st.toggle(
        "Sử dụng giá điều chỉnh (adj_open/adj_close)",
        value=True,
        disabled=(source_mode == "demo"),
    )
    use_ohlc_atr = st.toggle(
        "Tính ATR bằng High/Low thực tế (nếu có)",
        value=False,
        disabled=(source_mode == "demo"),
        help="Tắt để khớp chính xác notebook gốc (dùng max/min của Open và Close). Bật để tính True Range theo adj_high/adj_low.",
    )
    exclude_vnindex = st.toggle(
        "Loại bỏ VNINDEX khỏi danh mục giao dịch",
        value=False,
        disabled=(source_mode == "demo"),
        help="Trong HOSE_2020_2023.csv có dòng VNINDEX. Tắt để khớp chính xác kết quả notebook gốc.",
    )

    with st.expander("Lịch sử thành viên Universe (tùy chọn)"):
        uploaded_membership = st.file_uploader(
            "CSV `date,ticker` (Point-in-Time)", type=["csv"], key="membership_uploader"
        )

    st.divider()

    # 2. Optimization & Strategy
    st.markdown("### 2. Chiến lược & Tối ưu hóa")
    method = st.selectbox(
        "Phương pháp phân bổ tỷ trọng",
        options=list(METHOD_LABELS.keys()),
        index=0,
        format_func=lambda k: METHOD_LABELS[k],
    )
    rebal_freq = st.selectbox(
        "Tần suất tái cân bằng",
        options=list(FREQ_LABELS.keys()),
        index=0,
        format_func=lambda k: FREQ_LABELS[k],
    )
    top_n = st.slider("Số mã tối đa trong danh mục (Top N)", min_value=2, max_value=15, value=5, step=1)
    max_weight_pct = st.slider("Tỷ trọng tối đa mỗi mã — Base (%)", min_value=10, max_value=100, value=25, step=5)
    run_grid = st.toggle(
        "Chạy Grid Search trên tập Train",
        value=True,
        help="Mặc định 49 cấu hình giống notebook (tối ưu Sharpe tập Train, khóa tham số trước khi Test).",
    )

    if run_grid:
        with st.expander("Tùy chỉnh lưới Grid Search", expanded=False):
            g_atr = st.multiselect("Chu kỳ ATR", options=[7, 10, 14, 20, 21], default=[10, 14])
            g_macd_opts = {
                "(12, 26, 9)": (12, 26, 9),
                "(8, 21, 5)": (8, 21, 5),
                "(5, 13, 5)": (5, 13, 5),
                "(10, 30, 9)": (10, 30, 9),
            }
            g_macd_labels = st.multiselect(
                "Bộ ba MACD (fast, slow, signal)",
                options=list(g_macd_opts.keys()),
                default=["(12, 26, 9)", "(8, 21, 5)"],
            )
            g_w_atr = st.multiselect("Trọng số ATR", options=[0.2, 0.3, 0.5, 0.7, 0.8], default=[0.3, 0.5, 0.7])
            g_mw_pct = st.multiselect("Trần tỷ trọng (%)", options=[15, 20, 25, 30, 35, 50], default=[20, 30])
            g_lb = st.multiselect("Lookback (phiên)", options=[63, 126, 189, 252], default=[63, 126])
    else:
        g_atr = [10, 14]
        g_macd_opts = {"(12, 26, 9)": (12, 26, 9), "(8, 21, 5)": (8, 21, 5)}
        g_macd_labels = ["(12, 26, 9)", "(8, 21, 5)"]
        g_w_atr = [0.3, 0.5, 0.7]
        g_mw_pct = [20, 30]
        g_lb = [63, 126]

    # 3. Base Indicator Parameters
    with st.expander("3. Tham số chỉ báo cơ sở (Base Config)", expanded=not run_grid):
        atr_period = st.number_input("ATR Period", min_value=2, max_value=60, value=14, step=1)
        c_atr1, c_atr2 = st.columns(2)
        atr_min_pct = c_atr1.number_input("ATR min (%)", min_value=0.0, max_value=50.0, value=1.0, step=0.25)
        atr_max_pct = c_atr2.number_input("ATR max (%)", min_value=0.5, max_value=100.0, value=10.0, step=0.5)
        c_m1, c_m2, c_m3 = st.columns(3)
        macd_fast = c_m1.number_input("Fast", min_value=2, max_value=50, value=12, step=1)
        macd_slow = c_m2.number_input("Slow", min_value=3, max_value=100, value=26, step=1)
        macd_signal = c_m3.number_input("Signal", min_value=2, max_value=50, value=9, step=1)
        weight_atr = st.slider("Trọng số ATR (MACD = 1 - ATR)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
        lookback = st.selectbox("Lookback covariance (phiên)", options=[63, 90, 126, 189, 252], index=2)

    # 4. Backtest & Cost
    with st.expander("4. Vốn, Phí & Phân chia dữ liệu", expanded=False):
        initial_cash = st.number_input(
            "Vốn ban đầu (cùng đơn vị giá)", min_value=10_000, max_value=10_000_000_000, value=1_000_000, step=100_000
        )
        cost_rate_pct = st.number_input("Phí giao dịch mỗi chiều (%)", min_value=0.0, max_value=5.0, value=0.15, step=0.01)
        rf_pct = st.number_input("Lãi suất phi rủi ro / năm (%)", min_value=0.0, max_value=20.0, value=0.0, step=0.25)
        test_months = st.slider("Số tháng tập Test (OOS)", min_value=3, max_value=24, value=12, step=1)
        show_vnindex_chart = st.toggle("Hiển thị đường VNINDEX (nếu có)", value=True)

    run_btn = st.button("🚀 Chạy tối ưu hóa & Backtest", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Parameter Validation
# ---------------------------------------------------------------------------
if macd_fast >= macd_slow:
    st.error("Lỗi cấu hình MACD: `Fast` phải nhỏ hơn `Slow`.")
    st.stop()
if atr_min_pct >= atr_max_pct:
    st.error("Lỗi cấu hình ATR: `ATR min` phải nhỏ hơn `ATR max`.")
    st.stop()
if run_grid and not (g_atr and g_macd_labels and g_w_atr and g_mw_pct and g_lb):
    st.error("Vui lòng chọn ít nhất một giá trị cho mỗi tham số trong Grid Search.")
    st.stop()
if source_mode == "upload" and uploaded_csv is None:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-title">📈 Tối ưu hóa Danh mục Đầu tư ATR + MACD</div>
          <div class="hero-sub">Vui lòng tải lên file CSV giá cổ phiếu ở thanh bên trái (hoặc chuyển sang dữ liệu có sẵn / DEMO) để bắt đầu phân tích.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Định dạng CSV yêu cầu các cột: `date`, `ticker`, `adj_open`/`adj_close` (hoặc `open`/`close`), "
        "tùy chọn thêm `high`/`low`/`adj_high`/`adj_low` và `volume`."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Execute Pipeline (Cached)
# ---------------------------------------------------------------------------
file_bytes = uploaded_csv.getvalue() if uploaded_csv is not None else None
file_name = uploaded_csv.name if uploaded_csv is not None else ""
membership_bytes = uploaded_membership.getvalue() if uploaded_membership is not None else None

base_cfg = Config(
    atr_period=int(atr_period),
    macd_fast=int(macd_fast),
    macd_slow=int(macd_slow),
    macd_signal=int(macd_signal),
    atr_min_pct=float(atr_min_pct) / 100.0,
    atr_max_pct=float(atr_max_pct) / 100.0,
    weight_atr=float(weight_atr),
    top_n=int(top_n),
    max_weight=float(max_weight_pct) / 100.0,
    lookback=int(lookback),
)

atr_periods_t = tuple(sorted(set(int(x) for x in g_atr)))
macd_tuples_t = tuple(g_macd_opts[k] for k in g_macd_labels)
weight_atrs_t = tuple(sorted(set(float(x) for x in g_w_atr)))
max_weights_t = tuple(sorted(set(float(x) / 100.0 for x in g_mw_pct)))
lookbacks_t = tuple(sorted(set(int(x) for x in g_lb)))

# Clicking button just forces rerun with current widgets; cache speeds up repeat runs.
_ = run_btn

try:
    with st.spinner("Đang tải dữ liệu, tính chỉ báo ATR/MACD và tối ưu hóa danh mục..."):
        md = load_market_data(
            source_mode,
            file_bytes,
            file_name,
            date_format,
            use_adjusted,
            use_ohlc_atr,
            exclude_vnindex,
        )
        res = execute_pipeline(
            source_mode=source_mode,
            file_bytes=file_bytes,
            file_name=file_name,
            date_format=date_format,
            adjusted=use_adjusted,
            use_ohlc=use_ohlc_atr,
            exclude_vnindex=exclude_vnindex,
            membership_bytes=membership_bytes,
            base_cfg=base_cfg,
            method=method,
            rebal_freq=rebal_freq,
            initial_cash=float(initial_cash),
            cost_rate=float(cost_rate_pct) / 100.0,
            risk_free_annual=float(rf_pct) / 100.0,
            test_months=int(test_months),
            run_grid=bool(run_grid),
            atr_periods=atr_periods_t,
            macd_tuples=macd_tuples_t,
            weight_atrs=weight_atrs_t,
            max_weights=max_weights_t,
            lookbacks=lookbacks_t,
        )
except Exception as exc:  # noqa: BLE001
    st.error(f"Đã xảy ra lỗi khi xử lý dữ liệu hoặc tối ưu hóa: {exc}")
    st.info(
        "Gợi ý: Kiểm tra lại định dạng ngày (`date`), tùy chọn giá điều chỉnh (`adj_open`/`adj_close`), "
        "hoặc thử bật `Dữ liệu giả định (DEMO)` để xác nhận ứng dụng hoạt động."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Hero Header & Top KPIs
# ---------------------------------------------------------------------------
best_cfg: Config = res["best_cfg"]
source_badge_cls = "badge badge-warn" if md.is_demo else "badge badge-ok"
n_configs = len(res["grid_results"])
rebal_short = FREQ_LABELS[rebal_freq].split(" (")[0]

st.markdown(
    f"""
    <div class="hero-card">
      <div class="hero-title">📈 Tối ưu hóa Danh mục Đầu tư ATR + MACD → Top {best_cfg.top_n}</div>
      <div class="hero-sub">
        Luồng nghiên cứu: Dữ liệu giá → ATR &amp; MACD → Lọc &amp; Chấm điểm Percentile → Chọn Top {best_cfg.top_n}
        → Phân bổ tỷ trọng có giới hạn → Tái cân bằng {rebal_short.lower()} → Kiểm định ngoài mẫu (OOS)
      </div>
      <div class="badge-row">
        <span class="{source_badge_cls}">{'⚠️ ' if md.is_demo else '✅ '}{md.source_label}</span>
        <span class="badge">{md.closes.shape[1]} mã × {len(md.dates):,} phiên</span>
        <span class="badge">Train: {res['train_start'].date()} → {res['train_end'].date()}</span>
        <span class="badge">Test (OOS): {res['test_start'].date()} → {res['test_end'].date()}</span>
        <span class="badge">{METHOD_LABELS[method]}</span>
        <span class="badge">Grid: {n_configs} cấu hình</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if md.is_demo:
    st.warning("Bạn đang chạy ở chế độ **DỮ LIỆU GIẢ ĐỊNH (DEMO)** — số liệu chỉ dùng để kiểm thử kỹ thuật, không phản ánh thị trường thực.")
elif not res["membership_used"]:
    st.caption(
        "Lưu ý: Không có file lịch sử thành viên Universe (`date,ticker`). "
        "Universe được lấy từ các mã có mặt trong CSV (có thể tồn tại survivorship bias). "
        f"Số dòng `volume = 0`: **{md.zero_vol_count:,}**."
    )

test_m = compute_metrics(res["test_curve"], float(initial_cash), float(rf_pct) / 100.0)
eq_m = compute_metrics(res["equal_curve"], float(initial_cash), float(rf_pct) / 100.0)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Lợi nhuận OOS",
    f"{test_m['Return'] * 100:.2f}%",
    f"{(test_m['Return'] - eq_m['Return']) * 100:+.2f}% vs Equal",
)
k2.metric(
    "CAGR OOS",
    f"{test_m['CAGR'] * 100:.2f}%",
    f"{(test_m['CAGR'] - eq_m['CAGR']) * 100:+.2f}% vs Equal",
)
k3.metric(
    "Sharpe Ratio OOS",
    f"{test_m['Sharpe']:.4f}" if np.isfinite(test_m["Sharpe"]) else "N/A",
    f"{(test_m['Sharpe'] - eq_m['Sharpe']):+.4f} vs Equal"
    if np.isfinite(test_m["Sharpe"]) and np.isfinite(eq_m["Sharpe"])
    else None,
)
k4.metric(
    "Max Drawdown OOS",
    f"{test_m['MaxDrawdown'] * 100:.2f}%",
    f"{(test_m['MaxDrawdown'] - eq_m['MaxDrawdown']) * 100:+.2f}% vs Equal",
)
k5.metric(
    "Biến động năm (Vol)",
    f"{test_m['Volatility'] * 100:.2f}%",
    f"{(test_m['Volatility'] - eq_m['Volatility']) * 100:+.2f}% vs Equal",
    delta_color="inverse",
)

st.write("")

# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab_perf, tab_port, tab_grid, tab_stock, tab_logs = st.tabs(
    [
        "📈 Hiệu suất & So sánh",
        f"🏆 Top {best_cfg.top_n} & Tỷ trọng",
        "🔬 Grid Search (Training)",
        "📊 Phân tích cổ phiếu (ATR/MACD)",
        "🧾 Nhật ký, Kiểm thử & Xuất Excel",
    ]
)


# ======================= TAB 1: PERFORMANCE =======================
with tab_perf:
    col_left, col_right = st.columns([1.65, 1])

    with col_left:
        st.markdown("#### Bảng tổng hợp hiệu suất")
        sum_disp = res["summary"].copy()
        st.dataframe(
            sum_disp,
            use_container_width=True,
            column_config={
                "Return": st.column_config.NumberColumn("Return", format="%.4f"),
                "CAGR": st.column_config.NumberColumn("CAGR", format="%.4f"),
                "Volatility": st.column_config.NumberColumn("Volatility", format="%.4f"),
                "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.4f"),
                "MaxDrawdown": st.column_config.NumberColumn("Max DD", format="%.4f"),
                "TotalCost": st.column_config.NumberColumn("Tổng phí", format="%.1f"),
                "TotalTurnover": st.column_config.NumberColumn("Turnover", format="%.2f"),
                "AvgHoldings": st.column_config.NumberColumn("Số mã TB", format="%.2f"),
                "InvestedDays": st.column_config.NumberColumn("Phiên đầu tư", format="%d"),
                "BlockedRebalances": st.column_config.NumberColumn("Kỳ hoãn", format="%d"),
            },
        )
        st.caption("Tỷ lệ hiển thị dạng thập phân (0.1837 = 18.37%), khớp quy ước file Excel từ notebook.")

    with col_right:
        st.markdown("#### Bộ tham số khóa trước Test")
        p1, p2, p3 = st.columns(3)
        p1.metric("ATR Period", f"{best_cfg.atr_period}")
        p2.metric("MACD", f"{best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal}")
        p3.metric("Lookback", f"{best_cfg.lookback} phiên")
        p4, p5, p6 = st.columns(3)
        p4.metric("Trọng số ATR", f"{best_cfg.weight_atr:.2f}")
        p5.metric("Trọng số MACD", f"{1 - best_cfg.weight_atr:.2f}")
        p6.metric("Max Weight", f"{best_cfg.max_weight * 100:.0f}%")

    # Out-of-sample Equity & Drawdown synchronized chart
    st.markdown("#### Đường cong vốn ngoài mẫu (Base 100) & Drawdown (%)")
    fig_perf = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.66, 0.34],
        subplot_titles=("Out-of-sample Equity (Base = 100)", "Drawdown (%)"),
    )

    strat_label = METHOD_LABELS[method].split(" (")[0]
    curves_to_plot = [
        (strat_label, res["test_curve"], "#2563eb", 2.5, "solid"),
        ("Equal Weight", res["equal_curve"], "#f59e0b", 2.0, "dash"),
    ]
    if show_vnindex_chart and res["vnindex_curve"] is not None:
        curves_to_plot.append(("VNINDEX (B&H)", res["vnindex_curve"], "#10b981", 1.8, "dot"))

    for name, c_df, color, width, dash in curves_to_plot:
        fig_perf.add_trace(
            go.Scatter(
                x=c_df.index,
                y=c_df["equity"] / float(initial_cash) * 100.0,
                name=name,
                line=dict(color=color, width=width, dash=dash),
                hovertemplate="%{x|%Y-%m-%d}<br>" + name + ": <b>%{y:.2f}</b><extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig_perf.add_trace(
            go.Scatter(
                x=c_df.index,
                y=c_df["drawdown"] * 100.0,
                name=f"{name} DD",
                showlegend=False,
                line=dict(color=color, width=width - 0.3, dash=dash),
                fill="tozeroy" if name == strat_label else None,
                fillcolor="rgba(37, 99, 235, 0.12)" if name == strat_label else None,
                hovertemplate="%{x|%Y-%m-%d}<br>" + name + " DD: <b>%{y:.2f}%</b><extra></extra>",
            ),
            row=2,
            col=1,
        )

    fig_perf.update_layout(
        height=560,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_perf.update_yaxes(title_text="Chỉ số vốn (100 = vốn đầu)", row=1, col=1)
    fig_perf.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    st.plotly_chart(fig_perf, use_container_width=True)

    with st.expander("Xem thêm đường cong vốn tập Training (In-Sample)"):
        tr_c = res["train_curve"]
        fig_tr = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.65, 0.35],
            subplot_titles=("Training Equity (Base = 100)", "Training Drawdown (%)"),
        )
        fig_tr.add_trace(
            go.Scatter(
                x=tr_c.index,
                y=tr_c["equity"] / float(initial_cash) * 100.0,
                name="Training",
                line=dict(color="#6366f1", width=2.2),
            ),
            row=1,
            col=1,
        )
        fig_tr.add_trace(
            go.Scatter(
                x=tr_c.index,
                y=tr_c["drawdown"] * 100.0,
                name="Training DD",
                showlegend=False,
                line=dict(color="#ef4444", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(239, 68, 68, 0.12)",
            ),
            row=2,
            col=1,
        )
        fig_tr.update_layout(height=420, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_tr, use_container_width=True)


# ======================= TAB 2: PORTFOLIO & WEIGHTS =======================
with tab_port:
    test_rebals = res["test_rebals"]
    if test_rebals.empty:
        st.info("Không có kỳ tái cân bằng nào trong tập Test.")
    else:
        completed = test_rebals.loc[test_rebals["ticker"] != "BLOCKED"]
        if completed.empty:
            st.warning("Tất cả các kỳ tái cân bằng trong tập Test đều bị hoãn do volume = 0.")
        else:
            last_exec = completed["execution_date"].max()
            latest = completed.loc[completed["execution_date"] == last_exec].copy()
            last_sig = latest["signal_date"].iloc[0]
            last_equity = float(res["test_curve"]["equity"].iloc[-1])

            st.markdown(
                f"#### Danh mục ở đợt tái cân bằng cuối cùng — Khớp ngày **{last_exec.date()}** "
                f"(tín hiệu cuối phiên **{last_sig.date()}**)"
            )

            noncash_latest = latest.loc[~latest["ticker"].isin(["CASH"])].copy()
            selected_latest = noncash_latest.loc[noncash_latest["target_weight"] > 0].sort_values(
                "target_weight", ascending=False
            )
            sold_out = noncash_latest.loc[noncash_latest["target_weight"] == 0]
            cash_w = float(latest["cash_weight"].iloc[0])

            # Build chart Series including CASH
            labels_w = selected_latest["ticker"].tolist() + ["CASH"]
            values_w = [float(x) for x in selected_latest["target_weight"]] + [cash_w]
            palette_w = ["#2563eb", "#3b82f6", "#0ea5e9", "#14b8a6", "#6366f1", "#8b5cf6", "#06b6d4"]
            colors_w = [palette_w[i % len(palette_w)] for i in range(len(selected_latest))] + ["#94a3b8"]

            c_bar, c_pie = st.columns([1.2, 1])
            with c_bar:
                fig_w = go.Figure(
                    go.Bar(
                        x=labels_w,
                        y=[v * 100.0 for v in values_w],
                        text=[f"{v * 100:.2f}%" for v in values_w],
                        textposition="outside",
                        marker_color=colors_w,
                        hovertemplate="%{x}: <b>%{y:.2f}%</b><extra></extra>",
                    )
                )
                fig_w.add_hline(
                    y=best_cfg.max_weight * 100.0,
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text=f"Trần {best_cfg.max_weight * 100:.0f}%",
                    annotation_position="top right",
                )
                fig_w.update_layout(
                    title="Tỷ trọng mục tiêu kỳ tái cân bằng cuối (%)",
                    yaxis_title="Tỷ trọng (%)",
                    yaxis_range=[0, max(max(values_w) * 100.0, best_cfg.max_weight * 100.0) * 1.22],
                    height=380,
                    margin=dict(l=20, r=20, t=50, b=20),
                )
                st.plotly_chart(fig_w, use_container_width=True)

            with c_pie:
                fig_pie = go.Figure(
                    go.Pie(
                        labels=labels_w,
                        values=[v * 100.0 for v in values_w],
                        hole=0.48,
                        marker=dict(colors=colors_w),
                        textinfo="label+percent",
                        hovertemplate="%{label}: <b>%{value:.2f}%</b><extra></extra>",
                    )
                )
                fig_pie.update_layout(
                    title="Cơ cấu phân bổ vốn (gồm tiền mặt)",
                    height=380,
                    margin=dict(l=20, r=20, t=50, b=20),
                    showlegend=False,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            # Detailed table of latest selected stocks
            tbl_disp = selected_latest[
                ["ticker", "score", "atr_pct", "hist_norm", "prior_weight", "target_weight"]
            ].copy()
            tbl_disp["est_value"] = tbl_disp["target_weight"] * last_equity
            st.markdown(f"**Chi tiết Top {len(tbl_disp)} mã được nắm giữ (ước tính theo Equity cuối kỳ {last_equity:,.0f})**")
            st.dataframe(
                tbl_disp,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticker": "Mã CP",
                    "score": st.column_config.NumberColumn("Score", format="%.4f"),
                    "atr_pct": st.column_config.NumberColumn("ATR (%)", format="%.4f"),
                    "hist_norm": st.column_config.NumberColumn("MACD Hist/Close", format="%.5f"),
                    "prior_weight": st.column_config.NumberColumn("Tỷ trọng cũ", format="%.4f"),
                    "target_weight": st.column_config.ProgressColumn(
                        "Tỷ trọng mục tiêu",
                        format="%.4f",
                        min_value=0.0,
                        max_value=float(best_cfg.max_weight),
                    ),
                    "est_value": st.column_config.NumberColumn("Giá trị dự kiến", format="%.0f"),
                },
            )

            if not sold_out.empty:
                st.caption(
                    "Các mã bị bán ra hoàn toàn (tỷ trọng về 0%) trong kỳ này: "
                    + ", ".join(f"`{t}`" for t in sold_out["ticker"].tolist())
                    + f" | Tiền mặt còn lại: **{cash_w * 100:.2f}%**."
                )

            # Method comparison on the same signal day
            if not res["method_comparison"].empty:
                with st.expander("So sánh tỷ trọng 4 phương pháp phân bổ tại cùng ngày tín hiệu cuối"):
                    st.dataframe(
                        res["method_comparison"],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "ticker": "Mã CP",
                            "score": st.column_config.NumberColumn("Score", format="%.4f"),
                            "atr_pct": st.column_config.NumberColumn("ATR (%)", format="%.4f"),
                            "hist_norm": st.column_config.NumberColumn("MACD Hist/Close", format="%.5f"),
                            "Score Weight": st.column_config.NumberColumn("Score Weight", format="%.4f"),
                            "Max Sharpe Ratio": st.column_config.NumberColumn("Max Sharpe Ratio", format="%.4f"),
                            "Minimum Variance": st.column_config.NumberColumn("Min Variance", format="%.4f"),
                            "Equal Weight": st.column_config.NumberColumn("Equal Weight", format="%.4f"),
                        },
                    )
                    if best_cfg.top_n * best_cfg.max_weight <= 1.0 + 1e-9:
                        st.caption(
                            "Ghi chú: Khi `Top N × max_weight ≤ 100%`, ràng buộc đẳng thức buộc Minimum Variance "
                            "và Equal Weight bằng nhau; riêng Max Sharpe Ratio cho phép giữ tiền mặt nếu tối ưu hơn."
                        )

            # Weight evolution stacked bar chart across all Test rebalances
            st.markdown("#### Lịch sử phân bổ tỷ trọng qua các kỳ tái cân bằng (Test OOS)")
            cash_series = completed.groupby("execution_date")["cash_weight"].first()
            evo = completed.loc[~completed["ticker"].isin(["CASH"])].pivot_table(
                index="execution_date",
                columns="ticker",
                values="target_weight",
                aggfunc="sum",
                fill_value=0.0,
            )
            evo = evo.reindex(cash_series.index, fill_value=0.0)
            if not evo.empty:
                active_cols = [c for c in evo.columns if evo[c].max() > 1e-4]
                evo_plot = evo[active_cols].copy()
                evo_plot["CASH"] = cash_series.reindex(evo.index).fillna(0.0)

                fig_evo = go.Figure()
                for col in evo_plot.columns:
                    fig_evo.add_trace(
                        go.Bar(
                            x=[d.strftime("%Y-%m-%d") for d in evo_plot.index],
                            y=evo_plot[col] * 100.0,
                            name=col,
                            marker_color="#94a3b8" if col == "CASH" else None,
                            hovertemplate=col + " (%{x}): <b>%{y:.2f}%</b><extra></extra>",
                        )
                    )
                fig_evo.update_layout(
                    barmode="stack",
                    yaxis_title="Tỷ trọng (%)",
                    xaxis_title="Ngày khớp lệnh tái cân bằng",
                    height=430,
                    margin=dict(l=20, r=20, t=30, b=20),
                    legend=dict(orientation="h", yanchor="top", y=-0.2),
                )
                st.plotly_chart(fig_evo, use_container_width=True)


# ======================= TAB 3: GRID SEARCH =======================
with tab_grid:
    gr = res["grid_results"].copy()
    st.markdown(f"#### Kết quả Grid Search trên tập Training ({len(gr)} cấu hình)")
    st.caption(
        "Cấu hình tối ưu được chọn **duy nhất** trên tập Training theo Sharpe sau phí, "
        "sau đó **khóa nguyên** khi kiểm định ngoài mẫu (Test) để tránh overfitting."
    )

    gr_valid = gr.replace([np.inf, -np.inf], np.nan).dropna(subset=["Sharpe", "Volatility", "Return"])
    if len(gr_valid) >= 2:
        c_sc, c_hm = st.columns([1.15, 1])
        with c_sc:
            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(
                    x=gr_valid["Volatility"] * 100.0,
                    y=gr_valid["Return"] * 100.0,
                    mode="markers",
                    marker=dict(
                        size=11,
                        color=gr_valid["Sharpe"],
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Sharpe"),
                        line=dict(width=0.6, color="white"),
                    ),
                    text=[
                        f"ATR={r.atr_period}, MACD=({r.macd_fast},{r.macd_slow},{r.macd_signal})<br>"
                        f"w_ATR={r.weight_atr}, maxW={r.max_weight:.2f}, LB={r.lookback}<br>"
                        f"Sharpe={r.Sharpe:.4f}"
                        for r in gr_valid.itertuples()
                    ],
                    hovertemplate="%{text}<br>Vol: %{x:.2f}% | Return: %{y:.2f}%<extra></extra>",
                    name="Cấu hình",
                )
            )
            best_row = gr_valid.iloc[0]
            fig_sc.add_trace(
                go.Scatter(
                    x=[best_row["Volatility"] * 100.0],
                    y=[best_row["Return"] * 100.0],
                    mode="markers",
                    marker=dict(symbol="star", size=18, color="#ef4444", line=dict(width=1.2, color="white")),
                    name="Tối ưu nhất",
                    hovertemplate=f"Tối ưu: Sharpe <b>{best_row['Sharpe']:.4f}</b><extra></extra>",
                )
            )
            fig_sc.update_layout(
                title="Rủi ro (Vol) vs Lợi nhuận trên tập Train",
                xaxis_title="Volatility năm hóa (%)",
                yaxis_title="Tổng lợi nhuận (%)",
                height=390,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        with c_hm:
            piv = gr_valid.pivot_table(
                index="weight_atr", columns="max_weight", values="Sharpe", aggfunc="max"
            )
            if piv.shape[0] >= 1 and piv.shape[1] >= 1:
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=piv.to_numpy(),
                        x=[f"{c * 100:.0f}%" for c in piv.columns],
                        y=[f"{r:.2f}" for r in piv.index],
                        colorscale="Blues",
                        text=np.round(piv.to_numpy(), 4),
                        texttemplate="%{text}",
                        hovertemplate="w_ATR: %{y}<br>Max W: %{x}<br>Max Sharpe: <b>%{z:.4f}</b><extra></extra>",
                    )
                )
                fig_hm.update_layout(
                    title="Sharpe tốt nhất theo Trọng số ATR × Trần tỷ trọng",
                    xaxis_title="Max Weight",
                    yaxis_title="Trọng số ATR",
                    height=390,
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.info("Bật Grid Search với nhiều tổ hợp hơn để xem biểu đồ phân tán và heatmap.")

    st.markdown("#### Bảng chi tiết toàn bộ cấu hình (xếp theo Sharpe giảm dần)")
    cols_show = [
        "atr_period", "macd_fast", "macd_slow", "macd_signal",
        "weight_atr", "max_weight", "lookback",
        "Return", "CAGR", "Volatility", "Sharpe", "MaxDrawdown", "TotalCost",
    ]
    st.dataframe(
        gr[cols_show].replace([np.inf, -np.inf], np.nan),
        use_container_width=True,
        hide_index=True,
        column_config={
            "atr_period": "ATR",
            "macd_fast": "Fast",
            "macd_slow": "Slow",
            "macd_signal": "Signal",
            "weight_atr": st.column_config.NumberColumn("w_ATR", format="%.2f"),
            "max_weight": st.column_config.NumberColumn("Max W", format="%.2f"),
            "lookback": "Lookback",
            "Return": st.column_config.NumberColumn("Return", format="%.4f"),
            "CAGR": st.column_config.NumberColumn("CAGR", format="%.4f"),
            "Volatility": st.column_config.NumberColumn("Vol", format="%.4f"),
            "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.4f"),
            "MaxDrawdown": st.column_config.NumberColumn("Max DD", format="%.4f"),
            "TotalCost": st.column_config.NumberColumn("Tổng phí", format="%.1f"),
        },
    )


# ======================= TAB 4: STOCK INDICATOR INSPECTOR =======================
with tab_stock:
    st.markdown("#### Soi tín hiệu ATR & MACD cho từng cổ phiếu")
    all_tickers = sorted(md.closes.columns.tolist())

    default_ticker = all_tickers[0]
    if not res["test_rebals"].empty:
        comp_tmp = res["test_rebals"].loc[
            ~res["test_rebals"]["ticker"].isin(["CASH", "BLOCKED"])
            & res["test_rebals"]["target_weight"].gt(0)
        ]
        if not comp_tmp.empty:
            last_dt_tmp = comp_tmp["execution_date"].max()
            top1 = (
                comp_tmp.loc[comp_tmp["execution_date"] == last_dt_tmp]
                .sort_values("target_weight", ascending=False)["ticker"]
                .iloc[0]
            )
            if top1 in all_tickers:
                default_ticker = top1

    c_tk, c_rg = st.columns([1, 2])
    chosen_ticker = c_tk.selectbox(
        "Chọn mã cổ phiếu",
        options=all_tickers,
        index=all_tickers.index(default_ticker),
    )
    range_choice = c_rg.radio(
        "Khoảng thời gian hiển thị",
        options=["Chỉ tập Test (OOS)", "Train + Test", "Toàn bộ dữ liệu"],
        horizontal=True,
        index=0,
    )

    if range_choice == "Chỉ tập Test (OOS)":
        mask = md.dates >= res["test_start"]
    elif range_choice == "Train + Test":
        mask = md.dates >= res["train_start"]
    else:
        mask = pd.Series(True, index=md.dates).to_numpy()

    idx_sub = md.dates[mask]
    best_ind = res["best_ind"]
    px = md.closes.loc[idx_sub, chosen_ticker]
    atr_p_s = best_ind["atr_pct"].loc[idx_sub, chosen_ticker] * 100.0
    macd_s = best_ind["macd"].loc[idx_sub, chosen_ticker]
    sig_s = best_ind["signal"].loc[idx_sub, chosen_ticker]
    hist_s = best_ind["hist"].loc[idx_sub, chosen_ticker]

    last_close = float(px.dropna().iloc[-1]) if px.notna().any() else np.nan
    last_atr_pct = float(atr_p_s.dropna().iloc[-1]) if atr_p_s.notna().any() else np.nan
    last_hist = float(hist_s.dropna().iloc[-1]) if hist_s.notna().any() else np.nan
    passes_filter = (
        np.isfinite(last_atr_pct)
        and np.isfinite(last_hist)
        and best_cfg.atr_min_pct * 100.0 <= last_atr_pct <= best_cfg.atr_max_pct * 100.0
        and last_hist > 0
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Giá đóng cửa gần nhất", f"{last_close:,.2f}" if np.isfinite(last_close) else "N/A")
    s2.metric(f"ATR% ({best_cfg.atr_period})", f"{last_atr_pct:.2f}%" if np.isfinite(last_atr_pct) else "N/A")
    s3.metric("MACD Histogram", f"{last_hist:+.4f}" if np.isfinite(last_hist) else "N/A")
    s4.metric("Đạt bộ lọc cuối kỳ?", "✅ ĐẠT" if passes_filter else "❌ CHƯA ĐẠT")

    fig_st = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.46, 0.25, 0.29],
        subplot_titles=(
            f"Giá đóng cửa — {chosen_ticker}",
            f"ATR% (chu kỳ {best_cfg.atr_period}) & vùng lọc [{best_cfg.atr_min_pct * 100:.1f}%, {best_cfg.atr_max_pct * 100:.1f}%]",
            f"MACD ({best_cfg.macd_fast}, {best_cfg.macd_slow}, {best_cfg.macd_signal})",
        ),
    )
    fig_st.add_trace(
        go.Scatter(x=idx_sub, y=px, name="Close", line=dict(color="#1d4ed8", width=2.0)),
        row=1, col=1,
    )

    # Mark BUY / SELL trades for this ticker if any
    all_tr = pd.concat([res["train_trades"], res["test_trades"]], ignore_index=True)
    if not all_tr.empty:
        tk_tr = all_tr.loc[(all_tr["ticker"] == chosen_ticker) & (all_tr["date"].isin(idx_sub))]
        for side, sym, col_m in [("BUY", "triangle-up", "#10b981"), ("SELL", "triangle-down", "#ef4444")]:
            sub_tr = tk_tr.loc[tk_tr["side"] == side]
            if not sub_tr.empty:
                fig_st.add_trace(
                    go.Scatter(
                        x=sub_tr["date"],
                        y=sub_tr["open_price"],
                        mode="markers",
                        name=f"Lệnh {side}",
                        marker=dict(symbol=sym, size=11, color=col_m, line=dict(width=0.8, color="white")),
                    ),
                    row=1, col=1,
                )

    fig_st.add_trace(
        go.Scatter(x=idx_sub, y=atr_p_s, name="ATR%", line=dict(color="#f59e0b", width=1.8)),
        row=2, col=1,
    )
    fig_st.add_hline(y=best_cfg.atr_min_pct * 100.0, line_dash="dash", line_color="#10b981", row=2, col=1)
    fig_st.add_hline(y=best_cfg.atr_max_pct * 100.0, line_dash="dash", line_color="#ef4444", row=2, col=1)

    hist_colors = ["#10b981" if (pd.notna(v) and v >= 0) else "#ef4444" for v in hist_s]
    fig_st.add_trace(
        go.Bar(x=idx_sub, y=hist_s, name="Histogram", marker_color=hist_colors, opacity=0.72),
        row=3, col=1,
    )
    fig_st.add_trace(
        go.Scatter(x=idx_sub, y=macd_s, name="MACD", line=dict(color="#2563eb", width=1.6)),
        row=3, col=1,
    )
    fig_st.add_trace(
        go.Scatter(x=idx_sub, y=sig_s, name="Signal", line=dict(color="#f97316", width=1.4)),
        row=3, col=1,
    )

    fig_st.update_layout(
        height=640,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_st, use_container_width=True)


# ======================= TAB 5: LOGS, CHECKS & EXPORT =======================
with tab_logs:
    st.markdown("#### Kiểm thử tính toàn vẹn chiến lược")
    chk_cols = st.columns(2)
    for idx_c, (title, passed, detail) in enumerate(res["checks"]):
        cls = "check-card check-pass" if passed else "check-card check-fail"
        icon = "✅" if passed else "❌"
        chk_cols[idx_c % 2].markdown(
            f'<div class="{cls}"><strong>{icon} {title}</strong><br><span class="small-note">{detail}</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown("#### Xuất báo cáo")
    settings_export = {
        "method": method,
        "rebal_freq": rebal_freq,
        "use_ohlc": use_ohlc_atr,
        "exclude_vnindex": exclude_vnindex,
        "initial_cash": float(initial_cash),
        "cost_rate": float(cost_rate_pct) / 100.0,
        "risk_free_annual": float(rf_pct) / 100.0,
    }
    excel_bytes = build_excel_bytes(res, md, settings_export)

    dl1, dl2, dl3 = st.columns([1.4, 1, 1])
    dl1.download_button(
        label="📥 Tải báo cáo Excel đầy đủ (12 sheets)",
        data=excel_bytes,
        file_name="ATR_MACD_Portfolio_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        use_container_width=True,
        key="dl_excel_full",
    )
    dl2.download_button(
        label="📥 Tải Test Weights (CSV)",
        data=res["test_rebals"].to_csv(index=False).encode("utf-8-sig"),
        file_name="test_weights.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_test_weights",
    )
    dl3.download_button(
        label="📥 Tải Test Trades (CSV)",
        data=res["test_trades"].to_csv(index=False).encode("utf-8-sig"),
        file_name="test_trades.csv",
        mime="text/csv",
        use_container_width=True,
        key="dl_test_trades",
    )

    st.divider()

    st.markdown("#### Chi tiết bảng tái cân bằng & nhật ký giao dịch")
    log_choice = st.selectbox(
        "Chọn bảng dữ liệu muốn xem",
        options=[
            "Test Weights (tỷ trọng từng kỳ)",
            "Test Trades (nhật ký khớp lệnh)",
            "Train Weights",
            "Train Trades",
            "Equal Weight — Weights",
            "Equal Weight — Trades",
        ],
    )
    log_map = {
        "Test Weights (tỷ trọng từng kỳ)": res["test_rebals"],
        "Test Trades (nhật ký khớp lệnh)": res["test_trades"],
        "Train Weights": res["train_rebals"],
        "Train Trades": res["train_trades"],
        "Equal Weight — Weights": res["equal_rebals"],
        "Equal Weight — Trades": res["equal_trades"],
    }
    chosen_df = log_map[log_choice]
    if chosen_df.empty:
        st.info("Bảng này hiện chưa có bản ghi nào.")
    else:
        st.dataframe(chosen_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Footer Disclaimer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "⚠️ **Miễn trừ trách nhiệm:** Ứng dụng được xây dựng cho mục đích nghiên cứu và giáo dục từ notebook "
    "`ATR+MACD_MAX_SHARPE_RATIO_.ipynb`. Mô phỏng sử dụng số lượng cổ phiếu phân số và giá điều chỉnh; "
    "chưa mô phỏng đầy đủ lô giao dịch, thanh khoản thị trường thực tế, biên độ trần/sàn, thuế và chu kỳ thanh toán. "
    "Kết quả quá khứ không đảm bảo hiệu suất tương lai và không phải là khuyến nghị đầu tư."
)
