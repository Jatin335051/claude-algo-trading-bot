"""
EMA crossover futures strategy for Delta Exchange.

Modes:
  Backtest with synthetic data:
    python ema_futures_strategy.py --mode backtest

  Backtest with Delta market data:
    python ema_futures_strategy.py --mode backtest --live-data --delta-symbol BTCUSD

  Check Delta credentials, product, wallet, position:
    python ema_futures_strategy.py --mode delta-check --delta-symbol BTCUSD

  Run live scanner in dry-run mode:
    python ema_futures_strategy.py --mode delta-live --delta-symbol BTCUSD

  Allow real orders:
    python ema_futures_strategy.py --mode delta-live --delta-symbol BTCUSD --execute --i-understand-risk

Install:
  pip install pandas numpy requests delta-rest-client python-dotenv colorama

Warning:
  Futures trading can lose money quickly. This script is trade-ready from a
  plumbing perspective, not a profitability guarantee. Test on Delta testnet
  before using production keys.
"""

import argparse
import math
import os
import requests
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Optional

import numpy as np
import pandas as pd

try:
    from delta_rest_client import DeltaRestClient, OrderType
except ImportError:
    DeltaRestClient = None
    OrderType = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from colorama import Fore, Style, init as colorama_init

    colorama_init()
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False


DELTA_BASE_URLS = {
    "india-testnet": "https://cdn-ind.testnet.deltaex.org",
    "india-prod": "https://api.india.delta.exchange",
    "global-testnet": "https://testnet-api.delta.exchange",
    "global-prod": "https://api.delta.exchange",
}


@dataclass
class Config:
    symbol: str = "BTC/USDT"
    delta_symbol: str = "BTCUSD"
    timeframe: str = "1h"

    ema_fast: int = 9
    ema_slow: int = 21
    ema_trend: int = 50
    adx_period: int = 14
    adx_threshold: float = 25.0

    risk_per_trade: float = 0.02
    leverage: int = 5
    stop_loss_pct: float = 0.025
    take_profit_r: float = 2.5
    max_order_contracts: int = 1
    min_order_contracts: int = 1
    trailing_stop: bool = True

    initial_capital: float = 10_000.0

    delta_env: str = "india-testnet"
    delta_base_url: str = DELTA_BASE_URLS["india-testnet"]
    api_key: str = ""
    api_secret: str = ""
    execute: bool = False
    understand_risk: bool = False


@dataclass
class Trade:
    direction: str
    entry_price: float
    stop_loss: float
    take_profit: float
    qty: float
    entry_time: datetime
    exit_price: float = 0.0
    exit_time: Optional[datetime] = None
    pnl_pct: float = 0.0
    pnl_usd: float = 0.0
    status: str = "open"
    trailing_stop: float = 0.0


def _c(text: str, color: str) -> str:
    if HAS_COLOR:
        colors = {
            "green": Fore.GREEN,
            "red": Fore.RED,
            "cyan": Fore.CYAN,
            "yellow": Fore.YELLOW,
            "reset": Style.RESET_ALL,
        }
        return f"{colors.get(color, '')}{text}{Style.RESET_ALL}"
    return text


def load_env_file() -> None:
    if load_dotenv is not None:
        load_dotenv()
        return

    if not os.path.exists(".env"):
        return
    with open(".env", "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def require_delta_client() -> None:
    if DeltaRestClient is None:
        raise ImportError("Install Delta client: pip install delta-rest-client")


def make_delta_client(cfg: Config) -> DeltaRestClient:
    require_delta_client()
    if not cfg.api_key or not cfg.api_secret:
        raise ValueError("Set DELTA_KEY and DELTA_SECRET in .env before using Delta account modes.")
    return DeltaRestClient(
        base_url=cfg.delta_base_url,
        api_key=cfg.api_key,
        api_secret=cfg.api_secret,
    )


def explain_delta_http_error(exc: requests.HTTPError) -> str:
    text = str(exc)
    if "invalid_api_key" in text:
        return "Delta rejected the API key for this environment. Testnet and production keys are separate."
    if "ip_not_whitelisted_for_api_key" in text:
        return "Delta blocked this machine because the API key has IP whitelisting enabled. Add this machine's client IP to the key whitelist in Delta."
    if "401 HTTP Error" in text:
        return "Delta authentication failed. Check DELTA_KEY, DELTA_SECRET, environment, and API permissions."
    return text


def resolution_to_seconds(timeframe: str) -> int:
    mapping = {
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "2h": 7200,
        "4h": 14400,
        "1d": 86400,
    }
    if timeframe not in mapping:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Use one of: {', '.join(mapping)}")
    return mapping[timeframe]


def timeframe_to_delta_resolution(timeframe: str) -> str:
    mapping = {
        "1m": "1m",
        "3m": "3m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1h",
        "2h": "2h",
        "4h": "4h",
        "1d": "1d",
    }
    return mapping.get(timeframe, timeframe)


def fetch_delta_ohlcv(client: DeltaRestClient, symbol: str, timeframe: str, limit: int = 500) -> pd.DataFrame:
    now = int(time.time())
    step = resolution_to_seconds(timeframe)
    start = now - (limit + 5) * step
    candles = client.get_candles(
        symbol=symbol,
        resolution=timeframe_to_delta_resolution(timeframe),
        start=start,
        end=now,
    )
    if not candles:
        raise RuntimeError(f"No candles returned for {symbol} {timeframe}")

    df = pd.DataFrame(candles)
    rename = {"time": "timestamp", "t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise RuntimeError(f"Delta candle response missing columns: {missing}. Got: {list(df.columns)}")

    df = df[required].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(None)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.dropna(inplace=True)
    df.sort_values("timestamp", inplace=True)
    df.set_index("timestamp", inplace=True)
    return df.tail(limit)


def generate_sample_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prices = [30_000.0]
    regimes = rng.choice([-1, 0, 1], size=n, p=[0.25, 0.35, 0.40])
    for i in range(1, n):
        drift = regimes[i] * 0.0003
        vol = 0.018 + abs(regimes[i]) * 0.004
        prices.append(prices[-1] * np.exp(drift + vol * rng.standard_normal()))

    prices = np.array(prices)
    timestamps = pd.date_range("2024-01-01", periods=n, freq="1h")
    noise = rng.uniform(0.002, 0.008, size=n)
    return pd.DataFrame(
        {
            "open": np.roll(prices, 1),
            "high": prices * (1 + noise),
            "low": prices * (1 - noise),
            "close": prices,
            "volume": rng.lognormal(mean=10, sigma=1, size=n),
        },
        index=timestamps,
    )


def add_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]
    df["ema_fast"] = c.ewm(span=cfg.ema_fast, adjust=False).mean()
    df["ema_slow"] = c.ewm(span=cfg.ema_slow, adjust=False).mean()
    df["ema_trend"] = c.ewm(span=cfg.ema_trend, adjust=False).mean()
    df["cross_up"] = (df["ema_fast"] > df["ema_slow"]) & (df["ema_fast"].shift(1) <= df["ema_slow"].shift(1))
    df["cross_down"] = (df["ema_fast"] < df["ema_slow"]) & (df["ema_fast"].shift(1) >= df["ema_slow"].shift(1))

    high, low = df["high"], df["low"]
    prev_close = c.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm[plus_dm < minus_dm] = 0
    minus_dm[minus_dm < plus_dm] = 0

    atr = tr.ewm(span=cfg.adx_period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(span=cfg.adx_period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(span=cfg.adx_period, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df["adx"] = dx.ewm(span=cfg.adx_period, adjust=False).mean()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    df["atr"] = atr
    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["vol_surge"] = df["volume"] > df["vol_ma"]
    return df.dropna()


def generate_signals(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.copy()
    trend_filter_long = df["close"] > df["ema_trend"]
    trend_filter_short = df["close"] < df["ema_trend"]
    adx_filter = df["adx"] > cfg.adx_threshold
    df["signal_long"] = df["cross_up"] & trend_filter_long & adx_filter & (df["plus_di"] > df["minus_di"])
    df["signal_short"] = df["cross_down"] & trend_filter_short & adx_filter & (df["minus_di"] > df["plus_di"])
    return df


def position_size(capital: float, entry: float, stop: float, cfg: Config) -> float:
    risk_amount = capital * cfg.risk_per_trade
    distance_pct = abs(entry - stop) / entry
    qty = risk_amount / (entry * distance_pct)
    return round(max(qty, 0), 6)


def contracts_from_risk(capital: float, cfg: Config) -> int:
    raw_contracts = (capital * cfg.risk_per_trade) / max(cfg.stop_loss_pct, 1e-9)
    contracts = int(math.floor(raw_contracts))
    contracts = max(cfg.min_order_contracts, contracts)
    return min(cfg.max_order_contracts, contracts)


def backtest(df: pd.DataFrame, cfg: Config) -> dict:
    capital = cfg.initial_capital
    peak_capital = capital
    trades: list[Trade] = []
    open_trade: Optional[Trade] = None
    equity_curve = [capital]
    max_drawdown = 0.0

    for ts, row in df.iterrows():
        close = row["close"]
        high = row["high"]
        low = row["low"]

        if open_trade:
            t = open_trade
            hit_sl = hit_tp = False
            exit_p = close

            if t.direction == "long":
                if low <= t.stop_loss:
                    hit_sl, exit_p = True, t.stop_loss
                if high >= t.take_profit:
                    hit_tp, exit_p = True, t.take_profit
                if cfg.trailing_stop and high >= t.entry_price + (t.entry_price - t.stop_loss):
                    t.stop_loss = max(t.stop_loss, close - (t.entry_price - t.stop_loss))
            else:
                if high >= t.stop_loss:
                    hit_sl, exit_p = True, t.stop_loss
                if low <= t.take_profit:
                    hit_tp, exit_p = True, t.take_profit
                if cfg.trailing_stop and low <= t.entry_price - (t.stop_loss - t.entry_price):
                    t.stop_loss = min(t.stop_loss, close + (t.stop_loss - t.entry_price))

            if hit_tp or hit_sl:
                t.exit_price = exit_p
                t.exit_time = ts
                sign = 1 if t.direction == "long" else -1
                raw_pct = sign * (t.exit_price - t.entry_price) / t.entry_price
                t.pnl_pct = raw_pct * cfg.leverage
                t.pnl_usd = capital * cfg.risk_per_trade * (t.pnl_pct / cfg.stop_loss_pct)
                t.status = "win" if t.pnl_usd >= 0 else "loss"
                capital = max(0, capital + t.pnl_usd)
                trades.append(t)
                open_trade = None

        if open_trade is None:
            if row["signal_long"]:
                sl = close * (1 - cfg.stop_loss_pct)
                tp = close + (close - sl) * cfg.take_profit_r
                open_trade = Trade("long", close, sl, tp, position_size(capital, close, sl, cfg), ts)
            elif row["signal_short"]:
                sl = close * (1 + cfg.stop_loss_pct)
                tp = close - (sl - close) * cfg.take_profit_r
                open_trade = Trade("short", close, sl, tp, position_size(capital, close, sl, cfg), ts)

        equity_curve.append(capital)
        peak_capital = max(peak_capital, capital)
        max_drawdown = max(max_drawdown, (peak_capital - capital) / peak_capital)

    if open_trade:
        open_trade.exit_price = df["close"].iloc[-1]
        open_trade.exit_time = df.index[-1]
        open_trade.status = "open->closed"
        trades.append(open_trade)

    closed = [t for t in trades if t.status in ("win", "loss")]
    wins = [t for t in closed if t.status == "win"]
    losses = [t for t in closed if t.status == "loss"]
    profit_factor = abs(sum(t.pnl_usd for t in wins) / sum(t.pnl_usd for t in losses)) if losses else float("inf")
    return {
        "trades": trades,
        "final_capital": capital,
        "total_return_pct": (capital - cfg.initial_capital) / cfg.initial_capital * 100,
        "max_drawdown_pct": max_drawdown * 100,
        "total_trades": len(closed),
        "win_rate": (len(wins) / len(closed) * 100) if closed else 0,
        "profit_factor": profit_factor,
        "avg_win_usd": np.mean([t.pnl_usd for t in wins]) if wins else 0,
        "avg_loss_usd": np.mean([t.pnl_usd for t in losses]) if losses else 0,
        "equity_curve": equity_curve,
    }


def print_report(results: dict, cfg: Config) -> None:
    sep = "-" * 64
    print(f"\n{sep}")
    print(_c("EMA CROSSOVER FUTURES STRATEGY - BACKTEST REPORT", "cyan"))
    print(sep)
    print(f"Symbol: {cfg.symbol} / Delta: {cfg.delta_symbol} | Timeframe: {cfg.timeframe}")
    print(f"EMA: {cfg.ema_fast}/{cfg.ema_slow}/{cfg.ema_trend} | ADX > {cfg.adx_threshold}")
    print(f"Leverage: {cfg.leverage}x | Risk/trade: {cfg.risk_per_trade * 100:.2f}%")
    print(f"SL: {cfg.stop_loss_pct * 100:.2f}% | TP: {cfg.take_profit_r:.2f}R")
    print(sep)
    print(f"Total Return: {results['total_return_pct']:.2f}%")
    print(f"Final Capital: ${results['final_capital']:,.2f}")
    print(f"Max Drawdown: {results['max_drawdown_pct']:.2f}%")
    print(f"Total Trades: {results['total_trades']}")
    print(f"Win Rate: {results['win_rate']:.1f}%")
    print(f"Profit Factor: {results['profit_factor']:.2f}")
    print(sep)
    print("Last 10 trades:")
    for t in results["trades"][-10:]:
        ts = t.entry_time.strftime("%Y-%m-%d %H:%M") if hasattr(t.entry_time, "strftime") else str(t.entry_time)
        print(f"{ts} {t.direction:<5} entry={t.entry_price:.2f} exit={t.exit_price:.2f} pnl=${t.pnl_usd:.2f} {t.status}")
    print(sep)


def signal_from_row(row: pd.Series) -> Optional[str]:
    if bool(row.get("signal_long")):
        return "long"
    if bool(row.get("signal_short")):
        return "short"
    return None


def trade_levels(direction: str, close: float, cfg: Config) -> tuple[float, float]:
    if direction == "long":
        stop = close * (1 - cfg.stop_loss_pct)
        take_profit = close + (close - stop) * cfg.take_profit_r
    else:
        stop = close * (1 + cfg.stop_loss_pct)
        take_profit = close - (stop - close) * cfg.take_profit_r
    return stop, take_profit


def print_signal(row: pd.Series, ts, cfg: Config) -> Optional[str]:
    direction = signal_from_row(row)
    if direction is None:
        return None

    close = float(row["close"])
    stop, take_profit = trade_levels(direction, close, cfg)
    print("\n" + "=" * 58)
    print(_c(f"SIGNAL: {direction.upper()} {cfg.delta_symbol}", "green" if direction == "long" else "red"))
    print(f"Time: {ts}")
    print(f"Price: {close:.2f}")
    print(f"Stop: {stop:.2f}")
    print(f"Take profit: {take_profit:.2f}")
    print(f"ADX: {row['adx']:.1f} | EMA fast/slow: {row['ema_fast']:.2f}/{row['ema_slow']:.2f}")
    print("=" * 58)
    return direction


def find_delta_product(client: DeltaRestClient, delta_symbol: str) -> dict:
    products = client.get_products()
    target = delta_symbol.upper().replace("/", "").replace("-", "")
    candidates = []
    for product in products:
        symbol = str(product.get("symbol", "")).upper().replace("/", "").replace("-", "")
        contract_type = str(product.get("contract_type", "")).lower()
        if symbol == target:
            return product
        if target in symbol and "perpetual" in contract_type:
            candidates.append(product)
    if candidates:
        return candidates[0]
    raise RuntimeError(f"Could not find Delta product for {delta_symbol}. Run find_product.py to list symbols.")


def available_usd_balance(wallets: list[dict], fallback: float = 10_000.0) -> float:
    preferred_assets = {"USDT", "USD", "USDC"}
    for wallet in wallets:
        asset_symbol = str(wallet.get("asset_symbol") or wallet.get("asset", "")).upper()
        if asset_symbol in preferred_assets:
            for key in ("available_balance", "balance", "available_margin", "available"):
                if key in wallet and wallet[key] is not None:
                    return float(wallet[key])
    for wallet in wallets:
        for key in ("available_balance", "balance", "available_margin", "available"):
            if key in wallet and wallet[key] is not None:
                return float(wallet[key])
    return fallback


def round_price(price: float, tick_size, side: str) -> str:
    tick = Decimal(str(tick_size or "0.5"))
    value = Decimal(str(price))
    if tick <= 0:
        return str(price)
    quotient = value / tick
    rounding = ROUND_FLOOR if side == "sell" else ROUND_CEILING
    rounded = quotient.to_integral_value(rounding=rounding) * tick
    return format(rounded.normalize(), "f")


def position_size_from_position(position: Optional[dict]) -> int:
    if not position:
        return 0
    size = position.get("size", position.get("open_size", 0))
    try:
        return int(float(size))
    except (TypeError, ValueError):
        return 0


def place_delta_trade(client: DeltaRestClient, product: dict, direction: str, row: pd.Series, cfg: Config) -> None:
    close = float(row["close"])
    stop, take_profit = trade_levels(direction, close, cfg)
    wallets = client.get_all_wallet_balances()
    balance = available_usd_balance(wallets, cfg.initial_capital)
    size = contracts_from_risk(balance, cfg)
    side = "buy" if direction == "long" else "sell"
    exit_side = "sell" if direction == "long" else "buy"
    product_id = int(product["id"])
    tick_size = product.get("tick_size") or product.get("contract_unit_currency_tick_size") or "0.5"

    print(f"Prepared {direction.upper()} {size} contract(s) on product_id={product_id}")
    print(f"Entry side={side}, stop={stop:.2f}, take_profit={take_profit:.2f}, execute={cfg.execute}")

    if not cfg.execute:
        print(_c("Dry-run only. Add --execute --i-understand-risk to place real Delta orders.", "yellow"))
        return
    if not cfg.understand_risk:
        raise RuntimeError("Refusing live order without --i-understand-risk")

    client.set_leverage(product_id, cfg.leverage)
    entry = client.place_order(
        product_id=product_id,
        size=size,
        side=side,
        order_type=OrderType.MARKET,
        client_order_id=f"ema-entry-{int(time.time())}",
    )
    print(_c(f"Entry order submitted: {entry}", "green"))

    stop_order = {
        "product_id": product_id,
        "size": size,
        "side": exit_side,
        "order_type": "market_order",
        "stop_order_type": "stop_loss_order",
        "stop_price": round_price(stop, tick_size, exit_side),
        "reduce_only": "true",
        "client_order_id": f"ema-sl-{int(time.time())}",
    }
    take_profit_order = {
        "product_id": product_id,
        "size": size,
        "side": exit_side,
        "order_type": "limit_order",
        "limit_price": round_price(take_profit, tick_size, exit_side),
        "post_only": "false",
        "reduce_only": "true",
        "client_order_id": f"ema-tp-{int(time.time())}",
    }
    sl_response = client.create_order(stop_order)
    tp_response = client.create_order(take_profit_order)
    print(_c(f"Stop order submitted: {sl_response}", "green"))
    print(_c(f"Take-profit order submitted: {tp_response}", "green"))


def run_backtest(cfg: Config, use_live_data: bool = False) -> None:
    print(_c("\nFetching data...", "cyan"))
    if use_live_data:
        client = make_delta_client(cfg)
        df = fetch_delta_ohlcv(client, cfg.delta_symbol, cfg.timeframe, limit=500)
    else:
        print(_c("Using synthetic data. Add --live-data to backtest Delta candles.", "yellow"))
        df = generate_sample_data(n=500)

    print(f"Bars loaded: {len(df)}")
    df = generate_signals(add_indicators(df, cfg), cfg)
    print(f"Signals found: {int(df['signal_long'].sum() + df['signal_short'].sum())}")
    print_report(backtest(df, cfg), cfg)


def run_delta_check(cfg: Config) -> None:
    client = make_delta_client(cfg)
    product = find_delta_product(client, cfg.delta_symbol)
    wallets = client.get_all_wallet_balances()
    position = client.get_position(int(product["id"]))
    print(_c("\nDelta account check OK", "green"))
    print(f"Environment: {cfg.delta_env} ({cfg.delta_base_url})")
    print(f"Product: id={product.get('id')} symbol={product.get('symbol')} contract_type={product.get('contract_type')}")
    print(f"Wallets returned: {len(wallets)} | Available balance used for sizing: {available_usd_balance(wallets, cfg.initial_capital):.4f}")
    print(f"Current position: {position}")


def run_delta_live(cfg: Config) -> None:
    client = make_delta_client(cfg)
    product = find_delta_product(client, cfg.delta_symbol)
    product_id = int(product["id"])
    sleep_secs = resolution_to_seconds(cfg.timeframe)
    print(_c(f"\nDelta live strategy: {product.get('symbol')} [{cfg.timeframe}]", "cyan"))
    print(f"Environment: {cfg.delta_env} | Product id: {product_id}")
    print(f"Execution: {'LIVE ORDERS ENABLED' if cfg.execute else 'dry-run'}")
    print("Press Ctrl+C to stop.\n")

    last_signal_candle = None
    while True:
        try:
            df = fetch_delta_ohlcv(client, cfg.delta_symbol, cfg.timeframe, limit=150)
            df = generate_signals(add_indicators(df, cfg), cfg)
            if len(df) < 2:
                raise RuntimeError("Not enough candles returned to evaluate a closed candle.")
            last = df.iloc[-2]
            ts = df.index[-2]
            print(f"[{ts}] close={last['close']:.2f} adx={last['adx']:.1f} ema={last['ema_fast']:.2f}/{last['ema_slow']:.2f}")

            direction = print_signal(last, ts, cfg)
            if direction and ts != last_signal_candle:
                position = client.get_position(product_id)
                if position_size_from_position(position) != 0:
                    print(_c("Existing position detected. Skipping new entry.", "yellow"))
                else:
                    place_delta_trade(client, product, direction, last, cfg)
                last_signal_candle = ts

            time.sleep(sleep_secs)
        except KeyboardInterrupt:
            print(_c("\nStrategy stopped.", "yellow"))
            break
        except requests.HTTPError as exc:
            print(_c(f"Delta HTTP error: {explain_delta_http_error(exc)}", "red"))
            time.sleep(30)
        except Exception as exc:
            print(_c(f"Error: {exc}", "red"))
            time.sleep(30)


def build_config(args: argparse.Namespace) -> Config:
    load_env_file()
    env_name = args.delta_env
    base_url = args.delta_base_url or os.getenv("DELTA_BASE_URL") or DELTA_BASE_URLS[env_name]
    return Config(
        symbol=args.symbol,
        delta_symbol=args.delta_symbol,
        timeframe=args.timeframe,
        leverage=args.leverage,
        risk_per_trade=args.risk,
        initial_capital=args.capital,
        stop_loss_pct=args.stop_loss,
        take_profit_r=args.take_profit_r,
        max_order_contracts=args.max_contracts,
        min_order_contracts=args.min_contracts,
        delta_env=env_name,
        delta_base_url=base_url,
        api_key=os.getenv("DELTA_KEY", ""),
        api_secret=os.getenv("DELTA_SECRET", ""),
        execute=args.execute,
        understand_risk=args.i_understand_risk,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="EMA crossover futures strategy for Delta Exchange")
    parser.add_argument("--mode", choices=["backtest", "delta-check", "delta-live"], default="backtest")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--delta-symbol", default=os.getenv("DELTA_SYMBOL", "BTCUSD"))
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--leverage", type=int, default=5)
    parser.add_argument("--risk", type=float, default=0.02, help="Risk per trade as decimal, e.g. 0.02 = 2%%")
    parser.add_argument("--capital", type=float, default=10_000)
    parser.add_argument("--stop-loss", type=float, default=0.025)
    parser.add_argument("--take-profit-r", type=float, default=2.5)
    parser.add_argument("--max-contracts", type=int, default=1)
    parser.add_argument("--min-contracts", type=int, default=1)
    parser.add_argument("--delta-env", choices=sorted(DELTA_BASE_URLS), default=os.getenv("DELTA_ENV", "india-testnet"))
    parser.add_argument("--delta-base-url", default="")
    parser.add_argument("--live-data", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Place real orders in delta-live mode.")
    parser.add_argument("--i-understand-risk", action="store_true", help="Required with --execute.")
    args = parser.parse_args()

    cfg = build_config(args)

    try:
        if args.mode == "backtest":
            run_backtest(cfg, use_live_data=args.live_data)
        elif args.mode == "delta-check":
            run_delta_check(cfg)
        elif args.mode == "delta-live":
            run_delta_live(cfg)
    except requests.HTTPError as exc:
        print(_c(f"Delta HTTP error: {explain_delta_http_error(exc)}", "red"))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
