# core_stock_engine.py
import os
import json
import pandas as pd
from datetime import datetime, timedelta, timezone, date
from zoneinfo import ZoneInfo
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from dual_advisor import ask_dual_ai_decision
from market_memory import MarketMemoryManager
from stock_learning_library import StockLearningLibrary
from telegram_notifier import send_telegram_alert

STATE_FILE = "stock_bot_state.json"
MARKET_TZ = ZoneInfo("America/New_York")

COOLDOWN_DAYS_AFTER_LOSS = 3
MAX_LOSSES_IN_5_DAYS = 2
MIN_NEW_ENTRY_SCORE = 72
MIN_PYRAMID_SCORE = 82
MAX_POSITIONS_PER_SECTOR = 2
CUSHION_SPLIT_RATIO = 0.50  # 50% des bénéfices mis de côté dans le coussin 50/50

# Budget strict de day-trades sur 5 jours ouvrables glissants
MAX_DAY_TRADES_5_BDAYS = 3
INTRADAY_TAKE_PROFIT_NORMAL = 0.0135     # +1,35% latent -> vise >= +1,20% net (jokers 1 et 2)
INTRADAY_TAKE_PROFIT_LAST_JOKER = 0.0180 # +1,80% latent -> réserve le 3e joker aux gros mouvements

# Verrouillage progressif Swing (>= J+1) pour viser au moins +0,50% net
PROFIT_LOCK_TRIGGER_1 = 0.008   # +0,80% latent -> plancher verrouillé à +0,55%
PROFIT_LOCK_FLOOR_1 = 0.0055    # +0,55% net minimum
PROFIT_LOCK_TRIGGER_2 = 0.020   # +2,00% latent -> plancher verrouillé à +1,30%
PROFIT_LOCK_FLOOR_2 = 0.013     # +1,30% net minimum
MIN_NET_PROFIT_EXIT = 0.0055    # +0,55% minimum pour sortir sur essoufflement

SECTOR_MAP = {
    # Tech & Croissance
    "AAPL": "TECH", "MSFT": "TECH", "GOOGL": "TECH", "AMZN": "TECH",
    "NVDA": "TECH", "META": "TECH", "TSLA": "TECH", "AMD": "TECH",
    "AVGO": "TECH", "NFLX": "TECH", "SHOP": "TECH", "CRM": "TECH",
    # Banques & Finance
    "TD": "FINANCE_CA", "RY": "FINANCE_CA", "BNS": "FINANCE_CA",
    "JPM": "FINANCE_US", "V": "FINANCE_US", "MA": "FINANCE_US",
    # Défensives, Santé, Consommation & Cycliques
    "UNH": "SANTE", "LLY": "SANTE",
    "PG": "CONSO_DEF", "KO": "CONSO_DEF", "PEP": "CONSO_DEF", "WMT": "CONSO_DEF", "COST": "CONSO_DEF",
    "HD": "CONSO_DISC", "DIS": "CONSO_DISC",
    "CNI": "INDUST_TRANS", "CAT": "INDUST_TRANS", "XOM": "ENERGIE",
}


class StockSwingEngine:
    def __init__(self, initial_capital=1000.0):
        self.api_key = os.getenv("ALPACA_API_KEY")
        self.secret_key = os.getenv("ALPACA_SECRET_KEY")

        if not self.api_key or not self.secret_key:
            raise ValueError("Les clés ALPACA_API_KEY ou ALPACA_SECRET_KEY sont manquantes.")

        self.trading_client = TradingClient(self.api_key, self.secret_key, paper=True)
        self.data_client = StockHistoricalDataClient(self.api_key, self.secret_key)
        self.memory = MarketMemoryManager()
        self.library = StockLearningLibrary()

        # Univers de 30 actions (US & Canada) pour l'observation et le swing/intraday trading
        self.symbols = [
            # Tech & Croissance (10)
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AMD", "AVGO", "NFLX",
            # Canada / Finance / Rail / Commerce (6)
            "SHOP", "TD", "RY", "CNI", "BNS", "CRM",
            # Finance US, Santé, Consommation & Défensives (14)
            "JPM", "V", "MA", "UNH", "HD", "PG", "COST", "DIS", "PEP", "KO", "WMT", "LLY", "CAT", "XOM",
        ]

        # Gestion du risque & Pyramiding
        self.tranche_pct = 0.02          # 2% nominal par tranche
        self.max_per_stock_pct = 0.08    # 8% max par action (4 tranches)
        self.max_capital_usage = 0.40    # 40% max global

        self.take_profit_pct = 0.06      # Take-profit Swing à +6%
        self.base_stop_loss_pct = -0.03  # Stop-loss initial à -3% (Palier 1)
        self.min_gain_to_pyramid = 0.01  # +1% de gain minimum pour renforcer

        self.load_state()

    def load_state(self):
        default_state = {
            "last_run": None,
            "trades": [],
            "last_buy_dates": {},
            "day_trades_log": [],
            "cushion_reserve": 0.0,
            "cushion_history": [],
            "market_journal": {
                "signals": [],
                "stats": {"total_5d": 0, "wins_5d": 0},
            },
        }
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    self.trade_history = loaded
                    self.trade_history.setdefault("trades", [])
                    self.trade_history.setdefault("last_buy_dates", {})
                    self.trade_history.setdefault("day_trades_log", [])
                    self.trade_history.setdefault("cushion_reserve", 0.0)
                    self.trade_history.setdefault("cushion_history", [])
                    journal = self.trade_history.setdefault(
                        "market_journal", {"signals": [], "stats": {"total_5d": 0, "wins_5d": 0}}
                    )
                    journal.setdefault("signals", [])
                    journal.setdefault("stats", {"total_5d": 0, "wins_5d": 0})
                    journal["stats"].setdefault("total_5d", 0)
                    journal["stats"].setdefault("wins_5d", 0)
                    return
            except Exception:
                pass
        self.trade_history = default_state

    def save_state(self):
        self.trade_history["last_run"] = datetime.now(timezone.utc).isoformat()
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.trade_history, f, indent=4, ensure_ascii=False)

    # -------------------------------------------------------------------------
    # GESTION DU BUDGET GLISSANT DE 3 DAY-TRADES SUR 5 JOURS OUVRABLES
    # -------------------------------------------------------------------------
    def _market_today_str(self, now_utc: datetime | None = None) -> str:
        ref = now_utc or datetime.now(timezone.utc)
        return ref.astimezone(MARKET_TZ).strftime("%Y-%m-%d")

    def _get_5_business_days_window_start(self, ref_date: date) -> date:
        """Retourne le 1er jour de la fenêtre glissante des 5 derniers jours ouvrables (lun-ven)."""
        cur = ref_date
        bdays_seen = 1 if cur.weekday() < 5 else 0
        while bdays_seen < 5:
            cur -= timedelta(days=1)
            if cur.weekday() < 5:
                bdays_seen += 1
        return cur

    def get_day_trade_budget(self, now_utc: datetime | None = None) -> dict:
        """Calcule le nombre de day-trades utilisés et restants sur 5 jours ouvrables."""
        ref_ny = (now_utc or datetime.now(timezone.utc)).astimezone(MARKET_TZ).date()
        window_start = self._get_5_business_days_window_start(ref_ny)

        valid_entries = []
        for entry in self.trade_history.get("day_trades_log", []):
            d_str = str(entry.get("date", ""))[:10]
            try:
                d_obj = datetime.strptime(d_str, "%Y-%m-%d").date()
            except ValueError:
                continue
            if d_obj >= window_start:
                valid_entries.append(entry)

        used = len(valid_entries)
        remaining = max(0, MAX_DAY_TRADES_5_BDAYS - used)
        return {
            "used": used,
            "remaining": remaining,
            "max": MAX_DAY_TRADES_5_BDAYS,
            "window_start": window_start.isoformat(),
            "entries": valid_entries,
        }

    def _record_day_trade_usage(self, symbol: str, plpc: float, pl_dollars: float, now_utc: datetime | None = None):
        """Enregistre l'utilisation d'un joker day-trade."""
        ref = now_utc or datetime.now(timezone.utc)
        market_day = self._market_today_str(ref)
        self.trade_history.setdefault("day_trades_log", []).append({
            "date": market_day,
            "timestamp_utc": ref.isoformat(),
            "symbol": symbol,
            "realized_plpc": round(plpc * 100.0, 2),
            "realized_pl": round(pl_dollars, 2),
        })
        # Conserve les 30 derniers enregistrements pour audit
        self.trade_history["day_trades_log"] = self.trade_history["day_trades_log"][-30:]

    # -------------------------------------------------------------------------
    # NORMALISATION DU VOLUME INTRAJOURNALIER (RVOL SELON L'HEURE DE SÉANCE)
    # -------------------------------------------------------------------------
    def _get_session_elapsed_fraction(self, now_utc: datetime | None = None) -> float:
        """Retourne la fraction écoulée de la séance régulière US (9h30-16h00 NY, soit 390 min)."""
        now_ny = (now_utc or datetime.now(timezone.utc)).astimezone(MARKET_TZ)
        if now_ny.weekday() >= 5:
            return 1.0

        session_open = now_ny.replace(hour=9, minute=30, second=0, microsecond=0)
        session_close = now_ny.replace(hour=16, minute=0, second=0, microsecond=0)

        if now_ny <= session_open:
            return 0.08  # Plancher de sécurité tout début de séance (~30 min)
        if now_ny >= session_close:
            return 1.0

        elapsed_minutes = (now_ny - session_open).total_seconds() / 60.0
        # Plancher à 30 min (30/390 ≈ 0.077) pour éviter d'exploser le ratio dans les 5 premières minutes
        return min(1.0, max(30.0 / 390.0, elapsed_minutes / 390.0))

    def _compute_normalized_rvol(self, df: pd.DataFrame, now_utc: datetime | None = None) -> tuple[float, bool]:
        """Calcule le volume relatif corrigé si la dernière barre correspond à la séance du jour."""
        if df is None or len(df) < 21:
            return 1.0, False

        # Moyenne des 20 séances COMPLÈTES précédentes (hors bougie en cours du jour)
        completed_vol20 = float(df["Volume"].iloc[-21:-1].mean())
        if completed_vol20 <= 0:
            return 1.0, False

        last_vol = float(df["Volume"].iloc[-1])
        today_ny = self._market_today_str(now_utc)
        last_ts = df["timestamp"].iloc[-1] if "timestamp" in df.columns else None

        is_today_bar = False
        if last_ts is not None:
            try:
                ts_pd = pd.Timestamp(last_ts)
                if ts_pd.tzinfo is None:
                    ts_pd = ts_pd.tz_localize("UTC")
                is_today_bar = (ts_pd.tz_convert(MARKET_TZ).strftime("%Y-%m-%d") == today_ny)
            except Exception:
                is_today_bar = False

        if is_today_bar:
            fraction = self._get_session_elapsed_fraction(now_utc)
            expected_vol_now = completed_vol20 * fraction
            rvol = last_vol / expected_vol_now if expected_vol_now > 0 else 1.0
            return float(rvol), True

        return float(last_vol / completed_vol20), False

    def get_dual_accounts_summary(self, total_portfolio: float, current_invested: float) -> dict:
        """Retourne les soldes du compte de trading actif et du coussin 50/50 mis à l'écart."""
        cushion_reserve = max(0.0, float(self.trade_history.get("cushion_reserve", 0.0)))
        active_capital = max(0.0, total_portfolio - cushion_reserve)
        available_to_invest = max(0.0, (active_capital * self.max_capital_usage) - current_invested)
        return {
            "total_portfolio": round(total_portfolio, 2),
            "cushion_reserve": round(cushion_reserve, 2),
            "active_capital": round(active_capital, 2),
            "current_invested": round(current_invested, 2),
            "available_to_invest": round(available_to_invest, 2),
        }

    def print_dual_accounts_summary(self, total_portfolio: float, current_invested: float):
        """Affiche en fin de cycle le compte de trading restant et le coussin 50/50."""
        summary = self.get_dual_accounts_summary(total_portfolio, current_invested)
        dt_budget = self.get_day_trade_budget()
        print("\n🏦 RÉCAPITULATIF DES 2 COMPTES & BUDGET DAY-TRADE (FIN DE CYCLE) :", flush=True)
        print(
            f"   • Compte Trading (capital actif) : {summary['active_capital']:.2f} $ "
            f"(Investi : {summary['current_invested']:.2f} $ | Marge restante sous 40% : {summary['available_to_invest']:.2f} $)",
            flush=True,
        )
        print(
            f"   • Coussin 50/50 (réserve à l'écart) : {summary['cushion_reserve']:.2f} $ "
            f"(Équité totale Alpaca : {summary['total_portfolio']:.2f} $)",
            flush=True,
        )
        print(
            f"   • Jokers Day-Trade (5j ouvrables depuis {dt_budget['window_start']}) : "
            f"{dt_budget['remaining']}/{dt_budget['max']} restant(s) ({dt_budget['used']} utilisé(s))",
            flush=True,
        )

    def is_market_open(self):
        try:
            return bool(self.trading_client.get_clock().is_open)
        except Exception as e:
            print(f"⚠️ Impossible de vérifier l'état du marché: {e}", flush=True)
            return False

    def get_historical_bars(self, symbol: str, calendar_days: int = 120) -> pd.DataFrame:
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=calendar_days)

        request_params = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame.Day,
            start=start_date,
            end=end_date,
            feed=DataFeed.IEX,
        )

        df = self.data_client.get_stock_bars(request_params).df
        if df.empty:
            return pd.DataFrame()

        df = df.reset_index().rename(columns={
            "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
        })
        return df

    def get_market_macro_context(self) -> tuple[str, float]:
        """Évalue la tendance macro (SPY vs SMA20) et la variation intrajournalière de SPY."""
        try:
            spy_df = self.get_historical_bars("SPY", calendar_days=45)
            if len(spy_df) >= 20:
                spy_sma20 = float(spy_df["Close"].rolling(window=20).mean().iloc[-1])
                spy_close = float(spy_df["Close"].iloc[-1])
                spy_open = float(spy_df["Open"].iloc[-1])
                spy_intraday_pct = ((spy_close - spy_open) / spy_open) * 100.0 if spy_open > 0 else 0.0
                diff_pct = ((spy_close - spy_sma20) / spy_sma20) * 100.0
                if spy_close > spy_sma20:
                    return (
                        f"HAUSSIER (SPY à {spy_close:.2f}$, {diff_pct:+.2f}% vs SMA20, séance {spy_intraday_pct:+.2f}%)",
                        spy_intraday_pct,
                    )
                return (
                    f"BAISSIER / PRUDENCE (SPY à {spy_close:.2f}$, {diff_pct:+.2f}% sous SMA20, séance {spy_intraday_pct:+.2f}%)",
                    spy_intraday_pct,
                )
        except Exception as e:
            print(f"⚠️ Impossible de récupérer la tendance SPY : {e}", flush=True)
        return "NEUTRE_BOURSE", 0.0

    def _candle_quality_penalty(self, df: pd.DataFrame) -> tuple[int, str]:
        """Pénalise une forte mèche haute de rejet vendeur sur la dernière séance."""
        if df is None or len(df) < 1:
            return 0, ""
        last = df.iloc[-1]
        high = float(last["High"])
        low = float(last["Low"])
        close_p = float(last["Close"])
        open_p = float(last["Open"])
        total_range = high - low
        if total_range <= 0:
            return 0, ""

        upper_wick = high - max(open_p, close_p)
        upper_wick_ratio = upper_wick / total_range
        if upper_wick_ratio > 0.45 and close_p < open_p:
            return -10, f"Rejet en séance (mèche haute {upper_wick_ratio*100:.0f}%)"
        return 0, ""

    def evaluate_stock_opportunity(self, df, spy_intraday_pct: float = 0.0, now_utc: datetime | None = None):
        """Évalue structure Swing + rythme intrajournalier (RVOL normalisé & force relative vs SPY)."""
        if len(df) < 55:
            return 0, "Données insuffisantes (<55 séances)", {"above_sma20": False, "vol_ratio": 1.0, "intraday_pct": 0.0}

        df = df.copy()
        df["SMA20"] = df["Close"].rolling(window=20).mean()
        df["SMA50"] = df["Close"].rolling(window=50).mean()

        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=14).mean()
        rs = gain / loss.replace(0.0, pd.NA)
        df["RSI"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        last_row = df.iloc[-1]
        prev_row = df.iloc[-2]
        sma50_prev = float(df["SMA50"].iloc[-6]) if len(df) >= 6 and pd.notna(df["SMA50"].iloc[-6]) else float(last_row["SMA50"])

        if pd.isna(last_row["SMA20"]) or pd.isna(last_row["SMA50"]) or float(last_row["SMA50"]) <= 0:
            return 0, "Indicateurs indisponibles", {"above_sma20": False, "vol_ratio": 1.0, "intraday_pct": 0.0}

        close_now = float(last_row["Close"])
        open_now = float(last_row["Open"])
        close_prev = float(prev_row["Close"])
        sma20 = float(last_row["SMA20"])
        sma50 = float(last_row["SMA50"])
        rsi = float(last_row["RSI"])

        vol_ratio, is_intraday_norm = self._compute_normalized_rvol(df, now_utc=now_utc)
        sma50_slope_pct = ((sma50 - sma50_prev) / sma50_prev) * 100.0 if sma50_prev > 0 else 0.0
        intraday_pct = ((close_now - open_now) / open_now) * 100.0 if open_now > 0 else 0.0
        rel_strength_vs_spy = intraday_pct - spy_intraday_pct

        not_dumping = close_now >= close_prev * 0.985
        healthy_volume = vol_ratio >= 0.85

        score = 0
        reasons = []

        if sma20 > sma50 and sma50_slope_pct > -0.30:
            score += 35
            reasons.append(f"Structure haussière (SMA20 > SMA50, pente50 {sma50_slope_pct:+.2f}%)")

        if float(prev_row["Low"]) <= float(prev_row["SMA20"]) * 1.005 and close_now > sma20 and not_dumping:
            score += 35
            reasons.append("Rebond propre sur SMA20")
        elif close_now > sma20 and not_dumping:
            score += 20
            reasons.append("Cours soutenu au-dessus de SMA20")

        if 42.0 <= rsi <= 68.0:
            score += 20
            reasons.append(f"RSI sain ({rsi:.1f})")

        rvol_tag = "RVOL séance" if is_intraday_norm else "Vol"
        if vol_ratio >= 1.35:
            score += 15
            reasons.append(f"Forte accélération {rvol_tag} ({vol_ratio:.1f}x)")
        elif healthy_volume:
            score += 10
            reasons.append(f"{rvol_tag} confirmé ({vol_ratio:.1f}x)")
        else:
            reasons.append(f"{rvol_tag} faible ({vol_ratio:.1f}x)")

        # Détection de leaders intrajournaliers capables de viser +1,20% net
        if intraday_pct >= 0.45 and rel_strength_vs_spy >= 0.70 and close_now > sma20 and vol_ratio >= 1.0:
            score += 10
            reasons.append(f"Leader séance ({intraday_pct:+.2f}%, alpha {rel_strength_vs_spy:+.2f}% vs SPY)")

        if not not_dumping:
            score = max(0, score - 25)
            reasons.append("Repli journalier marqué")

        wick_penalty, wick_reason = self._candle_quality_penalty(df)
        if wick_penalty != 0:
            score = max(0, score + wick_penalty)
            reasons.append(wick_reason)

        metrics = {
            "above_sma20": bool(close_now > sma20),
            "vol_ratio": vol_ratio,
            "intraday_pct": intraday_pct,
        }

        return int(min(100, score)), " | ".join(reasons) if reasons else "Pas de signal", metrics

    def _check_early_risk_exit(self, symbol: str, unrealized_plpc: float, regime_tag: str) -> str | None:
        """Détecte une dégradation technique ou macro sur une position ouverte avant le stop-loss de base."""
        if unrealized_plpc >= 0:
            return None
        try:
            df = self.get_historical_bars(symbol, calendar_days=60)
            if len(df) < 22:
                return None
            sma20 = float(df["Close"].rolling(window=20).mean().iloc[-1])
            last = df.iloc[-1]
            prev = df.iloc[-2]
            close_now = float(last["Close"])
            close_prev = float(prev["Close"])
            vol_ratio, _ = self._compute_normalized_rvol(df)
            _, wick_reason = self._candle_quality_penalty(df)

            cal = self.library.get_early_exit_calibration()
            mult = float(cal.get("multiplier", 1.0))
            req_vol = 1.20 / mult
            req_pl = -0.008 * (1.15 if mult < 1.0 else 1.0)

            if close_now < sma20 * 0.992 and vol_ratio >= req_vol and unrealized_plpc <= req_pl:
                return f"Cassure SMA20 sous RVOL {vol_ratio:.1f}x"

            if regime_tag == "BAISSIER" and close_now < close_prev * 0.985 and unrealized_plpc <= -0.015:
                extra = f" + {wick_reason}" if wick_reason else ""
                return f"Repli baissier SPY + baisse titre{extra}"
        except Exception:
            return None
        return None

    def _check_profit_exhaustion_exit(self, symbol: str, unrealized_plpc: float, regime_tag: str) -> str | None:
        """Encaisse dès +0,55% net en Swing (>= J+1) si essoufflement ou retournement macro."""
        if unrealized_plpc < MIN_NET_PROFIT_EXIT or unrealized_plpc >= 0.015:
            return None
        try:
            df = self.get_historical_bars(symbol, calendar_days=30)
            if df.empty:
                return None
            wick_penalty, wick_reason = self._candle_quality_penalty(df)
            if wick_penalty < 0:
                return f"Essoufflement ({wick_reason})"
            if regime_tag == "BAISSIER":
                return "Sécurisation +0.50% net sous régime SPY baissier"
        except Exception:
            return None
        return None

    def compute_volatility_adjusted_tranche(self, df: pd.DataFrame, active_capital: float):
        """Module la tranche nominale de 2% (sur le capital actif) selon l'ADR% sur 14 jours."""
        base_pct = self.tranche_pct
        if df is None or len(df) < 14:
            return active_capital * base_pct, base_pct * 100, 0.0

        recent = df.tail(14)
        valid = recent[recent["Close"] > 0]
        if valid.empty:
            return active_capital * base_pct, base_pct * 100, 0.0

        adr_pct = float(((valid["High"] - valid["Low"]) / valid["Close"]).mean())
        if adr_pct > 0.035:
            multiplier = 0.75
        elif adr_pct < 0.015:
            multiplier = 1.25
        else:
            multiplier = 1.00

        adj_pct = base_pct * multiplier
        return active_capital * adj_pct, adj_pct * 100, adr_pct * 100

    def _parse_iso_utc(self, iso_str):
        if not iso_str:
            return None
        try:
            dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                return dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None

    def _record_closed_trade(self, symbol: str, reason_tag: str, plpc: float, pl_dollars: float) -> float:
        """Enregistre la clôture et prélève 50% des bénéfices nets dans le coussin 50/50."""
        now_iso = datetime.now(timezone.utc).isoformat()
        cushion_added = 0.0

        if pl_dollars > 0:
            cushion_added = round(pl_dollars * CUSHION_SPLIT_RATIO, 2)
            current_cushion = max(0.0, float(self.trade_history.get("cushion_reserve", 0.0)))
            new_cushion = round(current_cushion + cushion_added, 2)
            self.trade_history["cushion_reserve"] = new_cushion
            self.trade_history.setdefault("cushion_history", []).append({
                "date": now_iso,
                "symbol": symbol,
                "reason": reason_tag,
                "trade_profit": round(pl_dollars, 2),
                "cushion_added": cushion_added,
                "cushion_total": new_cushion,
            })

        self.trade_history.setdefault("trades", []).append({
            "date": now_iso,
            "type": "CLÔTURE",
            "reason": reason_tag,
            "symbol": symbol,
            "realized_plpc": round(plpc * 100, 2),
            "realized_pl": round(pl_dollars, 2),
            "cushion_added": cushion_added,
        })
        self.library.record_closed_trade(symbol, plpc, pl_dollars, reason_tag=reason_tag)
        tag = "gagnante" if plpc > 0 else "perdante"
        cushion_note = f" (Coussin 50/50 +{cushion_added:.2f}$)" if cushion_added > 0 else ""
        self.memory.add_lesson(
            f"Clôture {tag} ({reason_tag}) à {plpc*100:+.2f}% ({pl_dollars:+.2f}$){cushion_note}.",
            symbol=symbol,
            pnl_pct=plpc * 100.0,
        )
        return cushion_added

    def _stats_for_closed_trades(self, closed_trades: list) -> dict:
        """Calcule les statistiques clés pour une liste donnée de trades clôturés."""
        n = len(closed_trades)
        if n == 0:
            return {"count": 0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "expectancy": 0.0}

        wins = [float(t["realized_plpc"]) for t in closed_trades if float(t["realized_plpc"]) > 0]
        losses = [abs(float(t["realized_plpc"])) for t in closed_trades if float(t["realized_plpc"]) <= 0]

        p_win = len(wins) / n
        p_loss = len(losses) / n
        avg_win = sum(wins) / len(wins) if wins else 0.0
        avg_loss = sum(losses) / len(losses) if losses else 0.0
        expectancy = (p_win * avg_win) - (p_loss * avg_loss)

        return {
            "count": n,
            "win_rate": round(p_win * 100, 1),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "expectancy": round(expectancy, 2),
        }

    def compute_expectancy_stats(self) -> dict:
        """Calcule l'espérance globale ainsi que la comparaison par motif de sortie."""
        closed = [
            t for t in self.trade_history.get("trades", [])
            if t.get("type") == "CLÔTURE" and isinstance(t.get("realized_plpc"), (int, float))
        ]
        stats = self._stats_for_closed_trades(closed)

        early_trades = [t for t in closed if t.get("reason") == "SORTIE-ANTICIPÉE"]
        sl_trades = [t for t in closed if t.get("reason") == "STOP-LOSS"]
        be_trades = [t for t in closed if t.get("reason") == "BREAK-EVEN"]
        tp_trades = [t for t in closed if t.get("reason") == "TAKE-PROFIT"]
        dt_trades = [t for t in closed if t.get("reason") == "DAY-TRADE-PROFIT"]
        locked_trades = [t for t in closed if t.get("reason") in ("PROFIT-LOCK", "GAIN-PROTÉGÉ")]

        stats["by_reason"] = {
            "early_exit": self._stats_for_closed_trades(early_trades),
            "stop_loss": self._stats_for_closed_trades(sl_trades),
            "break_even": self._stats_for_closed_trades(be_trades),
            "take_profit": self._stats_for_closed_trades(tp_trades),
            "day_trade_profit": self._stats_for_closed_trades(dt_trades),
            "profit_lock": self._stats_for_closed_trades(locked_trades),
        }
        return stats

    def check_sector_concentration(self, symbol: str, positions_map: dict, is_pyramid: bool) -> tuple[bool, str]:
        """Limite l'exposition simultanée à un même secteur pour éviter les paris corrélés."""
        sector = SECTOR_MAP.get(symbol, "AUTRE")
        same_sector_count = 0
        for held_sym in positions_map.keys():
            if held_sym == symbol and is_pyramid:
                continue
            if SECTOR_MAP.get(held_sym, "AUTRE") == sector:
                same_sector_count += 1

        if same_sector_count >= MAX_POSITIONS_PER_SECTOR:
            return False, f"Concentration sectorielle sur {sector} ({same_sector_count}/{MAX_POSITIONS_PER_SECTOR} titres déjà ouverts)."
        return True, "Secteur sain"

    def can_open_stock_trade(self, candidate: dict, now_utc: datetime, exp_stats: dict, positions_map: dict) -> tuple[bool, str]:
        """Garde-fous Trader Pro adaptés au swing/intraday actions."""
        symbol = candidate["symbol"]
        is_pyramid = bool(candidate.get("is_pyramid"))
        score = int(candidate["score"])

        sector_ok, sector_msg = self.check_sector_concentration(symbol, positions_map, is_pyramid)
        if not sector_ok:
            return False, sector_msg

        closed_trades = [
            t for t in self.trade_history.get("trades", [])
            if t.get("type") == "CLÔTURE" and isinstance(t.get("realized_plpc"), (int, float))
        ]

        if not is_pyramid:
            cutoff_5d = now_utc - timedelta(days=5)
            recent_losses_5d = 0
            for t in closed_trades:
                dt = self._parse_iso_utc(t.get("date"))
                if float(t.get("realized_plpc", 0.0)) < 0 and dt and dt >= cutoff_5d:
                    recent_losses_5d += 1
            if recent_losses_5d >= MAX_LOSSES_IN_5_DAYS:
                return False, f"Pause nouvelles entrées : {recent_losses_5d} clôture(s) perdante(s) en 5j."

        cooldown_cutoff = now_utc - timedelta(days=COOLDOWN_DAYS_AFTER_LOSS)
        for t in reversed(closed_trades):
            if t.get("symbol") != symbol:
                continue
            if float(t.get("realized_plpc", 0.0)) < 0:
                dt = self._parse_iso_utc(t.get("date"))
                if dt and dt >= cooldown_cutoff:
                    days_left = max(0.1, (dt + timedelta(days=COOLDOWN_DAYS_AFTER_LOSS) - now_utc).total_seconds() / 86400.0)
                    return False, f"Cooldown actif sur {symbol} après perte ({t.get('realized_plpc'):+.2f}%) — ~{days_left:.1f}j restants."
            break

        if not is_pyramid and exp_stats.get("count", 0) >= 4 and exp_stats.get("expectancy", 0.0) < -1.0 and score < 85:
            return False, f"Espérance historique négative ({exp_stats['expectancy']:+.2f}%) et score {score} < 85."

        return True, "Validé"

    def _record_and_evaluate_observations(self, snapshots: list, today_str: str):
        """Enregistre les signaux >= seuil sur les 30 actions et évalue ceux d'au moins 7 jours calendaires (~5 séances)."""
        journal = self.trade_history.setdefault("market_journal", {"signals": [], "stats": {"total_5d": 0, "wins_5d": 0}})
        signals = journal.setdefault("signals", [])
        stats = journal.setdefault("stats", {"total_5d": 0, "wins_5d": 0})
        price_map = {item["symbol"]: item["price"] for item in snapshots}
        today_date = datetime.strptime(today_str, "%Y-%m-%d").date()

        for obs in signals:
            if not obs.get("evaluated_5d") and obs["symbol"] in price_map:
                try:
                    obs_date = datetime.strptime(obs["date"][:10], "%Y-%m-%d").date()
                except ValueError:
                    continue
                if (today_date - obs_date).days >= 7 and obs["price"] > 0:
                    exit_ref = price_map[obs["symbol"]]
                    ret_pct = ((exit_ref - obs["price"]) / obs["price"]) * 100.0
                    obs["evaluated_5d"] = True
                    obs["return_5d_pct"] = round(ret_pct, 2)
                    stats["total_5d"] += 1
                    if ret_pct > 0:
                        stats["wins_5d"] += 1

        for item in snapshots:
            if item["score"] >= MIN_NEW_ENTRY_SCORE:
                already_logged_today = any(
                    s["symbol"] == item["symbol"] and s["date"][:10] == today_str for s in signals
                )
                if not already_logged_today:
                    signals.append({
                        "date": today_str,
                        "symbol": item["symbol"],
                        "price": round(item["price"], 2),
                        "score": item["score"],
                        "regime": item["regime"],
                        "evaluated_5d": False,
                    })

        journal["signals"] = signals[-100:]
        self.library.sync_from_journal(signals)

    def _build_market_memory_summary(self, snapshots: list, target_symbol: str | None = None, regime_tag: str = "NEUTRE") -> str:
        """Construit un résumé statistique sobre des 30 actions, de la mémoire et de la bibliothèque pour le comité IA."""
        evaluated_count = sum(1 for s in snapshots if s.get("analyzed"))
        above_sma20_count = sum(1 for s in snapshots if s.get("above_sma20"))
        breadth_pct = (above_sma20_count / evaluated_count * 100.0) if evaluated_count > 0 else 0.0

        stats = self.trade_history.get("market_journal", {}).get("stats", {})
        total_5d = stats.get("total_5d", 0)
        wins_5d = stats.get("wins_5d", 0)

        if total_5d >= 10:
            win_rate = (wins_5d / total_5d) * 100.0
            perf_str = f"Taux rebonds positifs ~5j: {win_rate:.1f}% ({wins_5d}/{total_5d})"
        else:
            perf_str = f"Historique signaux ~5j en cours ({total_5d}/10 évalués)"

        exp_stats = self.compute_expectancy_stats()
        by_reason = exp_stats.get("by_reason", {})
        early_s = by_reason.get("early_exit", {})
        sl_s = by_reason.get("stop_loss", {})
        detail_sorties = ""
        if early_s.get("count", 0) > 0 or sl_s.get("count", 0) > 0:
            detail_sorties = (
                f" [Sortie anticipée ({early_s.get('count', 0)}): perte moy. -{early_s.get('avg_loss', 0.0):.2f}%, "
                f"esp. {early_s.get('expectancy', 0.0):+.2f}% | "
                f"Stop-Loss ({sl_s.get('count', 0)}): perte moy. -{sl_s.get('avg_loss', 0.0):.2f}%, "
                f"esp. {sl_s.get('expectancy', 0.0):+.2f}%]"
            )
        exp_str = (
            f"Espérance trades clôturés ({exp_stats['count']}): {exp_stats['expectancy']:+.2f}% "
            f"(Win {exp_stats['win_rate']:.1f}%, Gain moy. +{exp_stats['avg_win']:.2f}%, Perte moy. -{exp_stats['avg_loss']:.2f}%){detail_sorties}"
            if exp_stats["count"] > 0 else "Espérance trades clôturés: aucun trade fermé"
        )

        dt_budget = self.get_day_trade_budget()
        dt_txt = f"Budget Day-Trades (5j ouvrables): {dt_budget['remaining']}/{dt_budget['max']} dispo"

        lib_txt = self.library.get_summary_for_committee(target_symbol, regime_tag) if target_symbol else ""
        wk_txt = self.library.get_weekly_playbook_summary()
        mem_txt = self.memory.get_recent_lessons_summary(limit=3)

        extra = " | ".join(p for p in (dt_txt, lib_txt, wk_txt, mem_txt) if p)
        return (
            f"Largeur univers ({above_sma20_count}/{evaluated_count} titres > SMA20: {breadth_pct:.1f}%) | "
            f"{perf_str} | {exp_str}"
            f"{' | ' + extra if extra else ''}. "
            f"Vérifier corrélation sectorielle, RVOL séance et absence d'Earnings sous 48h."
        )

    def _cancel_open_orders_for_symbol(self, symbol: str):
        """Annule les ordres Stop/Trailing liés avant de clôturer ou d'ajuster une position."""
        orders = self.trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol]))
        for order in orders:
            try:
                self.trading_client.cancel_order_by_id(order.id)
            except Exception:
                pass

    def manage_open_positions(self, open_positions, active_capital, regime_tag="NEUTRE", now_utc: datetime | None = None):
        """Gère les sorties Swing (+0,55% net) ET les prises de profit intrajournalières (+1,35% / +1,20% net) sous budget 3/5j."""
        if not open_positions:
            return 0

        ref_now = now_utc or datetime.now(timezone.utc)
        today_ny_str = self._market_today_str(ref_now)
        dt_budget = self.get_day_trade_budget(ref_now)

        print(
            f"\n📋 Suivi des {len(open_positions)} position(s) ouverte(s) "
            f"(Jokers Day-Trade : {dt_budget['remaining']}/{dt_budget['max']} dispo) :",
            flush=True,
        )
        closed_count = 0

        for pos in open_positions:
            symbol = pos.symbol
            unrealized_plpc = float(pos.unrealized_plpc)
            unrealized_pl = float(pos.unrealized_pl)
            market_value = float(pos.market_value)
            weight_pct = (market_value / active_capital) * 100.0 if active_capital > 0 else 0.0
            tranches_est = max(1, round(weight_pct / (self.tranche_pct * 100.0)))

            if tranches_est >= 3:
                dynamic_sl = 0.00
            elif tranches_est == 2:
                dynamic_sl = -0.01
            else:
                dynamic_sl = self.base_stop_loss_pct

            last_buy_date = self.trade_history.get("last_buy_dates", {}).get(symbol)
            is_same_day = (last_buy_date == today_ny_str)

            # Rafraîchit le budget à chaque position au cas où un joker vient d'être utilisé dans cette boucle
            dt_budget = self.get_day_trade_budget(ref_now)
            remaining_jokers = dt_budget["remaining"]

            if is_same_day:
                intraday_target = (
                    INTRADAY_TAKE_PROFIT_LAST_JOKER if remaining_jokers == 1 else INTRADAY_TAKE_PROFIT_NORMAL
                )
                target_txt = (
                    f"Cible Day-Trade +{intraday_target*100:.2f}% ({remaining_jokers}/3 jokers)"
                    if remaining_jokers > 0
                    else "Mode Swing forcé (0/3 jokers restants)"
                )
                print(
                    f"   • {symbol:6} | Palier {tranches_est}/4 ({weight_pct:4.1f}%) | "
                    f"P&L: {unrealized_plpc*100:+6.2f}% | {target_txt}",
                    flush=True,
                )

                # 1. Prise de profit intrajournalière à >= +1,35% latent (+1,20% net) si budget disponible
                if remaining_jokers > 0 and unrealized_plpc >= intraday_target:
                    used_after = dt_budget["used"] + 1
                    print(
                        f"   ⚡ DAY-TRADE PROFIT sur {symbol} ({unrealized_plpc*100:+.2f}% >= {intraday_target*100:+.2f}%) "
                        f"-> Clôture intrajournalière (Joker {used_after}/{MAX_DAY_TRADES_5_BDAYS}) !",
                        flush=True,
                    )
                    self._cancel_open_orders_for_symbol(symbol)
                    self.trading_client.close_position(symbol)
                    self.trade_history.get("last_buy_dates", {}).pop(symbol, None)
                    self._record_day_trade_usage(symbol, unrealized_plpc, unrealized_pl, now_utc=ref_now)
                    cushion_added = self._record_closed_trade(symbol, "DAY-TRADE-PROFIT", unrealized_plpc, unrealized_pl)
                    cushion_msg = f" | Coussin 50/50: `+{cushion_added:.2f}$`" if cushion_added > 0 else ""
                    send_telegram_alert(
                        f"⚡ *DAY-TRADE PROFIT (+1,20% net visé)* sur `{symbol}` : "
                        f"`{unrealized_plpc*100:+.2f}%` (`{unrealized_pl:+.2f}$`) | "
                        f"Joker `{used_after}/{MAX_DAY_TRADES_5_BDAYS}` (5j ouvrables){cushion_msg}"
                    )
                    closed_count += 1
                    continue

                # 2. Catastrophe extrême (-5%) autorisée même le jour même, sinon maintien Swing jusqu'à demain
                if unrealized_plpc > -0.05:
                    reason_hold = (
                        f"gain {unrealized_plpc*100:+.2f}% < cible intraday +{intraday_target*100:.2f}%"
                        if remaining_jokers > 0
                        else "budget 3/3 day-trades épuisé"
                    )
                    print(
                        f"     ⏳ Position du jour ({today_ny_str}) maintenue en Swing jusqu'à demain ({reason_hold}).",
                        flush=True,
                    )
                    continue

            # --- GESTION SWING (>= J+1, 0 DAY-TRADE CONSOMMÉ) ---
            profit_floor = None
            if not is_same_day:
                if unrealized_plpc >= PROFIT_LOCK_TRIGGER_2:
                    profit_floor = PROFIT_LOCK_FLOOR_2
                elif unrealized_plpc >= PROFIT_LOCK_TRIGGER_1:
                    profit_floor = PROFIT_LOCK_FLOOR_1

            floor_display = f"{profit_floor*100:+.2f}%" if profit_floor is not None else f"{dynamic_sl*100:+.1f}%"
            if not is_same_day:
                print(
                    f"   • {symbol:6} | Palier {tranches_est}/4 ({weight_pct:4.1f}%) | "
                    f"P&L: {unrealized_plpc*100:+6.2f}% | Plancher/SL Swing: {floor_display}",
                    flush=True,
                )

            early_reason = self._check_early_risk_exit(symbol, unrealized_plpc, regime_tag)
            exhaustion_reason = self._check_profit_exhaustion_exit(symbol, unrealized_plpc, regime_tag)

            if unrealized_plpc >= self.take_profit_pct:
                print(f"   🎯 TAKE-PROFIT atteint sur {symbol} ({unrealized_plpc*100:+.2f}%) -> Clôture !", flush=True)
                self._cancel_open_orders_for_symbol(symbol)
                self.trading_client.close_position(symbol)
                self.trade_history.get("last_buy_dates", {}).pop(symbol, None)
                cushion_added = self._record_closed_trade(symbol, "TAKE-PROFIT", unrealized_plpc, unrealized_pl)
                cushion_msg = f" | Coussin 50/50: `+{cushion_added:.2f}$`" if cushion_added > 0 else ""
                send_telegram_alert(
                    f"🎯 *TAKE-PROFIT* sur `{symbol}` : `{unrealized_plpc*100:+.2f}%` (`{unrealized_pl:+.2f}$`){cushion_msg}"
                )
                closed_count += 1

            elif profit_floor is not None and unrealized_plpc <= profit_floor:
                print(f"   🔒 PROFIT-LOCK atteint sur {symbol} ({unrealized_plpc*100:+.2f}% <= {profit_floor*100:+.2f}%) -> Clôture !", flush=True)
                self._cancel_open_orders_for_symbol(symbol)
                self.trading_client.close_position(symbol)
                self.trade_history.get("last_buy_dates", {}).pop(symbol, None)
                cushion_added = self._record_closed_trade(symbol, "PROFIT-LOCK", unrealized_plpc, unrealized_pl)
                cushion_msg = f" | Coussin 50/50: `+{cushion_added:.2f}$`" if cushion_added > 0 else ""
                send_telegram_alert(
                    f"🔒 *PROFIT-LOCK* sur `{symbol}` : `{unrealized_plpc*100:+.2f}%` (`{unrealized_pl:+.2f}$`){cushion_msg}"
                )
                closed_count += 1

            elif exhaustion_reason:
                print(f"   💰 GAIN-PROTÉGÉ sur {symbol} ({unrealized_plpc*100:+.2f}%) : {exhaustion_reason}", flush=True)
                self._cancel_open_orders_for_symbol(symbol)
                self.trading_client.close_position(symbol)
                self.trade_history.get("last_buy_dates", {}).pop(symbol, None)
                cushion_added = self._record_closed_trade(symbol, "GAIN-PROTÉGÉ", unrealized_plpc, unrealized_pl)
                cushion_msg = f" | Coussin 50/50: `+{cushion_added:.2f}$`" if cushion_added > 0 else ""
                send_telegram_alert(
                    f"💰 *GAIN-PROTÉGÉ* sur `{symbol}` : `{unrealized_plpc*100:+.2f}%` (`{unrealized_pl:+.2f}$`) — {exhaustion_reason}{cushion_msg}"
                )
                closed_count += 1

            elif unrealized_plpc <= dynamic_sl:
                sl_type = "BREAK-EVEN" if dynamic_sl == 0.0 else "STOP-LOSS"
                print(f"   🛑 {sl_type} atteint sur {symbol} ({unrealized_plpc*100:+.2f}%) -> Clôture !", flush=True)
                self._cancel_open_orders_for_symbol(symbol)
                self.trading_client.close_position(symbol)
                self.trade_history.get("last_buy_dates", {}).pop(symbol, None)
                cushion_added = self._record_closed_trade(symbol, sl_type, unrealized_plpc, unrealized_pl)
                cushion_msg = f" | Coussin 50/50: `+{cushion_added:.2f}$`" if cushion_added > 0 else ""
                send_telegram_alert(
                    f"🛑 *{sl_type}* sur `{symbol}` (Palier {tranches_est}/4) : `{unrealized_plpc*100:+.2f}%` (`{unrealized_pl:+.2f}$`){cushion_msg}"
                )
                closed_count += 1

            elif early_reason:
                print(f"   ⚠️ SORTIE ANTICIPÉE sur {symbol} ({unrealized_plpc*100:+.2f}%) : {early_reason}", flush=True)
                self._cancel_open_orders_for_symbol(symbol)
                self.trading_client.close_position(symbol)
                self.trade_history.get("last_buy_dates", {}).pop(symbol, None)
                cushion_added = self._record_closed_trade(symbol, "SORTIE-ANTICIPÉE", unrealized_plpc, unrealized_pl)
                cushion_msg = f" | Coussin 50/50: `+{cushion_added:.2f}$`" if cushion_added > 0 else ""
                send_telegram_alert(
                    f"⚠️ *SORTIE ANTICIPÉE* sur `{symbol}` : `{unrealized_plpc*100:+.2f}%` (`{unrealized_pl:+.2f}$`) — {early_reason}{cushion_msg}"
                )
                closed_count += 1

        return closed_count

    def run_cycle(self):
        now_utc = datetime.now(timezone.utc)
        print(f"[{now_utc.isoformat()}] Lancement du cycle Swing & Sniper Intraday Actions...", flush=True)

        if not self.is_market_open():
            print("💤 Le marché boursier est actuellement FERMÉ. Cycle ignoré.", flush=True)
            return

        account = self.trading_client.get_account()
        total_portfolio = float(account.equity)
        cushion_reserve = max(0.0, float(self.trade_history.get("cushion_reserve", 0.0)))
        active_capital = max(0.0, total_portfolio - cushion_reserve)

        nominal_tranche = active_capital * self.tranche_pct
        max_per_stock_capital = active_capital * self.max_per_stock_pct
        max_exposure_capital = active_capital * self.max_capital_usage

        market_trend, spy_intraday_pct = self.get_market_macro_context()
        regime_tag = "HAUSSIER" if "HAUSSIER" in market_trend else ("BAISSIER" if "BAISSIER" in market_trend else "NEUTRE")
        today_ny_str = self._market_today_str(now_utc)

        open_positions = self.trading_client.get_all_positions()
        if self.manage_open_positions(open_positions, active_capital, regime_tag=regime_tag, now_utc=now_utc) > 0:
            open_positions = self.trading_client.get_all_positions()
            cushion_reserve = max(0.0, float(self.trade_history.get("cushion_reserve", 0.0)))
            active_capital = max(0.0, total_portfolio - cushion_reserve)
            nominal_tranche = active_capital * self.tranche_pct
            max_per_stock_capital = active_capital * self.max_per_stock_pct
            max_exposure_capital = active_capital * self.max_capital_usage

        open_orders = self.trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
        pending_buy_symbols = {o.symbol for o in open_orders if o.side == OrderSide.BUY}

        positions_map = {pos.symbol: pos for pos in open_positions}
        current_invested = sum(float(pos.market_value) for pos in open_positions)
        current_exposure_pct = (current_invested / active_capital) * 100.0 if active_capital > 0 else 0.0
        dt_budget = self.get_day_trade_budget(now_utc)

        exp_stats = self.compute_expectancy_stats()
        print(
            f"\n💰 Compte Trading (actif) : {active_capital:.2f} $ | Coussin 50/50 : {cushion_reserve:.2f} $ "
            f"(Équité Alpaca : {total_portfolio:.2f} $)",
            flush=True,
        )
        print(f"💵 Tranche nominale (2% actif) : {nominal_tranche:.2f} $", flush=True)
        print(f"📊 Exposition globale : {current_invested:.2f} $ ({current_exposure_pct:.1f}% / 40.0% max)", flush=True)
        print(
            f"⚡ Budget Day-Trades (5j ouvrables) : {dt_budget['remaining']}/{dt_budget['max']} dispo "
            f"(cible intraday : +{(INTRADAY_TAKE_PROFIT_LAST_JOKER if dt_budget['remaining'] == 1 else INTRADAY_TAKE_PROFIT_NORMAL)*100:.2f}%)",
            flush=True,
        )
        print(f"🌍 Météo Marché : {market_trend}", flush=True)
        if exp_stats["count"] > 0:
            print(
                f"📈 Espérance réelle ({exp_stats['count']} clôtures) : {exp_stats['expectancy']:+.2f}% "
                f"| Win rate : {exp_stats['win_rate']:.1f}% | Gain moy. : +{exp_stats['avg_win']:.2f}% | Perte moy. : -{exp_stats['avg_loss']:.2f}%",
                flush=True,
            )

        candidates = []
        snapshots = []
        print(f"\n🔍 Scan des {len(self.symbols)} actions de la watchlist (RVOL séance normalisé)...", flush=True)

        for symbol in self.symbols:
            try:
                df = self.get_historical_bars(symbol, calendar_days=120)
                if df.empty:
                    continue

                current_price = float(df["Close"].iloc[-1])
                score, reason, metrics = self.evaluate_stock_opportunity(
                    df, spy_intraday_pct=spy_intraday_pct, now_utc=now_utc
                )
                tranche_capital, adj_pct, adr_pct = self.compute_volatility_adjusted_tranche(df, active_capital)

                snapshots.append({
                    "symbol": symbol,
                    "price": current_price,
                    "score": score,
                    "regime": regime_tag,
                    "analyzed": len(df) >= 55,
                    "above_sma20": metrics["above_sma20"],
                })

                if symbol in pending_buy_symbols:
                    print(f"   • {symbol:10} | Ordre d'achat déjà en attente chez Alpaca - Ignoré", flush=True)
                    continue

                existing_pos = positions_map.get(symbol)
                current_stock_value = float(existing_pos.market_value) if existing_pos else 0.0
                current_stock_pct = (current_stock_value / active_capital) * 100.0 if active_capital > 0 else 0.0

                if not existing_pos:
                    print(f"   • {symbol:10} | Prix: {current_price:8.2f}$ | ADR14: {adr_pct:4.1f}% ({adj_pct:4.1f}%) | Score: {score:3}/100 | {reason}", flush=True)
                    if score >= MIN_NEW_ENTRY_SCORE and (current_stock_value + tranche_capital) <= (max_per_stock_capital * 1.05):
                        candidates.append({
                            "symbol": symbol,
                            "price": current_price,
                            "score": score,
                            "tranche_capital": tranche_capital,
                            "adj_pct": adj_pct,
                            "reason": f"[Entrée 1/4 - {adj_pct:.1f}%] {reason}",
                            "is_pyramid": False,
                            "tranche_num": 1,
                        })
                else:
                    unrealized_plpc = float(existing_pos.unrealized_plpc)
                    next_tranche = min(4, round(current_stock_pct / 2.0) + 1)
                    print(
                        f"   • {symbol:10} | Prix: {current_price:8.2f}$ | ADR14: {adr_pct:4.1f}% | "
                        f"Score: {score:3}/100 | En cours ({current_stock_pct:.1f}%, P&L: {unrealized_plpc*100:+.1f}%)",
                        flush=True,
                    )

                    if (current_stock_value + tranche_capital) <= (max_per_stock_capital * 1.05):
                        if score >= MIN_PYRAMID_SCORE and unrealized_plpc >= self.min_gain_to_pyramid:
                            candidates.append({
                                "symbol": symbol,
                                "price": current_price,
                                "score": min(100, score + 5),
                                "tranche_capital": tranche_capital,
                                "adj_pct": adj_pct,
                                "reason": f"[Renforcement {next_tranche}/4 -> +{adj_pct:.1f}%] P&L {unrealized_plpc*100:+.1f}% | {reason}",
                                "is_pyramid": True,
                                "tranche_num": next_tranche,
                            })
            except Exception as e:
                print(f"   ⚠️ Erreur d'analyse sur {symbol}: {e}", flush=True)

        self._record_and_evaluate_observations(snapshots, today_ny_str)

        if candidates:
            candidates.sort(key=lambda x: x["score"], reverse=True)

            best_choice = None
            for cand in candidates:
                allowed, block_reason = self.can_open_stock_trade(cand, now_utc, exp_stats, positions_map)
                if not allowed:
                    print(f"🛡️ [Filtre Pro Actions] {cand['symbol']} ignoré : {block_reason}", flush=True)
                    continue

                lib_eval = self.library.evaluate_candidate(
                    symbol=cand["symbol"],
                    base_score=cand["score"],
                    regime=regime_tag,
                    is_pyramid=bool(cand.get("is_pyramid")),
                )
                if lib_eval["veto"]:
                    print(f"📚 [Bibliothèque] {cand['symbol']} refusé : {lib_eval['summary']}", flush=True)
                    continue

                cand["score"] = lib_eval["adjusted_score"]
                cand["reason"] = f"{cand['reason']} | Biblio ({lib_eval['delta']:+d}): {lib_eval['summary']}"
                best_choice = cand
                break

            if not best_choice:
                print("😴 Aucun candidat ne passe les garde-fous pro actions et la bibliothèque (mode flat / maintien).", flush=True)
                self.library.generate_weekly_playbook_if_due(
                    now_utc,
                    exp_stats,
                    self.get_dual_accounts_summary(total_portfolio, current_invested),
                    self.memory.get_recent_lessons_summary(limit=3),
                )
                self.print_dual_accounts_summary(total_portfolio, current_invested)
                self.save_state()
                return

            chosen_tranche = round(float(best_choice["tranche_capital"]), 2)
            if chosen_tranche <= 0 or (current_invested + chosen_tranche) > max_exposure_capital:
                print(f"🛑 Plafond global de 40% atteint ({current_exposure_pct:.1f}%) ou capital actif insuffisant. Aucun nouvel achat.", flush=True)
                self.library.generate_weekly_playbook_if_due(
                    now_utc,
                    exp_stats,
                    self.get_dual_accounts_summary(total_portfolio, current_invested),
                    self.memory.get_recent_lessons_summary(limit=3),
                )
                self.print_dual_accounts_summary(total_portfolio, current_invested)
                self.save_state()
                return

            clean_symbol = best_choice["symbol"]
            action_label = f"RENFORCEMENT ({best_choice['tranche_num']}/4)" if best_choice["is_pyramid"] else "NOUVELLE ENTRÉE (1/4)"
            enriched_memory = self._build_market_memory_summary(snapshots, target_symbol=clean_symbol, regime_tag=regime_tag)

            print(f"\n🧠 Soumission du dossier {clean_symbol} [{action_label}] au comité multi-IA...", flush=True)
            decision, feedback = ask_dual_ai_decision(
                symbol=clean_symbol,
                price=best_choice["price"],
                score=best_choice["score"],
                reason=best_choice["reason"],
                trend=market_trend,
                recent_history=list(positions_map.keys()),
                memory_summary=enriched_memory,
            )

            if decision != "VALIDÉ":
                print(f"🛡️ Ordre annulé pour {clean_symbol} : {feedback}", flush=True)
                self.library.generate_weekly_playbook_if_due(
                    now_utc,
                    exp_stats,
                    self.get_dual_accounts_summary(total_portfolio, current_invested),
                    self.memory.get_recent_lessons_summary(limit=3),
                )
                self.print_dual_accounts_summary(total_portfolio, current_invested)
                self.save_state()
                return

            order_req = MarketOrderRequest(
                symbol=clean_symbol,
                notional=chosen_tranche,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
            order = self.trading_client.submit_order(order_req)
            self.trade_history.setdefault("last_buy_dates", {})[clean_symbol] = today_ny_str
            self.trade_history.setdefault("trades", []).append({
                "date": now_utc.isoformat(),
                "type": "OUVERTURE",
                "symbol": clean_symbol,
                "notional": chosen_tranche,
                "price": round(float(best_choice["price"]), 2),
                "score": best_choice["score"],
                "order_id": str(getattr(order, "id", "")),
            })
            current_invested += chosen_tranche
            print(f"✅ Ordre d'achat soumis pour {clean_symbol} ({chosen_tranche:.2f}$ — {action_label}).", flush=True)
            send_telegram_alert(
                f"🚀 *ACHAT {action_label}* : `{clean_symbol}` à `{best_choice['price']:.2f}$` "
                f"(`{chosen_tranche:.2f}$`, score `{best_choice['score']}/100`)"
            )
        else:
            print("\n😴 Aucun signal d'entrée ou de renforcement détecté sur ce cycle.", flush=True)

        self.library.generate_weekly_playbook_if_due(
            now_utc,
            exp_stats,
            self.get_dual_accounts_summary(total_portfolio, current_invested),
            self.memory.get_recent_lessons_summary(limit=3),
        )
        self.print_dual_accounts_summary(total_portfolio, current_invested)
        self.save_state()
