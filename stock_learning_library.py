# stock_learning_library.py
import os
import json
from datetime import datetime, timezone, timedelta

LIBRARY_FILE = "stock_learning_library.json"
WEEKLY_PLAYBOOK_FILE = "weekly_playbook.json"


class StockLearningLibrary:
    """
    Bibliothèque d'apprentissage local (0 $ d'API) pour le swing trading actions.
    Consolide les performances par titre, par régime macro (SPY) et par motif de sortie,
    calibre la sortie anticipée et maintient un briefing hebdomadaire.
    """

    def __init__(self, library_file: str = LIBRARY_FILE, playbook_file: str = WEEKLY_PLAYBOOK_FILE):
        self.library_file = library_file
        self.playbook_file = playbook_file
        self.data = self._default_data()
        self.load()

    @staticmethod
    def _default_data() -> dict:
        return {
            "updated_at": None,
            "pairs": {},    # stats par symbole (ex: AAPL, NVDA, TD)
            "regimes": {},  # stats par régime marché (HAUSSIER, BAISSIER, NEUTRE)
            "exits": {},    # stats par motif de clôture (SORTIE-ANTICIPÉE, STOP-LOSS, BREAK-EVEN, TAKE-PROFIT)
        }

    def load(self):
        if os.path.exists(self.library_file):
            try:
                with open(self.library_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    base = self._default_data()
                    if isinstance(loaded.get("pairs"), dict):
                        base["pairs"] = loaded["pairs"]
                    if isinstance(loaded.get("regimes"), dict):
                        base["regimes"] = loaded["regimes"]
                    if isinstance(loaded.get("exits"), dict):
                        base["exits"] = loaded["exits"]
                    base["updated_at"] = loaded.get("updated_at")
                    self.data = base
                    return
            except Exception:
                pass
        self.data = self._default_data()

    def save(self):
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.library_file, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=4, ensure_ascii=False)

    def record_closed_trade(self, symbol: str, plpc: float, pl_dollars: float, reason_tag: str = ""):
        """Met à jour les statistiques historiques d'un titre et d'un motif de sortie à la clôture."""
        pnl_pct = float(plpc) * 100.0
        pnl_usd = float(pl_dollars)
        now_iso = datetime.now(timezone.utc).isoformat()
        reason_key = str(reason_tag or "AUTRE").upper()

        # 1. Stats par titre
        pairs = self.data.setdefault("pairs", {})
        stats = pairs.setdefault(symbol, {
            "closed_trades": 0,
            "wins": 0,
            "losses": 0,
            "total_pl_dollars": 0.0,
            "sum_pl_pct": 0.0,
            "avg_pl_pct": 0.0,
            "last_pl_pct": 0.0,
            "last_reason": "",
            "last_date": None,
        })

        stats["closed_trades"] = int(stats.get("closed_trades", 0)) + 1
        if pnl_pct > 0:
            stats["wins"] = int(stats.get("wins", 0)) + 1
        else:
            stats["losses"] = int(stats.get("losses", 0)) + 1

        stats["total_pl_dollars"] = round(float(stats.get("total_pl_dollars", 0.0)) + pnl_usd, 2)
        stats["sum_pl_pct"] = round(float(stats.get("sum_pl_pct", 0.0)) + pnl_pct, 2)
        stats["avg_pl_pct"] = round(stats["sum_pl_pct"] / max(1, stats["closed_trades"]), 2)
        stats["last_pl_pct"] = round(pnl_pct, 2)
        stats["last_reason"] = reason_key
        stats["last_date"] = now_iso

        # 2. Stats par motif de sortie
        exits = self.data.setdefault("exits", {})
        ex_stats = exits.setdefault(reason_key, {
            "count": 0,
            "wins": 0,
            "losses": 0,
            "sum_pl_pct": 0.0,
            "avg_pl_pct": 0.0,
            "sum_loss_pct": 0.0,
            "avg_loss_pct": 0.0,
            "total_pl_dollars": 0.0,
        })
        ex_stats["count"] = int(ex_stats.get("count", 0)) + 1
        ex_stats["sum_pl_pct"] = round(float(ex_stats.get("sum_pl_pct", 0.0)) + pnl_pct, 2)
        ex_stats["avg_pl_pct"] = round(ex_stats["sum_pl_pct"] / ex_stats["count"], 2)
        ex_stats["total_pl_dollars"] = round(float(ex_stats.get("total_pl_dollars", 0.0)) + pnl_usd, 2)

        if pnl_pct > 0:
            ex_stats["wins"] = int(ex_stats.get("wins", 0)) + 1
        else:
            ex_stats["losses"] = int(ex_stats.get("losses", 0)) + 1
            ex_stats["sum_loss_pct"] = round(float(ex_stats.get("sum_loss_pct", 0.0)) + abs(pnl_pct), 2)
            ex_stats["avg_loss_pct"] = round(ex_stats["sum_loss_pct"] / max(1, ex_stats["losses"]), 2)

        self.save()

    def get_early_exit_calibration(self) -> dict:
        """
        Compare SORTIE-ANTICIPÉE vs STOP-LOSS pour calibrer la prudence de sortie anticipée.
        Retourne un multiplicateur borné [0.85, 1.15] autour de 1.0.
        """
        exits = self.data.get("exits") or {}
        early = exits.get("SORTIE-ANTICIPÉE", {})
        sl = exits.get("STOP-LOSS", {})

        early_n = int(early.get("count", 0))
        sl_n = int(sl.get("count", 0))
        early_loss = float(early.get("avg_loss_pct", 0.0))
        sl_loss = float(sl.get("avg_loss_pct", 3.0))

        if early_n >= 3 and sl_n >= 2:
            if early_loss < sl_loss * 0.75:
                return {
                    "multiplier": 1.10,
                    "note": f"Sortie anticipée efficace (perte moy -{early_loss:.2f}% vs SL -{sl_loss:.2f}%)",
                }
            if early_loss >= sl_loss * 0.95:
                return {
                    "multiplier": 0.88,
                    "note": f"Sortie anticipée peu différenciée du SL (-{early_loss:.2f}% vs -{sl_loss:.2f}%) — filtrage durci",
                }

        return {"multiplier": 1.0, "note": "Calibration sortie anticipée standard"}

    def sync_from_journal(self, signals: list):
        """Reconsolide les statistiques par régime à partir des signaux évalués à ~5 jours."""
        if not isinstance(signals, list):
            return

        evaluated_by_regime: dict[str, list[float]] = {}
        for sig in signals:
            if not isinstance(sig, dict):
                continue
            if not sig.get("evaluated_5d"):
                continue
            ret = sig.get("return_5d_pct")
            if not isinstance(ret, (int, float)):
                continue
            regime = str(sig.get("regime") or "NEUTRE").upper()
            evaluated_by_regime.setdefault(regime, []).append(float(ret))

        regimes_out = {}
        for regime, returns in evaluated_by_regime.items():
            n = len(returns)
            wins = sum(1 for r in returns if r > 0)
            regimes_out[regime] = {
                "signals_5d": n,
                "wins_5d": wins,
                "win_rate_5d_pct": round((wins / n) * 100.0, 1) if n > 0 else 0.0,
                "avg_ret_5d_pct": round(sum(returns) / n, 2) if n > 0 else 0.0,
            }

        self.data["regimes"] = regimes_out
        self.save()

    def evaluate_candidate(self, symbol: str, base_score: int, regime: str, is_pyramid: bool = False) -> dict:
        """
        Ajuste le score ou applique un veto local basé sur la mémoire historique du titre et du régime.
        Borné entre -18 et +8 points pour éviter toute dérive.
        """
        score = int(base_score)
        delta = 0
        veto = False
        notes = []

        reg_key = str(regime or "NEUTRE").upper()
        reg_stats = (self.data.get("regimes") or {}).get(reg_key, {})
        pair_stats = (self.data.get("pairs") or {}).get(symbol, {})

        reg_n = int(reg_stats.get("signals_5d", 0))
        reg_wr = float(reg_stats.get("win_rate_5d_pct", 0.0))
        reg_avg = float(reg_stats.get("avg_ret_5d_pct", 0.0))

        if reg_n >= 10:
            if reg_wr < 42.0 or reg_avg < -0.8:
                delta -= 8
                notes.append(f"régime {reg_key} faible sur 5j (WR {reg_wr:.1f}%, moy {reg_avg:+.2f}%)")
                if not is_pyramid and score < 85:
                    veto = True
            elif reg_wr >= 60.0 and reg_avg > 0.8:
                delta += 4
                notes.append(f"régime {reg_key} porteur sur 5j (WR {reg_wr:.1f}%, moy {reg_avg:+.2f}%)")

        closed_cnt = int(pair_stats.get("closed_trades", 0))
        avg_pl = float(pair_stats.get("avg_pl_pct", 0.0))
        losses = int(pair_stats.get("losses", 0))

        if closed_cnt >= 2:
            if avg_pl < -1.5:
                delta -= 8
                notes.append(f"historique faible sur {symbol} (moy {avg_pl:+.2f}% sur {closed_cnt} trades)")
                if not is_pyramid and losses >= 2 and score < 88:
                    veto = True
            elif avg_pl > 2.0 and losses == 0:
                delta += 4
                notes.append(f"historique solide sur {symbol} (moy {avg_pl:+.2f}%)")

        delta = max(-18, min(8, delta))
        adjusted_score = max(0, min(100, score + delta))

        return {
            "veto": veto,
            "adjusted_score": adjusted_score,
            "delta": delta,
            "summary": "; ".join(notes) if notes else "bibliothèque neutre",
        }

    def get_summary_for_committee(self, symbol: str, regime: str) -> str:
        """Résumé court à injecter dans le prompt du comité IA."""
        reg_key = str(regime or "NEUTRE").upper()
        reg_stats = (self.data.get("regimes") or {}).get(reg_key, {})
        pair_stats = (self.data.get("pairs") or {}).get(symbol, {})
        cal = self.get_early_exit_calibration()

        if pair_stats.get("closed_trades", 0) > 0:
            pair_txt = (
                f"{symbol}: {pair_stats['closed_trades']} trade(s) clos, "
                f"moy {pair_stats['avg_pl_pct']:+.2f}%, cumul {pair_stats['total_pl_dollars']:+.2f}$"
            )
        else:
            pair_txt = f"{symbol}: aucun trade clos en bibliothèque"

        if reg_stats.get("signals_5d", 0) > 0:
            reg_txt = (
                f"Régime {reg_key} (5j, n={reg_stats['signals_5d']}): "
                f"WR {reg_stats['win_rate_5d_pct']:.1f}%, moy {reg_stats['avg_ret_5d_pct']:+.2f}%"
            )
        else:
            reg_txt = f"Régime {reg_key}: collecte 5j en cours"

        return f"Bibliothèque -> {pair_txt} | {reg_txt} | {cal['note']}"

    def get_weekly_playbook_summary(self) -> str:
        """Retourne les 3 règles du briefing hebdomadaire si générées dans les 8 derniers jours."""
        if not os.path.exists(self.playbook_file):
            return ""
        try:
            with open(self.playbook_file, "r", encoding="utf-8") as f:
                pb = json.load(f)
            if not isinstance(pb, dict):
                return ""
            created_str = pb.get("created_at")
            if created_str:
                dt = datetime.fromisoformat(str(created_str).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - dt) > timedelta(days=8):
                    return ""
            rules = pb.get("rules") or []
            if not rules:
                return ""
            return "Briefing hebdo -> " + " / ".join(str(r).strip() for r in rules[:3])
        except Exception:
            return ""

    def generate_weekly_playbook_if_due(self, now_utc: datetime, exp_stats: dict, accounts_summary: dict, lessons_summary: str):
        """
        Génère un briefing hebdomadaire (3 règles) le vendredi après la clôture US (>= 21h UTC),
        en 1 appel Gemini optionnel avec repli local déterministe à 0 $ d'API.
        """
        if now_utc.weekday() != 4 or now_utc.hour < 21:
            return False

        week_tag = now_utc.strftime("%Y-W%W")
        if os.path.exists(self.playbook_file):
            try:
                with open(self.playbook_file, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if isinstance(existing, dict) and existing.get("week_tag") == week_tag:
                    return False
            except Exception:
                pass

        rules = []
        gemini_key = os.getenv("GEMINI_API_KEY")
        if gemini_key:
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(timeout=20000))
                prompt = (
                    "Tu es analyste quantitatif swing trading (US & Canada). "
                    "À partir de ces données, rédige exactement 3 règles d'action courtes (1 ligne chacune, sans numérotation ni puces) :\n"
                    f"- Espérance : {exp_stats.get('expectancy', 0.0):+.2f}%, Win rate : {exp_stats.get('win_rate', 0.0):.1f}%\n"
                    f"- Compte actif : {accounts_summary.get('active_capital', 0.0):.2f}$, Coussin 50/50 : {accounts_summary.get('cushion_reserve', 0.0):.2f}$\n"
                    f"- Leçons récentes : {lessons_summary}"
                )
                resp = client.models.generate_content(model="gemini-3.8-flash", contents=prompt)
                lines = [ln.strip(" -*•\t") for ln in (resp.text or "").splitlines() if ln.strip()]
                rules = lines[:3]
            except Exception:
                rules = []

        if len(rules) < 3:
            fallback_rules = [
                "Exiger un score technique élevé et un volume confirmé avant toute nouvelle entrée.",
                "Protéger les positions gagnantes et couper tôt les cassures de tendance sur volume vendeur.",
                "Respecter les plafonds par secteur et préserver le coussin 50/50 sur les trades gagnants.",
            ]
            rules = (rules + fallback_rules)[:3]

        payload = {
            "week_tag": week_tag,
            "created_at": now_utc.isoformat(),
            "rules": rules,
        }
        with open(self.playbook_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)
        return True
