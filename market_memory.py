# market_memory.py
import os
import json
from datetime import datetime, timezone

MEMORY_FILE = "stock_market_memory.json"

SECTOR_MAP = {
    "AAPL": "TECH", "MSFT": "TECH", "GOOGL": "TECH", "AMZN": "TECH",
    "NVDA": "TECH", "META": "TECH", "TSLA": "TECH", "AMD": "TECH",
    "AVGO": "TECH", "NFLX": "TECH", "SHOP": "TECH", "CRM": "TECH",
    "TD": "FINANCE_CA", "RY": "FINANCE_CA", "BNS": "FINANCE_CA",
    "JPM": "FINANCE_US", "V": "FINANCE_US", "MA": "FINANCE_US",
    "UNH": "SANTE", "LLY": "SANTE",
    "PG": "CONSO_DEF", "KO": "CONSO_DEF", "PEP": "CONSO_DEF", "WMT": "CONSO_DEF", "COST": "CONSO_DEF",
    "HD": "CONSO_DISC", "DIS": "CONSO_DISC",
    "CNI": "INDUST_TRANS", "CAT": "INDUST_TRANS", "XOM": "ENERGIE",
}


class MarketMemoryManager:
    def __init__(self, memory_file: str = MEMORY_FILE, max_lessons: int = 120):
        self.memory_file = memory_file
        self.max_lessons = max_lessons
        self.lessons = []
        self.load_memory()

    def load_memory(self):
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("lessons"), list):
                    self.lessons = data["lessons"][-self.max_lessons :]
                    return
            except Exception:
                pass
        self.lessons = []

    def save_memory(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump({"lessons": self.lessons[-self.max_lessons :]}, f, indent=4, ensure_ascii=False)

    def _infer_signal_type(self, lesson_text: str) -> str:
        low = str(lesson_text).lower()
        if "sma20" in low or "rebond" in low:
            return "SMA20_BOUNCE"
        if "sortie anticip" in low or "cassure" in low:
            return "EARLY_EXIT"
        if "stop-loss" in low or "break-even" in low:
            return "STOP_EXIT"
        if "veto" in low:
            return "AI_VETO"
        return "GENERAL"

    def _infer_high_volume(self, lesson_text: str) -> bool | None:
        low = str(lesson_text).lower()
        if "volume faible" in low or "< 0.8x" in low:
            return False
        if "volume confirm" in low or "volume 1." in low or "volume 2." in low or ">= 0.8x" in low:
            return True
        return None

    def add_lesson(
        self,
        lesson_text: str,
        symbol: str | None = None,
        pnl_pct: float | None = None,
        sector: str | None = None,
        regime: str | None = None,
        signal_type: str | None = None,
        high_volume: bool | None = None,
        kind: str = "TRADE",
    ):
        clean_sym = symbol.upper() if symbol else None
        resolved_sector = sector or (SECTOR_MAP.get(clean_sym, "AUTRE") if clean_sym else None)
        resolved_regime = regime.upper() if regime else None
        resolved_signal = signal_type or self._infer_signal_type(lesson_text)
        resolved_vol = high_volume if high_volume is not None else self._infer_high_volume(lesson_text)

        entry = {
            "date": datetime.now(timezone.utc).isoformat(),
            "symbol": clean_sym,
            "sector": resolved_sector,
            "regime": resolved_regime,
            "signal_type": resolved_signal,
            "high_volume": resolved_vol,
            "kind": kind,
            "pnl_pct": round(float(pnl_pct), 2) if isinstance(pnl_pct, (int, float)) else None,
            "lesson": str(lesson_text),
        }
        self.lessons.append(entry)
        self.lessons = self.lessons[-self.max_lessons :]
        self.save_memory()

    def get_recent_lessons_summary(self, limit: int = 5) -> str:
        if not self.lessons:
            return "Aucune leçon mémoire enregistrée."
        recent = self.lessons[-limit:]
        parts = []
        for item in recent:
            if isinstance(item, dict):
                sym = f"[{item['symbol']}] " if item.get("symbol") else ""
                parts.append(f"{sym}{item.get('lesson', '')}")
            else:
                parts.append(str(item))
        return " | ".join(p for p in parts if p)

    def get_similar_lessons_summary(
        self,
        symbol: str | None = None,
        regime: str | None = None,
        signal_type: str | None = None,
        high_volume: bool | None = None,
        limit: int = 3,
    ) -> str:
        """Retourne les leçons les plus proches du contexte courant (symbole, secteur, régime, signal, volume)."""
        if not self.lessons:
            return ""

        target_sym = symbol.upper() if symbol else None
        target_sector = SECTOR_MAP.get(target_sym, "AUTRE") if target_sym else None
        target_regime = regime.upper() if regime else None
        target_signal = signal_type.upper() if signal_type else None

        scored = []
        total_items = len(self.lessons)
        for idx, item in enumerate(self.lessons):
            if not isinstance(item, dict):
                continue
            score = 0
            item_sym = item.get("symbol")
            item_sector = item.get("sector") or (SECTOR_MAP.get(item_sym, "AUTRE") if item_sym else None)
            item_regime = (item.get("regime") or "").upper()
            item_signal = (item.get("signal_type") or "").upper()
            item_vol = item.get("high_volume")

            if target_sym and item_sym == target_sym:
                score += 5
            if target_sector and item_sector == target_sector:
                score += 2
            if target_regime and item_regime and item_regime in target_regime:
                score += 2
            if target_signal and item_signal and target_signal == item_signal:
                score += 2
            if high_volume is not None and item_vol is not None and item_vol == high_volume:
                score += 2

            # Légère pondération de fraîcheur pour départager les égalités
            recency_bonus = (idx + 1) / max(1, total_items)
            scored.append((score + recency_bonus, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_items = [item for sc, item in scored[:limit] if sc > 0.5]
        if not top_items:
            return self.get_recent_lessons_summary(limit=limit)

        parts = []
        for item in top_items:
            sym = f"[{item['symbol']}] " if item.get("symbol") else ""
            reg = f"({item['regime']}) " if item.get("regime") else ""
            parts.append(f"{sym}{reg}{item.get('lesson', '')}")
        return "Cas similaires : " + " | ".join(parts)
