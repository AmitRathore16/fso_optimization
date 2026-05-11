import os
import sqlite3
import pandas as pd


class DataManager:
    def __init__(self, db_path: str = "data/attenuation_logs.db"):
        self.db_path = db_path
        self._init_db()

    # ── Setup ────────────────────────────────────────────────────────────────

    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp        DATETIME DEFAULT CURRENT_TIMESTAMP,
                    city             TEXT,
                    condition        TEXT,
                    visibility_km    REAL,
                    attenuation_kruse REAL,
                    attenuation_kim  REAL,
                    temp             REAL,
                    humidity         REAL
                )
            """)
            conn.commit()

    # ── Write ────────────────────────────────────────────────────────────────

    def log_prediction(
        self,
        city: str,
        condition: str,
        visibility: float,
        atten_kruse: float,
        atten_kim: float,
        temp: float,
        humidity: float,
    ):
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """INSERT INTO predictions
                       (city, condition, visibility_km, attenuation_kruse,
                        attenuation_kim, temp, humidity)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (city, condition, visibility, atten_kruse, atten_kim, temp, humidity),
                )
                conn.commit()
        except Exception as e:
            print(f"[DataManager] Error logging: {e}")

    # ── Read ─────────────────────────────────────────────────────────────────

    def get_history(self, city: str = None) -> pd.DataFrame:
        try:
            with sqlite3.connect(self.db_path) as conn:
                query = "SELECT * FROM predictions"
                params = []
                if city:
                    query += " WHERE city = ?"
                    params.append(city)
                return pd.read_sql_query(query, conn, params=params)
        except Exception as e:
            print(f"[DataManager] Error reading history: {e}")
            return pd.DataFrame()

    def export_to_csv(self, city: str = None, filename: str = "data/export.csv") -> str | None:
        df = self.get_history(city)
        if df.empty:
            return None
        df.to_csv(filename, index=False)
        return filename