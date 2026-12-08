import os

import pandas as pd

from settings import db_connect


def run(work_dir: str) -> None:
    """Öneri modeli için ham veriyi veritabanından çekip CSV olarak yazar."""
    conn = db_connect()
    try:
        # Sorgular
        df_logs = pd.read_sql('SELECT * FROM "UserContentLogs";', conn)
        df_stress = pd.read_sql('SELECT * FROM "StressTestResults";', conn)
        df_contents = pd.read_sql('SELECT * FROM "Contents";', conn)
    finally:
        conn.close()

    df_logs.to_csv(os.path.join(work_dir, "user_content_logs.csv"), index=False)
    df_stress.to_csv(os.path.join(work_dir, "stress_test_results.csv"), index=False)
    df_contents.to_csv(os.path.join(work_dir, "contents.csv"), index=False)

    print(f"Veriler başarıyla çekildi: {len(df_logs)} log, {len(df_stress)} stres sonucu, {len(df_contents)} içerik.")
