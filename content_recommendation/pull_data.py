import os
import psycopg2
import pandas as pd
from dotenv import load_dotenv

# Bağlantı bilgileri repo kökündeki .env dosyasından okunur (bkz. .env.example)
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

conn = psycopg2.connect(
    host=os.environ["DB_HOST"],
    database=os.environ["DB_NAME"],
    user=os.environ["DB_USER"],
    password=os.environ["DB_PASSWORD"],
    port=os.environ.get("DB_PORT", 5432)
)

# Sorgular
query_logs = 'SELECT * FROM "UserContentLogs";'
query_stress = 'SELECT * FROM "StressTestResults";'
query_contents = 'SELECT * FROM "Contents";'

# Data çekme
df_logs = pd.read_sql(query_logs, conn)
df_stress = pd.read_sql(query_stress, conn)
df_contents = pd.read_sql(query_contents, conn)

conn.close()

# CSV olarak kaydet (istersen)
df_logs.to_csv("user_content_logs.csv", index=False)
df_stress.to_csv("stress_test_results.csv", index=False)
df_contents.to_csv("contents.csv", index=False)

print("Veriler başarıyla çekildi.")
