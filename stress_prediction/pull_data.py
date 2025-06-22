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

# SQL sorguları
query_logs = 'SELECT * FROM "UserContentLogs";'
query_stress = 'SELECT * FROM "StressTestResults";'
query_contents = 'SELECT * FROM "Contents";'

# Verileri oku
df_logs = pd.read_sql(query_logs, conn)
df_stress = pd.read_sql(query_stress, conn)
df_contents = pd.read_sql(query_contents, conn)
conn.close()

# Tarihleri datetime'e çevir
df_logs['CreatedAt'] = pd.to_datetime(df_logs['CreatedAt'])
df_stress['CreatedAt'] = pd.to_datetime(df_stress['CreatedAt'])

# Kategori bilgisi için join
df_logs = df_logs.merge(df_contents[['Id', 'Category']], left_on='ContentId', right_on='Id', suffixes=('', '_content'))
df_logs = df_logs.drop(columns=['Id_content'])
df_logs['CategoryEncoded'] = df_logs['Category'].astype('category').cat.codes

# Kullanıcı bazlı eşleştirme
def get_closest_stress(user_id, log_time):
    user_stress = df_stress[df_stress['UserId'] == user_id]
    before_logs = user_stress[user_stress['CreatedAt'] <= log_time]
    if not before_logs.empty:
        return before_logs.sort_values('CreatedAt').iloc[-1]['Score']
    return None

df_logs['StressScore'] = df_logs.apply(
    lambda row: get_closest_stress(row['UserId'], row['CreatedAt']),
    axis=1
)

def get_previous_stress(user_id, current_time):
    user_stress = df_stress[df_stress['UserId'] == user_id]
    before_logs = user_stress[user_stress['CreatedAt'] < current_time]
    if len(before_logs) >= 2:
        return before_logs.sort_values('CreatedAt').iloc[-2]['Score']
    return None

df_logs['PreviousStressScore'] = df_logs.apply(
    lambda row: get_previous_stress(row['UserId'], row['CreatedAt']),
    axis=1
)
# sessionCountToday
df_logs['Date'] = df_logs['CreatedAt'].dt.date
session_counts = df_logs.groupby(['UserId', 'Date']).size().reset_index(name='sessionCountToday')
df_logs = df_logs.merge(session_counts, on=['UserId', 'Date'], how='left')

# averageDailyStress (son 3 günlük rolling ortalama)
df_stress['Date'] = df_stress['CreatedAt'].dt.date
daily_avg = df_stress.groupby(['UserId', 'Date'])['Score'].mean().reset_index()

daily_avg['averageDailyStress'] = (
    daily_avg.groupby('UserId')['Score']
    .transform(lambda x: x.rolling(window=3, min_periods=1).mean())
)

df_logs = df_logs.merge(daily_avg[['UserId', 'Date', 'averageDailyStress']], on=['UserId', 'Date'], how='left')


# Eksik verileri temizle
df_final = df_logs.dropna(subset=['StressScore', 'PreviousStressScore', 'sessionCountToday', 'averageDailyStress'])

# Gereksiz kolonları at
df_final = df_final[[
    'UserId',
    'CategoryEncoded',
    'DurationInSeconds',
    'CreatedAt',
    'PreviousStressScore',
    'sessionCountToday',
    'averageDailyStress',
    'StressScore'
]]

# CSV olarak kaydet
df_final.to_csv("merged_stress_data.csv", index=False)
print("Stress prediction verisi başarıyla hazırlandı.")
