"""Sentetik kullanıcı verisi üretir ve veritabanına yazar.

Gerçek kullanıcı verisi olmadığı için modelleri eğitip değerlendirebilmek amacıyla
yazıldı. Veri rastgele değil: aşağıdaki davranış varsayımlarına göre üretilir, böylece
modellerin öğrenebileceği örüntüler içerir. Gürültü bilerek eklenir; amaç kusursuz
değil, gerçekçi ve açıklanabilir metrikler.

Varsayımlar (özet):
  * Her kullanıcı bir "persona"ya sahiptir: temel stres seviyesi, aktif olduğu saatler,
    kategori tercihleri ve içeriklerden ne kadar fayda gördüğü buna göre değişir.
  * Gizli (latent) günlük stres = kişisel taban + haftanın günü etkisi + dönemsel
    yoğunluk (örn. sınav haftası) + zamana bağlı gürültü - uygulama kullanımının birikmiş faydası.
  * PSS-10 testi birkaç günde bir çözülür; skor gizli stresin gürültülü bir ölçümüdür (0–40).
  * İçerik seçimi o anki strese, saate ve güne bağlıdır: stres yüksekken nefes ve
    meditasyon, gece uyku içerikleri, hafta sonu oyunlar, mesai saatinde odak içerikleri.
  * İnsanların rutinleri vardır: her kullanıcının günün her dilimi (sabah, gündüz, akşam,
    gece) için bir alışkanlık içeriği olur ve o dilimde çoğu zaman onu açar.
  * Düzenli kullanım stresi zamanla düşürür; fayda, geri bildirim ve süreyle orantılıdır.

Sentetik kullanıcıların e-postaları @synthetic.relaxify ile biter ve tek komutla silinebilir.

Kullanım (repo kökünden):
    python synthetic_data.py                     # varsayılan: 200 kullanıcı, 56 gün, seed 42
    python synthetic_data.py --users 300 --days 84
    python synthetic_data.py --delete            # sadece sentetik veriyi sil
"""
import argparse
import math
import random
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
from psycopg2.extras import execute_values

from settings import db_connect

EMAIL_DOMAIN = "synthetic.relaxify"

# Tüm sentetik hesapların şifresi "Test1234!" (BCrypt hash'i). Sadece geliştirme verisi içindir;
# istenirse bir sentetik kullanıcıyla giriş yapıp tahminleri arayüzden görmek için.
PASSWORD_HASH = "$2a$11$X2VBC97s7nzYF.4aaJs5j.ojTOrOkvb9CfLq1lU9MSOnGTWgq77/O"

# Kullanıcıların yerel saati (Türkiye, UTC+3). Davranış yerel saate göre üretilir, UTC olarak yazılır.
LOCAL_TZ = timezone(timedelta(hours=3))

# Backend'deki ContentCategory enum'u (Domain/Enums/ContentCategory.cs).
CATEGORY_CODE = {"Breathing": 0, "Music": 1, "Meditation": 2, "Game": 3}

# Backend'deki FeedbackType enum'u.
FEEDBACK_RELAXED, FEEDBACK_NEUTRAL, FEEDBACK_STRESSED = 0, 1, 2

# PSS-10 eşikleri ve arayüzün kaydettiği seviye metinleri (stress-test.component.ts).
def stress_level_label(score: int) -> str:
    if score <= 13:
        return "Düşük Stres 😊"
    if score <= 26:
        return "Orta Düzey Stres 😐"
    return "Yüksek Stres 😟"


# ---------------------------------------------------------------------------
# Personalar
# ---------------------------------------------------------------------------
# hours: (merkez saat, ağırlık, standart sapma) — kullanıcının aktif olduğu saatler.
# prefs: kategori tercih çarpanları. responsiveness: içeriklerden görülen fayda çarpanı.
PERSONAS = {
    "busy_professional": dict(
        share=0.30, base_stress=24, weekday_effect=3, weekend_effect=-4, activity=0.55,
        hours=[(12.5, 0.3, 0.8), (21.0, 0.7, 1.3)],
        prefs={"Breathing": 1.4, "Meditation": 1.0, "Music": 1.0, "Game": 0.4},
        responsiveness=1.0, busy_period_boost=4, routine_rate=0.45,
    ),
    "student": dict(
        share=0.25, base_stress=20, weekday_effect=1, weekend_effect=-2, activity=0.45,
        hours=[(16.0, 0.3, 2.0), (23.0, 0.7, 1.3)],
        prefs={"Breathing": 0.6, "Meditation": 0.6, "Music": 1.4, "Game": 1.7},
        responsiveness=0.7, busy_period_boost=7, routine_rate=0.30,  # boost: sınav haftası
    ),
    "morning_meditator": dict(
        share=0.15, base_stress=15, weekday_effect=1, weekend_effect=-1, activity=0.8,
        hours=[(7.0, 0.8, 0.9), (21.5, 0.2, 1.0)],
        prefs={"Breathing": 0.9, "Meditation": 2.2, "Music": 0.6, "Game": 0.2},
        responsiveness=1.3, busy_period_boost=2, routine_rate=0.60,
    ),
    "poor_sleeper": dict(
        share=0.15, base_stress=22, weekday_effect=2, weekend_effect=-1, activity=0.6,
        hours=[(23.5, 0.85, 1.0), (14.0, 0.15, 2.0)],
        prefs={"Breathing": 0.8, "Meditation": 1.3, "Music": 1.6, "Game": 0.3},
        responsiveness=0.9, busy_period_boost=3, routine_rate=0.50,
    ),
    "casual": dict(
        share=0.15, base_stress=17, weekday_effect=1, weekend_effect=-2, activity=0.2,
        hours=[(15.0, 1.0, 4.0)],
        prefs={"Breathing": 0.7, "Meditation": 0.5, "Music": 1.5, "Game": 1.0},
        responsiveness=0.6, busy_period_boost=2, routine_rate=0.20,
    ),
}
# routine_rate: o gün dilimindeki alışkanlık içeriğini açma olasılığı.

# Kategori bazında stres azaltıcı etki (görece). Meditasyon ve nefes daha etkili varsayıldı.
CATEGORY_BENEFIT = {"Breathing": 0.8, "Meditation": 1.0, "Music": 0.5, "Game": 0.3}

# Rastgele (bağlamdan bağımsız) içerik seçme olasılığı: keşif davranışı ve gürültü.
EXPLORATION_RATE = 0.05

# Gün dilimleri ve rutin içeriği belirlerken kullanılan temsili saat.
DAY_SLOTS = {"morning": 8, "day": 14, "evening": 20, "night": 23}


def day_slot(hour: int) -> str:
    if 5 <= hour <= 10:
        return "morning"
    if 11 <= hour <= 17:
        return "day"
    if 18 <= hour <= 21:
        return "evening"
    return "night"

# Birikmiş faydanın günlük sönümü ve stres skoruna etkisi.
BENEFIT_DECAY = 0.85
BENEFIT_TO_STRESS = 1.2


# ---------------------------------------------------------------------------
# Bağlam ve içerik seçimi
# ---------------------------------------------------------------------------
@dataclass
class Context:
    stress: float      # o anki gizli stres (0–40 ölçeğinde)
    hour: int          # yerel saat
    weekday: int       # Pazartesi=0

    @property
    def high(self): return self.stress >= 27

    @property
    def low(self): return self.stress <= 13

    @property
    def night(self): return self.hour >= 22 or self.hour <= 3

    @property
    def morning(self): return 5 <= self.hour <= 10

    @property
    def evening(self): return 18 <= self.hour <= 21

    @property
    def weekend(self): return self.weekday >= 5

    @property
    def work_hours(self): return not self.weekend and 9 <= self.hour <= 17


def category_weights(persona: dict, ctx: Context) -> dict:
    w = dict(persona["prefs"])
    if ctx.high:
        w["Breathing"] *= 2.0; w["Meditation"] *= 1.5; w["Game"] *= 0.6
    elif ctx.low:
        w["Breathing"] *= 0.5; w["Meditation"] *= 0.8; w["Music"] *= 1.3; w["Game"] *= 1.5
    if ctx.night:
        w["Meditation"] *= 1.3; w["Music"] *= 1.3; w["Breathing"] *= 0.8; w["Game"] *= 0.4
    if ctx.weekend:
        w["Game"] *= 1.5
    return w


SLEEP_SOUNDS = {"Yağmur", "Okyanus Dalgaları", "Rüzgâr", "Mırlayan Kedi", "Uçak Kabini"}
FOCUS_SOUNDS = {"Piyano", "Flüt", "Sonsuzluk", "Su Altı"}
NATURE_SOUNDS = {"Kuş Sesleri", "Rüzgâr Çanı", "Karda Yürüyüş", "Kamp Ateşi", "Gök Gürültüsü"}


def item_weight(title: str, ctx: Context) -> float:
    """Bir içeriğin, kendi kategorisi içinde bu bağlamda seçilme ağırlığı."""
    # Nefes egzersizleri
    if title == "Hızlı Sakinleşme": return 3.0 if ctx.high else 0.5
    if title == "4-7-8 Nefesi":     return 3.0 if ctx.night else 0.8
    if title == "Kutu Nefesi":      return 2.5 if ctx.work_hours else 0.8
    if title == "Diyafram Nefesi":  return 1.8 if (ctx.low or ctx.morning) else 1.0
    # Meditasyonlar
    if title == "Uykuya Hazırlık":  return 4.0 if ctx.night else 0.2
    if title == "Nefese Odaklan":   return 2.5 if (ctx.morning or ctx.work_hours) else 0.7
    if title == "Beden Taraması":   return 2.0 if ctx.evening else 1.0
    if title == "Doğada Huzur":     return 2.0 if ctx.weekend else 1.0
    if title == "Kendine Şefkat":   return 2.5 if ctx.high else 0.6
    # Sesler
    if title in SLEEP_SOUNDS:       return 3.0 if ctx.night else 0.6
    if title in FOCUS_SOUNDS:       return 2.5 if ctx.work_hours else 0.8
    if title in NATURE_SOUNDS:      return 2.0 if (ctx.morning or ctx.weekend) else 0.9
    if title == "Müzik Kutusu":     return 1.5 if ctx.low else 0.8
    # Oyunlar
    if title == "Baloncuk Patlatma": return 2.5 if ctx.high else 1.0
    if title == "Zen Garden":        return 2.0 if ctx.evening else 1.0
    if title == "Kum Simülasyonu":   return 1.5 if ctx.low else 1.0
    return 1.0


@dataclass
class ContentItem:
    id: str
    title: str
    category: str
    planned_seconds: int = 0   # nefes egzersizleri için: tur sayısı × tur süresi
    step_count: int = 0        # meditasyon adım sayısı


def load_contents(cur) -> list:
    cur.execute("""
        SELECT c."Id", c."Title", c."Category",
               COALESCE(b."StepCount" * b."Duration", 0),
               COALESCE(jsonb_array_length(m."Steps"::jsonb), 0)
        FROM "Contents" c
        LEFT JOIN "BreathingContents" b ON b."ContentId" = c."Id"
        LEFT JOIN "MeditationContents" m ON m."ContentId" = c."Id"
        WHERE c."IsActive"
    """)
    items = [ContentItem(str(r[0]), r[1], r[2], int(r[3]), int(r[4])) for r in cur.fetchall()]
    if not items:
        raise SystemExit("Veritabanında aktif içerik yok. Önce backend'i çalıştırıp seed'in tamamlanmasını bekleyin.")
    return items


# ---------------------------------------------------------------------------
# Simülasyon
# ---------------------------------------------------------------------------
@dataclass
class SimUser:
    id: str
    email: str
    persona_name: str
    persona: dict
    base_stress: float
    start_day: int
    end_day: int
    taste: dict                      # içerik başına kişisel zevk çarpanı (gürültü)
    busy_days: set = field(default_factory=set)
    routine: dict = field(default_factory=dict)  # gün dilimi -> alışkanlık içeriği
    rows: dict = field(default_factory=lambda: defaultdict(list))


class Generator:
    def __init__(self, contents: list, n_users: int, n_days: int, seed: int):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.contents = contents
        self.by_category = defaultdict(list)
        for c in contents:
            self.by_category[c.category].append(c)
        self.n_users = n_users
        self.n_days = n_days
        # Son gün bugündür; gelecekte zaman damgası üretilmez.
        self.now_utc = datetime.now(timezone.utc)
        self.first_day = (self.now_utc.astimezone(LOCAL_TZ).date()) - timedelta(days=n_days - 1)

    def new_id(self) -> str:
        return str(uuid.UUID(int=self.rng.getrandbits(128), version=4))

    def local_time(self, day: date, hour: int) -> datetime:
        hour = hour % 24
        # Backend gibi mikrosaniye hassasiyetiyle (DateTime.UtcNow).
        ts = datetime(day.year, day.month, day.day, hour, self.rng.randrange(60),
                      self.rng.randrange(60), self.rng.randrange(1_000_000), tzinfo=LOCAL_TZ)
        return ts.astimezone(timezone.utc)

    def sample_hour(self, persona: dict) -> int:
        centers = persona["hours"]
        center, _, sd = self.rng.choices(centers, weights=[h[1] for h in centers])[0]
        return int(round(self.rng.gauss(center, sd))) % 24

    def weighted_choice(self, items, weights):
        return self.rng.choices(items, weights=weights)[0]

    # --- kullanıcılar ---------------------------------------------------------
    def make_users(self) -> list:
        names = list(PERSONAS)
        shares = [PERSONAS[n]["share"] for n in names]
        users = []
        for i in range(self.n_users):
            pname = self.rng.choices(names, weights=shares)[0]
            persona = PERSONAS[pname]
            start = self.rng.randrange(0, min(14, self.n_days))
            # Ara sıra kullananların bir kısmı uygulamayı bırakır.
            end = self.n_days - 1
            if pname == "casual" and self.rng.random() < 0.4:
                end = self.rng.randrange(start, self.n_days)
            busy = set()
            if self.n_days >= 14 and self.rng.random() < 0.6:
                b = self.rng.randrange(0, self.n_days - 7)
                busy = set(range(b, b + 7))
            users.append(SimUser(
                id=self.new_id(), email=f"user{i + 1:03d}@{EMAIL_DOMAIN}", persona_name=pname, persona=persona,
                base_stress=self.rng.gauss(persona["base_stress"], 3.0),
                start_day=start, end_day=end,
                taste={c.id: math.exp(self.rng.gauss(0, 0.4)) for c in self.contents},
                busy_days=busy,
            ))
            u = users[-1]
            for slot, hour in DAY_SLOTS.items():
                ctx = Context(stress=u.base_stress, hour=hour, weekday=2)
                u.routine[slot] = self.choose_content(u, ctx, allow_routine=False, allow_explore=False)
        return users

    # --- bir kullanıcının tüm geçmişi ---------------------------------------
    def simulate_user(self, u: SimUser):
        p = u.persona
        ar_noise, benefit = 0.0, 0.0
        usage = Counter()

        for d in range(u.start_day, u.end_day + 1):
            day = self.first_day + timedelta(days=d)
            weekday = day.weekday()

            ar_noise = 0.6 * ar_noise + self.rng.gauss(0, 2.0)
            latent = (u.base_stress
                      + (p["weekend_effect"] if weekday >= 5 else p["weekday_effect"])
                      + (p["busy_period_boost"] if d in u.busy_days else 0)
                      + ar_noise
                      - BENEFIT_TO_STRESS * benefit)
            latent = min(max(latent, 0.0), 40.0)

            # Stres testi: ilk gün her zaman, sonra birkaç günde bir (stresliyken daha sık).
            test_prob = 0.22 + (0.10 if latent >= 27 else 0.0)
            if d == u.start_day or self.rng.random() < test_prob:
                score = int(round(min(max(self.rng.gauss(latent, 1.5), 0), 40)))
                ts = self.local_time(day, self.sample_hour(p))
                if ts <= self.now_utc:
                    u.rows["stress"].append((self.new_id(), u.id, score, stress_level_label(score), ts))

            # Oturumlar
            activity = p["activity"] * (1.25 if latent >= 27 else 1.0)
            gains = 0.0
            if self.rng.random() < min(activity, 0.95):
                n_sessions = self.rng.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
                for _ in range(n_sessions):
                    hour = self.sample_hour(p)
                    ts = self.local_time(day, hour)
                    if ts > self.now_utc:
                        continue
                    ctx = Context(stress=latent + self.rng.gauss(0, 1.0), hour=hour, weekday=weekday)
                    gains += self.session(u, ctx, ts, usage)

            benefit = BENEFIT_DECAY * benefit + gains

        self.favorites_and_goals(u, usage)

    def choose_content(self, u: SimUser, ctx: Context, allow_routine=True, allow_explore=True) -> ContentItem:
        if allow_routine and self.rng.random() < u.persona["routine_rate"]:
            return u.routine[day_slot(ctx.hour)]
        if allow_explore and self.rng.random() < EXPLORATION_RATE:
            return self.rng.choice(self.contents)
        cw = category_weights(u.persona, ctx)
        cats = [c for c in cw if self.by_category.get(c)]
        category = self.weighted_choice(cats, [cw[c] for c in cats])
        items = self.by_category[category]
        return self.weighted_choice(items, [item_weight(i.title, ctx) * u.taste[i.id] for i in items])

    def duration_for(self, item: ContentItem, ctx: Context) -> int:
        if item.category == "Breathing":
            planned = item.planned_seconds or 120
            frac = 1.0 if self.rng.random() < 0.75 else self.rng.uniform(0.3, 0.9)
            return max(15, int(planned * frac + self.rng.gauss(0, 5)))
        if item.category == "Meditation":
            mean = 600 * (1.3 if ctx.night else 1.0)
            return int(min(max(self.rng.gauss(mean, 150), 120), 1500))
        if item.category == "Music":
            mean = 1500 if ctx.night else 600
            return int(min(max(self.rng.lognormvariate(math.log(mean), 0.5), 60), 3600))
        # Game: sakin ve hafta sonu günlerinde daha uzun oynanır.
        mean = 300 * (1.4 if (ctx.low or ctx.weekend) else 1.0)
        return int(min(max(self.rng.lognormvariate(math.log(mean), 0.5), 30), 1500))

    def session(self, u: SimUser, ctx: Context, ts: datetime, usage: Counter) -> float:
        item = self.choose_content(u, ctx)
        duration = self.duration_for(item, ctx)
        cat_code = CATEGORY_CODE[item.category]
        usage[item.id] += 1
        u.rows["logs"].append((self.new_id(), u.id, item.id, cat_code, duration, ts))

        # Geri bildirim: bağlama uygun içerik ve fayda görmeye yatkın kullanıcı daha çok rahatlar.
        fit = math.log(item_weight(item.title, ctx))
        p_relaxed = 0.45 + 0.12 * fit + 0.15 * (u.persona["responsiveness"] - 1) - 0.01 * (ctx.stress - 20)
        p_relaxed = min(max(p_relaxed, 0.1), 0.9)
        p_stressed = min(0.05 + 0.12 * ctx.stress / 40, 1 - p_relaxed)
        r = self.rng.random()
        feedback = FEEDBACK_RELAXED if r < p_relaxed else FEEDBACK_STRESSED if r < p_relaxed + p_stressed else FEEDBACK_NEUTRAL
        if self.rng.random() < 0.6:  # herkes geri bildirim bırakmaz
            u.rows["feedback"].append((self.new_id(), item.id, cat_code, feedback, duration, ts, u.id))

        if item.category == "Meditation":
            self.meditation_details(u, item, ctx, duration, ts)

        # Bu oturumun birikmiş stres faydasına katkısı.
        feedback_factor = {FEEDBACK_RELAXED: 1.3, FEEDBACK_NEUTRAL: 1.0, FEEDBACK_STRESSED: 0.3}[feedback]
        typical = {"Breathing": 180, "Meditation": 600, "Music": 600, "Game": 300}[item.category]
        return (0.6 * CATEGORY_BENEFIT[item.category] * u.persona["responsiveness"]
                * feedback_factor * min(duration / typical, 1.5))

    def meditation_details(self, u: SimUser, item: ContentItem, ctx: Context, duration: int, ts: datetime):
        steps = item.step_count or 4
        parts = self.np_rng.dirichlet(np.full(steps, 4.0)) * duration
        for i, sec in enumerate(parts):
            u.rows["steps"].append((self.new_id(), u.id, item.id, i, int(round(sec)), ts))
        # Odak kaybı: stres yüksekken ve gece daha fazla.
        rate = self.rng.gauss(0.08 + 0.006 * (ctx.stress - 20) + (0.05 if ctx.night else 0), 0.04)
        rate = round(min(max(rate, 0.0), 0.6), 2)
        u.rows["focus"].append((self.new_id(), u.id, item.id, int(rate * duration), rate, ts))

    def favorites_and_goals(self, u: SimUser, usage: Counter):
        created = self.local_time(self.first_day + timedelta(days=u.end_day), 12)
        created = min(created, self.now_utc)
        for content_id, count in usage.most_common(3):
            if count >= 3 and self.rng.random() < 0.6:
                u.rows["favorites"].append((self.new_id(), u.id, content_id, created))
        if usage and self.rng.random() < 0.4:
            by_cat = Counter()
            for c in self.contents:
                by_cat[c.category] += usage[c.id]
            main_cat = by_cat.most_common(1)[0][0]
            target_days = self.rng.choice([3, 4, 5, 7])
            min_daily = self.rng.choice([5, 10, 15])
            start_ts = self.local_time(self.first_day + timedelta(days=u.start_day), 10)
            u.rows["goals"].append((self.new_id(), u.id, CATEGORY_CODE[main_cat], target_days,
                                    target_days * min_daily, start_ts, min_daily))

    def run(self) -> list:
        users = self.make_users()
        for u in users:
            self.simulate_user(u)
        return users


# ---------------------------------------------------------------------------
# Veritabanı
# ---------------------------------------------------------------------------
USER_TABLES = ["ContentFeedbackLogs", "MeditationFocusLossLogs", "MeditationStepLogs", "StressTestResults",
               "UserAchievements", "UserContentLogs", "UserFavorites", "UserGoals"]


def delete_synthetic(cur) -> int:
    cur.execute('SELECT "Id" FROM "Users" WHERE "Email" LIKE %s', (f"%@{EMAIL_DOMAIN}",))
    ids = [r[0] for r in cur.fetchall()]
    if ids:
        for table in USER_TABLES:
            cur.execute(f'DELETE FROM "{table}" WHERE "UserId" = ANY(%s::uuid[])', (ids,))
        cur.execute('DELETE FROM "Users" WHERE "Id" = ANY(%s::uuid[])', (ids,))
    return len(ids)


INSERTS = {
    "stress":    ('StressTestResults', '"Id","UserId","Score","StressLevel","CreatedAt"'),
    "logs":      ('UserContentLogs', '"Id","UserId","ContentId","Category","DurationInSeconds","CreatedAt"'),
    "feedback":  ('ContentFeedbackLogs', '"Id","ContentId","Category","Feedback","Duration","CreatedAt","UserId"'),
    "steps":     ('MeditationStepLogs', '"Id","UserId","ContentId","StepIndex","DurationInSeconds","CreatedAt"'),
    "focus":     ('MeditationFocusLossLogs', '"Id","UserId","ContentId","FocusLossInSeconds","FocusLossRate","CreatedAt"'),
    "favorites": ('UserFavorites', '"Id","UserId","ContentId","CreatedAt"'),
    "goals":     ('UserGoals', '"Id","UserId","Category","TargetDays","TargetMinutes","CreatedAt","MinimumDailyMinutes"'),
}


def write(cur, gen: Generator, users: list) -> dict:
    user_rows = []
    for u in users:
        created = gen.local_time(gen.first_day + timedelta(days=u.start_day), 9)
        user_rows.append((u.id, "Sentetik", f"{u.persona_name}-{u.email.split('@')[0][4:]}",
                          u.email, PASSWORD_HASH, min(created, gen.now_utc)))
    execute_values(cur, 'INSERT INTO "Users" ("Id","Name","Surname","Email","Password","CreatedAt") VALUES %s',
                   user_rows)
    counts = {"users": len(user_rows)}
    for key, (table, cols) in INSERTS.items():
        rows = [r for u in users for r in u.rows[key]]
        if rows:
            execute_values(cur, f'INSERT INTO "{table}" ({cols}) VALUES %s', rows, page_size=1000)
        counts[key] = len(rows)
    return counts


def print_summary(gen: Generator, users: list, counts: dict):
    print("Yazılan kayıtlar: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print("Persona dağılımı: " + ", ".join(f"{k}={v}" for k, v in Counter(u.persona_name for u in users).items()))

    # Örüntü kontrolü: kullanıcının son test skoruna göre kategori dağılımı.
    title_cat = {c.id: c.category for c in gen.contents}
    bands = defaultdict(Counter)
    for u in users:
        tests = sorted(u.rows["stress"], key=lambda r: r[4])
        for log in u.rows["logs"]:
            prev = [t for t in tests if t[4] <= log[5]]
            if prev:
                s = prev[-1][2]
                band = "düşük (0-13)" if s <= 13 else "orta (14-26)" if s <= 26 else "yüksek (27-40)"
                bands[band][title_cat[log[2]]] += 1
    print("Son stres skoruna göre seçilen kategoriler (%):")
    for band in ["düşük (0-13)", "orta (14-26)", "yüksek (27-40)"]:
        c = bands[band]
        total = sum(c.values()) or 1
        print(f"  {band:15s} n={total:5d}  " + "  ".join(f"{k}={100 * c[k] / total:4.1f}" for k in CATEGORY_CODE))


def main():
    parser = argparse.ArgumentParser(description="Sentetik Relaxify kullanıcı verisi üretir.")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--days", type=int, default=56)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delete", action="store_true", help="Sadece mevcut sentetik veriyi sil.")
    args = parser.parse_args()

    conn = db_connect()
    try:
        with conn, conn.cursor() as cur:
            removed = delete_synthetic(cur)
            if removed:
                print(f"Önceki sentetik veri silindi: {removed} kullanıcı.")
            if args.delete:
                return
            gen = Generator(load_contents(cur), args.users, args.days, args.seed)
            users = gen.run()
            counts = write(cur, gen, users)
        print_summary(gen, users, counts)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
