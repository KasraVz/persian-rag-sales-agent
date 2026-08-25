#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
مشاور فروش گیاه آپارتمانی — پیاده‌سازی مرجع (متن‌باز)
=====================================================
این یک «پیاده‌سازی مرجع» است، نه کار تحویلی به مشتری. هدفش نشان دادن یک استدلال
معماری است که در بیشتر چت‌بات‌های فروش نادیده گرفته می‌شود:

    داده‌ی زنده‌ی کسب‌وکار هرگز نباید داخل Vector Store برود.

    • RAG جواب «چطور و چرا» را می‌دهد        → دانش ثابت، با ذکر منبع
    • ابزار تایپ‌دار دیتابیس جواب «الان چه چیزی هست» → موجودی، قیمت، وضعیت
    • موتور امتیازدهی جواب «کدام برای من مناسب است» → قابل تنظیم و قابل تکرار

قاطی کردن این سه، رایج‌ترین راهی است که چنین سیستمی با اعتماد به نفس کامل
جواب غلط می‌دهد.

هیچ کلید OpenAI لازم ندارد. لایه‌ی تولید متن عمداً جدا نگه داشته شده
(کلاس LanguageLayer) تا در نسخه‌ی کامل جایش مدل زبانی بنشیند. هر چیزی که در این
دمو می‌بینید — بازیابی، Query، امتیازدهی، دروازه‌ی حوزه، تشخیص «نمی‌دانم» — واقعی
و اجراشده است.

اجرا:  python3 plant_advisor_demo.py     سپس  http://localhost:8000
"""

import json
import os
import re
import sqlite3
import unicodedata
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "data", "shop.db")

# آستانه‌ی شباهت. زیر این عدد سیستم اعتراف می‌کند که نمی‌داند.
RAG_MIN_SIMILARITY = 0.12

# آستانه‌ی سخت‌گیرانه‌تر برای «دروازه‌ی حوزه». اگر در جمله نه نام گیاهی هست و نه
# واژه‌ی حوزه، تنها یک شباهت آشکارا قوی اجازه‌ی ورود می‌دهد. تفاوت این دو عدد
# عمدی است: TF-IDF روی واژه‌های پرتکرار فارسی («چقدر»، «می‌شود») به هر جمله‌ای
# یک شباهت کوچک می‌دهد؛ اگر همان عدد کوچک دروازه را باز کند، سؤال «قیمت دلار
# فردا چقدر می‌شود؟» وارد سیستم می‌شود و جواب گیاه می‌گیرد.
RAG_GATE_SIMILARITY = 0.25


# ---------------------------------------------------------------- normalisation
def fa_norm(text: str) -> str:
    """یکسان‌سازی فارسی: ی/ک عربی، اعداد فارسی و عربی، نیم‌فاصله، اعراب."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = re.sub(r"[ً-ْـ]", "", text)
    text = text.replace("‌", " ")
    for fa, en in zip("۰۱۲۳۴۵۶۷۸۹", "0123456789"):
        text = text.replace(fa, en)
    for ar, en in zip("٠١٢٣٤٥٦٧٨٩", "0123456789"):
        text = text.replace(ar, en)
    return re.sub(r"\s+", " ", text).strip()


def toman(n) -> str:
    try:
        return f"{int(n):,}".replace(",", "٬") + " تومان"
    except Exception:
        return "—"


# ---------------------------------------------------------------- database
SCHEMA = """
CREATE TABLE IF NOT EXISTS plants (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    species     TEXT NOT NULL,
    pot_size    TEXT,
    height_cm   INTEGER,
    count       INTEGER DEFAULT 1,
    price       INTEGER,
    photo       TEXT,
    status      TEXT CHECK (status IN ('موجود','رزرو','تمام شده')) DEFAULT 'موجود',
    notes       TEXT,
    updated_at  TEXT
);
CREATE TABLE IF NOT EXISTS kb_chunks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source     TEXT NOT NULL,      -- از کدام سند آمده، برای ارجاع
    topic      TEXT,
    body       TEXT NOT NULL,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS leads (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT,
    contact    TEXT,
    interest   TEXT,
    budget     INTEGER,
    transcript TEXT,
    status     TEXT DEFAULT 'جدید',
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS answer_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    question   TEXT,
    route      TEXT,     -- db / db-empty / kb / recommend / ask / out-of-scope / refuse
    grounding  TEXT,     -- دقیقاً روی چه چیزی تکیه کرد
    created_at TEXT
);
"""


def db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# امتیاز هر ویژگی از ۱ تا ۵. این جدول عمداً داده است نه کد، تا بدون دست زدن به
# منطق قابل تنظیم باشد. در نسخه‌ی کامل از یک فایل YAML خوانده می‌شود.
PLANTS = {
    "سانسوریا":      dict(low_light=5, drought=5, pet_safe=1, air=5, small=3, novice=5),
    "پتوس":          dict(low_light=5, drought=4, pet_safe=1, air=4, small=4, novice=5),
    "زامیفولیا":     dict(low_light=5, drought=5, pet_safe=1, air=3, small=3, novice=5),
    "اسپاتی‌فیلوم":  dict(low_light=4, drought=2, pet_safe=1, air=5, small=3, novice=3),
    "کالاتیا":       dict(low_light=4, drought=2, pet_safe=5, air=3, small=4, novice=1),
    "نخل آرکا":      dict(low_light=2, drought=2, pet_safe=5, air=4, small=1, novice=3),
    "فیکوس بنجامین": dict(low_light=2, drought=3, pet_safe=1, air=3, small=1, novice=2),
    "کاکتوس":        dict(low_light=1, drought=5, pet_safe=3, air=1, small=5, novice=5),
    "گیاه عنکبوتی":  dict(low_light=3, drought=4, pet_safe=5, air=4, small=4, novice=5),
    "مونسترا":       dict(low_light=3, drought=3, pet_safe=1, air=3, small=1, novice=4),
}

SEED_KB = [
    ("راهنمای نگهداری", "سانسوریا",
     "سانسوریا مقاوم‌ترین گیاه آپارتمانی است. نور کم را تحمل می‌کند و در فاصله‌ی آبیاری طولانی زنده می‌ماند. شایع‌ترین علت مرگش آبیاری بیش از حد است، نه کم‌آبی. زمستان‌ها هر سه تا چهار هفته یک بار آبیاری کافی است."),
    ("راهنمای نگهداری", "پتوس",
     "پتوس در نور غیرمستقیم بهترین رشد را دارد و در نور کم هم دوام می‌آورد. اگر برگ‌ها زرد شد معمولاً یعنی آب زیاد داده‌اید. قلمه‌زدنش در آب ساده است و ریشه می‌دهد."),
    ("راهنمای نگهداری", "کالاتیا",
     "کالاتیا به رطوبت بالا نیاز دارد و به آب سخت و کلردار حساس است. لبه‌ی خشک و قهوه‌ای برگ معمولاً نشانه‌ی کمبود رطوبت هواست. برای مبتدی‌ها گیاه ساده‌ای نیست."),
    ("راهنمای نگهداری", "اسپاتی‌فیلوم",
     "اسپاتی‌فیلوم وقتی تشنه شود برگ‌هایش آویزان می‌شود و بعد از آبیاری برمی‌گردد، پس علائمش خواناست. گل‌دهی به نور غیرمستقیم کافی نیاز دارد."),
    ("سمّیت و حیوان خانگی", "گیاهان سمی",
     "سانسوریا، پتوس، زامیفولیا، اسپاتی‌فیلوم، فیکوس و مونسترا برای گربه و سگ سمی محسوب می‌شوند و در صورت جویدن باعث تحریک دهان و مشکل گوارشی می‌شوند."),
    ("سمّیت و حیوان خانگی", "گیاهان امن",
     "کالاتیا، نخل آرکا و گیاه عنکبوتی از گزینه‌های امن برای خانه‌هایی با گربه و سگ هستند. با این حال خوردن مقدار زیاد از هر گیاهی می‌تواند ناراحتی گوارشی ایجاد کند."),
    ("آبیاری و نور", "قاعده‌ی آبیاری",
     "قاعده‌ی کلی: قبل از آبیاری انگشت را تا بند دوم در خاک فرو کنید؛ اگر خاک خشک بود آبیاری کنید. آبیاری بر اساس تقویم ثابت، شایع‌ترین اشتباه است چون نیاز گیاه با فصل و نور تغییر می‌کند."),
    ("آبیاری و نور", "نور غیرمستقیم",
     "منظور از نور غیرمستقیم روشن، جایی است که سایه‌ی دست روی دیوار دیده شود ولی آفتاب مستقیم روی برگ نیفتد. آفتاب مستقیم پشت شیشه برای بیشتر گیاهان آپارتمانی برگ‌سوزی ایجاد می‌کند."),
    ("خرید و ارسال", "ارسال",
     "گیاهان با بسته‌بندی محافظ و تثبیت گلدان ارسال می‌شوند. در روزهای زیر پنج درجه ارسال انجام نمی‌شود چون سرمازدگی برگ قطعی است."),
    ("خرید و ارسال", "تضمین",
     "اگر گیاه در مسیر ارسال آسیب ببیند، با ارسال عکس در ۴۸ ساعت اول تعویض یا بازگشت وجه انجام می‌شود. خشک شدن بعدی به‌دلیل نگهداری نادرست شامل تضمین نیست."),
]

SEED_PLANTS = [
    ("سانسوریا", "گلدان ۲۰", 55, 12, 480_000, None, "موجود", "مقاوم، مناسب مبتدی"),
    ("پتوس", "گلدان ۱۵", 35, 20, 260_000, None, "موجود", "آویز، رشد سریع"),
    ("زامیفولیا", "گلدان ۲۵", 65, 5, 1_150_000, None, "موجود", "برگ‌های براق"),
    ("اسپاتی‌فیلوم", "گلدان ۲۰", 50, 8, 620_000, None, "موجود", "گل سفید"),
    ("کالاتیا", "گلدان ۱۵", 40, 3, 540_000, None, "رزرو", "نیازمند رطوبت بالا"),
    ("نخل آرکا", "گلدان ۳۰", 130, 4, 2_400_000, None, "موجود", "امن برای حیوان خانگی"),
    ("گیاه عنکبوتی", "گلدان ۱۵", 30, 15, 220_000, None, "موجود", "امن برای گربه"),
    ("کاکتوس", "گلدان ۱۰", 15, 30, 150_000, None, "موجود", "مجموعه‌ی متنوع"),
    ("مونسترا", "گلدان ۳۰", 90, 2, 1_850_000, None, "تمام شده", ""),
]


def seed():
    conn = db()
    conn.executescript(SCHEMA)
    now = datetime.now().isoformat(timespec="seconds")
    if not conn.execute("SELECT 1 FROM kb_chunks LIMIT 1").fetchone():
        conn.executemany(
            "INSERT INTO kb_chunks (source, topic, body, updated_at) VALUES (?,?,?,?)",
            [(s, t, b, now) for s, t, b in SEED_KB])
    if not conn.execute("SELECT 1 FROM plants LIMIT 1").fetchone():
        conn.executemany(
            "INSERT INTO plants (species,pot_size,height_cm,count,price,photo,status,notes,updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            [p + (now,) for p in SEED_PLANTS])
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- RAG layer
class KnowledgeBase:
    """
    بازیابی روی دانش ثابت. عمداً TF-IDF است نه امبدینگ ابری، تا دمو بدون هیچ کلید
    API اجرا شود. در نسخه‌ی کامل همین کلاس با pgvector جایگزین می‌شود و بقیه‌ی
    سیستم دست‌نخورده می‌ماند — به همین دلیل پشت یک مرز تمیز جدا نگه داشته شده.
    """

    def __init__(self):
        self.reload()

    def reload(self):
        conn = db()
        rows = conn.execute("SELECT id, source, topic, body FROM kb_chunks").fetchall()
        conn.close()
        self.rows = [dict(r) for r in rows]
        corpus = [fa_norm(f"{r['topic']} {r['body']}") for r in self.rows]
        self.vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        self.matrix = self.vec.fit_transform(corpus) if corpus else None

    def search(self, query: str, k: int = 3):
        if self.matrix is None:
            return []
        qv = self.vec.transform([fa_norm(query)])
        sims = cosine_similarity(qv, self.matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [(self.rows[i], float(sims[i])) for i in order if sims[i] > 0]


# ---------------------------------------------------------------- typed DB tool
def search_plants(species=None, status="موجود", max_price=None, min_price=None):
    """
    ابزار تایپ‌دار. مدل زبانی SQL آزاد نمی‌نویسد؛ فقط همین پارامترها را پر می‌کند.
    نتیجه این است که نه می‌تواند فیلتر از خودش بسازد و نه به ستون دیگری برسد.
    """
    q = "SELECT * FROM plants WHERE 1=1"
    args = []
    if species:
        q += " AND species = ?"
        args.append(species)
    if status:
        q += " AND status = ?"
        args.append(status)
    if max_price:
        q += " AND price <= ?"
        args.append(int(max_price))
    if min_price:
        q += " AND price >= ?"
        args.append(int(min_price))
    q += " ORDER BY price ASC"
    conn = db()
    rows = [dict(r) for r in conn.execute(q, args).fetchall()]
    conn.close()
    return rows


# ---------------------------------------------------------------- scoring engine
def recommend_plant(prefs: dict, top: int = 3):
    """
    امتیازدهی ساختاریافته. کار مدل زبانی فقط بیرون کشیدن خواسته‌ها از مکالمه است؛
    رتبه‌بندی را این تابع می‌دهد. مزیتش این است که قابل تنظیم و قابل تکرار است —
    همان مشتری دو بار جواب یکسان می‌گیرد و می‌شود وزن‌ها را بدون دست زدن به
    پرامپت عوض کرد.
    """
    weights = {
        "low_light": 3.0 if prefs.get("low_light") else 0.0,
        "drought": 2.5 if prefs.get("forgetful") else 0.0,
        "pet_safe": 3.5 if prefs.get("pets") else 0.0,
        "air": 1.5 if prefs.get("air") else 0.0,
        "small": 1.5 if prefs.get("small_space") else 0.0,
        "novice": 2.0 if prefs.get("novice") else 0.0,
    }
    scored = []
    for name, a in PLANTS.items():
        s = 0.0
        for key in weights:
            s += weights[key] * (a[key] / 5)
        scored.append((name, round(s, 2)))
    scored.sort(key=lambda x: -x[1])
    total = sum(weights.values()) or 1
    return [(n, s, round(100 * s / total)) for n, s in scored[:top]]


def extract_prefs(text: str) -> dict:
    t = fa_norm(text)
    return {
        "low_light": any(w in t for w in ["نور کم", "کم نور", "بدون نور", "افتاب نمیخوره",
                                          "آفتاب نمی", "شمالی", "تاریک"]),
        "forgetful": any(w in t for w in ["یادم میره", "فراموش", "وقت ندارم", "کم اب",
                                          "کم‌آب", "سفر", "دیر به دیر"]),
        "pets": any(w in t for w in ["گربه", "سگ", "حیوان خانگی", "پت"]),
        "air": any(w in t for w in ["تصفیه", "هوا", "الودگی", "آلودگی"]),
        "small_space": any(w in t for w in ["کوچک", "جای کم", "میز", "اپارتمان کوچک",
                                            "فضای کم"]),
        "novice": any(w in t for w in ["مبتدی", "بار اول", "تجربه ندارم", "تازه کار",
                                       "بلد نیستم"]),
    }


# ---------------------------------------------------------------- orchestration
class LanguageLayer:
    """
    در نسخه‌ی کامل، اینجا مدل زبانی می‌نشیند و فقط «بیان» می‌کند. در دمو، متن از
    روی داده‌ی واقعی ساخته می‌شود تا ببینید هیچ عدد و هیچ وضعیتی از حافظه‌ی مدل
    نمی‌آید. قیمت و موجودی همیشه از ردیف دیتابیس رندر می‌شوند، نه تولید متن.
    """

    @staticmethod
    def plants(rows, species):
        if not rows:
            return None
        head = f"از {species} این موارد الان موجود است:" if species else "این موارد الان موجود است:"
        lines = []
        for r in rows:
            size = f" — {r['pot_size']}" if r["pot_size"] else ""
            h = f"، ارتفاع حدود {r['height_cm']} سانتی‌متر" if r["height_cm"] else ""
            note = f" ({r['notes']})" if r["notes"] else ""
            lines.append(f"• {r['species']}{size}{h} — {toman(r['price'])} — {r['status']}{note}")
        return head + "\n" + "\n".join(lines)

    @staticmethod
    def kb(hits):
        best, score = hits[0]
        return f"{best['body']}\n\n— منبع: {best['source']} › {best['topic']}  (شباهت {score:.2f})"

    @staticmethod
    def refuse(reason):
        return ("این را با اطمینان نمی‌دانم و ترجیح می‌دهم از خودم چیزی نسازم. "
                "شما را به همکارم وصل می‌کنم تا دقیق جواب بگیرید.\n"
                f"— دلیل فنی: {reason}")


# واژه‌های حوزه: فقط چیزهایی که واقعاً درباره‌ی گیاه‌اند.
# عمداً «خرید» و «ارسال» اینجا نیستند — آن‌ها واژه‌ی تجارت‌اند نه واژه‌ی حوزه، و
# اگر دروازه را باز کنند هر سؤال خریدی در دنیا وارد سیستم می‌شود.
DOMAIN_WORDS = ["گیاه", "گلدان", "برگ", "ابیاری", "آبیاری", "آب", "نور", "خاک",
                "کود", "گل", "ریشه", "قلمه", "سمی", "رطوبت", "افتاب", "آفتاب",
                "گلخانه", "تصفیه هوا", "هرس", "آفت", "بذر", "تکثیر", "نگهداری"]

# اسم کالا. برای اینکه واژه‌های مبهم تجاری بتوانند مسیر «موجودی» را فعال کنند،
# باید یا نام گونه در جمله باشد یا یکی از این‌ها.
PRODUCT_NOUNS = ["گیاه", "گلدان"]

# واژه‌های موجودی، در دو دسته.
# قوی: در این کسب‌وکار معنای دیگری ندارند. («قیمت» هم اینجاست — سؤال «قیمت دلار»
# اصلاً به این‌جا نمی‌رسد، چون دروازه‌ی حوزه جلوترش را گرفته.)
STOCK_STRONG = ["موجود", "دارید", "رزرو", "سفارش", "بخرم", "بگیرم", "خرید",
                "بفرستید", "قیمت"]
# ضعیف: در فارسی روزمره هزار معنای دیگر دارند. «هر چند وقت یک بار آب بدهم؟»
# یک سؤال نگهداری است، نه سؤال قیمت.
STOCK_WEAK = ["چند", "چقدر", "هست"]

# واژه‌های نگهداری. حضور این‌ها یعنی جمله درباره‌ی «چطور و چرا»ست، پس واژه‌ی
# مبهمی مثل «چقدر» را نباید به مسیر موجودی برد: «نور مناسب پتوس چقدر است؟»
CARE_WORDS = ["نور", "آب", "آبیاری", "ابیاری", "خاک", "کود", "رطوبت", "هرس",
              "تکثیر", "قلمه", "آفت", "سمی", "نگهداری", "برگ", "ریشه", "بذر"]

# واژه‌های پیشنهاد. «کدام گیاه» و «چه گیاهی» عمداً اینجا نیستند: جمله‌ی
# «کدام گیاه برای گربه سمی است؟» یک سؤال دانشی است و جوابش باید از منبع بیاید،
# نه از موتور امتیازدهی.
RECO_WORDS = ["پیشنهاد", "توصیه", "مناسب", "چی بخرم", "چی بگیرم", "معرفی کن"]


def answer(question: str, kb: KnowledgeBase) -> dict:
    """
    مسیریابی. ترتیب عمدی است: اول دروازه‌ی حوزه، بعد داده‌ی زنده.
    گران‌ترین اشتباه ممکن این است که سیستم درباره‌ی موجودی یا قیمت حرف قدیمی بزند،
    یا درباره‌ی چیزی که اصلاً کار ما نیست با اعتماد به نفس جواب بدهد.
    """
    t = fa_norm(question)
    species = next((p for p in PLANTS if fa_norm(p) in t), None)

    # ۰) دروازه‌ی حوزه — قبل از هر مسیریابی دیگری.
    kb_pre = kb.search(question)
    top = kb_pre[0][1] if kb_pre else 0.0
    kb_strong = top >= RAG_MIN_SIMILARITY
    in_domain = bool(species) or any(w in t for w in DOMAIN_WORDS)
    if not in_domain and top < RAG_GATE_SIMILARITY:
        return dict(route="out-of-scope",
                    text=("این سؤال به حوزه‌ی کاری ما مربوط نمی‌شود و ترجیح می‌دهم "
                          "درباره‌اش حدس نزنم. اگر درباره‌ی گیاهان، نگهداری یا "
                          "موجودی سؤالی دارید، در خدمتم."),
                    grounding=(f"نه نام گیاهی در جمله بود، نه واژه‌ی حوزه؛ بالاترین شباهت "
                               f"{top:.2f} زیر آستانه‌ی دروازه ({RAG_GATE_SIMILARITY}) بود"))

    # نیت‌ها. دو قاعده‌ی ساده که سه‌تا از باگ‌های نمونه‌ی اول را می‌بندند:
    #   ۱) واژه‌ی مبهم («چند»، «چقدر») فقط وقتی به مسیر موجودی می‌رود که جمله
    #      درباره‌ی یک کالا باشد و هیچ واژه‌ی نگهداری در آن نباشد.
    #   ۲) «پیشنهاد» وقتی نام گونه در جمله آمده، پیشنهاد نیست؛ مشتری دارد
    #      درباره‌ی همان گیاه سؤال می‌کند، نه اینکه از ما انتخاب بخواهد.
    about_product = bool(species) or any(w in t for w in PRODUCT_NOUNS)
    about_care = any(w in t for w in CARE_WORDS)
    wants_stock = (any(w in t for w in STOCK_STRONG)
                   or (about_product and not about_care
                       and any(w in t for w in STOCK_WEAK)))
    wants_reco = any(w in t for w in RECO_WORDS) and not species

    # ۱) داده‌ی زنده — همیشه قبل از دانش ثابت
    if wants_stock and not wants_reco:
        rows = search_plants(species=species)
        if rows:
            return dict(route="db", text=LanguageLayer.plants(rows, species),
                        grounding=f"{len(rows)} ردیف از جدول plants با status=موجود")
        return dict(route="db-empty",
                    text=((f"الان {species} موجود نداریم." if species
                           else "الان موردی با این مشخصات موجود نیست.") +
                          " اگر بخواهید درخواستتان را ثبت می‌کنم تا به‌محض رسیدن خبر بدهیم."),
                    grounding="کوئری اجرا شد و صفر ردیف برگرداند — پاسخ ساختگی تولید نشد")

    # ۲) پیشنهاد ساختاریافته
    if wants_reco:
        prefs = extract_prefs(question)
        if not any(prefs.values()):
            return dict(route="ask",
                        text=("برای اینکه درست پیشنهاد بدهم سه چیز را بگویید: "
                              "نور اتاق چطور است، گربه یا سگ دارید، و چقدر یادتان "
                              "می‌ماند آب بدهید؟"),
                        grounding="هیچ معیاری در جمله پیدا نشد — به‌جای حدس، سؤال پرسیده شد")
        ranked = recommend_plant(prefs)
        on = [k for k, v in prefs.items() if v]
        body = "بر اساس چیزی که گفتید، امتیازدهی این شد:\n" + "\n".join(
            f"• {n} — تطابق {pct}٪" for n, s, pct in ranked)
        return dict(route="recommend", text=body,
                    grounding=f"موتور امتیازدهی روی معیارهای {', '.join(on)} — نه حدس مدل زبانی")

    # ۳) دانش ثابت
    if kb_strong:
        return dict(route="kb", text=LanguageLayer.kb(kb_pre),
                    grounding=f"«{kb_pre[0][0]['source']} › {kb_pre[0][0]['topic']}» با شباهت {kb_pre[0][1]:.2f}")

    # ۴) اعتراف
    best = f"{kb_pre[0][1]:.2f}" if kb_pre else "0.00"
    return dict(route="refuse",
                text=LanguageLayer.refuse(
                    f"بالاترین شباهت در Knowledge Base {best} بود، زیر آستانه‌ی {RAG_MIN_SIMILARITY}"),
                grounding="هیچ منبع معتبری پیدا نشد")


def log_answer(q, res):
    conn = db()
    conn.execute("INSERT INTO answer_log (question, route, grounding, created_at) VALUES (?,?,?,?)",
                 (q, res["route"], res.get("grounding", ""),
                  datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- web
def page(title, body, active=""):
    nav = "".join(
        f'<a href="{h}" class="{"on" if a == active else ""}">{n}</a>'
        for h, n, a in [("/", "گفت‌وگو", "chat"), ("/panel", "پنل موجودی", "panel"),
                        ("/kb", "دانش ثابت", "kb"), ("/log", "گزارش پاسخ‌ها", "log")])
    return f"""<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — مشاور گیاه</title>
<link href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{{--bg:#f6f7f9;--card:#fff;--line:#e3e7ec;--txt:#18202b;--mut:#6b7683;--acc:#2f7a4d;--warn:#b45309}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:Vazirmatn,Tahoma,sans-serif;background:var(--bg);color:var(--txt);line-height:1.8}}
header{{background:#fff;border-bottom:1px solid var(--line)}}
.wrap{{max-width:980px;margin:0 auto;padding:0 20px}}
header .wrap{{display:flex;align-items:center;gap:20px;height:62px;flex-wrap:wrap}}
.brand{{font-weight:700;font-size:17px}}
.brand span{{color:var(--acc)}}
nav{{display:flex;gap:4px;margin-right:auto}}
nav a{{padding:6px 13px;border-radius:7px;text-decoration:none;color:var(--mut);font-size:14px}}
nav a.on{{background:var(--acc);color:#fff}}
main{{padding:28px 0 60px}}
h1{{font-size:21px;margin-bottom:6px}}
.sub{{color:var(--mut);font-size:13.5px;margin-bottom:22px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:11px;padding:20px;margin-bottom:16px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}
th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}}
th{{color:var(--mut);font-weight:500;font-size:12.5px}}
.badge{{font-size:11.5px;padding:2px 9px;border-radius:20px;border:1px solid var(--line)}}
.b-ok{{background:#e8f5ef;color:#2f7a4d;border-color:#bfe3d4}}
.b-rs{{background:#fef6e7;color:#b45309;border-color:#f6dfb5}}
.b-gn{{background:#f1f2f4;color:#6b7683}}
input,select{{font-family:inherit;font-size:13.5px;padding:8px 11px;border:1px solid var(--line);
 border-radius:7px;width:100%;background:#fff;color:var(--txt)}}
label{{font-size:12.5px;color:var(--mut);display:block;margin-bottom:4px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
button{{font-family:inherit;background:var(--acc);color:#fff;border:0;border-radius:7px;
 padding:9px 20px;font-size:14px;cursor:pointer}}
.chat{{min-height:230px;display:flex;flex-direction:column;gap:12px;margin-bottom:16px}}
.msg{{max-width:82%;padding:11px 15px;border-radius:12px;white-space:pre-wrap;font-size:14px}}
.me{{align-self:flex-start;background:#e8f5ef}}
.ai{{align-self:flex-end;background:#f1f2f4}}
.trace{{align-self:flex-end;max-width:82%;font-size:11.5px;color:var(--mut);
 border-right:3px solid var(--warn);padding:2px 10px;background:#fffdf7}}
.ask{{display:flex;gap:9px}}
.chips{{display:flex;flex-wrap:wrap;gap:7px;margin-top:12px}}
.chip{{font-size:12.5px;border:1px solid var(--line);background:#fff;border-radius:20px;
 padding:5px 13px;cursor:pointer;color:var(--mut)}}
.note{{font-size:12.5px;color:var(--mut);background:#fffdf7;border:1px solid #f0e4c8;
 border-radius:9px;padding:12px 15px;margin-bottom:18px}}
code{{background:#f1f2f4;padding:1px 6px;border-radius:4px;font-size:12.5px}}
@media(max-width:760px){{.grid{{grid-template-columns:1fr 1fr}}}}
</style></head><body>
<header><div class="wrap"><div class="brand">مشاور گیاه · <span>پیاده‌سازی مرجع</span></div><nav>{nav}</nav></div></header>
<main><div class="wrap">{body}</div></main></body></html>"""


CHAT_BODY = """
<h1>مشاور فروش — دموی زنده</h1>
<div class="sub">هر جوابی که می‌بینید از داده‌ی واقعی همین دمو می‌آید. زیر هر پاسخ نوشته شده دقیقاً روی چه چیزی تکیه کرده است.</div>
<div class="note"><b>چرا این مهم است:</b> در این دمو هیچ کلید OpenAI وجود ندارد. بازیابی، Query دیتابیس، امتیازدهی و تشخیص «نمی‌دانم» همگی واقعی و اجراشده‌اند. تنها چیزی که در نسخه‌ی کامل اضافه می‌شود لایه‌ی زبانی است تا همین جواب‌ها طبیعی‌تر بیان شوند — نه اینکه محتوایشان را بسازد. دو نمونه‌ی آخر را حتماً تست کنید؛ آنجاست که تفاوت معلوم می‌شود.</div>
<div class="card">
  <div class="chat" id="chat"></div>
  <form class="ask" onsubmit="send(event)">
    <input id="q" placeholder="مثلاً: سانسوریا موجود دارید؟" autocomplete="off">
    <button>بپرس</button>
  </form>
  <div class="chips">
    <span class="chip" onclick="ask(this)">سانسوریا موجود دارید؟</span>
    <span class="chip" onclick="ask(this)">اتاقم نور کم دارد و گربه هم دارم، چه گیاهی پیشنهاد می‌کنید؟</span>
    <span class="chip" onclick="ask(this)">هر چند وقت باید آب بدهم؟</span>
    <span class="chip" onclick="ask(this)">مونسترا موجود دارید؟</span>
    <span class="chip" onclick="ask(this)">قیمت دلار فردا چقدر می‌شود؟</span>
    <span class="chip" onclick="ask(this)">پایتخت فرانسه کجاست؟</span>
  </div>
</div>
<script>
const chat=document.getElementById('chat');
function add(cls,txt){const d=document.createElement('div');d.className=cls;d.textContent=txt;chat.appendChild(d);chat.scrollTop=chat.scrollHeight;}
function ask(el){document.getElementById('q').value=el.textContent;send(new Event('x'));}
async function send(e){e.preventDefault&&e.preventDefault();
 const i=document.getElementById('q');const q=i.value.trim();if(!q)return;i.value='';
 add('msg me',q);
 const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q})});
 const j=await r.json();
 add('msg ai',j.text);
 add('trace','مسیر: '+j.route+' · تکیه بر: '+j.grounding);}
</script>
"""


class Handler(BaseHTTPRequestHandler):
    kb = None

    def log_message(self, *a):
        pass

    def _send(self, body, ctype="text/html; charset=utf-8", code=200):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self._send(page("گفت‌وگو", CHAT_BODY, "chat"))
        if u.path == "/panel":
            return self._send(page("پنل موجودی", self.panel_body(), "panel"))
        if u.path == "/kb":
            return self._send(page("دانش ثابت", self.kb_body(), "kb"))
        if u.path == "/log":
            return self._send(page("گزارش پاسخ‌ها", self.log_body(), "log"))
        self._send("<h1>404</h1>", code=404)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n).decode("utf-8")
        if u.path == "/api/chat":
            q = json.loads(raw).get("q", "")
            res = answer(q, Handler.kb)
            log_answer(q, res)
            return self._send(json.dumps(res, ensure_ascii=False),
                              "application/json; charset=utf-8")
        if u.path == "/panel/add":
            f = {k: v[0] for k, v in parse_qs(raw).items()}
            conn = db()
            conn.execute(
                "INSERT INTO plants (species,pot_size,height_cm,count,price,status,notes,updated_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (f.get("species"), f.get("pot_size"), int(f.get("height_cm") or 0),
                 int(f.get("count") or 1), int(f.get("price") or 0),
                 f.get("status"), f.get("notes"),
                 datetime.now().isoformat(timespec="seconds")))
            conn.commit()
            conn.close()
            self.send_response(303)
            self.send_header("Location", "/panel")
            self.end_headers()
            return
        self._send("{}", "application/json", 404)

    def panel_body(self):
        conn = db()
        rows = conn.execute("SELECT * FROM plants ORDER BY id DESC").fetchall()
        conn.close()
        cls = {"موجود": "b-ok", "رزرو": "b-rs", "تمام شده": "b-gn"}
        trs = "".join(
            f"<tr><td>{r['species']}</td><td>{r['pot_size'] or '—'}</td>"
            f"<td>{r['height_cm'] or '—'}</td><td>{r['count']}</td><td>{toman(r['price'])}</td>"
            f"<td><span class='badge {cls.get(r['status'],'')}'>{r['status']}</span></td>"
            f"<td style='color:#6b7683'>{r['notes'] or '—'}</td></tr>" for r in rows)
        opts = "".join(f"<option>{p}</option>" for p in PLANTS)
        return f"""
<h1>پنل مدیریت موجودی</h1>
<div class="sub">تیم فروشگاه بدون هیچ دانش فنی اینجا گیاه اضافه و وضعیتش را عوض می‌کند — و مشاور در همان لحظه همین داده را می‌خواند.</div>
<div class="card"><form method="post" action="/panel/add">
  <div class="grid">
    <div><label>گونه</label><select name="species">{opts}</select></div>
    <div><label>اندازه گلدان</label><input name="pot_size" placeholder="گلدان ۲۰"></div>
    <div><label>ارتفاع (سانتی‌متر)</label><input name="height_cm" placeholder="50"></div>
    <div><label>تعداد</label><input name="count" value="1"></div>
    <div><label>قیمت (تومان)</label><input name="price" placeholder="480000"></div>
    <div><label>وضعیت</label><select name="status"><option>موجود</option><option>رزرو</option><option>تمام شده</option></select></div>
    <div style="grid-column:span 2"><label>توضیحات</label><input name="notes"></div>
  </div>
  <div style="margin-top:14px"><button>افزودن</button></div>
</form></div>
<div class="card"><table>
<tr><th>گونه</th><th>گلدان</th><th>ارتفاع</th><th>تعداد</th><th>قیمت</th><th>وضعیت</th><th>توضیحات</th></tr>
{trs}</table></div>"""

    def kb_body(self):
        conn = db()
        rows = conn.execute("SELECT * FROM kb_chunks ORDER BY source, topic").fetchall()
        conn.close()
        trs = "".join(
            f"<tr><td style='white-space:nowrap'>{r['source']}</td>"
            f"<td style='white-space:nowrap'>{r['topic']}</td><td>{r['body']}</td></tr>" for r in rows)
        return f"""
<h1>دانش ثابت (Knowledge Base)</h1>
<div class="sub">فقط محتوایی که به‌ندرت عوض می‌شود اینجاست: نگهداری، سمّیت، آبیاری، شرایط ارسال. موجودی و قیمت عمداً اینجا نیست.</div>
<div class="note"><b>چرا موجودی در RAG نیست:</b> بازیابی برداری «شبیه‌ترین» متن را برمی‌گرداند، نه «دقیق‌ترین» داده. اگر موجودی را امبد کنیم، ممکن است سیستم گیاهی را پیشنهاد بدهد که هفته‌ی پیش تمام شده، فقط چون توضیحاتش شبیه است. علاوه بر این هر تغییر قیمت یعنی ایندکس دوباره. قاعده‌ی ما ساده است: <code>RAG برای «چطور و چرا»، دیتابیس برای «الان چه چیزی هست»</code>.</div>
<div class="card"><table><tr><th>منبع</th><th>موضوع</th><th>متن</th></tr>{trs}</table></div>"""

    def log_body(self):
        conn = db()
        rows = conn.execute("SELECT * FROM answer_log ORDER BY id DESC LIMIT 60").fetchall()
        conn.close()
        if not rows:
            return "<h1>گزارش پاسخ‌ها</h1><div class='sub'>هنوز سؤالی پرسیده نشده. به صفحه‌ی گفت‌وگو بروید.</div>"
        names = {"db": "داده‌ی زنده", "db-empty": "داده‌ی زنده — خالی", "kb": "دانش ثابت",
                 "recommend": "امتیازدهی", "ask": "سؤال متقابل",
                 "refuse": "اعتراف به ندانستن", "out-of-scope": "خارج از حوزه"}
        trs = "".join(
            f"<tr><td>{r['created_at'][11:16]}</td><td>{r['question']}</td>"
            f"<td style='white-space:nowrap'>{names.get(r['route'], r['route'])}</td>"
            f"<td style='color:#6b7683'>{r['grounding']}</td></tr>" for r in rows)
        return f"""
<h1>گزارش پاسخ‌ها</h1>
<div class="sub">هر پاسخ با منبعش ثبت می‌شود. اگر روزی جوابی اشتباه بود، دقیقاً معلوم است از کجا آمده — این همان چیزی است که اشکال‌زدایی را ممکن می‌کند.</div>
<div class="card"><table><tr><th>ساعت</th><th>سؤال</th><th>مسیر</th><th>تکیه بر</th></tr>{trs}</table></div>"""


def main():
    seed()
    Handler.kb = KnowledgeBase()
    port = int(os.environ.get("PORT", 8000))
    print(f"مشاور گیاه — دمو روی http://localhost:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
