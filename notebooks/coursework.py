# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Исследование изменчивости потребительских предпочтений для обнаружения поведенческих паттернов во времени
#
# Курсовой проект по дисциплине «Технологии обработки больших данных». Кузнецова А., группа ИД24-1.
#
# Ноутбук построен по этапам CRISP-DM: понимание задачи → понимание данных → подготовка → моделирование → оценка → внедрение. После каждого результата идёт вывод. Все числа в пояснительной записке взяты из этого ноутбука.

# %% [markdown]
# ## 0. Окружение и замер времени
#
# Время измеряется через `time.perf_counter()`. Если методы сравниваются между собой, каждый запускается 5 раз и в журнал идёт медиана (функция `bench`): одиночный замер шумит, а первый вызов библиотеки бывает медленнее следующих.

# %%
import os, sys, json, re, time, glob, warnings
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image as _Img, display as _display

warnings.filterwarnings("ignore")
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 30)

# Папка проекта. В Colab и при запуске ноутбука отдельно от репозитория данных рядом нет,
# поэтому репозиторий скачивается с GitHub и недостающие библиотеки ставятся автоматически.
REPO = "https://github.com/ezzuzz/consumer-preferences"
def _find_base():
    for cand in [Path.cwd(), Path.cwd().parent, Path("/content/consumer-preferences")]:
        if (cand / "data" / "raw" / "census_retail" / "MARTS-mf.zip").exists():
            return cand.resolve()
    target = Path("/content/consumer-preferences") if Path("/content").exists() else Path.cwd() / "consumer-preferences"
    print("Данные не найдены рядом с ноутбуком, скачиваю репозиторий", REPO)
    os.system(f"git clone -q --depth 1 {REPO} {target}")
    return target.resolve()
BASE = _find_base()
print("Папка проекта:", BASE)

import importlib.util
_need = {"polars": "polars", "duckdb": "duckdb", "ruptures": "ruptures", "vaderSentiment": "vaderSentiment", "statsmodels": "statsmodels"}
_miss = [pkg for mod, pkg in _need.items() if importlib.util.find_spec(mod) is None]
if _miss:
    print("Устанавливаю:", _miss); os.system(f"{sys.executable} -m pip install -q " + " ".join(_miss))
RAW, PROC, FIG = BASE / "data" / "raw", BASE / "data" / "processed", BASE / "reports" / "figures"
PROC.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / "src"))
SEED = 42
rng = np.random.default_rng(SEED)
TIMINGS = []

@contextmanager
def timer(stage, method, rows=None):
    t0 = time.perf_counter(); yield; dt = time.perf_counter() - t0
    TIMINGS.append({"этап": stage, "метод": method, "сек (медиана)": round(dt, 4), "повторов": 1, "строк": rows})
    print(f"[{stage}] {method}: {dt:.3f} c")

def bench(stage, method, fn, rows=None, repeat=5):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter(); res = fn(); ts.append(time.perf_counter() - t0)
    TIMINGS.append({"этап": stage, "метод": method, "сек (медиана)": round(float(np.median(ts)), 4), "повторов": repeat, "строк": rows})
    print(f"[{stage}] {method}: медиана {np.median(ts):.3f} c из {repeat} запусков")
    return res

def savefig(name, caption=""):
    plt.tight_layout(); plt.savefig(FIG / f"{name}.png", dpi=150); plt.close()
    _display(_Img(filename=str(FIG / f"{name}.png"), width=850))
    if caption: print(caption)

# %% [markdown]
# ## 1. Понимание задачи
#
# Работа научная, бизнес-цели нет. Предпочтения покупателей видны в том, как они делят бюджет: какая доля расходов уходит на продукты, рестораны, бензин, одежду, покупки в интернете. Нужно выяснить, **как эти доли меняются во времени, какие повторяющиеся формы изменений (паттерны) в этом есть и с чем они связаны**.
#
# Что окажется важным, заранее неизвестно. Поэтому сначала паттерны ищутся в самих данных о продажах без подсказки дат и причин, а потом для каждого найденного паттерна смотрится, что происходило в это время: в календаре, экономике, политике, с погодой.
#
# **Объект:** потребительские предпочтения, выраженные в структуре розничных расходов.
# **Предмет:** поведенческие паттерны изменения структуры расходов во времени, их связь с внешними условиями и методы их выявления.
# **Цель:** выявить поведенческие паттерны изменения потребительских предпочтений во времени, определить, с какими внешними условиями они связаны, и на основе найденных закономерностей и построенных моделей сформулировать рекомендации для анализа и прогнозирования спроса.
#
# **Источники** (раздел 2): продажи США по категориям (реляционный набор Бюро переписи), экономические показатели (CSV), погода (JSON API), макроиндикаторы Всемирного банка (XML), обзоры ФРС (текст).

# %% [markdown]
# ## 2. Понимание данных
#
# | № | Источник | Формат | Что описывает | Период |
# |---|---|---|---|---|
# | 1 | Бюро переписи США, Advance Monthly Retail Trade (MARTS) | **реляционный набор**: 5 справочников и таблица значений в одном файле | продажи по категориям розницы | январь 1992 – октябрь 2026 |
# | 2 | FRED: безработица (BLS), индекс потребительских настроений (Мичиганский университет), индексы цен (BLS), норма сбережений (BEA) | CSV | экономическая ситуация | до октября 2026 |
# | 3 | NOAA, Climate at a Glance | **JSON API** | средняя температура и осадки по США | 1895 – октябрь 2026 |
# | 4 | Всемирный банк, Indicators API | **XML** | потребление домохозяйств и инфляция в США | 2010–2024 |
# | 5 | ФРС, обзоры Beige Book | **неструктурированный текст** | что компании говорят о покупателях | 2017 – ноябрь 2026 |
#
# Как получены данные, описано в `src/fetch_sources.py`. Сырые файлы сохранены в `data/raw` 29.11.2026.

# %% [markdown]
# ### 2.1. Реляционный набор: розничные продажи (Census MARTS)
#
# Бюро переписи публикует этот набор одним файлом, разделённым на секции. Каждая секция — отдельная таблица: справочник категорий, видов показателей, видов ошибок, географии, периодов и таблица значений `DATA`, которая ссылается на справочники по ключам `cat_idx`, `dt_idx`, `et_idx`, `geo_idx`, `per_idx`. Это реляционная схема «звезда».

# %%
import zipfile, io
def read_marts(path):
    raw = zipfile.ZipFile(path).read("MARTS-mf.csv").decode("utf-8").replace("\r\n", "\n")
    secs = {}
    for block in raw.split("\n\n"):
        block = block.strip("\n")
        if block:
            name, _, body = block.partition("\n"); secs[name.strip()] = body
    tabs = {k: pd.read_csv(io.StringIO(v)) for k, v in secs.items() if k in ["CATEGORIES", "DATA TYPES", "ERROR TYPES", "GEO LEVELS", "TIME PERIODS", "DATA"]}
    return tabs, secs["DATA UPDATED ON"].strip()
with timer("загрузка", "реляционный набор MARTS: разбор секций"):
    M, updated = read_marts(RAW / "census_retail" / "MARTS-mf.zip")
print("Данные обновлены:", updated)
pd.DataFrame([{"таблица": k, "строк": len(v), "столбцы": ", ".join(v.columns)} for k, v in M.items()])

# %%
M["DATA"].head(3)

# %% [markdown]
# Значения хранятся в «длинном» виде: одна строка — один период, категория, вид показателя, признак сезонной корректировки. Берутся продажи (`dt_code = SM`) **без сезонной корректировки** (`is_adj = 0`): в скорректированных рядах сезон уже удалён, а это один из паттернов, который нужно найти. Выбраны 12 категорий, которые вместе описывают основные направления трат. Категория 454 — торговля вне магазинов, в основном через интернет.

# %%
CAT_RU = {"441": "Автомобили и запчасти", "442": "Мебель и товары для дома", "443": "Электроника и техника",
          "444": "Стройматериалы и сад", "4451": "Продукты (супермаркеты)", "446": "Аптеки и здоровье", "447": "Автозаправки",
          "448": "Одежда и обувь", "451": "Спорт, хобби, книги", "452": "Универмаги и гипермаркеты",
          "454": "Интернет и внемагазинная торговля", "722": "Рестораны и бары"}
print("Пропуски по таблицам:", {k: int(v.isna().sum().sum()) for k, v in M.items()})
print("Нечисловые значения в DATA:", M["DATA"].val[pd.to_numeric(M["DATA"].val, errors="coerce").isna()].value_counts().to_dict())

# %% [markdown]
# Пропусков нет. Нечисловые отметки `Z` (значение округляется до нуля) встречаются только в строках ошибок выборки, которые не используются.

# %% [markdown]
# ### 2.2. Экономические показатели (CSV через FRED)

# %%
with timer("загрузка", "read_csv: экономика (FRED)"):
    econ_raw = pd.read_csv(RAW / "economy" / "fred_econ.csv", parse_dates=["observation_date"]).rename(columns={"observation_date": "date"})
ECON_NAMES = {"UNRATE": "безработица, %", "UMCSENT": "индекс потребительских настроений", "PSAVERT": "норма сбережений, %",
              "CPIAUCNS": "индекс цен, все товары", "CUUR0000SAF11": "индекс цен, продукты для дома",
              "CUUR0000SEFV": "индекс цен, питание вне дома", "CUUR0000SETB01": "индекс цен, бензин"}
econ = econ_raw.set_index("date").loc["2014-01-01":]
print(econ.columns.tolist())
print("Пропуски с 2015 года:"); print(econ.loc["2015":].isna().sum())
econ[econ.loc["2015":].isna().any(axis=1).reindex(econ.index, fill_value=False)]

# %% [markdown]
# Пропуск за октябрь 2025 года не ошибка выгрузки: правительство США не работало из-за прекращения финансирования, и BLS не опубликовал безработицу и индексы цен. Значение восстанавливается линейной интерполяцией между сентябрём и ноябрём.

# %%
econ = econ.interpolate(limit=1, limit_area="inside")
econ["inflation_yoy"] = econ.CPIAUCNS.pct_change(12) * 100
econ[["UNRATE", "UMCSENT", "PSAVERT", "inflation_yoy"]].loc["2015":].describe().round(2)

# %% [markdown]
# ### 2.3. JSON API: погода (NOAA)
#
# Ответ API — словарь: ключ «ГГГГММ», значение — объект с полем `value`. Единицы американские, они переводятся в °C и мм. Сама температура повторяет сезон, поэтому нужна **аномалия**: отклонение от нормы месяца за 1991–2020 годы (стандартный период Всемирной метеорологической организации).

# %%
def load_noaa(path):
    js = json.load(open(path))
    s = pd.Series({pd.Timestamp(k[:4] + "-" + k[4:] + "-01"): v["value"] for k, v in js["data"].items()})
    return js["description"], s
with timer("загрузка", "json: NOAA температура и осадки"):
    d_t, t_f = load_noaa(RAW / "noaa" / "noaa_tavg.json")
    d_p, p_in = load_noaa(RAW / "noaa" / "noaa_pcp.json")
print(d_t, len(t_f), t_f.index.min().date(), "—", t_f.index.max().date())
print(d_p, len(p_in))
print(json.dumps({k: v for k, v in list(json.load(open(RAW / "noaa" / "noaa_tavg.json"))["data"].items())[-2:]}))

# %%
temp_c = (t_f - 32) * 5 / 9
prec_mm = p_in * 25.4
def anomaly(s):
    base = s.loc["1991":"2020"]
    norm = base.groupby(base.index.month).mean()
    return s - s.index.month.map(norm).values, norm
temp_anom, temp_norm = anomaly(temp_c)
prec_anom, prec_norm = anomaly(prec_mm)
weather = pd.DataFrame({"temp_c": temp_c, "temp_anom": temp_anom, "prec_mm": prec_mm, "prec_anom": prec_anom})
w15 = weather.loc["2015":]
print("Норма температуры по месяцам, °C:", temp_norm.round(1).to_dict())
print(f"Аномалия 2015–2026: ст. откл. {w15.temp_anom.std():.2f} °C, максимум {w15.temp_anom.max():.2f} ({w15.temp_anom.idxmax():%Y-%m}), минимум {w15.temp_anom.min():.2f} ({w15.temp_anom.idxmin():%Y-%m})")

# %% [markdown]
# ### 2.4. XML API: Всемирный банк
#
# `pandas.read_xml` пишется короче, но теряет код индикатора и код страны: они лежат в атрибутах вложенных элементов. Поэтому основной способ — обход дерева ElementTree. Берутся записи по США.

# %%
import xml.etree.ElementTree as ET
NS = {"wb": "http://www.worldbank.org"}
xml_files = sorted((RAW / "worldbank").glob("*.xml"))
def parse_wb():
    rec = []
    for f in xml_files:
        for d in ET.parse(f).getroot().findall("wb:data", NS):
            v = d.find("wb:value", NS).text
            rec.append({"indicator_id": d.find("wb:indicator", NS).get("id"), "indicator": d.find("wb:indicator", NS).text,
                        "country": d.find("wb:country", NS).text, "iso3": d.find("wb:countryiso3code", NS).text,
                        "year": int(d.find("wb:date", NS).text), "value": float(v) if v else np.nan,
                        "decimal": int(d.find("wb:decimal", NS).text)})
    return pd.DataFrame(rec)
wb = bench("загрузка", "XML: ElementTree (обход дерева)", parse_wb)
wb = wb[wb.iso3 == "USA"].reset_index(drop=True)
wb2 = bench("загрузка", "XML: pandas.read_xml", lambda: pd.concat([pd.read_xml(f, xpath="//wb:data/wb:data", namespaces=NS) for f in xml_files]))
print(wb.shape, "| столбцы read_xml:", list(wb2.columns))
wb.head(3)

# %% [markdown]
# ### 2.5. Неструктурированный текст: обзоры Beige Book
#
# Восемь раз в год ФРС публикует обзор того, что компании в 12 округах рассказывают о продажах, ценах и покупателях. Взяты общенациональные резюме за 2017 – ноябрь 2026 года: до мая 2020 года из архива на GitHub, позже со страниц ФРС. Из каждого вырезается один и тот же фрагмент: от раздела «Overall Economic Activity» до разбивки по округам.

# %%
def extract_summary(raw, suffix=".md"):
    if suffix == ".html":  # так сохраняет страницы скрипт src/fetch_sources.py при повторной загрузке
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S); raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", raw).replace("**", "").replace("####", "")
    i = raw.find("Overall Economic Activity")
    j = raw.find("Highlights by Federal Reserve District", i)
    if j < 0: j = raw.find("Highlights by District", i)
    return re.sub(r"\s+", " ", raw[i:j] if j > 0 else raw[i:]).strip()
with timer("загрузка", "чтение и разбор 80 обзоров Beige Book"):
    docs = []
    for f in sorted((RAW / "beigebook" / "raw").glob("*")):
        docs.append({"date": pd.Timestamp(f.stem + "-01"), "source": "GitHub-архив (txt)" if f.suffix == ".txt" else "сайт ФРС (markdown)",
                     "text": extract_summary(f.read_text(encoding="utf-8", errors="ignore"), f.suffix)})
bb = pd.DataFrame(docs).sort_values("date").reset_index(drop=True)
bb["words"] = bb.text.str.split().str.len()
print(len(bb), "обзоров;", bb.date.min().date(), "—", bb.date.max().date())
print(bb.groupby(bb.date.dt.year).words.agg(["count", "median"]))
print(bb.text.iloc[-1][:500])

# %% [markdown]
# ### 2.6. Шкалы и роли атрибутов

# %%
pd.DataFrame([
    ("продажи (MARTS)", "per_idx → месяц", "интервальная", "ключ слияния"),
    ("продажи (MARTS)", "cat_idx → cat_code, cat_desc", "номинальная", "категория расходов"),
    ("продажи (MARTS)", "dt_idx, is_adj, geo_idx", "номинальная", "вид показателя, корректировка, география"),
    ("продажи (MARTS)", "val", "отношений", "основная мера: объём и доля расходов"),
    ("экономика", "UNRATE, UMCSENT, PSAVERT, inflation_yoy", "отношений / интервальная", "возможное объяснение: экономическая ситуация"),
    ("экономика", "CUUR0000SETB01 (цена бензина)", "отношений", "возможное объяснение: цены"),
    ("погода NOAA", "temp_anom, prec_anom", "интервальная", "возможное объяснение: погода"),
    ("Всемирный банк", "indicator, year, value", "номинальная / отношений", "годовой фон США"),
    ("Beige Book", "дата, текст, тон, частоты слов", "интервальная / текст", "объяснение всплесков, настроения"),
], columns=["источник", "атрибут", "шкала", "роль в анализе"])

# %% [markdown]
# ## 3. Подготовка данных
#
# ### 3.1. Соединение таблиц реляционного набора: pandas, Polars, DuckDB
#
# Таблица значений соединяется со справочниками категорий, периодов и видов показателей, затем отбираются продажи без корректировки. Это одна и та же операция в трёх инструментах; каждый запускается 5 раз.

# %%
import polars as pl, duckdb
tD, tC, tP, tT = M["DATA"], M["CATEGORIES"], M["TIME PERIODS"], M["DATA TYPES"]
def run_pandas():
    x = tD.merge(tC, on="cat_idx").merge(tP, on="per_idx").merge(tT, on="dt_idx")
    return x[(x.dt_code == "SM") & (x.is_adj == 0) & (x.et_idx == 0) & x.cat_code.isin(list(CAT_RU))][["per_name", "cat_code", "val"]]
r_pd = bench("соединение таблиц MARTS", "pandas merge", run_pandas, len(tD))
Dp, Cp, Pp, Tp = (pl.from_pandas(z) for z in (tD, tC, tP, tT))
r_pl = bench("соединение таблиц MARTS", "Polars join", lambda: (Dp.join(Cp, on="cat_idx").join(Pp, on="per_idx").join(Tp, on="dt_idx")
             .filter((pl.col("dt_code") == "SM") & (pl.col("is_adj") == 0) & (pl.col("et_idx") == 0) & pl.col("cat_code").is_in(list(CAT_RU)))
             .select(["per_name", "cat_code", "val"])), len(tD))
con = duckdb.connect()
for n, z in [("data", tD), ("categories", tC), ("periods", tP), ("dtypes", tT)]: con.register(n, z)
SQLM = """SELECT p.per_name, c.cat_code, d.val FROM data d JOIN categories c USING (cat_idx) JOIN periods p USING (per_idx)
          JOIN dtypes t USING (dt_idx) WHERE t.dt_code = 'SM' AND d.is_adj = 0 AND d.et_idx = 0 AND c.cat_code IN ({})""".format(",".join(f"'{k}'" for k in CAT_RU))
r_db = bench("соединение таблиц MARTS", "DuckDB SQL join", lambda: con.execute(SQLM).df(), len(tD))
print("Строк после соединения:", len(r_pd), len(r_pl), len(r_db))
retail_long = r_db.copy()
retail_long["date"] = pd.to_datetime(retail_long.per_name, format="%b-%Y")
retail_long["category"] = retail_long.cat_code.map(CAT_RU); retail_long["sales_mln_usd"] = pd.to_numeric(retail_long.val)
print("Суммы совпадают:", np.isclose(pd.to_numeric(r_pd.val).sum(), retail_long.sales_mln_usd.sum()), np.isclose(pd.to_numeric(r_pl["val"].to_pandas()).sum(), retail_long.sales_mln_usd.sum()))
retail_long.sample(4, random_state=SEED)

# %% [markdown]
# ### 3.2. Доли категорий
#
# Структура расходов описывается **долей** каждой категории в сумме расходов 12 категорий за месяц. Доля, в отличие от суммы, не растёт вместе с ценами и населением и показывает, как люди делят бюджет. Анализ ведётся с января 2015 года: так в выборку попадают пять спокойных лет до пандемии.

# %%
sales = retail_long[retail_long.date >= "2015-01-01"].pivot(index="date", columns="category", values="sales_mln_usd").sort_index()
shares = sales.div(sales.sum(axis=1), axis=0) * 100
CATS = list(shares.mean().sort_values(ascending=False).index)
shares = shares[CATS]
print(shares.shape, shares.index.min().date(), "—", shares.index.max().date(), "| сумма долей = 100:", bool(np.allclose(shares.sum(axis=1), 100)))
shares.mean().round(2).rename("средняя доля, %").to_frame()

# %% [markdown]
# ### 3.3. Обработка текста: тон и темы
#
# Текст разбивается на предложения. Тон каждого предложения оценивается словарным методом VADER (от −1 до +1), тон обзора — среднее. Темы считаются по частоте слов-маркеров на 1000 слов. Для сравнения текст векторизуется двумя способами (TF-IDF и HashingVectorizer).

# %%
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
sia = SentimentIntensityAnalyzer()
THEMES = {"цены и инфляция": r"\bprices?\b|inflation", "пошлины": r"tariff", "пандемия": r"covid|pandemic|coronavirus",
          "онлайн": r"online|e-commerce|ecommerce", "разборчивость покупателей": r"price[- ]sensitiv|selective|\bvalue\b|discount|trad\w* down|cautious"}
def text_features(t):
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if len(s.split()) >= 5]
    low = t.lower(); nw = len(low.split())
    out = {"sentences": len(sents), "tone": float(np.mean([sia.polarity_scores(s)["compound"] for s in sents])),
           "neg_share": float(np.mean([sia.polarity_scores(s)["compound"] < -0.05 for s in sents]))}
    for k, rx in THEMES.items(): out[k] = len(re.findall(rx, low)) / nw * 1000
    return out
with timer("текст", "VADER и частоты тем по 80 обзорам", len(bb)):
    bb = pd.concat([bb, pd.DataFrame([text_features(t) for t in bb.text])], axis=1)
tfv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3)
X_tfidf = bench("векторизация", "TfidfVectorizer (1–2 граммы)", lambda: tfv.fit_transform(bb.text), len(bb))
X_hash = bench("векторизация", "HashingVectorizer (2^18)", lambda: HashingVectorizer(stop_words="english", ngram_range=(1, 2), n_features=2**18).transform(bb.text), len(bb))
print("TF-IDF:", X_tfidf.shape, " Hashing:", X_hash.shape)
bb[["date", "words", "tone", "neg_share"] + list(THEMES)].tail(4).round(3)

# %% [markdown]
# ### 3.4. Хранилище: Parquet и DuckDB
#
# Все источники сводятся к одной единице — **месяц** — и сохраняются в двух слоях: файлы Parquet (колоночный формат со сжатием) и база DuckDB (встраиваемая аналитическая СУБД с SQL, без сервера). DuckDB поддерживает `INSERT OR REPLACE`, это нужно для обновления: каждый месяц выходят новые данные, а старые значения пересматриваются. Схема — «звезда»: таблица месяцев `dim_month`, справочник категорий `dim_category` и таблицы фактов `fact_retail`, `fact_econ`, `fact_weather`, `fact_text`, `fact_macro`. Тот же код вынесен в `src/etl_merge_update.py`.

# %%
DB = PROC / "consumer_basket.duckdb"
if "db" in globals():  # при повторном запуске ячейки закрываем прежнее подключение
    try: db.close()
    except Exception: pass
if DB.exists(): DB.unlink()
db = duckdb.connect(str(DB))
dim_month = pd.DataFrame({"date": pd.date_range("2015-01-01", "2026-12-01", freq="MS")})
dim_month["year"] = dim_month.date.dt.year; dim_month["month"] = dim_month.date.dt.month
dim_month["season"] = dim_month.month.map({12: "зима", 1: "зима", 2: "зима", 3: "весна", 4: "весна", 5: "весна", 6: "лето", 7: "лето", 8: "лето", 9: "осень", 10: "осень", 11: "осень"})
dim_category = pd.DataFrame(list(CAT_RU.items()), columns=["cat_code", "category"])
fact_retail = retail_long[retail_long.date >= "2015-01-01"][["date", "cat_code", "sales_mln_usd"]]
fact_econ = econ.loc["2015":, ["UNRATE", "UMCSENT", "PSAVERT", "inflation_yoy", "CUUR0000SETB01"]].reset_index()
fact_weather = weather.loc["2015":].reset_index().rename(columns={"index": "date"})
fact_text = bb.drop(columns=["text"]).copy()
with timer("хранение", "запись таблиц в DuckDB"):
    for name, df in [("dim_month", dim_month), ("dim_category", dim_category), ("fact_retail", fact_retail), ("fact_econ", fact_econ),
                     ("fact_weather", fact_weather), ("fact_text", fact_text), ("fact_macro", wb)]:
        db.register("tmp", df); db.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp"); db.unregister("tmp")
print(db.execute("SELECT table_name, estimated_size AS строк FROM duckdb_tables() ORDER BY 1").df())
SQL = """
WITH r AS (SELECT date, cat_code, sales_mln_usd, SUM(sales_mln_usd) OVER (PARTITION BY date) AS total FROM fact_retail)
SELECT m.date, m.season, c.category, 100 * r.sales_mln_usd / r.total AS share,
       e.UNRATE AS unemployment, e.UMCSENT AS sentiment, e.inflation_yoy, w.temp_anom, w.prec_anom, t.tone AS bb_tone
FROM dim_month m JOIN r USING (date) JOIN dim_category c USING (cat_code)
LEFT JOIN fact_econ e USING (date) LEFT JOIN fact_weather w USING (date) LEFT JOIN fact_text t USING (date)
ORDER BY c.category, m.date"""
merged = bench("слияние источников", "DuckDB: продажи + экономика + погода + текст по месяцу", lambda: db.execute(SQL).df())
print(merged.shape); merged[merged.category == "Одежда и обувь"].iloc[63:67]

# %% [markdown]
# У месяцев без выпуска Beige Book (4 из 12 в году) тон пустой: это особенность источника. Проверка обновления: повторная вставка уже существующего месяца через `INSERT OR REPLACE` не создаёт дублей.

# %%
db.execute("CREATE TABLE fact_econ_upd AS SELECT * FROM fact_econ"); db.execute("ALTER TABLE fact_econ_upd ADD PRIMARY KEY (date)")
n1 = db.execute("SELECT COUNT(*) FROM fact_econ_upd").fetchone()[0]
db.execute("INSERT OR REPLACE INTO fact_econ_upd SELECT * FROM fact_econ WHERE date = (SELECT MAX(date) FROM fact_econ)")
print("строк до:", n1, " после повторной вставки:", db.execute("SELECT COUNT(*) FROM fact_econ_upd").fetchone()[0])
db.execute("DROP TABLE fact_econ_upd")

# %% [markdown]
# ## 4. Моделирование: поиск паттернов и их объяснение
#
# ### 4.1. Паттерн «ритм»
#
# Повторяются ли изменения структуры расходов из года в год? Для каждой категории в спокойные 2015–2019 годы строится регрессия доли на месяц года и плавный тренд. R² показывает, какую часть колебаний объясняет повторяющийся годовой рисунок; для сравнения приведён R² модели только с трендом.

# %%
import statsmodels.formula.api as smf
pre = shares.loc["2015":"2019"].copy()
rows = []
for c in CATS:
    d = pd.DataFrame({"y": pre[c].values, "m": pre.index.month, "t": np.arange(len(pre))})
    f_full = smf.ols("y ~ C(m) + t", d).fit(); f_tr = smf.ols("y ~ t", d).fit()
    prof = d.groupby("m").y.mean()
    rows.append({"категория": c, "R² сезон+тренд": f_full.rsquared, "R² только тренд": f_tr.rsquared,
                 "размах по месяцам, п.п.": prof.max() - prof.min(), "пик": int(prof.idxmax()), "минимум": int(prof.idxmin())})
season_tab = pd.DataFrame(rows).round(3)
season_tab

# %%
prof = pre.groupby(pre.index.month).mean(); dev = prof - prof.mean()
fig, ax = plt.subplots(figsize=(10, 5.2))
im = ax.imshow(dev.T.values, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
ax.set_yticks(range(len(CATS))); ax.set_yticklabels(CATS, fontsize=8)
ax.set_xticks(range(12)); ax.set_xticklabels(["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"])
plt.colorbar(im, label="отклонение доли от среднегодовой, п.п."); ax.set_title("Годовой ритм долей категорий, 2015–2019")
savefig("fig01_season_heatmap", "Рисунок 2.1 – Годовой ритм: отклонение доли категории от её среднего уровня по месяцам, 2015–2019 гг.")

# %% [markdown]
# **Выводы по 4.1.** Ритм есть, и он сильный. У 10 категорий из 12 месяц года вместе с трендом объясняет от 87 до 99 % колебаний доли: у одежды 99 %, у интернет-торговли и электроники 97 %, у стройматериалов и продуктов 95 %, у автомобилей 94 %. У мебели 79 %, у автозаправок 71 %: доля бензина зависит и от его цены. Один тренд без сезона объясняет гораздо меньше. Самые заметные пики:
# - **Автомобили:** максимум в марте, минимум в декабре, размах 3,5 п. п.
# - **Одежда, электроника, универмаги, интернет-торговля, спорт и хобби:** максимум в декабре.
# - **Стройматериалы и сад:** максимум в мае.
# - **Автозаправки:** максимум в июле.
# - **Продукты:** максимум в январе, минимум в декабре, когда растут траты на подарки.
#
# **Объяснение.** Пики совпадают с календарём: праздники, сезон поездок, начало садового сезона.

# %% [markdown]
# ### 4.2. Паттерн «перелом» и «устойчивый сдвиг»
#
# Ищем моменты, когда структура расходов меняется скачком. Даты алгоритму не подсказываются. Из долей вычитается годовой ритм 2015–2019 годов (иначе алгоритм находил бы каждое Рождество), затем на ряду из 12 долей запускаются четыре алгоритма библиотеки `ruptures`. Параметр `jump=1` обязателен: по умолчанию проверяется только каждая пятая точка.

# %%
import ruptures as rpt
deseas = shares - prof.loc[shares.index.month].values
Z = ((deseas - deseas.mean()) / deseas.std()).values
pen_tab = {pen: len(rpt.Pelt(model="l2", min_size=3, jump=1).fit(Z).predict(pen=pen)) - 1 for pen in [5, 10, 20, 30, 50]}
print("Штраф PELT → число переломов:", pen_tab)
cps = {}
for name, make, kw in [("PELT (штраф 30)", lambda: rpt.Pelt(model="l2", min_size=3, jump=1), {"pen": 30}),
                       ("Бинарная сегментация (4)", lambda: rpt.Binseg(model="l2", min_size=3, jump=1), {"n_bkps": 4}),
                       ("Динамическое программирование (4)", lambda: rpt.Dynp(model="l2", min_size=3, jump=1), {"n_bkps": 4}),
                       ("Скользящее окно (4)", lambda: rpt.Window(width=12, model="l2", jump=1), {"n_bkps": 4})]:
    bk = bench("точки перелома", name, lambda: make().fit(Z).predict(**kw), len(Z))
    cps[name] = [shares.index[i].strftime("%Y-%m") for i in bk[:-1]]
    print(f"{name}: новый режим начинается с", cps[name])

# %% [markdown]
# **Что происходило в найденные даты.** Сравним экономические показатели и средние доли между переломами. Отрезки названы по событиям, совпавшим с найденными датами.

# %%
per = {"до пандемии 2015–02.2020": ("2015-01", "2020-02"), "локдаун 04–05.2020": ("2020-04", "2020-05"),
       "пандемия 03.2020–06.2021": ("2020-03", "2021-06"), "инфляция 07.2021–06.2023": ("2021-07", "2023-06"),
       "после 07.2023–10.2026": ("2023-07", "2026-10")}
period_tab = pd.DataFrame({k: shares.loc[a:b].mean() for k, (a, b) in per.items()})
period_tab["изменение: после vs до, п.п."] = period_tab.iloc[:, -1] - period_tab.iloc[:, 0]
period_tab["изменение: локдаун vs до, п.п."] = period_tab.iloc[:, 1] - period_tab.iloc[:, 0]
print("Рост цен за 12 мес., максимум по годам, %:"); print(econ.inflation_yoy.loc["2019":"2026"].groupby(lambda d: d.year).max().round(1).to_dict())
print("Безработица: максимум", econ.UNRATE.loc["2020"].max(), "в", econ.UNRATE.loc["2020"].idxmax().strftime("%Y-%m"),
      "| настроения: минимум", econ.UMCSENT.loc["2015":].min(), "в", econ.UMCSENT.loc["2015":].idxmin().strftime("%Y-%m"))
period_tab.round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 5))
for c in ["Продукты (супермаркеты)", "Рестораны и бары", "Интернет и внемагазинная торговля", "Одежда и обувь"]:
    ax.plot(shares.index, shares[c].rolling(3, center=True).mean(), label=c)
for (a, b), col in [(("2020-03-01", "2021-06-30"), "red"), (("2021-07-01", "2023-06-30"), "orange")]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, alpha=0.12)
ax.text(pd.Timestamp("2020-04-01"), ax.get_ylim()[1] * 0.97, "пандемия", fontsize=9); ax.text(pd.Timestamp("2021-09-01"), ax.get_ylim()[1] * 0.97, "высокая инфляция", fontsize=9)
ax.set_ylabel("доля в расходах, % (скользящее среднее 3 мес.)"); ax.legend(fontsize=8); ax.set_title("Доли категорий в 2015–2026 годах")
savefig("fig02_periods", "Рисунок 2.2 – Доли четырёх категорий в 2015–2026 гг. (скользящее среднее за 3 месяца)")

# %% [markdown]
# **Выводы по 4.2.** Три алгоритма из четырёх, не зная дат, нашли переломы в марте 2020, июне 2020, июле 2021 и в 2023 году (июнь или октябрь). Скользящее окно видит только локальные изменения и дало менее согласованные даты. PELT отмечает ещё январь 2018 года, для него внешнего события в данных нет.
#
# **Объяснение.** Даты совпадают с экономическими событиями: март 2020 — локдаун (безработица в апреле 14,8 %), июнь 2020 — начало восстановления, июль 2021 — начало периода, когда цены росли быстрее 4 % в год (максимум 9,1 % в 2022 году), 2023 — спад инфляции. В пик локдауна (апрель–май 2020):
# - **выросли** доли продуктов (с 11,9 до 14,9 %), интернет-торговли (с 10,7 до 17,3 %) и стройматериалов с садом (с 6,4 до 9,1 %);
# - **упали** доли ресторанов (с 12,4 до 8,2 %) и одежды (с 4,6 до 1,2 %).
#
# **Паттерн «устойчивый сдвиг».** Рестораны и стройматериалы потом вернулись к прежней доле. Интернет-торговля закрепилась: её доля после июля 2023 года на 6,0 п. п. выше, чем до пандемии. Автомобили, универмаги, одежда, электроника и мебель потеряли от 0,5 до 1,3 п. п.

# %% [markdown]
# ### 4.3. Паттерн «всплеск»
#
# Короткие отклонения: один-два месяца доля сильно отличается от обычного, потом возвращается. Из доли вычитается годовой ритм и медленный уровень (скользящая медиана за 13 месяцев), остаток стандартизируется. Необычным считается месяц с отклонением больше 2,5 стандартного отклонения. Пандемийные месяцы (03.2020–06.2021) исключены: это уже найденный перелом.

# %%
deseas_m = shares - prof.loc[shares.index.month].values
resid = deseas_m - deseas_m.rolling(13, center=True, min_periods=7).median()
calm_r = resid[~((resid.index >= "2020-03-01") & (resid.index <= "2021-06-01"))]
zsc = (calm_r - calm_r.mean()) / calm_r.std()
an = zsc.stack().rename("z").reset_index(); an.columns = ["date", "категория", "z"]
an = an[an.z.abs() >= 2.5].copy()
an["отклонение, п.п."] = [calm_r.loc[d, c] for d, c in zip(an.date, an["категория"])]
holiday = an.date.dt.month.isin([11, 12])
print(f"Необычных значений: {len(an)} из {zsc.size} ({len(an) / zsc.size:.1%}); в ноябре–декабре: {int(holiday.sum())}, в остальные месяцы: {int((~holiday).sum())}")

# %% [markdown]
# Для месяцев вне ноября–декабря объяснение ищется в тексте: из ближайшего выпуска Beige Book (вышедшего в этот месяц или позже) отбираются предложения со словами, относящимися к категории. Для автозаправок показано изменение цены бензина за месяц.

# %%
KEYS = {"Автомобили и запчасти": r"\bauto|vehicle", "Автозаправки": r"\bgas\b|gasoline|fuel", "Рестораны и бары": r"restaurant|dining",
        "Интернет и внемагазинная торговля": r"online|e-commerce", "Продукты (супермаркеты)": r"grocer", "Одежда и обувь": r"apparel|clothing",
        "Стройматериалы и сад": r"home improvement|garden|building material", "Универмаги и гипермаркеты": r"department store",
        "Аптеки и здоровье": r"pharmac|drugstore", "Мебель и товары для дома": r"furniture|home furnishing",
        "Электроника и техника": r"electronic|appliance", "Спорт, хобби, книги": r"sporting|hobby"}
bb_by_date = bb.set_index("date").text.sort_index()
gas_mom = econ.CUUR0000SETB01.pct_change() * 100
def explain(row):
    nxt = bb_by_date[bb_by_date.index >= row.date]
    if nxt.empty: return pd.Series({"выпуск": "", "предложение из Beige Book": ""})
    sent = [x for x in re.split(r"(?<=[.!?])\s+", nxt.iloc[0]) if re.search(KEYS[row["категория"]], x, re.I)]
    return pd.Series({"выпуск": nxt.index[0].strftime("%Y-%m"), "предложение из Beige Book": sent[0] if sent else "—"})
spikes = an[~holiday].sort_values("date").reset_index(drop=True)
spikes = pd.concat([spikes, spikes.apply(explain, axis=1)], axis=1)
spikes["бензин за месяц, %"] = [round(gas_mom.get(d, np.nan), 1) if c == "Автозаправки" else np.nan for d, c in zip(spikes.date, spikes["категория"])]
spikes.to_csv(BASE / "reports" / "spikes.csv", index=False)
with pd.option_context("display.max_colwidth", 160): display(spikes.assign(date=spikes.date.dt.strftime("%Y-%m")).round(2))

# %%
NOTES_AUTO = {"2021-08-01": ("нехватка микросхем", (-40, -22)), "2024-06-01": ("кибератака на дилеров", (-60, -22)), "2025-04-01": ("покупки до пошлин (ниже порога)", (-70, 18))}
NOTES_GAS = {"2022-03-01": ("бензин +19,8 % за месяц", (-175, 0)), "2022-06-01": ("пик цены бензина", (12, -4))}
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
for k, (c, notes) in enumerate([("Автомобили и запчасти", NOTES_AUTO), ("Автозаправки", NOTES_GAS)]):
    r = resid[c]; ax[k].plot(r.index, r, color="C0", lw=1.2); ax[k].axhline(0, color="grey", lw=0.6)
    ax[k].axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"), color="red", alpha=0.07)
    pts = an[an["категория"] == c]; ax[k].scatter(pts.date, [r[d] for d in pts.date], color="C3", zorder=3, s=30)
    for d, (t, off) in notes.items():
        if pd.Timestamp(d) in r.index: ax[k].annotate(t, (pd.Timestamp(d), r[d]), xytext=off, textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="-", color="grey", lw=0.6))
    ax[k].margins(y=0.15)
    ax[k].set_title(c + ": отклонение доли от годового ритма и медленного уровня, п.п.", fontsize=10)
savefig("fig03_spikes", "Рисунок 2.3 – Отклонения долей автомобилей и автозаправок от годового ритма; точками отмечены необычные месяцы")

# %% [markdown]
# **Выводы по 4.3.** Найдено 50 необычных значений из 1512 (3,3 %), 27 из них в ноябре–декабре: праздничный сезон каждый год проходит немного по-разному, и по месячным данным не сказать почему. Для 9 из 23 остальных объяснение нашлось в данных:
# - **Цены.** Март, май, июнь и июль 2022 года — доля автозаправок выше обычного. Бензин подорожал в марте на 19,8 % за месяц, в мае на 7,8 %, в июне на 9,9 %. В июльском обзоре ФРС пишет, что дорогие продукты и бензин сократили остальные траты.
# - **Перебои с товаром.** Август 2021 и июль 2022 года — доля автомобилей ниже обычного: обзоры объясняют это нехваткой машин у дилеров, в 2021 году называя дефицит микросхем.
# - **Эпидемия.** Январь 2022 года — доля ресторанов резко упала на фоне роста заболеваемости. Июль 2021 года — рестораны выше обычного, обзор пишет об их открытии.
# - **Отдельное событие.** Июнь 2024 года — провал доли автомобилей, обзор называет одной из причин кибератаку на автодилеров.
#
# **Пограничный случай — политика.** Доля автомобилей в марте и апреле 2025 года была выше обычного два месяца подряд (2,17 и 2,48 стандартного отклонения, то есть чуть ниже порога 2,5). ФРС в апрельском обзоре объясняет рост продаж машин тем, что люди спешили купить их до повышения цен из-за пошлин. В июне доля опустилась ниже обычного.
#
# Для остальных 14 месяцев объяснения в используемых данных нет, их мы не толкуем.

# %% [markdown]
# ### 4.4. Проверка погоды как объяснения
#
# Для каждой категории строится регрессия доли на аномалию температуры (°C) и осадков (на 10 мм) с поправкой на месяц и год. Пандемия исключена. Стандартные ошибки устойчивы к гетероскедастичности (HC1).

# %%
dd = shares.copy(); dd["Ta"] = weather.temp_anom.reindex(dd.index); dd["Pa"] = weather.prec_anom.reindex(dd.index) / 10
dd["m"] = dd.index.month; dd["y"] = dd.index.year
calm = dd[~((dd.index >= "2020-03-01") & (dd.index <= "2021-06-01"))]
rows = []
for c in CATS:
    f = smf.ols("s ~ C(m) + C(y) + Ta + Pa", calm.rename(columns={c: "s"})).fit(cov_type="HC1")
    rows.append({"категория": c, "эффект +1 °C, п.п.": f.params["Ta"], "p (температура)": f.pvalues["Ta"],
                 "эффект +10 мм осадков, п.п.": f.params["Pa"], "p (осадки)": f.pvalues["Pa"]})
weather_tab = pd.DataFrame(rows).round(4); weather_tab

# %%
rows = []
for c in ["Стройматериалы и сад", "Одежда и обувь", "Рестораны и бары"]:
    for lab, mm in [("весна", [3, 4, 5]), ("лето", [6, 7, 8]), ("зима", [12, 1, 2])]:
        sub = calm[calm.m.isin(mm)].rename(columns={c: "s"})
        f = smf.ols("s ~ C(m) + C(y) + Ta + Pa", sub).fit(cov_type="HC1")
        rows.append({"категория": c, "сезон": lab, "эффект +1 °C, п.п.": f.params["Ta"], "p": f.pvalues["Ta"], "месяцев": len(sub)})
weather_season = pd.DataFrame(rows).round(3); weather_season

# %%
# Частная регрессия: из доли и из температуры убираются месяц, год и осадки, как в модели выше,
# поэтому наклон линии равен коэффициенту при температуре из таблицы weather_season (весна)
sub = calm[calm.m.isin([3, 4, 5])].rename(columns={"Стройматериалы и сад": "s"})
res_s = smf.ols("s ~ C(m) + C(y) + Pa", sub).fit().resid
res_t = smf.ols("Ta ~ C(m) + C(y) + Pa", sub).fit().resid
k = np.polyfit(res_t, res_s, 1); print(f"Наклон линии: {k[0]:+.3f} п.п. доли на 1 °C")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(res_t, res_s, s=25)
xs = np.linspace(res_t.min(), res_t.max(), 10); ax.plot(xs, np.polyval(k, xs), color="C1")
ax.set_xlabel("отклонение температуры от нормы, °C (за вычетом обычного для месяца и года)"); ax.set_ylabel("отклонение доли от обычного для месяца и года, п.п.")
ax.set_title("Стройматериалы и сад весной: теплее нормы — покупают больше")
savefig("fig04_weather_garden", "Рисунок 2.4 – Доля стройматериалов и сада в весенние месяцы и отклонение температуры от нормы")

# %% [markdown]
# **Выводы по 4.4.** На уровне всей страны погода влияет слабо.
# - Значимый эффект температуры за год есть только у стройматериалов и сада: +0,04 п. п. доли на градус сверх нормы (p = 0,012), весной +0,08 п. п. (p = 0,003). Тёплая весна раньше запускает садовый сезон.
# - Рестораны весной показывают обратную связь (−0,07 п. п. на градус, p = 0,004): доли в сумме дают 100 %, поэтому рост одной категории механически уменьшает другие.
# - Одежда значимо не реагирует, осадки не значимы ни в одной категории.
#
# Погода не создаёт отдельного паттерна, а лишь немного сдвигает весенний пик ритма. Ограничение: погода усреднена по всей территории США.

# %% [markdown]
# ### 4.5. Вклад причин и паттерн «инерция»
#
# **Вклад.** Линейная модель доли на четыре группы признаков: сезон, тренд, погода, экономика. Вклад группы — насколько падает R², если её убрать.

# %%
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
X = pd.DataFrame(index=shares.index)
for m in range(2, 13): X[f"m{m}"] = (shares.index.month == m).astype(int)
X["t"] = np.arange(len(X)) / 12
X["temp_anom"] = weather.temp_anom.reindex(X.index); X["prec_anom"] = weather.prec_anom.reindex(X.index)
X["unemployment"] = econ.UNRATE.reindex(X.index); X["inflation"] = econ.inflation_yoy.reindex(X.index)
X["sentiment"] = econ.UMCSENT.reindex(X.index); X["lockdown"] = ((X.index >= "2020-03-01") & (X.index <= "2021-06-01")).astype(int)
GROUPS = {"сезон": [f"m{m}" for m in range(2, 13)], "тренд": ["t"], "погода": ["temp_anom", "prec_anom"],
          "экономика": ["unemployment", "inflation", "sentiment", "lockdown"]}
print("Пропусков в признаках:", int(X.isna().sum().sum()))
lin = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
full = lin().fit(X, shares); r2_full = r2_score(shares, full.predict(X), multioutput="raw_values")
contrib = {}
for g, cols in GROUPS.items():
    Xd = X.drop(columns=cols); contrib[g] = r2_full - r2_score(shares, lin().fit(Xd, shares).predict(Xd), multioutput="raw_values")
contrib = pd.DataFrame(contrib, index=CATS); contrib["R² полной модели"] = r2_full
contrib.round(3)

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
cc = contrib[["сезон", "экономика", "тренд", "погода"]].clip(lower=0)
cc.plot.barh(stacked=True, ax=ax, color=["#2E5A88", "#C8553D", "#9AA5B1", "#6A994E"])
ax.invert_yaxis(); ax.set_xlabel("уникальный вклад в R² (насколько хуже модель без этой группы)")
ax.set_title("Что сильнее всего определяет долю категории"); ax.legend(fontsize=8)
savefig("fig05_contrib", "Рисунок 2.5 – Уникальный вклад групп причин в объяснение долей категорий")

# %% [markdown]
# **Прогноз.** Модели обучаются на январе 2015 – декабре 2023 года и проверяются на январе 2024 – октябре 2026 года. Базовое правило: доля как в том же месяце прошлого года. Метрика — средняя абсолютная ошибка (MAE) в процентных пунктах.

# %%
tr = X.index < "2024-01-01"; te = ~tr
def mae(p): return float(np.mean(np.abs(shares[te].values - p)))
fc = [{"модель": "как год назад (базовое правило)", "MAE, п.п.": mae(shares.shift(12)[te].values), "обучение, с": 0.0}]
for name, make in [("линейная (Ridge)", lin),
                   ("случайный лес", lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
                   ("градиентный бустинг", lambda: MultiOutputRegressor(GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, random_state=SEED)))]:
    mdl = bench("прогноз", name, lambda: make().fit(X[tr], shares[tr]), int(tr.sum()))
    fc.append({"модель": name, "MAE, п.п.": mae(mdl.predict(X[te])), "обучение, с": TIMINGS[-1]["сек (медиана)"]})
fc = pd.DataFrame(fc).round(3); fc

# %% [markdown]
# **Выводы по 4.5.** Главная причина изменений у категорий разная:
# - **сезон** — у стройматериалов и сада (0,60 R²), автомобилей (0,48), спорта и хобби (0,45), универмагов (0,42), одежды (0,41);
# - **экономика** — у ресторанов (0,64), автозаправок (0,40), аптек (0,30), продуктов (0,22);
# - **тренд** — у интернет-торговли, мебели, электроники;
# - **погода** добавляет не больше 0,006 R².
#
# **Паттерн «инерция».** В прогнозе на 2024–2026 годы ни одна модель не обыграла правило «как в том же месяце прошлого года»: его ошибка 0,26 п. п., у моделей от 0,32 до 0,42 п. п. В обычное время люди тратят так же, как год назад: прошлогодний месяц уже содержит и ритм, и накопленные сдвиги. Экономические показатели нужны, чтобы объяснить потрясения, но не чтобы прогнозировать обычные месяцы.

# %% [markdown]
# ### 4.6. Текст: что компании говорят о покупателях

# %%
yearly = bb.groupby(bb.date.dt.year)[["tone", "neg_share"] + list(THEMES)].mean()
from scipy import stats
j = bb.set_index("date").join(econ[["UMCSENT", "UNRATE", "inflation_yoy"]])
j = j.dropna(subset=["UMCSENT", "UNRATE", "inflation_yoy"])
print("Выпусков с парой в экономических данных:", len(j))
rho_s = stats.spearmanr(j.tone, j.UMCSENT); rho_u = stats.spearmanr(j.tone, j.UNRATE); rho_i = stats.spearmanr(j["цены и инфляция"], j.inflation_yoy)
print(f"Тон обзора и индекс настроений: ρ = {rho_s.statistic:.3f}, p = {rho_s.pvalue:.3f}")
print(f"Тон обзора и безработица: ρ = {rho_u.statistic:.3f}, p = {rho_u.pvalue:.3f}")
print(f"Частота слов о ценах и инфляция: ρ = {rho_i.statistic:.3f}, p = {rho_i.pvalue:.3f}")
print("Самые негативные выпуски:"); print(bb.nsmallest(4, "tone")[["date", "tone", "neg_share"]].round(3))
yearly.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].plot(bb.date, bb.tone, "o-", ms=3); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_title("Тон обзоров Beige Book (VADER)")
for k in ["пандемия", "пошлины", "разборчивость покупателей"]:
    ax[1].plot(yearly.index, yearly[k], "o-", label=k)
ax[1].set_title("Частота тем, слов на 1000"); ax[1].legend(fontsize=8)
savefig("fig06_beige", "Рисунок 2.6 – Тон обзоров Beige Book и частота тем по годам")

# %% [markdown]
# **Выводы по 4.6.** Тон обзоров самый низкий в 2020 году (минимум в апреле–мае) и в 2025 году. Он согласуется с индексом потребительских настроений: ρ = 0,27, p = 0,016 (79 выпусков); с безработицей связи нет (p = 0,459). По частоте слов видна смена тем: 2020 год — пандемия, 2018–2019 и 2025–2026 годы — пошлины (максимум 7,0 на 1000 слов в 2025 году). Слова о разборчивости покупателей (price-sensitive, selective, discount) в 2017–2019 годах почти не встречались, а в 2024–2026 годах — от 2,6 до 4,7 на 1000 слов.

# %% [markdown]
# ### 4.7. Годовой фон США: XML Всемирного банка

# %%
wbp = wb.pivot_table(index="year", columns="indicator_id", values="value")
print(wbp.round(2))

# %% [markdown]
# **Выводы по 4.7.** Годовые данные подтверждают масштаб потрясений: потребление на душу в США упало в 2020 году на 2,9 % и выросло в 2021-м на 8,6 %, инфляция достигла 8,0 % в 2022 году. Это фон для найденных переломов.

# %% [markdown]
# ## 5. Оценка
#
# ### 5.1. Замеры времени

# %%
T = pd.DataFrame(TIMINGS); T.to_csv(BASE / "reports" / "timings.csv", index=False); T

# %% [markdown]
# **Выводы по времени.** Разбор реляционного файла занимает 0,05 с. На соединении его таблиц (59 234 строки) Polars и DuckDB быстрее pandas в 2–3,5 раза. Обход XML деревом быстрее и точнее `read_xml`. HashingVectorizer немного быстрее TF-IDF, но не хранит словарь. На месячных рядах все методы укладываются в доли секунды, и выбор определяется качеством. Случайный лес и бустинг обучаются в сотни раз дольше линейной модели и при этом проигрывают простому правилу.

# %% [markdown]
# ### 5.2. Найденные паттерны
#
# | Паттерн | Что найдено | С чем связан |
# |---|---|---|
# | Ритм | у 10 категорий из 12 месяц года с трендом объясняет 87–99 % колебаний доли | сезон: праздники, поездки, садовый сезон |
# | Перелом | алгоритмы без подсказки нашли 03.2020, 06.2020, 07.2021 и 2023 год | экономика: пандемия, высокая инфляция |
# | Устойчивый сдвиг | интернет-торговля осталась на 6,0 п. п. выше, чем до пандемии | потрясение 2020 года |
# | Всплеск | 50 необычных значений, для 9 из 23 вне праздников найдено объяснение | цены на бензин, нехватка машин, эпидемия, кибератака; пошлины 2025 года — пограничный случай |
# | Инерция | правило «как год назад» точнее моделей (0,26 против 0,32–0,42 п. п.) | привычки покупателей |
#
# Погода отдельного паттерна не даёт: значимо только то, что тёплая весна усиливает садовый сезон.
#
# ## 6. Рекомендации
#
# 1. Перед анализом спроса убирать годовой ритм, иначе любой декабрь выглядит как изменение предпочтений.
# 2. Для краткосрочного прогноза структуры расходов в спокойное время использовать правило «как в том же месяце прошлого года».
# 3. Следить за экономическими показателями и тоном деловых обзоров, чтобы заметить смену режима: с февраля по апрель 2020 года доля ресторанов упала с 13,7 до 7,7 %.
# 4. Отличать короткий всплеск от устойчивого сдвига: интернет-торговля после пандемии не вернулась, а всплески из-за цен на бензин или нехватки машин прошли за один-два месяца. Объявленные заранее политические решения, например пошлины, могут вызвать покупки впрок и последующий провал, который не означает смены предпочтений.
# 5. Погоду учитывать только для садового сезона весной.
#
# ## 7. Ограничения и внедрение
#
# - Данные о продажах относятся ко всей территории США и к категориям магазинов, а не к отдельным товарам.
# - Погода усреднена по стране.
# - Доли посчитаны в текущих ценах, поэтому в период инфляции часть сдвига объясняется ценами.
# - Последний месяц (октябрь 2026) — предварительная оценка Бюро переписи.
#
# Результаты собраны в дашборд `dashboard/dashboard.html` (скрипт `src/build_dashboard.py`). Хранилище обновляется скриптом `src/etl_merge_update.py`, загрузка данных — `src/fetch_sources.py`.

# %%
shares.to_parquet(PROC / "shares.parquet"); weather.to_parquet(PROC / "weather.parquet"); econ.to_parquet(PROC / "econ.parquet")
bb.drop(columns=["text"]).to_parquet(PROC / "beige_features.parquet")
for n, t in [("season_tab", season_tab), ("period_tab", period_tab), ("weather_tab", weather_tab), ("weather_season", weather_season),
             ("contrib", contrib), ("forecast", fc), ("beige_yearly", yearly), ("worldbank_usa", wb)]:
    t.to_csv(BASE / "reports" / f"{n}.csv")
json.dump({"cps_month": cps}, open(BASE / "reports" / "changepoints.json", "w"), ensure_ascii=False, indent=1)
print("Готово")

