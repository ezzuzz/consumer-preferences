"""Слияние источников в хранилище DuckDB и его инкрементальное обновление.

Запуск из корня проекта:  python src/etl_merge_update.py [--rebuild]

Хранилище data/processed/consumer_basket_etl.duckdb, схема «звезда»:
  marts_*       таблицы реляционного набора Census MARTS как есть (справочники и значения)
  dim_month     месяцы 2015–2026: год, месяц, сезон
  dim_category  12 категорий розницы
  fact_retail   продажи без сезонной корректировки, PK (date, cat_code)
  fact_econ     безработица, настроения, сбережения, рост цен, цена бензина (FRED), PK (date)
  fact_weather  температура и осадки, аномалии к норме 1991–2020 (NOAA JSON), PK (date)
  fact_macro    индикаторы Всемирного банка по США (XML), PK (indicator_id, year)
  fact_text     общенациональные резюме Beige Book, PK (date)
  v_basket      представление: доли категорий и все факторы по месяцу

Повторный запуск без --rebuild не создаёт дублей: ряды пишутся через INSERT OR REPLACE
(пересмотренные значения заменяются, новые месяцы добавляются), тексты Beige Book
добавляются только для новых выпусков.
"""
import argparse, io, json, re, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import duckdb
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW, PROC = BASE / "data" / "raw", BASE / "data" / "processed"
DB = PROC / "consumer_basket_etl.duckdb"
CAT_RU = {"441": "Автомобили и запчасти", "442": "Мебель и товары для дома", "443": "Электроника и техника",
          "444": "Стройматериалы и сад", "4451": "Продукты (супермаркеты)", "446": "Аптеки и здоровье", "447": "Автозаправки",
          "448": "Одежда и обувь", "451": "Спорт, хобби, книги", "452": "Универмаги и гипермаркеты",
          "454": "Интернет и внемагазинная торговля", "722": "Рестораны и бары"}
DDL = """
CREATE TABLE IF NOT EXISTS fact_retail (date DATE, cat_code VARCHAR, sales_mln_usd DOUBLE, loaded_at TIMESTAMP, PRIMARY KEY (date, cat_code));
CREATE TABLE IF NOT EXISTS fact_econ (date DATE, unemployment DOUBLE, sentiment DOUBLE, saving_rate DOUBLE, cpi DOUBLE, gasoline_cpi DOUBLE, inflation_yoy DOUBLE, loaded_at TIMESTAMP, PRIMARY KEY (date));
CREATE TABLE IF NOT EXISTS fact_weather (date DATE, temp_c DOUBLE, temp_anom DOUBLE, prec_mm DOUBLE, prec_anom DOUBLE, loaded_at TIMESTAMP, PRIMARY KEY (date));
CREATE TABLE IF NOT EXISTS fact_macro (indicator_id VARCHAR, year INTEGER, value DOUBLE, loaded_at TIMESTAMP, PRIMARY KEY (indicator_id, year));
CREATE TABLE IF NOT EXISTS fact_text (date DATE, words INTEGER, text VARCHAR, loaded_at TIMESTAMP, PRIMARY KEY (date));
"""


def upsert(con, table, df):
    df = df.copy(); df["loaded_at"] = pd.Timestamp.now()
    con.register("tmp", df); con.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM tmp"); con.unregister("tmp")
    return len(df)


def read_marts():
    raw = zipfile.ZipFile(RAW / "census_retail" / "MARTS-mf.zip").read("MARTS-mf.csv").decode("utf-8").replace("\r\n", "\n")
    secs = {}
    for block in raw.split("\n\n"):
        block = block.strip("\n")
        if block:
            name, _, body = block.partition("\n"); secs[name.strip()] = body
    keep = {"CATEGORIES": "marts_categories", "DATA TYPES": "marts_data_types", "ERROR TYPES": "marts_error_types",
            "GEO LEVELS": "marts_geo_levels", "TIME PERIODS": "marts_time_periods", "DATA": "marts_data"}
    return {keep[k]: pd.read_csv(io.StringIO(v), dtype={"val": str}) for k, v in secs.items() if k in keep}


def load_retail(con):
    for name, df in read_marts().items():  # исходные таблицы реляционного набора сохраняются как есть
        con.register("tmp", df); con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp"); con.unregister("tmp")
    codes = ",".join(f"'{k}'" for k in CAT_RU)
    df = con.execute(f"""
        SELECT strptime(p.per_name, '%b-%Y')::DATE AS date, c.cat_code, CAST(d.val AS DOUBLE) AS sales_mln_usd
        FROM marts_data d JOIN marts_categories c USING (cat_idx) JOIN marts_time_periods p USING (per_idx)
        JOIN marts_data_types t USING (dt_idx)
        WHERE t.dt_code = 'SM' AND d.is_adj = 0 AND d.et_idx = 0 AND c.cat_code IN ({codes})
          AND strptime(p.per_name, '%b-%Y') >= DATE '2015-01-01'""").df()
    return upsert(con, "fact_retail", df)


def load_econ(con):
    e = pd.read_csv(RAW / "economy" / "fred_econ.csv", parse_dates=["observation_date"]).set_index("observation_date").loc["2014-01-01":]
    e = e.interpolate(limit=1, limit_area="inside")  # октябрь 2025: данные BLS не публиковались
    e["inflation_yoy"] = e.CPIAUCNS.pct_change(12) * 100
    out = e.loc["2015":, ["UNRATE", "UMCSENT", "PSAVERT", "CPIAUCNS", "CUUR0000SETB01", "inflation_yoy"]].dropna().reset_index()
    return upsert(con, "fact_econ", out)


def load_weather(con):
    def series(fn):
        js = json.load(open(RAW / "noaa" / fn))
        return pd.Series({pd.Timestamp(k[:4] + "-" + k[4:] + "-01"): v["value"] for k, v in js["data"].items()})
    def anom(s):
        b = s.loc["1991":"2020"]; return s - s.index.month.map(b.groupby(b.index.month).mean()).values
    t = (series("noaa_tavg.json") - 32) * 5 / 9; p = series("noaa_pcp.json") * 25.4
    w = pd.DataFrame({"temp_c": t, "temp_anom": anom(t), "prec_mm": p, "prec_anom": anom(p)}).loc["2015":]
    return upsert(con, "fact_weather", w.reset_index().rename(columns={"index": "date"}))


def load_macro(con):
    ns = {"wb": "http://www.worldbank.org"}; rec = []
    for f in sorted((RAW / "worldbank").glob("*.xml")):
        for d in ET.parse(f).getroot().findall("wb:data", ns):
            if d.find("wb:countryiso3code", ns).text != "USA":
                continue
            v = d.find("wb:value", ns).text
            rec.append((d.find("wb:indicator", ns).get("id"), int(d.find("wb:date", ns).text), float(v) if v else None))
    return upsert(con, "fact_macro", pd.DataFrame(rec, columns=["indicator_id", "year", "value"]))


def summary_text(raw, suffix):
    if suffix == ".html":
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S); raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", raw).replace("**", "").replace("####", "")
    i = raw.find("Overall Economic Activity"); j = raw.find("Highlights by Federal Reserve District", i)
    if j < 0: j = raw.find("Highlights by District", i)
    return re.sub(r"\s+", " ", raw[i:j] if j > 0 else raw[i:]).strip()


def append_text(con):
    have = {str(d)[:7] for (d,) in con.execute("SELECT date FROM fact_text").fetchall()}
    rows = []
    for f in sorted((RAW / "beigebook" / "raw").glob("*")):
        if f.stem in have: continue
        t = summary_text(f.read_text(encoding="utf-8", errors="ignore"), f.suffix)
        rows.append((pd.Timestamp(f.stem + "-01"), len(t.split()), t)); have.add(f.stem)
    if rows: upsert(con, "fact_text", pd.DataFrame(rows, columns=["date", "words", "text"]))
    return len(rows)


def build_dims_and_view(con):
    m = pd.DataFrame({"date": pd.date_range("2015-01-01", "2026-12-01", freq="MS")})
    m["year"] = m.date.dt.year; m["month"] = m.date.dt.month
    m["season"] = m.month.map({12: "зима", 1: "зима", 2: "зима", 3: "весна", 4: "весна", 5: "весна", 6: "лето", 7: "лето", 8: "лето", 9: "осень", 10: "осень", 11: "осень"})
    cat = pd.DataFrame(list(CAT_RU.items()), columns=["cat_code", "category"])
    for name, df in [("dim_month", m), ("dim_category", cat)]:
        con.register("t", df); con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM t"); con.unregister("t")
    con.execute("""
    CREATE OR REPLACE VIEW v_basket AS
    WITH r AS (SELECT date, cat_code, sales_mln_usd, SUM(sales_mln_usd) OVER (PARTITION BY date) AS total FROM fact_retail)
    SELECT m.date, m.season, c.category, 100 * r.sales_mln_usd / r.total AS share,
           e.unemployment, e.sentiment, e.inflation_yoy, w.temp_anom, w.prec_anom, t.words AS bb_words
    FROM dim_month m JOIN r USING (date) JOIN dim_category c USING (cat_code)
    LEFT JOIN fact_econ e USING (date) LEFT JOIN fact_weather w USING (date) LEFT JOIN fact_text t USING (date)""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    PROC.mkdir(parents=True, exist_ok=True)
    if a.rebuild and DB.exists(): DB.unlink()
    con = duckdb.connect(str(DB)); con.execute(DDL)
    for name, fn in [("розничные продажи (реляционный набор MARTS)", load_retail), ("экономика (CSV)", load_econ),
                     ("погода (JSON)", load_weather), ("Всемирный банк (XML)", load_macro), ("Beige Book (текст), новых выпусков", append_text)]:
        t0 = time.perf_counter(); n = fn(con); print(f"{name}: {n} строк, {time.perf_counter() - t0:.2f} c")
    build_dims_and_view(con)
    print(con.execute("SELECT table_name, estimated_size AS rows FROM duckdb_tables() ORDER BY 1").df().to_string(index=False))
    print(con.execute("SELECT category, ROUND(AVG(share), 2) AS share FROM v_basket GROUP BY 1 ORDER BY 2 DESC").df().to_string(index=False))
    con.close()
