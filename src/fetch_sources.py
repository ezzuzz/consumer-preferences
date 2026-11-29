"""Загрузка исходных данных в data/raw.

Запуск из корня проекта:  python src/fetch_sources.py [--skip-beigebook]

Источники:
  1. Розничные продажи по категориям — реляционный набор Census MARTS (zip с одним CSV из нескольких связанных таблиц).
  2. Экономические показатели — CSV с сайта FRED, ключ не нужен.
  3. Погода — JSON API NOAA Climate at a Glance.
  4. Макропоказатели США — XML API Всемирного банка.
  5. Обзоры Beige Book: 2017 – май 2020 из архива на GitHub (txt), остальные — страницы сайта ФРС.
"""
import argparse, re, shutil, subprocess, tempfile, time
from pathlib import Path
import requests

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
HEAD = {"User-Agent": "Mozilla/5.0 (coursework data collection)"}

ECON = ["UNRATE", "UMCSENT", "PSAVERT", "CPIAUCNS", "CUUR0000SAF11", "CUUR0000SEFV", "CUUR0000SETB01"]
WB_INDICATORS = ["NE.CON.PRVT.PC.KD.ZG", "FP.CPI.TOTL.ZG", "NE.CON.PRVT.ZS"]


def get(url, **kw):
    r = requests.get(url, headers=HEAD, timeout=120, **kw); r.raise_for_status(); return r


def fetch_marts():
    out = RAW / "census_retail"; out.mkdir(parents=True, exist_ok=True)
    (out / "MARTS-mf.zip").write_bytes(get("https://www.census.gov/econ_getzippedfile/?programCode=MARTS").content)
    print("Census MARTS: MARTS-mf.zip")


def fetch_fred(ids, path, start):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={','.join(ids)}&cosd={start}"
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(get(url).content)
    print("FRED:", path.name, len(path.read_text().splitlines()) - 1, "строк")


def fetch_noaa():
    out = RAW / "noaa"; out.mkdir(parents=True, exist_ok=True)
    for el, name in [("tavg", "noaa_tavg.json"), ("pcp", "noaa_pcp.json")]:
        url = f"https://www.ncei.noaa.gov/access/monitoring/climate-at-a-glance/national/time-series/110/{el}/1/0/1895-2026/data.json"
        (out / name).write_bytes(get(url).content); print("NOAA:", name)


def fetch_worldbank():
    out = RAW / "worldbank"; out.mkdir(parents=True, exist_ok=True)
    for ind in WB_INDICATORS:
        url = f"https://api.worldbank.org/v2/country/USA/indicator/{ind}?format=xml&date=2010:2025&per_page=100"
        (out / f"WB_{ind}_USA_2010_2025.xml").write_bytes(get(url).content); print("World Bank:", ind)


def git_clone(url, dst):
    subprocess.run(["git", "clone", "--depth", "1", "-q", url, str(dst)], check=True)


def fetch_beigebook(years=range(2017, 2027)):
    """2017 – май 2020: GitHub-архив oscarsuen/beige-book; далее — страницы ФРС (сохраняется HTML)."""
    out = RAW / "beigebook" / "raw"; out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        git_clone("https://github.com/oscarsuen/beige-book", Path(tmp) / "bb")
        for f in sorted((Path(tmp) / "bb" / "txt").glob("20*/*/*-su.txt")):
            y, m = f.name.split("-")[:2]
            if 2017 <= int(y) <= 2020:
                shutil.copy(f, out / f"{y}-{m}.txt")
    have = {p.stem for p in out.glob("*")}
    for y in years:
        page = ("https://www.federalreserve.gov/monetarypolicy/publications/beige-book-default.htm" if y == 2026
                else f"https://www.federalreserve.gov/monetarypolicy/beigebook{y}.htm")
        links = sorted(set(re.findall(r'href="(/monetarypolicy/beigebook\d{6,8}(?:-summary)?\.htm)"', get(page).text)))
        for link in links:
            ym = re.search(r"beigebook(\d{6})", link).group(1); key = f"{ym[:4]}-{ym[4:]}"
            if key in have:
                continue
            html = get("https://www.federalreserve.gov" + link).text
            (out / f"{key}.html").write_text(html, encoding="utf-8"); have.add(key)
            print("Beige Book:", key); time.sleep(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-beigebook", action="store_true")
    a = ap.parse_args()
    fetch_marts()
    fetch_fred(ECON, RAW / "economy" / "fred_econ.csv", "1980-01-01")
    fetch_noaa(); fetch_worldbank()
    if not a.skip_beigebook:
        fetch_beigebook()
