"""Интерактивный дашборд dashboard/dashboard.html по результатам ноутбука.
Запуск из корня проекта после выполнения notebooks/coursework.ipynb:  python src/build_dashboard.py
По умолчанию библиотека plotly встроена в страницу и файл открывается без интернета;
с ключом --cdn получается лёгкая версия (около 1 МБ), которой для открытия нужен интернет.
"""
from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import sys
CDN = "--cdn" in sys.argv  # облегчённая версия: библиотека plotly загружается из интернета

BASE = Path(__file__).resolve().parents[1]
PROC, REP, OUT = BASE / "data" / "processed", BASE / "reports", BASE / "dashboard"
OUT.mkdir(exist_ok=True)
TPL, BLUE, RED, GREEN, GREY = "plotly_white", "#2E5A88", "#C8553D", "#6A994E", "#8A8A8A"
MONTHS = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]

S = pd.read_parquet(PROC / "shares.parquet")
E = pd.read_parquet(PROC / "econ.parquet")
B = pd.read_parquet(PROC / "beige_features.parquet")
CP = json.load(open(REP / "changepoints.json"))
season = pd.read_csv(REP / "season_tab.csv", index_col=0)
period = pd.read_csv(REP / "period_tab.csv")
wtab = pd.read_csv(REP / "weather_tab.csv", index_col=0)
wseas = pd.read_csv(REP / "weather_season.csv", index_col=0)
contrib = pd.read_csv(REP / "contrib.csv", index_col=0)
fc = pd.read_csv(REP / "forecast.csv", index_col=0)
by = pd.read_csv(REP / "beige_yearly.csv")
wb = pd.read_csv(REP / "worldbank_usa.csv", index_col=0)
figs = []


def add(title, note, fig, h=460):
    fig.update_layout(template=TPL, height=h, margin=dict(l=60, r=30, t=40, b=50), legend=dict(orientation="h", y=-0.18))
    figs.append((title, note, fig))


# 1. Сезонный профиль: отклонение доли в месяце от среднегодовой (без пандемии)
# те же спокойные 2015–2019 годы, что на рисунке 2.1 записки и в ноутбуке
pre = S.loc["2015":"2019"]
prof = pre.groupby(pre.index.month).mean(); dev = prof - prof.mean()
dev = dev[season.sort_values("размах по месяцам, п.п.", ascending=False)["категория"]]
f = go.Figure(go.Heatmap(z=dev.T.values, x=MONTHS, y=dev.columns, colorscale="RdBu_r", zmid=0,
                         colorbar=dict(title="п. п."), hovertemplate="%{y}<br>%{x}: %{z:+.2f} п. п.<extra></extra>"))
add("Паттерн «ритм»: как доли категорий меняются в течение года",
    "Цвет показывает, насколько доля категории в этом месяце выше (красный) или ниже (синий) её среднего уровня за год. "
    "Пики совпадают с календарём: автомобили в марте, сад в мае, автозаправки летом, одежда, электроника и интернет в декабре. Расчёт по спокойным 2015–2019 годам.", f, 520)

# 2. Доли во времени и точки перелома
f = go.Figure()
show = ["Интернет и внемагазинная торговля", "Рестораны и бары", "Продукты (супермаркеты)", "Одежда и обувь"]
for c in S.columns:
    f.add_trace(go.Scatter(x=S.index, y=S[c], name=c, mode="lines", visible=True if c in show else "legendonly"))
for a, b, txt, col in [("2020-03-01", "2021-07-01", "пандемия", "rgba(200,85,61,0.10)"), ("2021-07-01", "2023-07-01", "высокая инфляция", "rgba(224,164,88,0.12)")]:
    f.add_vrect(x0=a, x1=b, fillcolor=col, line_width=0, annotation_text=txt, annotation_position="top left")
for d in CP["cps_month"]["PELT (штраф 30)"]:
    f.add_vline(x=d + "-01", line_dash="dot", line_color=GREY)
f.update_yaxes(title="доля в розничных продажах, %")
add("Паттерн «перелом»: доли категорий и точки перелома",
    "Пунктир показывает месяцы, где метод PELT без подсказки нашёл перелом в структуре расходов: 2018-01, 2020-03, 2020-06, 2021-07, 2023-10. "
    "Остальные категории включаются щелчком по легенде. Доля интернет-торговли выросла с 10,7 % до пандемии до 16,7 % после июля 2023 года и назад не вернулась.", f, 520)

# 3. Изменение долей: локдаун и «после» против «до»
p = period.set_index("category").sort_values("изменение: после vs до, п.п.")
f = go.Figure([go.Bar(y=p.index, x=p["изменение: локдаун vs до, п.п."], orientation="h", name="локдаун 04–05.2020 против 2015–02.2020", marker_color=RED),
               go.Bar(y=p.index, x=p["изменение: после vs до, п.п."], orientation="h", name="07.2023–10.2026 против 2015–02.2020", marker_color=BLUE)])
f.update_layout(barmode="group"); f.update_xaxes(title="изменение доли, п. п.")
add("Паттерн «устойчивый сдвиг»: что сдвинулось надолго, а что вернулось",
    "Красные столбцы показывают резкий сдвиг во время локдауна, синие показывают, что осталось через три года. "
    "Рестораны и стройматериалы вернулись к прежним долям, интернет-торговля закрепила прирост, одежда, автомобили и универмаги потеряли от 1,0 до 1,3 п. п.", f, 520)

# 4. Экономический фон
e = E.loc["2015":]
f = go.Figure([go.Scatter(x=e.index, y=e.UNRATE, name="безработица, %", line_color=RED),
               go.Scatter(x=e.index, y=e.inflation_yoy, name="рост цен за год, %", line_color="#E0A458"),
               go.Scatter(x=e.index, y=e.UMCSENT, name="индекс настроений потребителей (правая ось)", line_color=BLUE, yaxis="y2")])
f.update_layout(yaxis=dict(title="%"), yaxis2=dict(title="индекс", overlaying="y", side="right"))
add("Объяснение переломов: экономический фон США",
    "Найденные даты переломов совпадают с экономическими событиями. Безработица достигла 14,8 % в апреле 2020 года, рост цен 9,1 % в июне 2022 года, индекс настроений опустился до 44,8 в мае 2026 года. "
    "Данные BLS за октябрь 2025 года не публиковались из-за остановки работы правительства, на графике месяц заполнен соседними значениями.", f)

# Всплески: необычные месяцы
SP = pd.read_csv(REP / "spikes.csv", parse_dates=["date"])
prof15 = S.loc["2015":"2019"].groupby(S.loc["2015":"2019"].index.month).mean()
dev15 = S - prof15.loc[S.index.month].values
res15 = dev15 - dev15.rolling(13, center=True, min_periods=7).median()
res15.loc["2020-03-01":"2021-06-01"] = None  # пандемия исключена из поиска всплесков
NOTES = {("Автомобили и запчасти", "2021-08"): "нехватка микросхем", ("Автомобили и запчасти", "2022-07"): "мало машин у дилеров",
         ("Автомобили и запчасти", "2024-06"): "кибератака на дилеров", 
         ("Автозаправки", "2022-03"): "бензин +19,8 % за месяц", ("Автозаправки", "2022-06"): "пик цены бензина", ("Автозаправки", "2022-05"): "бензин +7,8 % за месяц", ("Автозаправки", "2022-07"): "дорогой бензин сократил другие траты",
         ("Рестораны и бары", "2022-01"): "рост заболеваемости", ("Рестораны и бары", "2021-07"): "открытие после ограничений"}
f = go.Figure()
for c, col in [("Автомобили и запчасти", BLUE), ("Автозаправки", "#E0A458"), ("Рестораны и бары", RED)]:
    f.add_trace(go.Scatter(x=res15.index, y=res15[c], name=c, mode="lines", line=dict(color=col, width=1.4)))
    q = SP[SP["категория"] == c]
    f.add_trace(go.Scatter(x=q.date, y=[res15.loc[d, c] for d in q.date], mode="markers", marker=dict(color=col, size=9, line=dict(color="#222", width=1)),
                           name=c + ": необычный месяц", text=[NOTES.get((c, d.strftime("%Y-%m")), "объяснения в данных нет") for d in q.date],
                           hovertemplate="%{x|%Y-%m}: %{y:+.2f} п. п.<br>%{text}<extra></extra>"))
f.add_vrect(x0="2020-03-01", x1="2021-07-01", fillcolor="rgba(200,85,61,0.08)", line_width=0, annotation_text="пандемия: исключена из поиска", annotation_position="top left")
f.update_yaxes(title="отклонение доли от годового ритма, п. п.")
add("Паттерн «всплеск»: необычные месяцы и их причины",
    "Найдено 50 необычных значений (больше 2,5 стандартного отклонения), 27 из них в ноябре–декабре. Для 9 из 23 остальных объяснение нашлось в обзорах ФРС "
    "и ценах: бензин весной–летом 2022 года, нехватка машин у дилеров в 2021–2022 годах, рост заболеваемости в январе 2022 года, кибератака на автодилеров в июне 2024 года. "
    "Пограничный случай — март–апрель 2025 года: доля автомобилей выше обычного (чуть ниже порога), ФРС объясняет это покупками до повышения пошлин. Причина видна при наведении на точку.", f, 480)

# 5. Погода
w = wtab.set_index("категория").sort_values("эффект +1 °C, п.п.")
col = [GREEN if pv < 0.05 else "#C9C9C9" for pv in w["p (температура)"]]
f = go.Figure(go.Bar(y=w.index, x=w["эффект +1 °C, п.п."], orientation="h", marker_color=col,
                     customdata=w["p (температура)"], hovertemplate="%{y}: %{x:+.3f} п. п., p = %{customdata:.3f}<extra></extra>"))
spring = wseas[wseas["сезон"] == "весна"].set_index("категория")
f.update_xaxes(title="изменение доли при месяце теплее нормы на 1 °C, п. п.")
txt = "; ".join((f"{k.split(' и ')[0].lower()} весной {v:+.3f} п. п. (p = {pv:.3f})").replace(".", ",").replace("-", "−").replace("п, п,", "п. п.") for k, v, pv in zip(spring.index, spring["эффект +1 °C, п.п."], spring["p"]) if pv < 0.05)
add("Проверка погоды как объяснения: влияет слабо и только на сад весной",
    "Зелёным отмечены значимые эффекты (p < 0,05). Сезон и год учтены в модели, пандемия исключена. Аномально тёплый месяц поднимает долю товаров для сада; "
    f"по сезонам: {txt}. Осадки не значимы ни для одной категории.", f, 480)

# 6. Вклад групп факторов
c = contrib.drop(columns="R² полной модели").sort_values("сезон")
f = go.Figure([go.Bar(y=c.index, x=c[k], name=k, orientation="h", marker_color=m) for k, m in zip(["сезон", "экономика", "тренд", "погода"], ["#2E5A88", "#C8553D", "#9AA5B1", "#6A994E"])])
f.update_layout(barmode="stack"); f.update_xaxes(title="на сколько падает R², если убрать группу факторов")
add("Что сильнее объясняет паттерны: сезон, погода или экономика",
    "Чем длиннее отрезок, тем больше модель теряет без этой группы. Для ресторанов и автозаправок главной оказалась экономика, для сада и автомобилей сезон. Погода почти ничего не добавляет.", f, 520)

# 7. Прогноз
f = go.Figure(go.Bar(x=fc["модель"], y=fc["MAE, п.п."], marker_color=[GREEN] + [BLUE] * (len(fc) - 1), text=fc["MAE, п.п."], textposition="outside"))
f.update_yaxes(title="средняя ошибка доли, п. п.")
add("Паттерн «инерция»: прогноз долей на 2024–2026 годы",
    "Модели обучены на данных до декабря 2023 года и проверены на январе 2024 – октябре 2026 года. Простое правило «доля как год назад» ошиблось меньше всех моделей: в обычное время люди тратят так же, как год назад.", f, 420)

# 8. Beige Book
f = go.Figure([go.Scatter(x=B.date, y=B.tone, name="тон выпуска Beige Book (VADER)", mode="lines+markers", line_color=BLUE),
               go.Scatter(x=e.index, y=e.UMCSENT, name="индекс настроений (правая ось)", line_color=GREY, yaxis="y2")])
f.update_layout(yaxis=dict(title="средний тон предложений"), yaxis2=dict(title="индекс", overlaying="y", side="right"))
add("Тексты ФРС: тон обзоров и настроения потребителей",
    "Тон 80 обзоров Beige Book 2017–2026 годов связан с индексом настроений (ρ = 0,27, p = 0,016). Самые негативные выпуски вышли в апреле и мае 2020 года, затем в феврале и мае 2025 года.", f)

topics = ["цены и инфляция", "пошлины", "пандемия", "онлайн", "разборчивость покупателей"]
f = go.Figure([go.Bar(x=by.date, y=by[t], name=t) for t in topics])
f.update_layout(barmode="group"); f.update_yaxes(title="упоминаний на 1000 слов"); f.update_xaxes(dtick=1)
add("О чём писала ФРС по годам",
    "Пошлины упоминались чаще всего в 2025 году (7,0 на 1000 слов), пандемия в 2020-м. Слова о разборчивости покупателей почти не встречались до 2024 года.", f)

# Всемирный банк: годовой фон США
f = go.Figure()
for ind, nm, col in [("NE.CON.PRVT.PC.KD.ZG", "рост потребления домохозяйств на душу", BLUE), ("FP.CPI.TOTL.ZG", "инфляция", RED)]:
    q = wb[wb.indicator_id == ind].sort_values("year")
    f.add_trace(go.Scatter(x=q.year, y=q.value, name=nm, mode="lines+markers", line_color=col))
f.update_yaxes(title="% за год")
add("Годовой фон США (Всемирный банк, XML)",
    "Потребление домохозяйств на душу населения упало в 2020 году на 2,9 % и выросло в 2021 году на 8,6 %. Инфляция достигла 8,0 % в 2022 году.", f, 400)

kpi = [("12", "категорий розницы, 2015–10.2026"), ("5 паттернов", "ритм, перелом, сдвиг, всплеск, инерция"),
       ("+6,0 п. п.", "прирост доли интернет-торговли после пандемии"), ("59 234", "строки реляционного набора Census MARTS"), ("80", "обзоров ФРС 2017–2026")]
html = ["<!DOCTYPE html><html lang='ru'><head><meta charset='utf-8'><title>Изменчивость потребительских предпочтений</title>",
        "<style>body{font-family:Arial,sans-serif;max-width:1150px;margin:24px auto;color:#222;padding:0 16px}h1{font-size:26px}"
        "h2{font-size:19px;margin:34px 0 6px}p{line-height:1.45;margin:4px 0 8px}.kpi{display:flex;gap:12px;flex-wrap:wrap}"
        ".k{flex:1;min-width:170px;background:#F2F5F9;border-radius:8px;padding:12px}.k b{font-size:24px;color:#2E5A88;display:block}"
        "nav a{margin-right:10px;font-size:13px}</style></head><body>",
        "<h1>Изменчивость потребительских предпочтений: поведенческие паттерны во времени</h1>",
        "<p>Курсовой проект по дисциплине «Технологии обработки больших данных», Кузнецова А., ИД24-1. Данные: Census MARTS и FRED, BLS, NOAA, "
        "Beige Book ФРС, Всемирный банк.</p><div class='kpi'>"]
html += [f"<div class='k'><b>{a}</b>{b}</div>" for a, b in kpi] + ["</div><nav>"]
html += [f"<a href='#s{i}'>{i + 1}</a>" for i, (t, _, _) in enumerate(figs)] + ["</nav>"]
for i, (t, n, fig) in enumerate(figs):
    html.append(f"<h2 id='s{i}'>{i + 1}. {t}</h2><p>{n}</p>")
    html.append(pio.to_html(fig, full_html=False, include_plotlyjs=(("cdn" if CDN else True) if i == 0 else False), config={"displaylogo": False}))
html.append("</body></html>")
(OUT / "dashboard.html").write_text("\n".join(html), encoding="utf-8")
print("dashboard/dashboard.html:", len(figs), "графиков")
