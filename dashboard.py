import os
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

# ___________ Константы и глобальное состояние ___________
VARIANT_NUMBER = 5
DATA_FILE = "data_variant_5.csv"
WINDOW_K = 60          # окно скользящего среднего по условию варианта
ALL = "Все"
WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
MONTH_NAMES = ["Январь", "Февраль", "Март", "Апрель", "Май", "Июнь", "Июль",
               "Август", "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"]
SESSIONS = ["Ночь", "Утро", "День", "Вечер"]
PERIODS = {"День": "D", "Неделя": "W", "Месяц": "MS"}
AGGS = {"Сумма": "sum", "Среднее": "mean", "Медиана": "median"}

df_raw = None          # исходные данные (не изменяются)
df_work = None         # очищенные данные с новыми признаками
months = []            # список месяцев для ползунков
current_chart = "line"
report = {}            # статистика очистки

sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ___________ Этап 0. Расширение датасета категориальными признаками ___________
def add_features(df):
    """Добавляет дату и текстовые признаки. Справочные поля синтетические."""
    df = df.copy()
    rng = np.random.default_rng(42)
    n = len(df)
    ids = df["ticker_id"].to_numpy()

    df["trade_time"] = pd.to_datetime(df["ts"], unit="s")                      # дата
    df["ticker"] = pd.Categorical.from_codes(
        ids, [f"TCK{i:02d}" for i in range(ids.max() + 1)])                    # текст
    sectors = np.array(["Финансы", "Нефть и газ", "IT", "Металлы", "Ритейл"])
    df["sector"] = sectors[ids % len(sectors)]                                 # отрасль
    df["board"] = np.where(ids % 3 == 0, "Второй эшелон", "Основной")          # площадка
    df["side"] = rng.choice(["Покупка", "Продажа"], n)                         # направление
    df["order_type"] = rng.choice(["Лимитная", "Рыночная"], n, p=[0.7, 0.3])   # тип заявки
    df["weekday"] = pd.Categorical.from_codes(
        df["trade_time"].dt.dayofweek, WEEKDAYS, ordered=True)
    df["session"] = pd.cut(df["trade_time"].dt.hour, bins=[-1, 5, 11, 17, 23],
                           labels=SESSIONS)
    return df


# ___________ Этап 1. Загрузка ___________
def load_data(path):
    columns = {"ts", "ticker_id", "price", "volume", "spread", "flag"}
    df = pd.read_csv(path, dtype={"ts": "int32", "ticker_id": "int16",
                                  "price": "float32", "volume": "float32",
                                  "spread": "float32", "flag": "uint8"})
    missing = columns - set(df.columns)
    if missing:
        raise ValueError(f"В файле нет столбцов: {', '.join(sorted(missing))}")
    return add_features(df)


# ___________ Этап 2. Предобработка и Feature Engineering ___________
def preprocess_data():
    df = df_raw.copy()                       # исходные данные не трогаем
    report["total"] = len(df)

    # 1. Правило варианта: spread < 0 -> 0; строки с volume <= 0 аномальны
    report["neg_spread"] = int((df["spread"] < 0).sum())
    df.loc[df["spread"] < 0, "spread"] = 0
    report["bad_volume"] = int((~(df["volume"] > 0)).sum())    # включая NaN
    df = df.loc[df["volume"] > 0].copy()
    # пропуски и неположительные цены не годятся для расчётов
    bad_price = ~(df["price"] > 0)
    report["bad_price"] = int(bad_price.sum())
    df = df.loc[~bad_price].dropna(subset=["spread"]).copy()

    # 2. Обрезка выбросов цены по IQR внутри каждого тикера
    q = df.groupby("ticker_id")["price"].quantile([0.25, 0.75]).unstack()
    iqr = q[0.75] - q[0.25]
    low = df["ticker_id"].map(q[0.25] - 1.5 * iqr)
    high = df["ticker_id"].map(q[0.75] + 1.5 * iqr)
    report["clipped"] = int(((df["price"] < low) | (df["price"] > high)).sum())
    df["price"] = df["price"].clip(lower=low, upper=high).astype("float32")

    # 3. Производные признаки (деление только при price > 0; spread = 0 допустим)
    df["turnover"] = df["price"] * df["volume"]
    df["rel_spread"] = np.where(df["price"] > 0,
                                df["spread"] / (df["price"] + 1e-8) * 100, 0)

    # 4. Оконные признаки: MA(60) цены и изменение объёма внутри тикера
    df = df.sort_values(["ticker_id", "ts"])
    grouped = df.groupby("ticker_id")
    df["price_ma"] = grouped["price"].transform(
        lambda s: s.rolling(WINDOW_K, min_periods=1).mean())
    df["volume_diff"] = grouped["volume"].diff().fillna(0)

    # 5. Оптимизация категориальных полей
    for col in ["sector", "board", "side", "order_type"]:
        df[col] = df[col].astype("category")

    report["left"] = len(df)
    return df.sort_values("ts").reset_index(drop=True)


# ___________ Фильтры интерфейса ___________
def get_filtered():
    mask = pd.Series(True, index=df_work.index)
    for combo, col in [(ticker_box, "ticker"), (sector_box, "sector"),
                       (side_box, "side")]:
        if combo.get() != ALL:
            mask &= df_work[col] == combo.get()
    start = months[int(date_from.get())]
    end = months[int(date_to.get())] + pd.offsets.MonthBegin(1)
    mask &= (df_work["trade_time"] >= start) & (df_work["trade_time"] < end)
    mask &= df_work["volume"] >= volume_min.get()
    return df_work.loc[mask].copy()


# ___________ Этап 4. Графики ___________
def plot_line(df):
    """Цена и всплески ликвидности во времени."""
    rule = PERIODS[period_box.get()]
    data = df.set_index("trade_time")
    price = data["price"].resample(rule).mean()
    # средний модуль изменения объёма = всплески ликвидности
    bursts = data["volume_diff"].abs().resample(rule).mean()

    ax1, ax2 = fig.subplots(2, 1, sharex=True, height_ratios=[2, 1])
    sns.lineplot(x=price.index, y=price.values, ax=ax1, label="Средняя цена",
                 linewidth=1)
    if smooth_var.get():
        # для одного тикера - MA по 60 сделкам, для всех - MA по периодам
        if ticker_box.get() != ALL:
            ma = data["price_ma"].resample(rule).last()
            label = f"MA по {WINDOW_K} сделкам"
        else:
            ma = price.rolling(8, min_periods=1).mean()
            label = "Скользящее среднее (8 периодов)"
        sns.lineplot(x=ma.index, y=ma.values, ax=ax1, label=label, linewidth=2)
    ax1.set(title=f"Динамика цены (шаг: {period_box.get().lower()})",
            ylabel="Цена, ₽")
    sns.lineplot(x=bursts.index, y=bursts.values, ax=ax2, color="darkorange",
                 linewidth=1)
    ax2.set(xlabel="Дата", ylabel="|Δ объёма|, шт")


def plot_bar(df):
    """Ликвидность активов: агрегат оборота, средний спред, макс. объём."""
    how = agg_var.get()
    table = df.groupby("ticker", observed=True).agg(
        turnover=("turnover", AGGS[how]),
        spread=("spread", "mean"),
        volume=("volume", "max"))
    top = table.nlargest(10, "turnover")
    order = top.index.astype(str)
    axes = fig.subplots(1, 3, sharey=True)
    panels = [("turnover", f"Оборот ({how.lower()}), ₽"),
              ("spread", "Средний спред, ₽"),
              ("volume", "Макс. объём, шт")]
    for ax, (col, title), color in zip(axes, panels, sns.color_palette()):
        sns.barplot(x=top[col].to_numpy(), y=order, ax=ax, color=color)
        ax.set(title=title, xlabel="", ylabel="")
    fig.suptitle("Топ-10 тикеров по обороту")


def plot_scatter(df):
    """Связь цены и спреда (случайная выборка, чтобы не тормозить)."""
    sample = df.sample(min(len(df), 4000), random_state=1)
    ax = fig.add_subplot(111)
    sns.scatterplot(data=sample, x="price", y="spread", hue="side",
                    size="volume", sizes=(8, 80), alpha=0.5, ax=ax)
    ax.set(title=f"Цена и спред (выборка {len(sample)} сделок)",
           xlabel="Цена, ₽", ylabel="Спред, ₽")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))


def plot_heatmap(df):
    """Активность по дням недели и сессиям."""
    how = agg_var.get()
    pivot = df.pivot_table(index="weekday", columns="session", values="turnover",
                           aggfunc=AGGS[how], observed=False)
    ax = fig.add_subplot(111)
    divider, unit = (1e6, "млн ₽") if how == "Сумма" else (1, "₽")
    sns.heatmap(pivot / divider, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": unit})
    ax.set(title=f"Оборот ({how.lower()}) по дням и сессиям, UTC",
           xlabel="Сессия", ylabel="День недели")


def plot_hist(df):
    """Биннинг: объёмы по интервалам и относительный спред по квартилям."""
    df["volume_bin"] = pd.cut(df["volume"], bins=[0, 2, 5, 10, 20, np.inf],
                              labels=["0-2", "2-5", "5-10", "10-20", ">20"])
    ax1, ax2 = fig.subplots(1, 2)
    sns.countplot(data=df, x="volume_bin", ax=ax1, color="steelblue")
    ax1.set(title="Распределение объёма сделок", xlabel="Объём, шт",
            ylabel="Число сделок")
    ax1.ticklabel_format(axis="y", style="plain")
    groups = pd.qcut(df["price"], 4, duplicates="drop",
                     labels=False).map(lambda i: f"Q{int(i) + 1}")
    med = df.groupby(groups)["rel_spread"].median()
    sns.barplot(x=med.index, y=med.values, ax=ax2, color="seagreen")
    ax2.set(title="Медианный спред по квартилям цены", xlabel="Квартиль цены",
            ylabel="Спред, % от цены")


CHARTS = {"line": ("Линейный", plot_line), "bar": ("Столбчатый", plot_bar),
          "scatter": ("Точечный", plot_scatter),
          "heat": ("Тепловая карта", plot_heatmap),
          "hist": ("Интервалы", plot_hist)}


# ___________ Этап 5. Обработчики событий ___________
def draw_chart(*_):
    if df_work is None:
        return
    fig.clear()
    data = get_filtered()
    if data.empty:
        fig.text(0.5, 0.5, "Нет данных для выбранных фильтров", ha="center")
    else:
        CHARTS[current_chart][1](data)
    status.set(f"Сделок в выборке: {len(data):,} из {len(df_work):,} | "
               f"удалено по volume ≤ 0: {report['bad_volume']:,} | "
               f"цен обрезано по IQR: {report['clipped']:,}")
    canvas.draw_idle()


def show_chart(name):
    global current_chart
    current_chart = name
    draw_chart()


def month_name(index):
    month = months[index]
    return f"{MONTH_NAMES[month.month - 1]} {month.year}"


def set_period_labels(*_):
    """Подписывает ползунки; вызывается и во время перетаскивания."""
    if not months:                         # данные ещё не загружены
        return
    first, last = int(date_from.get()), int(date_to.get())
    if first > last:                       # не даём границам пересечься
        date_to.set(first)
        last = first
    from_text.set(f"С: {month_name(first)}")
    to_text.set(f"По: {month_name(last)}")


def on_date_release(_event):
    set_period_labels()
    draw_chart()


def reset_filters():
    for combo in (ticker_box, sector_box, side_box):
        combo.set(ALL)
    date_from.set(0)
    date_to.set(len(months) - 1)
    volume_min.set(0)
    set_period_labels()
    draw_chart()


def prepare():
    """Пересчитывает рабочую копию и настраивает элементы управления."""
    global df_work, months
    df_work = preprocess_data()
    months = list(pd.date_range(df_work["trade_time"].min().to_period("M").start_time,
                                df_work["trade_time"].max(), freq="MS"))
    for combo, col in [(ticker_box, "ticker"), (sector_box, "sector"),
                       (side_box, "side")]:
        combo["values"] = [ALL] + sorted(df_work[col].astype(str).unique())
    date_from.configure(to=len(months) - 1)
    date_to.configure(to=len(months) - 1)


def refresh_data():
    prepare()
    reset_filters()


def open_file(path=None):
    global df_raw
    path = path or filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
    if not path:
        return
    try:
        df_raw = load_data(path)
        refresh_data()
    except (OSError, ValueError) as error:
        messagebox.showerror("Ошибка загрузки", str(error))


def export_plot():
    path = filedialog.asksaveasfilename(
        defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
    if path:
        fig.savefig(path, dpi=300, bbox_inches="tight")
        messagebox.showinfo("Экспорт", f"Сохранено:\n{path}")


# ___________ Этап 3. Окно и встраивание Figure в Tkinter ___________
root = tk.Tk()
root.title(f"Дашборд: вариант {VARIANT_NUMBER}, биржевые тики")
root.geometry("1200x780")

ctrl_frame = tk.Frame(root)
ctrl_frame.pack(fill=tk.X, padx=10, pady=5)
for key, (title, _) in CHARTS.items():
    tk.Button(ctrl_frame, text=title, width=14,
              command=lambda k=key: show_chart(k)).pack(side=tk.LEFT, padx=3)
for title, command in [("Экспорт", export_plot), ("Обновить", refresh_data),
                       ("Сброс", reset_filters), ("Открыть CSV", open_file)]:
    tk.Button(ctrl_frame, text=title, width=11,
              command=command).pack(side=tk.RIGHT, padx=3)

filter_frame = tk.Frame(root)
filter_frame.pack(fill=tk.X, padx=10)
boxes = []
for title in ["Тикер", "Отрасль", "Направление", "Шаг"]:
    tk.Label(filter_frame, text=title).pack(side=tk.LEFT, padx=(8, 2))
    box = ttk.Combobox(filter_frame, state="readonly", width=12)
    box.pack(side=tk.LEFT)
    box.bind("<<ComboboxSelected>>", draw_chart)
    boxes.append(box)
ticker_box, sector_box, side_box, period_box = boxes
period_box["values"] = list(PERIODS)
period_box.set("Неделя")

agg_var = tk.StringVar(value="Сумма")
tk.Label(filter_frame, text="Агрегация:").pack(side=tk.LEFT, padx=(15, 2))
for name in AGGS:
    tk.Radiobutton(filter_frame, text=name, value=name, variable=agg_var,
                   command=draw_chart).pack(side=tk.LEFT)
smooth_var = tk.BooleanVar(value=True)

slider_frame = tk.Frame(root)
slider_frame.pack(fill=tk.X, padx=10)
from_text = tk.StringVar(value="С:")
to_text = tk.StringVar(value="По:")
scales = []
for text, top, length in [(from_text, 1, 190), (to_text, 1, 190),
                          ("Мин. объём", 30, 150)]:
    if isinstance(text, tk.StringVar):     # подпись с выбранным месяцем
        tk.Label(slider_frame, textvariable=text, width=18,
                 anchor="e").pack(side=tk.LEFT, padx=(8, 2))
    else:
        tk.Label(slider_frame, text=text).pack(side=tk.LEFT, padx=(8, 2))
    scale = tk.Scale(slider_frame, from_=0, to=top, orient=tk.HORIZONTAL,
                     length=length, showvalue=(text == "Мин. объём"))
    scale.pack(side=tk.LEFT)
    scales.append(scale)
date_from, date_to, volume_min = scales
tk.Checkbutton(slider_frame, text="Сглаживание", variable=smooth_var,
               command=draw_chart).pack(side=tk.RIGHT, padx=10)
for scale in (date_from, date_to):
    scale.configure(command=set_period_labels)
    scale.bind("<ButtonRelease-1>", on_date_release)
volume_min.bind("<ButtonRelease-1>", draw_chart)

status = tk.StringVar(value="Загрузка данных...")
tk.Label(root, textvariable=status, anchor="w").pack(side=tk.BOTTOM, fill=tk.X, padx=10)

plot_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=1)
plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
fig = Figure(figsize=(9, 5.5), dpi=100, layout="constrained")
canvas = FigureCanvasTkAgg(fig, master=plot_frame)
toolbar = NavigationToolbar2Tk(canvas, plot_frame, pack_toolbar=False)
toolbar.update()
toolbar.pack(side=tk.BOTTOM, fill=tk.X)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


if __name__ == "__main__":
    # ищем CSV рядом со скриптом; если его нет, предлагаем выбрать вручную
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)), DATA_FILE)
    root.after(100, lambda: open_file(default if os.path.exists(default) else None))
    root.mainloop()        