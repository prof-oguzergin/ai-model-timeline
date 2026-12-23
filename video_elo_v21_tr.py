# -*- coding: utf-8 -*-
# Video uretme modellerinin Elo puani - YENI OLCEK (AA-Video-T2V v2.1)
# Veri: artificialanalysis.ai/video/leaderboard/text-to-video, 10 Kas 2026 goruntusu
# Eski olcekteki cizelge video_elo_tr.py icinde DONDURULDU; iki olcek karsilastirilamaz.
# Uretildi: _kod/elo_v21_uret.py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# [tarih, endeks, model, sirket]
DATA = [
["2026-01-30", 928.0, "Vidu Q3 Pro", "Vidu"],
["2026-01-30", 950.0, "Veo 3.1 Fast", "Google"],
["2026-01-30", 962.0, "Veo 3.1", "Google"],
["2026-02-04", 1000.0, "Kling 3.0 1080p (Pro)", "Kling"],
["2026-02-04", 1012.0, "Kling 3.0 Omni 1080p (Pro)", "Kling"],
["2026-02-09", 900.0, "Vidu Q3 Turbo", "Vidu"],
["2026-03-05", 828.0, "LTX-2.3 Fast", "Lightricks"],
["2026-03-05", 878.0, "LTX-2.3 Pro", "Lightricks"],
["2026-03-18", 1134.0, "SkyReels V4", "Skywork AI"],
["2026-03-18", 1136.0, "Dreamina Seedance 2.0", "ByteDance"],
["2026-03-23", 973.0, "PixVerse V6", "PixVerse"],
["2026-03-31", 950.0, "Veo 3.1 Lite", "Google"],
["2026-04-07", 1029.0, "HappyHorse-1.0", "Alibaba-ATH"],
["2026-05-30", 1049.0, "Grok Imagine Video 1.5", "xAI"],
["2026-06-12", 1031.0, "Wan2.7-260612", "Alibaba"],
["2026-06-22", 1044.0, "HappyHorse-1.1", "Alibaba-ATH"],
["2026-07-23", 1135.0, "FLUX 3", "FLUX"],
["2026-07-30", 1162.0, "MiniMax H3 (768p)", "MiniMax"],
["2026-07-31", 1152.0, "Dreamina Seedance 2.5", "ByteDance"],
["2026-08-11", 931.0, "LTX-2.5 Pro", "Lightricks"],
["2026-08-11", 933.0, "LTX-2.5 Fast", "Lightricks"],
["2026-08-19", 1168.0, "Wan 3.0", "Alibaba"],
["2026-08-22", 1068.0, "Agnes-Video-2.5", "Sapiens AI"],
["2026-08-26", 987.0, "Grok Imagine Video 1.5 Lite", "xAI"],
["2026-08-26", 1149.0, "MiniMax H3 Max", "Fal"],
["2026-08-28", 1119.0, "Gemini Omni Flash 1.1", "Google"],
["2026-09-01", 1041.0, "MAGI-2 Preview", "Sand.ai"],
["2026-09-15", 824.0, "Boreal", "Creatify"],
["2026-09-17", 1124.0, "P-Video-2-Pro", "Pruna AI"],
["2026-09-17", 1157.0, "Hyperflow H3", "Video Rebirth"],
["2026-09-30", 1172.0, "Utopai X", "Utopai"],
["2026-10-13", 1146.0, "HeyGen Video 1", "HeyGen"],
["2026-10-15", 1143.0, "Kling 4.0", "Kling"],
["2026-10-19", 1150.0, "FLUX 3 Max", "Fal"],
["2026-10-22", 1043.0, "PixVerse V6 Max", "PixVerse"],
["2026-10-29", 1119.0, "Pika H3 Flex", "Pika"],
["2026-11-05", 1149.0, "Gemini Omni Flash 1.2", "Google"],
["2026-11-12", 1117.0, "Dreamina Seedance 2.5 Flash (720p)", "ByteDance"],
["2026-11-24", 1149.0, "MAGI-2", "Sand.ai"],
["2026-12-07", 1197.0, "HappyWan", "Alibaba"],
["2026-12-08", 1174.0, "Agnes Video 3.0 Preview", "Sapiens AI"],
["2026-12-09", 1097.0, "FLUX 3.1 (Quality)", "FLUX"],
["2026-12-14", 1269.0, "Kling 4.5 Preview", "Kling"],
["2026-12-15", 1208.0, "PixVerse V7", "PixVerse"],
["2026-12-16", 1262.0, "Muse Video 2 (720p)", "Meta"]
]
L = {'ylabel': 'Video Kalite Elo (AA-Video-T2V v2.1)', 'title': 'Video Üretme Modellerinin Başarımı (Yeni Ölçek)', 'sub': '{n} modelin körlemesine insan oylamasıyla Elo puanı ({lo} – {hi})  ·  sarı merdiven: o güne kadarki en iyi  ·  ölçek: AA-Video-T2V v2.1, 23 Aralık 2026 görüntüsü', 'growth': '{a:.0f} → {b:.0f}\n(+{d:.0f} puan)', 'cloud': 'diğer ölçülen modeller', 'credit': 'Kaynak: artificialanalysis.ai (Video Arena, v2.1)  ·  Derleyen: Prof. Dr. Oğuz Ergin'}

COLORS = {"Anthropic": "#d97757", "OpenAI": "#10a37f", "Google": "#4285F4", "xAI": "#1da1f2",
          "Meta": "#0668E1", "DeepSeek": "#ef4444", "Alibaba": "#7C3AED", "Moonshot": "#14B8A6",
          "Z.ai": "#BE185D", "MiniMax": "#C77DFF", "Mistral": "#fa8005", "ByteDance": "#22D3EE",
          "Microsoft": "#F25022", "Amazon": "#ff9900", "NVIDIA": "#76b900", "Midjourney": "#a78bfa",
          "FLUX": "#fbbf24", "Ideogram": "#f472b6", "Stability": "#38bdf8", "Kling": "#fb923c",
          "Luma": "#2dd4bf", "Runway": "#8b5cf6", "Baidu": "#2932e1", "Recraft": "#e879f9",
          "Tencent": "#0ea5e9", "Alibaba Wan": "#7C3AED", "Pika": "#f43f5e",
          "Skywork AI": "#84cc16", "Lightricks": "#6366f1", "Vidu": "#0ea5e9",
          "PixVerse": "#f43f5e", "Alibaba-ATH": "#2dd4bf", "Pruna AI": "#94a3b8",
          "HeyGen": "#8b5cf6", "Utopai": "#14b8a6", "Fal": "#f59e0b", "Sand.ai": "#eab308",
          "Creatify": "#a3a3a3", "Sapiens AI": "#737373", "Krea": "#f97316",
          "Leonardo.Ai": "#c084fc", "HiDream": "#14b8a6", "Bria": "#a3e635",
          "Meituan": "#fbbf24", "InclusionAI": "#9ca3af", "VectorSpaceLab": "#9ca3af",
          }
OTHER = "#4a5160"
ay_tr = lambda d: ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"][d.month - 1] + " " + str(d.year)

df = pd.DataFrame(DATA, columns=["date", "ii", "name", "comp"])
df["Date"] = pd.to_datetime(df["date"])
df = df.sort_values("Date").reset_index(drop=True)

# --- sinir: o gune kadarki en iyi ---
front, best = [], -1
for _, r in df.iterrows():
    if r["ii"] > best:
        best = r["ii"]
        if front and front[-1]["Date"] == r["Date"]:
            front[-1] = r
        else:
            front.append(r)
fr = pd.DataFrame(front).reset_index(drop=True)

plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(26, 14))
fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#0d1117")

# arka plan bulutu
ax.scatter(df["Date"], df["ii"], s=34, c="#262c36", alpha=.85, edgecolors="none", zorder=1)

# sinir merdiveni
ax.step(fr["Date"], fr["ii"], where="post", color="#ffd166", lw=3.0, zorder=3, alpha=.95)
ax.fill_between(fr["Date"], fr["ii"], step="post", color="#ffd166", alpha=.05, zorder=2)
for _, r in fr.iterrows():
    ax.scatter([r["Date"]], [r["ii"]], s=230, c=COLORS.get(r["comp"], OTHER),
               edgecolors="white", linewidths=2.0, zorder=5)

# sinir etiketleri: PIKSEL uzayinda 2 boyutlu cakisma kontrolu
# (kademe farki tek basina yetmiyor: noktalarin kendi yuksekligi de degisiyor)
PX_DAY = (26 * 105 * 0.93) / max(1, (df["Date"].max() - df["Date"].min()).days + 120)
YLIM = fr["ii"].max() + (fr["ii"].max() - min(df["ii"])) * 0.22
PX_UNIT = (14 * 105 * 0.78) / max(1, YLIM - (min(df["ii"]) - 40))
TIERS = [26, -34, 66, -74, 106, -114, 146, -154]
x0 = df["Date"].min().toordinal()
boxes = []
noktalar = [((q["Date"].toordinal() - x0) * PX_DAY, q["ii"] * PX_UNIT) for _, q in fr.iterrows()]
for _, r in fr.iterrows():
    cx = (r["Date"].toordinal() - x0) * PX_DAY
    hw = len(r["name"]) * 6.2 + 16
    tier = TIERS[-1]
    for t in TIERS:
        cy = r["ii"] * PX_UNIT + t * 105 / 72
        if all(abs(cx - bx) > (hw + bw) or abs(cy - by) > 38 for bx, by, bw in boxes) and \
           all(abs(cx - nx) > hw + 14 or abs(cy - ny) > 32 for nx, ny in noktalar if (nx, ny) != (cx, r["ii"] * PX_UNIT)):
            tier = t; break
    boxes.append((cx, r["ii"] * PX_UNIT + tier * 105 / 72, hw))
    ax.annotate(r["name"], (r["Date"], r["ii"]), xytext=(0, tier), textcoords="offset points",
                fontsize=13, color="#e6edf3", fontweight="bold", ha="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.30", fc="#161b22", ec=COLORS.get(r["comp"], OTHER), lw=1.6, alpha=.96),
                arrowprops=dict(arrowstyle="-", color=COLORS.get(r["comp"], OTHER), lw=1.1, alpha=.55,
                                shrinkA=2, shrinkB=6))

ax.set_ylabel(L["ylabel"], fontsize=17, color="#8b949e", labelpad=16)
ax.set_ylim(min(df["ii"]) - 40, YLIM)
ax.set_xlim(df["Date"].min() - pd.Timedelta(days=25),
            df["Date"].max() + pd.Timedelta(days=95))   # sagdaki etiket tasmasin
ax.grid(True, axis="y", color="#21262d", lw=1.0)
ax.grid(True, axis="x", color="#161b22", lw=.7)
for s in ax.spines.values(): s.set_color("#30363d")
ax.tick_params(colors="#8b949e", labelsize=14)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: ay_tr(mdates.num2date(x))))
plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

# baslik + alt baslik
son = fr.iloc[-1]
bir_yil = fr.iloc[0]["ii"]
plt.title(L["title"], fontsize=30, color="white", pad=54, fontweight="bold")
ax.text(0.5, 1.045, L["sub"].format(n=len(df), lo=ay_tr(df["Date"].min()),
                                    hi=ay_tr(df["Date"].max())),
        transform=ax.transAxes, ha="center", fontsize=15, color="#8b949e", style="italic")

# buyume kutusu
ax.text(0.015, 0.965, L["growth"].format(a=bir_yil, b=son["ii"], k=son["ii"] / bir_yil, d=son["ii"] - bir_yil),
        transform=ax.transAxes, ha="left", va="top", fontsize=17, color="#ffd166", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.6", fc="#161b22", ec="#ffd166", lw=1.8, alpha=.95))

# lejant (sinirdaki sirketler)
import matplotlib.lines as mlines
comps = list(dict.fromkeys(fr["comp"]))
handles = [mlines.Line2D([], [], marker="o", linestyle="", markersize=13, markerfacecolor=COLORS.get(c, OTHER),
                         markeredgecolor="white", label=c) for c in comps]
handles.append(mlines.Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="#262c36",
                             markeredgecolor="none", label=L["cloud"]))
ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#161b22", edgecolor="#30363d",
          fontsize=14, labelcolor="#c9d1d9", ncol=2)

ax.text(0.995, -0.115, L["credit"], transform=ax.transAxes, ha="right", fontsize=13,
        color="#6e7681", style="italic")
plt.tight_layout()
plt.savefig("video_elo_v21_tr.png", dpi=105, facecolor="#0d1117", bbox_inches="tight")
print("kaydedildi: video_elo_v21_tr.png", len(df), " sinir:", len(fr))
