# -*- coding: utf-8 -*-
"""Yapay zekanin 2022'den bugune gelisimi: Artificial Analysis Progress Index v1 (Ilerleme Endeksi).

Kullanim (depo kokunden), ii51_uret.py'den SONRA:
  curl -sL --compressed -A "Mozilla/5.0" https://artificialanalysis.ai/evaluations/artificial-analysis-progress-index -o pi.html
  python -X utf8 _kod/ii_ilerleme_uret.py pi.html lb.html 2026-12-22
Neden bu endeks: Zeka Endeksi surum degistirdikce (v4.3, v5.1) puanlar kiyaslanamaz oluyor. Progress Index madde tepki
kuramiyla eski ve yeni modelleri tek olcege koyuyor (o3-mini 220, GPT-5.5 320). Yontem: /methodology/progress-index
Tarihler AA'nin tarihleridir. index.html'deki `const intelPI` satirini ve intelligence_index_zaman*.png'yi yeniler.
"""
import re, sys, json, datetime as dt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

oku = lambda f: open(f, encoding='utf-8', errors='replace').read().replace('\\"', '"')
t, lb, tarih = oku(sys.argv[1]), oku(sys.argv[2]), sys.argv[3]
assert 'Progress Index v1' in t and 'Progress Index v2' not in t, 'endeks surumu degismis, once bak'
M, _ = json.JSONDecoder().raw_decode(t[t.index('"models":[{"slug"') + 9:])
assert len(M) >= 500, len(M)
sade = lambda x: re.sub(r'[^a-z0-9.]', '', re.sub(r'\(.*?\)', '', x).lower())
# acik agirlik bayragi: eski seri + guncel siralama sayfasi + elle
ACIK = {sade(r[2]): r[4] for r in json.load(open('_kod/ii_data_open.json', encoding='utf-8'))}
for m in re.finditer(r'"release":\{"slug":"[^"]*","name":"([^"]+)"\}[^{}]*?"isOpenWeights":(true|false)', lb):
    ACIK[sade(m[1])] = int(m[2] == 'true')
ACIK.update({sade(k): 1 for k in ('DeepSeek V4 Flash 0420', 'DeepSeek V4 Pro 0424')})
SIR = {'SpaceXAI': 'xAI', 'Kimi': 'Moonshot'}
AD = {'DeepSeek V4.1 Flash 1214': 'DeepSeek V4.1 Flash', 'Gemini Helium': 'Gemini 4 Helium', 'ERNIE 5.5 Flash Preview': 'ERNIE 5.5 Flash'}
R = {}
for o in M:
    k = o['release']['name']
    if k not in R or o['progressIndex'] > R[k]['progressIndex']:
        R[k] = o
bilinmeyen = [k for k in R if sade(k) not in ACIK]
print('acik bayragi bilinmeyen (kapali sayildi, rekora etkisine bak):', [(k, round(R[k]['progressIndex'])) for k in bilinmeyen])
D0 = sorted([[o['releaseDate'], round(o['progressIndex'], 1), AD.get(k, re.sub(r"\s*\([^)]*'\s?\d\d\)", '', k)),
              SIR.get(o['creator']['name'], o['creator']['name']), ACIK.get(sade(k), 0)] for k, o in R.items()], key=lambda r: (r[0], r[1]))
s = open('index.html', encoding='utf-8', newline='').read()
s, n = re.subn(r'const intelPI = .*?;(?=\r?\n)', lambda m: 'const intelPI = ' + json.dumps({'t': tarih, 'd': D0}, ensure_ascii=False, separators=(',', ':')) + ';', s)
assert n == 1, n
open('index.html', 'w', encoding='utf-8', newline='').write(s)

RENK = json.loads(re.search(r'const INTEL_COLORS = (\{.*?\});', s, re.S).group(1))
D = dt.date.fromisoformat
ACK, SARI = '#3fb950', '#ffd166'


def merdiven(v):
    f, e = [], -1
    for r in v:
        if r[1] > e:
            e = r[1]
            if f and f[-1][0] == r[0]:
                f.pop()
            f.append(r)
    return f


def basamak(ax, f, **k):
    ax.step([D(r[0]) for r in f] + [D(tarih)], [r[1] for r in f] + [f[-1][1]], where='post', **k)


def etiketle(f, ax, v, boy, kenar):
    """Piksel uzayinda cakismasiz etiket; v: (tarih, puan, ad, sirket, acik)."""
    f.canvas.draw()
    R = f.canvas.get_renderer()
    P = [ax.transData.transform((mdates.date2num(D(r[0])), r[1])) for r in v]
    al = ax.get_window_extent()
    dolu = [(x - 9, y - 9, x + 9, y + 9) for x, y in P]
    sira = range(len(v))
    for i in sira:
        x, y = P[i]
        t = ax.text(0, 0, v[i][2], fontsize=boy, fontweight='bold')
        b = t.get_window_extent(R); w, h = b.width + 12, b.height + 9
        t.remove()
        aday = []
        for d in range(24, 420, 12):
            for kx in (0, -.45, .45, -.8, .8):
                for yon in (1, -1):
                    aday.append((d + abs(kx) * 18, x + kx * w, y + yon * d))
        aday += [(22, x + w / 2 + 15, y), (22, x - w / 2 - 15, y)]
        for _, cx, cy in sorted(aday):
            k = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            if k[0] < al.x0 + 3 or k[2] > al.x1 - 3 or k[1] < al.y0 + 3 or k[3] > al.y1 - 3:
                continue
            if any(k[0] < q[2] and k[2] > q[0] and k[1] < q[3] and k[3] > q[1] for q in dolu):
                continue
            break
        else:
            print('YER YOK:', v[i][2]); continue
        dolu.append(k)
        c = kenar(v[i])
        ax.annotate(v[i][2], (D(v[i][0]), v[i][1]), xytext=((cx - x) * 72 / f.dpi, (cy - y) * 72 / f.dpi), textcoords='offset points',
                    fontsize=boy, color='#e6edf3', fontweight='bold', ha='center', va='center', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.25', fc='#161b22', ec=c, lw=1.4, alpha=.96),
                    arrowprops=dict(arrowstyle='-', color=c, lw=1, alpha=.6, shrinkA=1, shrinkB=5))


AY = ['Oca', 'Şub', 'Mar', 'Nis', 'May', 'Haz', 'Tem', 'Ağu', 'Eyl', 'Eki', 'Kas', 'Ara']
AYE = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
METIN = {
    'tr': dict(ay=AY, bas='Yapay zekânın gelişimi, 2022-2026', alt='Artificial Analysis İlerleme Endeksi v1: eski ve yeni modeller tek ölçekte · sarı: o güne kadarki en iyi · yeşil kesikli: en iyi açık ağırlıklı',
               sol='2022\'den bugüne · %d model' % len(D0), sag='Son 3 ayın öne çıkanları (yakından)',
               kay='Kaynak: artificialanalysis.ai · Derleyen: Prof. Dr. Oğuz Ergin · yapayzeka.oguzergin.net', f='intelligence_index_zaman_tr.png'),
    'en': dict(ay=AYE, bas='Progress of AI models, 2022-2026', alt='Artificial Analysis Progress Index v1: old and new models on one scale · yellow: best so far · green dashed: best open-weights',
               sol='Since 2022 · %d models' % len(D0), sag='Highlights of the last 3 months (close-up)',
               kay='Source: artificialanalysis.ai · Compiled by Prof. Dr. Oğuz Ergin · yapayzeka.oguzergin.net', f='intelligence_index_zaman.png')}
fe, fo = merdiven(D0), merdiven([r for r in D0 if r[4]])
bas3 = (D(tarih) - dt.timedelta(days=92)).isoformat()
SON3 = sorted([r for r in D0 if r[0] >= bas3 and r[1] >= 318], key=lambda r: -r[1])
for L in METIN.values():
    f, (a, b) = plt.subplots(1, 2, figsize=(30, 15), dpi=95, facecolor='#0d1117', gridspec_kw=dict(width_ratios=[1.45, 1], wspace=.05))
    f.subplots_adjust(left=.03, right=.988, top=.875, bottom=.08)
    for ax in (a, b):
        ax.set_facecolor('#0d1117'); ax.grid(axis='y', color='#21262d'); ax.tick_params(colors='#8b949e', labelsize=14, length=0)
        for k in ax.spines.values(): k.set_color('#30363d')
        basamak(ax, fe, color=SARI, lw=3, zorder=3); basamak(ax, fo, color=ACK, lw=2.4, ls=(0, (6, 2)), zorder=2)
    a.set_xlim(D('2022-10-01'), D(tarih) + dt.timedelta(days=20)); a.set_ylim(60, 385)
    b.set_xlim(D(bas3) - dt.timedelta(days=1), D(tarih) + dt.timedelta(days=3)); b.set_ylim(312, 375)
    a.scatter([D(r[0]) for r in D0], [r[1] for r in D0], s=30, c='#39414f', zorder=1)
    for v, ke in ((fo, ACK), (fe, 'white')):
        a.scatter([D(r[0]) for r in v], [r[1] for r in v], s=140, c=[RENK.get(r[3], '#8b949e') for r in v], edgecolors=ke, linewidths=2, zorder=5)
    b.scatter([D(r[0]) for r in SON3], [r[1] for r in SON3], s=160, c=[RENK.get(r[3], '#8b949e') for r in SON3], edgecolors=[ACK if r[4] else 'white' for r in SON3], linewidths=2, zorder=5)
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); b.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p, L=L: '%s %d' % (L['ay'][mdates.num2date(x).month - 1], mdates.num2date(x).year)))
    b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p, L=L: '%d %s' % (mdates.num2date(x).day, L['ay'][mdates.num2date(x).month - 1])))
    a.text(.012, .975, L['sol'], transform=a.transAxes, color=SARI, fontsize=20, fontweight='bold', va='top')
    b.text(.985, .025, L['sag'], transform=b.transAxes, color=SARI, fontsize=20, fontweight='bold', va='bottom', ha='right')
    f.text(.03, .957, L['bas'], color='#f0f6fc', fontsize=32, fontweight='bold', va='center')
    f.text(.03, .91, L['alt'], color='#8b949e', fontsize=17, va='center')
    f.text(.988, .022, L['kay'], color='#8b949e', fontsize=14, ha='right', va='center')
    gor = {(r[0], r[2]): r for r in fe[::-1]}
    for r in fo[::-1]: gor.setdefault((r[0], r[2]), r)
    kn = lambda r: ACK if r[4] else RENK.get(r[3], '#8b949e')
    etiketle(f, a, list(gor.values()), 11, kn); etiketle(f, b, SON3, 12.5, kn)
    f.savefig(L['f'], facecolor='#0d1117'); plt.close(f)
print(len(D0), 'model; zirve', fe[-1], '; acik zirve', fo[-1], '; rekor', len(fe), len(fo))
