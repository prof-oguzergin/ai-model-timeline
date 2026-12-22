# -*- coding: utf-8 -*-
"""Zeka Endeksinin zaman icindeki gelisimi: solda eski olcek (v4.3), sagda yeni olcek (v5.1).

Veriyi index.html'deki intelData ve intel51'den okur; ii51_uret.py sonunda kendiliginden calisir.
Iki olcek tek egriye BAGLANMAZ: iki olcekte de puani olan 14 modelde dogrusal cevrim 10 puana kadar sapiyor.
Sag panelin zaman ekseni bilerek genistir (yeni modeller okunsun diye).
"""
import re, json, datetime as dt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker

s = open('index.html', encoding='utf-8').read()
E = sorted(json.loads(re.search(r'const intelData = (\[\[.*?\]\]);', s, re.S).group(1)), key=lambda r: r[0])
N = json.loads(re.search(r'const intel51 = (\{.*?\});', s).group(1))
RENK = json.loads(re.search(r'const INTEL_COLORS = (\{.*?\});', s, re.S).group(1))
GECIS = re.search(r'const INTEL_GECIS = "([\d-]+)"', s).group(1)
D = dt.date.fromisoformat
Y = sorted([(r[4], r[2], r[0], r[1], r[3]) for r in N['d']], key=lambda r: (r[0], r[1]))
YENI = [r for r in Y if r[0] > GECIS]
ACIK, YC, SARI = '#3fb950', '#58c4ff', '#ffd166'


def merdiven(v):
    f, e = [], -1
    for r in v:
        if r[1] > e:
            e = r[1]
            if f and f[-1][0] == r[0]:
                f.pop()
            f.append(r)
    return f


def basamak(ax, f, son, **k):
    ax.step([D(r[0]) for r in f] + [D(son)], [r[1] for r in f] + [f[-1][1]], where='post', **k)


def etiketle(f, ax, v, boy, kenar):
    """Piksel uzayinda cakismasiz etiket; v: (tarih, puan, ad, sirket, acik)."""
    f.canvas.draw()
    R = f.canvas.get_renderer()
    P = [ax.transData.transform((mdates.date2num(D(r[0])), r[1])) for r in v]
    al = ax.get_window_extent()
    dolu = [(x - 9, y - 9, x + 9, y + 9) for x, y in P]
    sira = sorted(range(len(v)), key=lambda i: -v[i][1])
    for i in sira:
        x, y = P[i]
        t = ax.text(0, 0, v[i][2], fontsize=boy, fontweight='bold')
        b = t.get_window_extent(R); w, h = b.width + 12, b.height + 9
        t.remove()
        aday = []
        for d in range(24, 330, 12):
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
    'tr': dict(ay=AY, bas='Yapay zeka modellerinin zekâ endeksi, 2022-2026',
               alt='Artificial Analysis Zekâ Endeksi · sarı ve mavi: o güne kadarki en iyi · yeşil kesikli: en iyi açık ağırlıklı',
               sol='Eski ölçek (v4.3) · %d model' % len(E), sag='Yeni ölçek (v5.1) · %d model' % len(YENI),
               uyari='Yeni sınavlar daha zor: iki panelin\npuanları birbiriyle karşılaştırılamaz',
               kay='Kaynak: artificialanalysis.ai · Derleyen: Prof. Dr. Oğuz Ergin · yapayzeka.oguzergin.net', f='intelligence_index_zaman_tr.png'),
    'en': dict(ay=AYE, bas='Intelligence index of AI models, 2022-2026',
               alt='Artificial Analysis Intelligence Index · yellow and blue: best so far · green dashed: best open-weights',
               sol='Old scale (v4.3) · %d models' % len(E), sag='New scale (v5.1) · %d models' % len(YENI),
               uyari='The new tests are harder: scores in the\ntwo panels cannot be compared',
               kay='Source: artificialanalysis.ai · Compiled by Prof. Dr. Oğuz Ergin · yapayzeka.oguzergin.net', f='intelligence_index_zaman.png')}
e_all = [(r[0], r[1], r[2], r[3], r[4]) for r in E]
fe, foe = merdiven(e_all), merdiven([r for r in e_all if r[4]])
# Mavi merdiven Fable 5.2 ile baslar: daha onceki zirve (Opus 5.5) yeni olcekte puanlanmadi
fy = merdiven([r for r in YENI if r[0] >= '2026-11-09'])
ea = max((r for r in Y if r[4] and r[0] <= GECIS), key=lambda r: r[1])
foy = merdiven([(GECIS,) + ea[1:]] + [r for r in YENI if r[4]])
for L in METIN.values():
    f, (a, b) = plt.subplots(1, 2, figsize=(27, 14), dpi=100, sharey=True, facecolor='#0d1117', gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.025))
    f.subplots_adjust(left=.035, right=.985, top=.87, bottom=.085)
    for ax in (a, b):
        ax.set_facecolor('#0d1117'); ax.set_ylim(0, 76)
        ax.grid(axis='y', color='#21262d'); ax.tick_params(colors='#8b949e', labelsize=14, length=0)
        for k in ax.spines.values(): k.set_color('#30363d')
    a.set_xlim(D('2022-10-20'), D(GECIS)); b.set_xlim(D(GECIS), D(N['t']) + dt.timedelta(days=5))
    a.scatter([D(r[0]) for r in E], [r[1] for r in E], s=30, c='#39414f', zorder=1)
    basamak(a, fe, GECIS, color=SARI, lw=3, zorder=3); basamak(a, foe, GECIS, color=ACIK, lw=2.4, ls=(0, (6, 2)), zorder=2)
    basamak(b, fy, N['t'], color=YC, lw=3.4, zorder=3); basamak(b, foy, N['t'], color=ACIK, lw=2.4, ls=(0, (6, 2)), zorder=2)
    for ax, v, ke in ((a, foe, ACIK), (a, fe, 'white')):
        ax.scatter([D(r[0]) for r in v], [r[1] for r in v], s=150, c=[RENK.get(r[3], '#8b949e') for r in v], edgecolors=ke, linewidths=2, zorder=5)
    b.scatter([D(r[0]) for r in YENI], [r[1] for r in YENI], s=150, c=[RENK.get(r[3], '#8b949e') for r in YENI],
              edgecolors=[ACIK if r[4] else 'white' for r in YENI], linewidths=2, zorder=5)
    b.text(D(GECIS) + dt.timedelta(days=.4), ea[1] + .7, ea[2], color=ACIK, fontsize=12, fontweight='bold', va='bottom')
    a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); b.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p, L=L: '%s %d' % (L['ay'][mdates.num2date(x).month - 1], mdates.num2date(x).year)))
    b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p, L=L: '%d %s' % (mdates.num2date(x).day, L['ay'][mdates.num2date(x).month - 1])))
    a.text(.012, .975, L['sol'], transform=a.transAxes, color=SARI, fontsize=19, fontweight='bold', va='top')
    b.text(.015, .975, L['sag'], transform=b.transAxes, color=YC, fontsize=19, fontweight='bold', va='top')
    b.text(.985, .025, L['uyari'], transform=b.transAxes, color='#c9d1d9', fontsize=14, ha='right', va='bottom', bbox=dict(fc='#161b22', ec='#30363d', boxstyle='round,pad=.5'))
    f.text(.035, .957, L['bas'], color='#f0f6fc', fontsize=30, fontweight='bold', va='center')
    f.text(.035, .908, L['alt'], color='#8b949e', fontsize=16, va='center')
    f.text(.985, .022, L['kay'], color='#8b949e', fontsize=13, ha='right', va='center')
    gor = {(r[0], r[2]): r for r in foe}; gor.update({(r[0], r[2]): r for r in fe})
    etiketle(f, a, list(gor.values()), 11, lambda r: ACIK if r[4] else RENK.get(r[3], '#8b949e'))
    etiketle(f, b, YENI, 12.5, lambda r: ACIK if r[4] else RENK.get(r[3], '#8b949e'))
    f.savefig(L['f'], facecolor='#0d1117'); plt.close(f)
    print(L['f'], len(fe), len(fy), len(YENI))
