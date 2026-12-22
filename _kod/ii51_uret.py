# -*- coding: utf-8 -*-
"""Zeka Endeksi bolumunun GUNCEL siralamasi (AA v5.1).

Kullanim (depo kokunden):
  curl -sL --compressed -A "Mozilla/5.0" https://artificialanalysis.ai/leaderboards/models -o lb.html
  python -X utf8 _kod/ii51_uret.py lb.html 2026-12-22
Yaptigi: her modelin en yuksek puanli ayarini alir, _kod/ii51_data.json yazar,
index.html'deki `const intel51 = ...` satirini ve PNG'leri yeniler,
sonra ii_zaman_uret.py ile zaman grafiginin PNG'lerini cizer.
ASSET_V ayrica artirilir. AA surum degistirirse (v5.2 ...) betik durur:
eski seri arsivlenir, olcekler karistirilmaz.
Eski v4.3 merdiveni arsivdir: intelligence_index*.py + intelData; dokunulmaz.
"""
import re, sys, json
SURUM = 'v5.1'
kaynak, tarih = sys.argv[1], sys.argv[2]
t = open(kaynak, encoding='utf-8', errors='replace').read().replace('\\"', '"')
assert 'Intelligence Index ' + SURUM in t, 'AA endeks surumu degismis, once bak'


def span(s, p):
    d, j, q = 0, p, False
    while j < len(s):
        c = s[j]
        if c == '"' and s[j - 1] != '\\':
            q = not q
        elif not q:
            if c == '{':
                d += 1
            elif c == '}':
                d -= 1
                if d == 0:
                    return s[p:j + 1]
        j += 1
    raise ValueError('kapanmadi')


kay = {}
for m in re.finditer(r'\{"id":"[0-9a-f-]{36}","release":\{', t):
    o = json.loads(span(t, m.start()))
    kay[o['id']] = o
assert len(kay) > 200, 'bicim degismis olabilir'
SIR = {'SpaceXAI': 'xAI', 'Kimi': 'Moonshot'}
AD = {'DeepSeek V4.1 Flash 1214': 'DeepSeek V4.1 Flash', 'Gemini Helium': 'Gemini 4 Helium',
      'ERNIE 5.5 Flash Preview': 'ERNIE 5.5 Flash'}
en = {}
for o in kay.values():
    ii = o.get('intelligenceIndex')
    if ii is None:
        continue
    r = o['release']['slug']
    if r not in en or ii > en[r]['intelligenceIndex']:
        en[r] = o
V = [[AD.get(o['release']['name'], o['release']['name']), SIR.get(o['modelCreatorName'], o['modelCreatorName']),
      round(o['intelligenceIndex'], 1), 1 if o['isOpenWeights'] else 0]
     for o in sorted(en.values(), key=lambda o: -o['intelligenceIndex'])]
assert len(V) >= 40
# cikis tarihleri: zaman cizelgesi > acik model kaynagi > eski seri > elle (EK_TARIH)
sade = lambda x: re.sub(r'[^a-z0-9.]', '', x.lower())
EK_TARIH = {'SubQ Savant 1.5': '2026-12-21',   # AA model sayfasi
            'Solar Mini 4.5': '2026-12-03'}    # Upstage degisiklik gunlugu
TAR = {}
for r in json.loads(re.search(r'const intelData = (\[\[.*?\]\]);', open('index.html', encoding='utf-8').read(), re.S).group(1)):
    TAR[sade(r[2])] = r[0]
for m in re.finditer(r'"ad": "([^"]+)",\s*"sir": "[^"]*",\s*"t": "([\d-]+)"', open('_kod/acik_modeller_kaynak.json', encoding='utf-8').read()):
    TAR[sade(m[1])] = m[2]
for m in re.finditer(r'\("([^"]+)",\s*"[^"]+",\s*"(\d{4}-\d\d-\d\d)"', open('ai_timeline_final_tr.py', encoding='utf-8').read()):
    TAR[sade(m[1])] = m[2]
TAR.update({sade(k): v for k, v in EK_TARIH.items()})
eksik = [v[0] for v in V if sade(v[0]) not in TAR]
assert not eksik, 'cikis tarihi yok, EK_TARIH ekle: %s' % eksik
V = [v + [TAR[sade(v[0])]] for v in V]
json.dump({'surum': SURUM, 'tarih': tarih, 'veri': V}, open('_kod/ii51_data.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)

p = 'index.html'
s = open(p, encoding='utf-8', newline='').read()
yeni = 'const intel51 = ' + json.dumps({'t': tarih, 'd': V}, ensure_ascii=False, separators=(',', ':')) + ';'
s, n = re.subn(r'const intel51 = .*?;(?=\r?\n)', lambda m: yeni, s)
assert n == 1, n
open(p, 'w', encoding='utf-8', newline='').write(s)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RENK = json.loads(re.search(r'const INTEL_COLORS = (\{.*?\});', s, re.S).group(1))
AY = ['Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', 'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık']
AYE = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
y, a, g = map(int, tarih.split('-'))
for dil, dosya in (('tr', 'intelligence_index_v51_tr.png'), ('en', 'intelligence_index_v51.png')):
    f, ax = plt.subplots(figsize=(13, 0.36 * len(V) + 2.4), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    f.subplots_adjust(left=.2, right=.95, top=1 - 1.5 / f.get_figheight(), bottom=.7 / f.get_figheight())
    for i, (ad, sir, ii, ac, _t) in enumerate(V):
        ax.barh(i, ii, height=.72, color=RENK.get(sir, '#8b949e'), edgecolor='#3fb950' if ac else 'none', linewidth=2)
        ax.text(-.7, i, ad, ha='right', va='center', color='#f0f6fc', fontsize=11, fontweight='bold')
        ax.text(ii + .6, i, ('%.1f' % ii).replace('.', ',' if dil == 'tr' else '.'), va='center', color='#ffd166', fontsize=11, fontweight='bold')
        ax.text(ii + 4.3, i, sir + ((' · açık ağırlıklı' if dil == 'tr' else ' · open weights') if ac else ''), va='center', color='#3fb950' if ac else '#8b949e', fontsize=9.5)
    ax.set_ylim(len(V) - .4, -.6)
    ax.set_xlim(0, max(v[2] for v in V) + 12)
    ax.axis('off')
    h = f.get_figheight()
    f.text(.03, 1 - .5 / h, 'Zekâ Endeksi: güncel sıralama' if dil == 'tr' else 'Intelligence Index: current ranking', color='#f0f6fc', fontsize=22, fontweight='bold', va='center')
    f.text(.03, 1 - 1.0 / h, ('Artificial Analysis %s · %d %s %d · %d model, her birinin en yüksek puanlı ayarı' % (SURUM, g, AY[a - 1], y, len(V))) if dil == 'tr'
           else ('Artificial Analysis %s · %d %s %d · %d models, highest-scoring setting of each' % (SURUM, g, AYE[a - 1], y, len(V))), color='#8b949e', fontsize=12, va='center')
    f.text(.95, .3 / h, 'Prof. Dr. Oğuz Ergin · yapayzeka.oguzergin.net', color='#8b949e', fontsize=11, ha='right', va='center')
    f.savefig(dosya, dpi=150, facecolor=f.get_facecolor())
    plt.close(f)
f, ax = plt.subplots(figsize=(7.2, 4.8), facecolor='#0d1117')
ax.set_position([.29, .03, .68, .94]); ax.axis('off')
for i, (ad, sir, ii, ac, _t) in enumerate(V[:12]):
    ax.barh(i, ii, height=.7, color=RENK.get(sir, '#8b949e'))
    ax.text(-1, i, ad, ha='right', va='center', color='#f0f6fc', fontsize=11, fontweight='bold')
    ax.text(ii + 1, i, ('%.1f' % ii).replace('.', ','), va='center', color='#ffd166', fontsize=12, fontweight='bold')
ax.set_ylim(11.6, -.6); ax.set_xlim(0, V[0][2] + 9)
f.savefig('onizleme-intel.png', dpi=100, facecolor='#0d1117'); plt.close(f)
print(len(V), 'model;', V[:3])

import subprocess
subprocess.run([sys.executable, '-X', 'utf8', '_kod/ii_zaman_uret.py'], check=True)
