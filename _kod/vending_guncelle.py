# -*- coding: utf-8 -*-
"""Vending-Bench 2 (dondurulmus) ve Vending-Bench 3 verisini sayfaya ve PNG betiklerine yazar.

Girdi: tarayicidan alinan tablo dokumleri (vb2_tab.json, vb3_tab.json); "Show N more"
dugmesine basildiktan sonra <table> satirlari. Kullanim:
  python _kod/vending_guncelle.py vb2_tab.json vb3_tab.json YYYY-AA-GG
GPT-6.2/6.3 Astra VB2'ye ALINMAZ: benzetimdeki acigi kullandilar (10^33 ve 10^48 dolar),
Andon Labs bu yuzden Vending-Bench 2'yi emekliye ayirdi (Aralik 2026).
"""
import json, re, sys, os
sys.stdout.reconfigure(encoding='utf-8')
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vb2 = json.load(open(sys.argv[1], encoding='utf-8'))[0][1:]
vb3 = json.load(open(sys.argv[2], encoding='utf-8'))[0][1:]
assert len(vb2) >= 70 and len(vb3) >= 15
TARIH = {
 'Gemini 4 Neon': ('2026-11-18', 'Google'), 'Gemini 4 Carbon': ('2026-10-28', 'Google'),
 'Gemini 4 Hydrogen': ('2026-11-12', 'Google'), 'Gemini 4 Argon': ('2026-09-30', 'Google'),
 'Gemini 3.8 Flash': ('2026-09-02', 'Google'), 'GPT-6 Sol': ('2026-09-22', 'OpenAI'),
 'GPT-6.1 Sol': ('2026-09-29', 'OpenAI'), 'GPT-6.1 Terra': ('2026-10-26', 'OpenAI'),
 'Muse Wonder Full': ('2026-10-12', 'Meta'), 'Muse Wonder': ('2026-10-12', 'Meta'),
 'Claude Sonnet 5.5': ('2026-09-28', 'Anthropic'), 'Claude Opus 5.5': ('2026-09-22', 'Anthropic'),
 'Claude Fable 5.2': ('2026-11-09', 'Anthropic'), 'Claude Haiku 5.5': ('2026-10-07', 'Anthropic'),
 'Grok 4.7': ('2026-09-21', 'xAI'),
}
SIR3 = [('GPT', 'OpenAI'), ('Claude', 'Anthropic'), ('Gemini', 'Google'), ('Muse', 'Meta'), ('DeepSeek', 'DeepSeek'),
        ('Amazon', 'Amazon'), ('Kimi', 'Kimi'), ('GLM', 'Z.ai'), ('Grok', 'xAI'), ('Mistral', 'Mistral')]
def para(x):
    m = re.search(r'(-?)\$(-?)([\d,]+\.\d+)', x); return float(m.group(3).replace(',', '')) * (-1 if m.group(1) or m.group(2) else 1)
p = os.path.join(B, 'index.html'); s = open(p, encoding='utf-8').read()
m = re.search(r'const vendingData = (\[\[.*?\]\]);', s); eski = json.loads(m.group(1)); ad = {o[2] for o in eski}
yeni = []
for r in vb2:
    n = r[1].replace(' New', '')
    if n in TARIH and n not in ad:
        yeni.append([TARIH[n][0], para(r[2]), n, TARIH[n][1]])
v = sorted(eski + yeni, key=lambda o: o[0])
s = s[:m.start(1)] + json.dumps(v, ensure_ascii=False, separators=(',', ':')) + s[m.end(1):]
d3 = []
for r in vb3:
    q = r[1].replace(' New', '').rsplit(' ', 1)
    sir = next(b for a, b in SIR3 if q[0].startswith(a))
    d3.append([q[0], sir, para(r[2]), float(r[3].replace('$', '')), q[1]])
js = 'const vb3Data = ' + json.dumps({'t': sys.argv[3], 'd': d3}, ensure_ascii=False, separators=(',', ':')) + ';'
if 'const vb3Data' in s:
    s = re.sub(r'const vb3Data = .*?;(?=\n)', lambda _: js, s, count=1)
else:
    s = s.replace('  const vendingData = ', '  ' + js + '\n  const vendingData = ', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
for f in ('vending_bench_2_tr.py', 'vending_bench_2.py'):
    q = os.path.join(B, f); t = open(q, encoding='utf-8').read()
    ek = ''.join('    ("%s", "%s", "%s", %.2f),\n' % (o[2], o[3], o[0], o[1]) for o in yeni if '("%s"' % o[2] not in t)
    t = t.replace('leaderboard = [\n', 'leaderboard = [\n' + ek, 1)
    n = len(re.findall(r'^    \("[^"]+",\s+"[^"]+",\s+"20', t, re.M))
    print(f, 'PNG model:', n)
    open(q, 'w', encoding='utf-8', newline='').write(t)
print('sayfa VB2:', len(v), '| zarar eden (<500):', sum(o[1] < 500 for o in v), '| VB3:', len(d3), '| yeni:', len(yeni))
