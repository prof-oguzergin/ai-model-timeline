# -*- coding: utf-8 -*-
"""AA /leaderboards/models yukunden acik agirlikli model kayitlarini cikarir.

Kullanim: python _kod/acik_aa_cek.py <lb.html> <cikti.json>
19 Ara 2026 bicimi: her kayit tek nesne; "release":{slug,name}, "name",
"isOpenWeights", "parameters" (milyar, yuvarlak), "contextWindowTokens",
"intelligenceIndex" (v5.1), "modelCreatorName". releaseDate YUKTE YOK.
Nesneler JSON olarak cozulur; sinir dengeli parantezle bulunur.
"""
import re, sys, json
sys.stdout.reconfigure(encoding='utf-8')
t = open(sys.argv[1], encoding='utf-8', errors='replace').read().replace('\\"', '"')


def span(s, p):
    # p bir '{' konumu; dengeli parantezle sonunu bul
    d, j, instr = 0, p, False
    while j < len(s):
        c = s[j]
        if c == '"' and s[j - 1] != '\\':
            instr = not instr
        elif not instr:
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
print('toplam kayit', len(kay))
assert len(kay) > 200, 'bicim degismis olabilir'
acik = [o for o in kay.values() if o.get('isOpenWeights')]
print('acik', len(acik), 'puanli acik', sum(1 for o in acik if o.get('intelligenceIndex') is not None))
json.dump(acik, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
