# -*- coding: utf-8 -*-
"""Acik model listesindeki her model icin Hugging Face'te aday depo arar.
Kullanim: python _kod/acik_hf_ara.py <satirlar.json> <cikti.json>
Nicemlenmis kopyalar (gguf, mlx, awq...) elenir; secim elle dogrulanir."""
import json, sys, re, urllib.request, urllib.parse, time
sys.stdout.reconfigure(encoding='utf-8')
rows = json.load(open(sys.argv[1], encoding='utf-8'))
KOT = re.compile(r'gguf|mlx|awq|gptq|exl2|bnb|4bit|8bit|-int4|-int8|onnx|quant', re.I)
out = {}
for r in rows:
    ad = r['name']
    qs = {ad, ad.replace(' ', '-'), re.sub(r'\s*\d{4}$', '', ad).replace(' ', '-')}
    cand = {}
    for q in qs:
        u = 'https://huggingface.co/api/models?' + urllib.parse.urlencode({'search': q, 'sort': 'downloads', 'limit': 15})
        try:
            js = json.load(urllib.request.urlopen(u, timeout=30))
        except Exception as e:
            print('HATA', q, e); continue
        for m in js:
            if KOT.search(m['id']) or any(t in ('gguf',) for t in m.get('tags', [])):
                continue
            if any(t.startswith('base_model:quantized:') or t.startswith('base_model:finetune:') or t.startswith('base_model:adapter:') for t in m.get('tags', [])):
                continue
            cand[m['id']] = m.get('downloads', 0)
        time.sleep(0.3)
    best = sorted(cand.items(), key=lambda x: -x[1])[:6]
    out[r['slug']] = best
    print(r['slug'], '->', best)
json.dump(out, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
