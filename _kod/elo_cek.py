# -*- coding: utf-8 -*-
"""AA gorsel/video arena sayfasindan Elo kaydi cikarir, aa_image.json / aa_video.json ile birlestirir.
  curl .../image/leaderboard/text-to-image -> img.html ; .../video/leaderboard/text-to-video -> vid.html
  python _kod/elo_cek.py img.html vid.html
AA'nin listeden cikardigi eski modeller son bilinen puaniyla kalir (olcek ayni: v2.1).
"""
import json, re, sys, os
sys.stdout.reconfigure(encoding='utf-8')
K = os.path.dirname(os.path.abspath(__file__))
for f, hedef, alt in ((sys.argv[1], 'aa_image.json', 70), (sys.argv[2], 'aa_video.json', 30)):
    t = open(f, encoding='utf-8').read().replace('\\"', '"')
    yeni = {}
    for m in re.finditer(r'"values":\{"id":"[^"]+","name":"([^"]+)","url":[^,]*,"rank":(?:\d+),"elo":([\d.]+),"appearances":\d+,"creator":\{"id":"[^"]+","name":"([^"]+)"[^}]*\},"releaseDate":"(\d{4}-\d\d-\d\d)"(.{0,300})', t):
        if '"rank":0,' in m.group(0) and yeni: break   # ikinci dizi (kategori alt listesi) basladi, sizmasin
        if '"isCurrent":true' not in m.group(5): continue   # emekli kayit; sayfadaki tabloda da gorunmez
        yeni.setdefault(m.group(1), {'model': m.group(1), 'uretici': m.group(3), 'elo': round(float(m.group(2))), 'tarih': m.group(4)})
    assert len(yeni) >= alt, (f, len(yeni))
    p = os.path.join(K, hedef); eski = {x['model']: x for x in json.load(open(p, encoding='utf-8'))}
    kalan = [x for n, x in eski.items() if n not in yeni]
    for n, x in yeni.items():
        if n in eski and 'cikis' in eski[n]: x['cikis'] = eski[n]['cikis']
    son = sorted(list(yeni.values()) + kalan, key=lambda x: -(x['elo'] or 0))
    json.dump(son, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(hedef, 'canli', len(yeni), 'eski kalan', len(kalan), 'yeni eklenen', len(set(yeni) - set(eski)), 'toplam', len(son), son[:3])
