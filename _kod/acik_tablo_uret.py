# -*- coding: utf-8 -*-
"""Acik agirlikli modeller tablosunun verisini uretir ve index.html'e gomer.

Kullanim: python _kod/acik_tablo_uret.py [--yaz]
  --yaz verilmezse yalniz denetim ciktisi basar, index.html'e dokunmaz.

Girdiler (hepsi _kod/ altinda):
  acik_aa_v502_20261217.json  AA /leaderboards/models, endeks v5.0.2 (17 Ara 2026 gorüntüsü)
  acik_aa_v51_20261219.json   AA /leaderboards/models, endeks v5.1 (19 Ara 2026)
  acik_aa_tarih_20261219.json AA model sayfasindaki "releases" listesi: slug -> cikis tarihi
  acik_hf/<slug>.api.json     Hugging Face API kaydi (lisans, safetensors sayimi)
Parametre ve etkin parametre asagidaki PAR sozlugunde ELLE, her biri bir kaynaga
bagli olarak yazildi (model karti satiri ya da HF safetensors sayimi). Kaynak
gosterilemeyen hucre None kalir, sayfada "-" gorunur. UYDURMA YOK.
Cikti: acik_modeller_kaynak.json (tam kayit + kaynak URL'leri) ve index.html'de
/*ACIK_VERI_BAS*/ ... /*ACIK_VERI_SON*/ arasi.
"""
import json, os, re, sys
sys.stdout.reconfigure(encoding='utf-8')
K = os.path.dirname(os.path.abspath(__file__))
KOK = os.path.dirname(K)
HFU = 'https://huggingface.co/'

# slug: (HF deposu, toplam milyar, etkin milyar ya da None=yogun, kaynak notu, yayimlanan bicim, dipnot)
# 'yogun' satirlarda etkin = None.  bicim: agirliklarin depoda yayimlandigi sayisal bicim
PAR = {
 'kimi-k3-1-pro': ('moonshotai/Kimi-K3.1-Pro', 2800, 104, 'kart: Total 2.8T, Activated 104B', 'MXFP4', None),
 'deepseek-v4-1-flash': ('deepseek-ai/DeepSeek-V4.1-Flash-1214', 748, '8/16', 'DeepSeek-V4.1-Flash karti: Backbone 552B + Engram 196B; Activated 8B (prefill) / 16B (decode)', 'FP8', 'engram'),
 'mistral-5-0-flash': ('mistralai/NemoChonk-Flash-422B-A24B-Preview', 422.1, 24.1, 'kart: Total 422.1B, Active 24.1B', None, None),
 'mistral-5-0-nano': ('mistralai/NemoChonk-Nano-95B-A7B-Preview', 95.2, 6.7, 'kart: Total 95.2B, Active 6.7B, Precision MXFP4', 'MXFP4', None),
 'amazon-ergo': ('Amazon-FMR/Ergo', 1100, 55, 'kart: 1.1T total, 55B active', 'MXFP4', None),
 'tencent-hy4': ('tencent/Hy4', 774.4, 49, 'HF safetensors BF16 toplami 774.4B (gorsel dahil); kart: dil omurgasi 770B, 49B etkin', None, None),
 'ling-3-2-flash': ('inclusionAI/Ling-3.2-flash', 560, 25, 'kart: Total 560B, Activated 25B', 'FP8', None),
 'ernie-5-5-flash': ('baidu/ERNIE-5.5-Flash-Preview', 280, 14, 'kart: Total Params 280B, Activated 14B', 'FP8', None),
 'inkling-2-small': ('thinkingmachines/Inkling-2-Small', 594, 17, 'kart: 594B total, 17B active', 'karisik', None),
 'mimo-v2-6-pro': ('XiaomiMiMo/MiMo-V2.6-Pro-RL', 1020, 42, 'kart: 1.02T total / 42B activated', 'FP8', None),
 'minimax-m3-1-flash': ('MiniMaxAI/MiniMax-M3.1-Flash', 428, 23, 'kart: approximately 428B total; 23B activated', 'MXFP8', None),
 'qwen3-8-flash-next': ('Qwen/Qwen3.8-Flash-Next', 176, 6, 'kart: 125B, 6B activated, plus 51B n-gram embedding (+4B MTP haric)', None, 'ngram'),
 'glm-5-4': ('zai-org/GLM-5.4', 754, 40, 'HF safetensors toplami 753,99B; etkin 40B: AA model sayfasi, config.json (256 uzmandan 8) ile uyumlu, kartta yazmiyor', 'MXFP8', None),
 'glm-5-3-flash': ('zai-org/GLM-5.3-Flash', 320, 18, 'kart: 320B total, 18B active', 'FP8', None),
 'mimo-v2-6-flash': ('XiaomiMiMo/MiMo-V2.6-Flash-RL', 309, 15, 'kart: 309B total / 15B activated', 'FP8', None),
 'mistral-large-4': ('mistralai/Mistral-Large-4-1T-A52B', 1000, 52, 'kart: ~1T total / ~52B active', 'FP8', None),
 'muse-spark-open': ('meta-models/Muse-Spark-Open-816B-A42B', 816, 42, 'resmi depo adi 816B-A42B (kart erisime kapali); AA parameters 816', None, None),
 'qwen4-35b-a3b': ('Qwen/Qwen4-35B-A3B', 55, 3, 'kart: 35B, 3B activated, plus 20B n-gram embedding (+2B MTP haric)', None, 'ngram'),
 'tencent-hy4-flash': ('tencent/Hy4-flash', 220, 12, 'kart: 220B total (64B Engram dahil), 12B active', None, None),
 'ling-3-2-air': ('inclusionAI/Ling-3.2-air', 124, 5.5, 'kart: Total 124B, Activated 5.5B', 'FP8', None),
 'deepseek-v4-pro': ('deepseek-ai/DeepSeek-V4-Pro-0813', 1600, 49, 'DeepSeek-V4-Pro karti: 1.6T, 49B activated', 'FP8', None),
 'nanbeige4-3-33b': ('Nanbeige/Nanbeige4.3-33B', 33.1, None, 'HF safetensors BF16 33.12B; config model_type llama (yogun)', None, None),
 'inkling-2-mini': ('thinkingmachines/Inkling-2-Mini', 26.4, 3.4, 'kart: 26.4B, 3.4B active', 'karisik', None),
 'k2-horizon-375b-a23b': ('IFM/K2-Horizon-375B-A23B', 379.2, 23, 'kart: gomme katmanlariyla 379.2B; 23B per token', None, None),
 'reflection-beam': ('reflection/Beam-1.0-501B-A23B', 501.3, 23.4, 'kart: Total 501.3B, Active 23.4B', None, None),
 'nanbeige4-3-3b': ('Nanbeige/Nanbeige4.3-3B', 4.17, None, 'HF safetensors BF16 4.17B; kart: 3B gomme-disi, dongulu transformer', None, None),
 'k2-horizon-32b': ('IFM/K2-Horizon-32B', 34.8, None, 'kart: gomme katmanlariyla 34.8B, yogun', None, None),
 'k2-horizon-mova-36b-a4b': ('IFM/K2-Horizon-MoVA-36B-A4B', 37.4, 4, 'kart: gomme katmanlariyla 37.4B; 4B per token', None, None),
 'nemotron-3-5-super-vl': ('nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16', 120, 12, 'kart: 120B total, 12B active', None, None),
 'inkling': ('thinkingmachines/Inkling', 975, 41, 'kart: 975B total, 41B active', None, None),
 'nemotron-3-ultra-550b-a55b': ('nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16', 550, 55, 'kart: 550B (55B active)', None, None),
 'minicpm5-15b-a2-5b': ('openbmb/MiniCPM5-15B-A2.5B', 15, 2.5, 'kart: 15B in total and 2.5B activated', None, None),
 'k2-horizon-7b': ('IFM/K2-Horizon-7B', 9.0, None, 'kart: gomme katmanlariyla 9.0B, yogun', None, None),
 'a-x-k2': ('skt/A.X-K2', 688, 33, 'kart: 688B total, 33B active', 'FP8', None),
 'k2-horizon-3-7b': ('IFM/K2-Horizon-3.7B', 5.1, None, 'kart: gomme katmanlariyla 5.1B, yogun', None, None),
 'k-exaone-2-0': ('LGAI-EXAONE/K-EXAONE-2.0-750B-A37B', 750, 37, 'kart: Number of Parameters 750B, Active 37B', None, None),
 'muse-glimmer': ('meta-models/Muse-Glimmer-30B', 29.6, None, 'kart: ~29.6B (gorsel kodlayici dahil)', None, None),
 'command-a-plus': ('CohereLabs/command-a-plus-05-2026-bf16', 218, 25, 'kart: 25B active, 218B total', None, None),
 'lfm3-1-7b': ('LiquidAI/LFM3-1.7B', 1.73, None, 'kart: Parameters 1.73B', None, None),
 'nemotron-3-5-lightning': ('nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16', 30, 3, 'kart: 30B Total / 3B Active', None, None),
 'gemma-4-e4b': ('google/gemma-4-E4B-it', 8, None, 'kart: 4.5B effective (8B with embeddings)', None, None),
 'mistral-medium-3-5': ('mistralai/Mistral-Medium-3.5-128B', 128, None, 'kart: Dense 128B parameters', 'FP8', None),
 'gemma-4-31b': ('google/gemma-4-31B-it', 30.7, None, 'kart: Total Parameters 30.7B, yogun', None, None),
 'mistral-small-4': ('mistralai/Mistral-Small-4-119B-2603', 119, 6.5, 'kart: 119B parameters, 6.5B activated', 'FP8', None),
 'gemma-4-26b-a4b': ('google/gemma-4-26B-A4B-it', 25.2, 3.8, 'kart: Total 25.2B, Active 3.8B', None, None),
 'gpt-oss-120b': ('openai/gpt-oss-120b', 117, 5.1, 'kart: 117B parameters with 5.1B active', 'MXFP4', None),
 'gemma-4-12b': ('google/gemma-4-12B-it', 11.95, None, 'kart: Total Parameters 11.95B, yogun', None, None),
 'north-mini-code': ('CohereLabs/North-Mini-Code-1.0', 30, 3, 'kart: 30B total; 3B active', None, None),
 'k2-horizon-0-9b': ('IFM/K2-Horizon-0.9B', 1.1, None, 'kart: gomme katmanlariyla 1.1B, yogun', None, None),
 'nvidia-nemotron-3-nano-4b': ('nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16', 3.97, None, 'kart: 3.97 x 10^9 parameters, Mamba2-Transformer hibrit', None, None),
 'lfm3-vl-2b': ('LiquidAI/LFM3-VL-2B', 1.92, None, 'kart: 1.92B (1.73B dil modeli + 164M gorsel kodlayici)', None, None),
 'muse-glimmer-1-5': ('meta-models/Muse-Glimmer-1.5-30B', 29.6, None, 'kart: ~29.6B, Dense Causal Transformer', None, None),
}

# Lisans adlari: HF cardData.license / license_name -> gorunen ad
LIS = {
 'apache-2.0': 'Apache 2.0', 'mit': 'MIT',
 'kimi-k3.1-pro': 'Kimi K3.1 Pro (özel)', 'amazon-ergo-open-weight-license': 'Amazon Ergo (özel)',
 'tencent-hy-license': 'Tencent Hy (özel)', 'minimax-community': 'MiniMax Community',
 'qwen-community-1.0': 'Qwen Community 1.0', 'mistral-5-ecosystem-open-weight-license': 'Mistral Ecosystem (özel)',
 'openmdw-1.1': 'OpenMDW 1.1', 'lfm1.0': 'LFM Open 1.0',
 'nvidia-nemotron-open-model-license': 'NVIDIA Nemotron Open', 'muse-model-license': 'Muse Model (özel)',
}
# HF kaydinda lisans adi yazmayanlar: model kartindaki cumle
LIS_EL = {
 'glm-5-4': ('GLM-5.4 (özel)', 'depo LICENSE: GLM-5.4 License'),
 'mistral-large-4': ('Mistral Ecosystem (özel)', 'kart: Mistral Ecosystem Open-Weight License'),
 'mistral-medium-3-5': ('Değiştirilmiş MIT', 'kart: Modified MIT License'),
}
CRE = {'Kimi': 'Moonshot', 'Institute of Foundation Models': 'IFM', 'Thinking Machines': 'Thinking Machines'}
AD = {'DeepSeek V4.1 Flash 1214': 'DeepSeek V4.1 Flash', 'DeepSeek V4 Pro 0813': 'DeepSeek V4 Pro',
      'ERNIE 5.5 Flash Preview': 'ERNIE 5.5 Flash', 'Beam 1.0': 'Reflection Beam 1.0'}
TARIH_EK = {'glm-5-4': ('2026-11-23', 'z.ai/blog/glm-5.4 (agirliklar 23 Ara 2026)'), 'muse-glimmer': ('2026-08-10', 'AA Ekim 2026 yükü (_kod/ii_data_open.json)')}


def yukle(f):
    return json.load(open(os.path.join(K, f), encoding='utf-8'))


def en_iyi(kayit):
    s = {}
    for o in kayit:
        if o.get('intelligenceIndex') is None:
            continue
        r = o['release']['slug']
        if r not in s or o['intelligenceIndex'] > s[r]['intelligenceIndex']:
            s[r] = o
    return s


v502 = en_iyi(yukle('acik_aa_v502_20261217.json'))
v51 = en_iyi(yukle('acik_aa_v51_20261219.json'))
tarih = yukle('acik_aa_tarih_20261219.json')
sluglar = sorted(set(v502) | set(v51))
assert len(sluglar) >= 40, len(sluglar)
eksik = [s for s in sluglar if s not in PAR]
assert not eksik, 'PAR eksik: %s' % eksik

satir, kaynak = [], []
for s in sluglar:
    o = v502.get(s) or v51.get(s)
    hfid, top, etk, pnot, bicim, dip = PAR[s]
    hf = json.load(open(os.path.join(K, 'acik_hf', s + '.api.json'), encoding='utf-8'))
    assert hf['id'] == hfid, (s, hf['id'], hfid)
    if s in LIS_EL:
        lis, lnot = LIS_EL[s]
    else:
        key = hf['license'] if hf['license'] != 'other' else hf['license_name']
        lis, lnot = LIS.get(key), 'HF cardData: %s/%s' % (hf['license'], hf['license_name'])
    t = tarih.get(s)
    tk = 'AA model sayfası releases listesi'
    if s in TARIH_EK:
        t, tk = TARIH_EK[s]
    # AA parametre alani ile denetim (yalniz uyari)
    aap = o.get('parameters')
    if aap and isinstance(top, (int, float)) and abs(aap - top) / top > 0.12:
        print('UYARI parametre farki: %-28s AA=%s biz=%s (%s)' % (s, aap, top, pnot))
    ad = AD.get(o['release']['name'], o['release']['name'])
    r = {
        's': s, 'ad': ad, 'sir': CRE.get(o['modelCreatorName'], o['modelCreatorName']),
        't': t, 'p': top, 'a': etk,
        'bf16': round(top * 2, 1) if top else None, 'q4': round(top * 0.55, 1) if top else None,
        'i502': round(v502[s]['intelligenceIndex'], 1) if s in v502 else None,
        'i51': round(v51[s]['intelligenceIndex'], 1) if s in v51 else None,
        'ctx': o.get('contextWindowTokens'), 'lis': lis, 'fmt': bicim, 'dip': dip,
        'hf': hfid,
    }
    satir.append(r)
    kaynak.append(dict(r, kaynak={
        'endeks_v502': 'https://artificialanalysis.ai/leaderboards/models (17 Ara 2026 görüntüsü, varyant: %s)' % (v502[s]['name'] if s in v502 else '-'),
        'endeks_v51': 'https://artificialanalysis.ai/leaderboards/models (19 Ara 2026, varyant: %s)' % (v51[s]['name'] if s in v51 else '-'),
        'tarih': tk + ' https://artificialanalysis.ai/models/' + s,
        'parametre': HFU + hfid + ' ; ' + pnot,
        'lisans': HFU + hfid + ' ; ' + lnot,
        'baglam': 'AA contextWindowTokens',
        'bicim': (HFU + hfid + '/blob/main/config.json quantization_config') if bicim else None,
    }))

satir.sort(key=lambda r: (r['i502'] is None, -(r['i502'] or 0), -(r['i51'] or 0)))
bos = {k: sum(1 for r in satir if r[k] is None) for k in ('t', 'p', 'a', 'i502', 'i51', 'ctx', 'lis')}
print('satir: %d | bos hucre: %s' % (len(satir), bos))
for r in satir:
    print('%-26s %-18s %s p=%-7s a=%-5s bf16=%-7s q4=%-7s 502=%-5s 51=%-5s ctx=%-8s %s %s' % (
        r['ad'], r['sir'], r['t'], r['p'], r['a'], r['bf16'], r['q4'], r['i502'], r['i51'], r['ctx'], r['lis'], r['fmt'] or ''))
json.dump(kaynak, open(os.path.join(K, 'acik_modeller_kaynak.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

if '--yaz' in sys.argv:
    p = os.path.join(KOK, 'index.html')
    h = open(p, encoding='utf-8').read()
    alan = ['ad', 'sir', 't', 'p', 'a', 'bf16', 'q4', 'i502', 'i51', 'ctx', 'lis', 'fmt', 'dip']
    js = 'var openData = ' + json.dumps([[r[k] for k in alan] for r in satir], ensure_ascii=False, separators=(',', ':')) + ';'
    yeni, n = re.subn(r'/\*ACIK_VERI_BAS\*/.*?/\*ACIK_VERI_SON\*/', lambda m: '/*ACIK_VERI_BAS*/' + js + '/*ACIK_VERI_SON*/', h, flags=re.S)
    assert n == 1, 'isaret bulunamadi'
    open(p, 'w', encoding='utf-8', newline='').write(yeni)
    print('index.html yazildi')
