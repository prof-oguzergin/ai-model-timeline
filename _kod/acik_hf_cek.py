# -*- coding: utf-8 -*-
"""Secilen HF depolarinin API kaydini, config.json'unu ve README'sini indirir.
Kullanim: python _kod/acik_hf_cek.py <cikti_klasoru>
Yalniz kucuk metin dosyalari; agirlik INDIRILMEZ."""
import json, sys, os, urllib.request, time
sys.stdout.reconfigure(encoding='utf-8')
HF = {  # AA release slug -> HF deposu (elle secildi, 19 Ara 2026)
 'kimi-k3-1-pro': 'moonshotai/Kimi-K3.1-Pro',
 'deepseek-v4-1-flash': 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
 'mistral-5-0-flash': 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
 'mistral-5-0-nano': 'mistralai/NemoChonk-Nano-95B-A7B-Preview',
 'amazon-ergo': 'Amazon-FMR/Ergo',
 'tencent-hy4': 'tencent/Hy4',
 'ling-3-2-flash': 'inclusionAI/Ling-3.2-flash',
 'ernie-5-5-flash': 'baidu/ERNIE-5.5-Flash-Preview',
 'inkling-2-small': 'thinkingmachines/Inkling-2-Small',
 'mimo-v2-6-pro': 'XiaomiMiMo/MiMo-V2.6-Pro-RL',
 'minimax-m3-1-flash': 'MiniMaxAI/MiniMax-M3.1-Flash',
 'qwen3-8-flash-next': 'Qwen/Qwen3.8-Flash-Next',
 'glm-5-4': 'zai-org/GLM-5.4',
 'glm-5-3-flash': 'zai-org/GLM-5.3-Flash',
 'mimo-v2-6-flash': 'XiaomiMiMo/MiMo-V2.6-Flash-RL',
 'mistral-large-4': 'mistralai/Mistral-Large-4-1T-A52B',
 'muse-spark-open': 'meta-models/Muse-Spark-Open-816B-A42B',
 'qwen4-35b-a3b': 'Qwen/Qwen4-35B-A3B',
 'tencent-hy4-flash': 'tencent/Hy4-flash',
 'ling-3-2-air': 'inclusionAI/Ling-3.2-air',
 'deepseek-v4-pro': 'deepseek-ai/DeepSeek-V4-Pro-0813',
 'nanbeige4-3-33b': 'Nanbeige/Nanbeige4.3-33B',
 'inkling-2-mini': 'thinkingmachines/Inkling-2-Mini',
 'k2-horizon-375b-a23b': 'IFM/K2-Horizon-375B-A23B',
 'reflection-beam': 'reflection/Beam-1.0-501B-A23B',
 'nanbeige4-3-3b': 'Nanbeige/Nanbeige4.3-3B',
 'k2-horizon-32b': 'IFM/K2-Horizon-32B',
 'k2-horizon-mova-36b-a4b': 'IFM/K2-Horizon-MoVA-36B-A4B',
 'nemotron-3-5-super-vl': 'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16',
 'inkling': 'thinkingmachines/Inkling',
 'nemotron-3-ultra-550b-a55b': 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16',
 'minicpm5-15b-a2-5b': 'openbmb/MiniCPM5-15B-A2.5B',
 'k2-horizon-7b': 'IFM/K2-Horizon-7B',
 'a-x-k2': 'skt/A.X-K2',
 'k2-horizon-3-7b': 'IFM/K2-Horizon-3.7B',
 'k-exaone-2-0': 'LGAI-EXAONE/K-EXAONE-2.0-750B-A37B',
 'muse-glimmer': 'meta-models/Muse-Glimmer-30B',
 'command-a-plus': 'CohereLabs/command-a-plus-05-2026-bf16',
 'lfm3-1-7b': 'LiquidAI/LFM3-1.7B',
 'nemotron-3-5-lightning': 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16',
 'gemma-4-e4b': 'google/gemma-4-E4B-it',
 'mistral-medium-3-5': 'mistralai/Mistral-Medium-3.5-128B',
 'gemma-4-31b': 'google/gemma-4-31B-it',
 'mistral-small-4': 'mistralai/Mistral-Small-4-119B-2603',
 'gemma-4-26b-a4b': 'google/gemma-4-26B-A4B-it',
 'gpt-oss-120b': 'openai/gpt-oss-120b',
 'gemma-4-12b': 'google/gemma-4-12B-it',
 'north-mini-code': 'CohereLabs/North-Mini-Code-1.0',
 'k2-horizon-0-9b': 'IFM/K2-Horizon-0.9B',
 'nvidia-nemotron-3-nano-4b': 'nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16',
 'lfm3-vl-2b': 'LiquidAI/LFM3-VL-2B',
 'muse-glimmer-1-5': 'meta-models/Muse-Glimmer-1.5-30B',
}
if __name__ == '__main__':
    d = sys.argv[1]; os.makedirs(d, exist_ok=True)
    for slug, rid in HF.items():
        f = os.path.join(d, slug)
        for suf, url in (('api.json', 'https://huggingface.co/api/models/' + rid),
                         ('config.json', 'https://huggingface.co/%s/raw/main/config.json' % rid),
                         ('README.md', 'https://huggingface.co/%s/raw/main/README.md' % rid)):
            p = f + '.' + suf
            if os.path.exists(p):
                continue
            try:
                b = urllib.request.urlopen(url, timeout=40).read()
                if len(b) > 3_000_000:
                    raise ValueError('cok buyuk')
                open(p, 'wb').write(b)
            except Exception as e:
                print('HATA', slug, suf, e)
            time.sleep(0.2)
        print('tamam', slug)
