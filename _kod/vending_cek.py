import json,sys
from playwright.sync_api import sync_playwright
from concurrent.futures import ThreadPoolExecutor
J={'vb2':'https://andonlabs.com/evals/vending-bench-2','vb3':'https://andonlabs.com/evals/vending-bench-3','img':'https://artificialanalysis.ai/image/leaderboard/text-to-image','vid':'https://artificialanalysis.ai/video/leaderboard/text-to-video'}
def f(kv):
    k,u=kv
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=r'C:\Program Files\Google\Chrome\Application\chrome.exe',headless=True)
        pg=b.new_page(viewport={'width':1500,'height':1200}); pg.goto(u,wait_until='domcontentloaded',timeout=60000); pg.wait_for_timeout(6000)
        for _ in range(3):
            for e in pg.query_selector_all('button'):
                try:
                    if (e.inner_text() or '').strip().lower().startswith('show') and 'more' in e.inner_text().lower(): e.click(timeout=2000); pg.wait_for_timeout(800)
                except Exception: pass
        r=pg.evaluate("()=>[...document.querySelectorAll('table')].map(t=>[...t.rows].map(r=>[...r.cells].map(c=>c.innerText.replace(/\\s+/g,' ').trim())))")
        b.close(); json.dump(r,open(k+'_tab.json','w',encoding='utf8'),ensure_ascii=False); return k,[(len(t),t[:3]) for t in r]
with ThreadPoolExecutor(4) as ex:
    for x in ex.map(f,J.items()): print(x)
