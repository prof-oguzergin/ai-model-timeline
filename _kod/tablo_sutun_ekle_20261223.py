import os,re,json,sys
sys.stdout.reconfigure(encoding='utf-8')
T=os.environ.get('YZ_KAYNAK','../')
aa=json.load(open(T+'aa_rec.json')); arc=json.load(open(T+'arc.json'))
NEW=[ # id, sinif, ad, ay, onune
('opus56','anthropic','Opus 5.6',12,'opus55'),('sonnet56','anthropic','Sonnet 5.6',12,'sonnet55'),('fable52','anthropic','Fable<br>5.2',11,'fable51'),
('gpt63','openai','GPT<br>6.3 Astra',12,'gpt61'),('gpt62','openai','GPT<br>6.2 Astra',11,'gpt61'),('gpt62sol','openai','GPT 6.2 Sol',11,'gpt61'),
('gemini4he','google','Gemini<br>Helium',12,'gemini4c'),('geminiti','google','Gemini<br>Titanium',12,'gemini4c'),('gemini4ne','google','Gemini<br>4 Neon',11,'gemini4c'),('gemini4h','google','Gemini 4<br>Hydrogen',11,'gemini4c'),
('kimi32f','kimi','Kimi K3.2<br>Flash',12,'kimi31'),('glm54','glm','GLM<br>5.4',11,'glm53'),('qwen4','qwen','Qwen4<br>Max',11,'qwen38'),
('minimaxm4','minimax','M4',12,'minimax-m3'),('museember11','meta','Muse Ember<br>1.1',12,'musewf')]
RENK={'opus56':'#fff1e6','sonnet56':'#f0a988','fable52':'#ecc2ff','gpt63':'#c6ffe0','gpt62':'#9ff5c8','gpt62sol':'#86efac','gemini4he':'#e6f0ff','geminiti':'#d6e6ff','gemini4ne':'#c7ddff','gemini4h':'#b3d1ff','kimi32f':'#99f6e4','glm54':'#f9a8d4','qwen4':'#ddd6fe','minimaxm4':'#e0b0ff','museember11':'#cfe6ff'}
AY={'tr':{11:'Kas',12:'Ara'},'en':{11:'Nov',12:'Dec'}}
S={'opus56':'claude-opus-5-6','opus55':'claude-opus-5-5','opus5':'claude-opus-5','fable52':'claude-fable-5-2','fable51':'claude-fable-5-1','mythos':'claude-fable-5','sonnet56':'claude-sonnet-5-6','sonnet55':'claude-sonnet-5-5','sonnet5':'claude-sonnet-5','haiku55':'claude-haiku-5-5',
'gpt63':'gpt-6-3-astra','gpt62':'gpt-6-2-astra','gpt62sol':'gpt-6-2-sol','gpt61':'gpt-6-1-sol','gpt6':'gpt-6-astra','gpt56':'gpt-5-6-sol','gemini4he':'gemini-helium','gemini4ne':'gemini-4-neon','gemini4h':'gemini-4-hydrogen','gemini4c':'gemini-4-carbon','gemini4':'gemini-4-argon','gemini38':'gemini-3-8-flash',
'kimi32f':'kimi-k3-2-flash','kimi31':'kimi-k3-1-pro','kimi3':'kimi-k3','glm54':'glm-5-4','glm53':'glm-5-3','qwen4':'qwen4-max','qwen38':'qwen3-8-max','deepseek41':'deepseek-v4-1-flash','minimaxm4':'minimax-m4','grok47':'grok-4-7','grok46':'grok-4-6','museember11':'muse-ember-1-1','musewf':'muse-wonder-full','musew':'muse-wonder','muse13':'muse-spark-1-3'}
def aarow(f,k): 
    o={}
    for c,s in S.items():
        v=aa.get(s,{}).get(f)
        if isinstance(v,(int,float)): o[c]=k(v)
    return o
yz=lambda v:'%.1f%%'%(v*100)
AAS=[('Zekâ Endeksi v5.1','Intelligence Index v5.1','intelligenceIndex',lambda v:'%.1f'%v,'Artificial Analysis\'in birçok ölçütü tek sayıda birleştiren endeksi.','Artificial Analysis index combining many benchmarks into one number.'),
('Terminal-Bench 4.1 (AA)','Terminal-Bench 4.1 (AA)','terminalBench41',yz,'Gerçek uçbirim ortamında zor görevler; 4.0 satırıyla karşılaştırılamaz.','Hard tasks in a real terminal environment; not comparable with the 4.0 row.'),
('FrontierCode 2.0 (AA)','FrontierCode 2.0 (AA)','frontiercode20',yz,'Cognition\'ın sınır düzeyi yazılım görevleri, AA ölçümü; Diamond satırından ayrı bir küme.','Cognition\'s frontier software tasks as run by AA; a different set from the Diamond row.'),
('Terminal-Bench-Science (AA)','Terminal-Bench-Science (AA)','terminalBenchScience',yz,'Bilimsel araştırma görevleri; bütün modeller aynı düzenekle AA tarafından ölçüldü.','Scientific research tasks; every model run by AA in the same setup.'),
('HLE-Diamond','HLE-Diamond','hleDiamond',yz,'Humanity\'s Last Exam\'in ayıklanmış yeni kümesi (araçsız); eski HLE satırıyla karşılaştırılamaz.','Refined new set of Humanity\'s Last Exam (no tools); not comparable with the older HLE row.'),
('CritPt Agentic Hard','CritPt Agentic Hard','critptAgenticHard',yz,'Araştırma düzeyinde fizik problemlerinin zor kümesi, araç kullanarak.','Hard set of research-level physics problems, with tool use.'),
('FrontierPhysics','FrontierPhysics','frontierphysics',yz,'Sınır düzeyi fizik soruları.','Frontier-level physics questions.'),
('AA-Omniscience (doğruluk)','AA-Omniscience (accuracy)','omniscienceAccuracy',yz,'Olgusal bilgi soruları, doğru yanıt oranı; uydurma cezası bu sayıya dahil değil.','Factual knowledge questions, share answered correctly; hallucination penalty not included.'),
('AutomationBench (AA, kısmi puan)','AutomationBench (AA, partial score)','automationbenchPartialScore',yz,'Uçtan uca iş akışı otomasyonu, kısmi puan.','End-to-end workflow automation, partial score.'),
('GDP.pdf (AA)','GDP.pdf (AA)','gdpPdfAllPass',yz,'Belge anlama; bütün ölçütleri geçen görevlerin oranı. Aşağıdaki görsel GDP.pdf satırından ayrı.','Document understanding; share of tasks passing every criterion. Separate from the vision GDP.pdf row below.'),
('GDPval-AA v2.1 (Elo)','GDPval-AA v2.1 (Elo)','gdpval',lambda v:'%d'%round(v),'İktisadi değeri olan gerçek işler, yeni ölçek; eski GDPval-AA satırıyla karşılaştırılamaz.','Economically valuable real-world tasks, new scale; not comparable with the older GDPval-AA row.'),
('HealthBench Professional (AA)','HealthBench Professional (AA)','healthbenchProfessional',yz,'Uzman hekim düzeyinde senaryolar, AA ölçümü; puanlayıcı farklı olduğu için firmaların satırıyla karşılaştırılamaz.','Professional clinician-level scenarios as run by AA; different grader, so not comparable with the vendor-reported row.')]
def p(**k): return {a:'%s%%'%b for a,b in k.items()}
# mevcut satirlara eklenenler
EK={'SWE-bench Pro':p(fable52=93.0),'SWE-bench Multilingual':p(fable52=96.6),'SWE-bench Multimodal':p(fable52=74.1),
'DeepSWE v1.1':p(fable52=74.3,qwen4=75.7),
'Terminal-Bench-Science 0.1':p(opus56=79.3,sonnet56=74.9,fable52=74.6,opus55=63.3,fable51=52.6,sonnet55=59.9,gpt63=78.9,gpt62=77.1,gpt62sol='68.0',gemini4ne=70.5,gemini4h=51.4,gemini4he='61.0',minimaxm4=42.9,kimi32f=47.1),
'Automation Bench':p(fable52=51.4,opus55=42.5,fable51=31.4,gpt6=41.4,gpt61=36.1,gpt62=52.4,gpt62sol=41.1,gemini4c=53.9,gemini4ne=56.3),
'ExploitBench':p(opus56='97.0',sonnet56='95.0',fable52='95.0',gpt63='100.0',gpt62='100.0',gpt62sol='100.0',gpt6='100.0',gpt61=99.7,gpt56=78.5),
"Humanity's Last Exam":p(fable52=74.3),'SciCode':p(fable52=67.7),'CritPt':p(fable52=35.4)}
E_=re.compile(r'-(max|xhigh|high|medium|low|none)$'); best={}
for m,v in arc.items():
    if 'provider-adapter' in m: continue
    b=best.setdefault(E_.sub('',m),{})
    for d,s in v.items(): b[d]=max(b.get(d,0),s*100)
AR={'opus56':'anthropic-claude-opus-5-6','sonnet56':'anthropic-claude-sonnet-5-6','fable52':'anthropic-claude-fable-5-2','opus55':'anthropic-claude-opus-5-5','sonnet55':'anthropic-claude-sonnet-5-5','haiku55':'anthropic-claude-haiku-5-5','opus5':'anthropic-claude-opus-5','fable51':'anthropic-claude-fable-5-1',
'gpt63':'openai-gpt-6-3-astra','gpt62':'openai-gpt-6-2-astra','gpt62sol':'openai-gpt-6-2-sol','gpt61':'openai-gpt-6-1-sol','gpt6':'openai-gpt-6-astra','gpt56':'openai-gpt-5-6-sol','gemini4ne':'google-gemini-4-neon','gemini4h':'google-gemini-4-hydrogen','gemini4c':'google-gemini-4-carbon','gemini4':'google-gemini-4-argon','gemini38':'google-gemini-3-8-flash','gemini37':'google-gemini-3-7-flash','gemini36':'gemini-3-6-flash',
'deepseek41':'deepseek-v4-1-flash','deepseek0813':'deepseek-v4-pro-0813','grok47':'xai-grok-4-7','grok46':'xai-grok-4-6','grok45':'xai-grok-4-5','kimi3':'moonshot-kimi-k3'}
for i in '123': EK['ARC-AGI-'+i]={c:'%.1f%%'%best[m]['v'+i] for c,m in AR.items() if 'v'+i in best[m]}
VB2=dict(gemini4ne=16843,gemini4c=16484,gpt6=15515,gemini4h=14549,gemini4=13718,gpt61=12861,musewf=12292,sonnet55=11165,grok47=10537,fable52=9628,musew=9432,opus55=9235,gemini38=5094,haiku55=3602)
VB3=dict(gpt63=73596,opus56=55424,fable52=12961,gpt62sol=12368,sonnet55=11505,gemini4ne=11485,gemini4he=9441,opus55=8595,gemini4c=8594,gemini4h=5824,musew=5813,deepseek41=5591,haiku55=4862,kimi31=4137,glm54=2927,grok47=2591)
dl=lambda d:{c:'$'+'{:,}'.format(v).replace(',','.') for c,v in d.items()}
EK['Vending-Bench 2 ($)']=dl(VB2)
# yeni satirlar: (hangi satirdan sonra, tr, en, degerler, tr aciklama, en aciklama)
YENI=[('Vending-Bench 2 ($)','Vending-Bench 3 ($)','Vending-Bench 3 ($)',dl(VB3),'Andon Labs\'ın Aralık 2026\'da çıkardığı yeni sürüm: işletmenin dönem sonu değeri, başlangıç 5.550 dolar. 2. sürüm bir açık yüzünden kapatıldı, ikisi karşılaştırılamaz.','Andon Labs\' new version from December 2026: final business value, starting from $5,550. Version 2 was retired over a loophole; the two are not comparable.'),
('OSWorld-Verified','OSWorld 2.1 (çevrimdışı küme)','OSWorld 2.1 (offline set)',p(opus56=89.9,fable52=89.6,sonnet56=89.1,gemini4ne=87.8,gpt63=87.4,opus55=87.2,sonnet55='84.0',gpt62sol='78.0'),'Bilgisayar kullanımı, kısmi puan. Bütün değerler Anthropic\'in Opus 5.6 bilgi kartından, kendi koşuları.','Computer use, partial score. All values are Anthropic\'s own runs from the Opus 5.6 system card.'),
('CursorBench 3.2','CursorBench 4.1','CursorBench 4.1',p(gpt63=67.7,gemini4ne=65.4,opus56=63.9,fable52=61.3,sonnet56=58.9,opus55=58.1,sonnet55=54.4),'Cursor\'ın yeni sürümü; 3.2 ile karşılaştırılamaz. Kaynak: Opus 5.6 bilgi kartı, koşuları Cursor yaptı.','Cursor\'s new version; not comparable with 3.2. Source: Opus 5.6 system card, run by Cursor.'),
('FrontierCode (Diamond)','FrontierSWE v2','FrontierSWE v2',p(fable52=69.9,gpt6=65.5,gemini4ne=62.4,opus55=62.3,sonnet55=61.9,gemini4c=61.2,fable51=56.3,gemini4='55.0',gpt62sol=48.8,kimi32f=46.2,minimaxm4=38.8,kimi31=34.4,glm53=30.2),'Uzun soluklu yazılım görevleri. Kaynak: Anthropic, Moonshot ve MiniMax duyuruları; ortak modellerin puanı üçünde de aynı.','Long-horizon software tasks. Sources: Anthropic, Moonshot and MiniMax releases; shared models have identical scores in each.'),
('FrontierSWE v2','ProgramBench','ProgramBench',p(gpt62sol='66.0',opus55='65.0',fable52=63.5,gpt6='55.0',kimi32f=54.5,gpt61=52.5,minimaxm4='40.0',qwen4=31.5,glm53='19.0'),'Yazılım geliştirme görevleri. Kaynak: Moonshot, MiniMax ve Qwen duyuruları.','Software development tasks. Sources: Moonshot, MiniMax and Qwen releases.'),
('ExploitBench','ExploitBench PLUS','ExploitBench PLUS',p(geminiti=63.5,gpt62=40.4,fable52=36.5,gpt62sol=28.8,gpt61=11.5,gemini4ne=7.7,opus55=1.9),'Chrome\'da tam denetim sağlayan açık üretme oranı. Kaynak: Google\'ın Titanium güvenlik raporu. Fable 5.2 sütunundaki sayı, korumaları kapalı kardeşi Mythos 5.2\'nin.','Rate of exploits gaining full control in Chrome. Source: Google\'s Titanium safety report. The Fable 5.2 value is for its sibling Mythos 5.2 without safeguards.'),
('ExploitBench PLUS','CWE-bench v2','CWE-bench v2',p(geminiti=77.1,fable52='75.0',gpt63=72.3,gemini4ne=70.7,gemini4he=70.5,gemini4h=68.1,gemini4c=67.3,opus55=67.1,gpt62=66.8,musew=66.1,gpt62sol='66.0',gemini4='65.0',gpt6=64.2,sonnet55=61.4,deepseek41=57.6,grok47=54.7),'Kodda güvenlik açığı bulma, ilk denemede. Kaynak: Google\'ın Titanium raporundaki Collinear sıralaması.','Finding vulnerabilities in code, first attempt. Source: Collinear leaderboard as shown in Google\'s Titanium report.'),
('CWE-bench v2','SEC-bench Pro','SEC-bench Pro',p(geminiti=92.2,gemini4ne=90.5,gpt63=89.9,gpt62sol=88.3,gemini4c=88.2,gpt62=86.8,gpt6=85.4,gpt61=78.8,gemini4he=77.2,gemini4h=74.1,deepseek41=62.8),'Güvenlik mühendisliği görevleri, ilk denemede. Kaynak: Google\'ın Titanium ve Helium raporları.','Security engineering tasks, first attempt. Source: Google\'s Titanium and Helium reports.')]
IPUCU={ # aciklamaya eklenecek kaynak notu
'Terminal-Bench-Science 0.1':(' Eylül 2026 sonrası modellerin değerleri firmaların kendi koşusu.',' Values for models released after September 2026 are vendor-reported.'),
'DeepSWE v1.1':(' Fable 5.2 (74,3) ve Qwen4 Max değerleri firmaların kendi koşusu.',' Fable 5.2 (74.3) and Qwen4 Max values are vendor-reported.'),
'Automation Bench':(' Yeni modeller 1.0.6 sürümüyle ölçüldü.',' Newer models measured on version 1.0.6.'),
'ExploitBench':(' Yeni değerler korumalar kapalıyken alındı; Fable 5.2 sütunu Mythos 5.2\'nin puanı. Ölçüt tavana dayandı.',' New values were taken with safeguards off; the Fable 5.2 column shows Mythos 5.2. The benchmark is saturated.'),
'ARC-AGI-3':(' Kaynak arcprize.org, standart düzenek, en iyi çaba düzeyi.',' Source: arcprize.org, standard harness, best effort level.')}
FLAG=['opus56','sonnet56','fable52','opus55','sonnet55','haiku55','gpt63','gpt62','gpt62sol','gpt61','gpt6','gemini4he','gemini4ne','gemini4h','gemini4c','kimi32f','kimi31','glm54','glm53','qwen4','qwen38','deepseek41','minimaxm4','grok47','museember11','musewf']
def bcls(c):
    for a,b in [('fable','mythos'),('mythos','mythos'),('opus','opus'),('sonnet','sonnet'),('haiku','haiku'),('gpt','gpt'),('gemini','gemini'),('deepseek','deepseek'),('grok','grok'),('kimi','kimi'),('glm','glm'),('qwen','qwen'),('minimax','minimax'),('muse','meta')]:
        if c.startswith(a): return b
NA='<td class="na">&mdash;</td>'
def say(x):
    x=re.sub('<.*?>','',x).replace('&mdash;','').strip()
    if not x: return None
    return float(x.replace('$','').replace('.','').replace(',','')) if '$' in x else float(x.replace('%','').replace(',',''))
for dil in('tr','en'):
    f=f'model_comparison_{dil}.html'; s=open(f,encoding='utf8').read()
    old=re.findall(r'<th class="col-([\w-]+) m-',s); assert 'opus56' not in old
    for c,m,ad,ay,o in NEW:
        k=f'        <th class="col-{o} m-{m}">'; assert s.count(k)==1,(c,s.count(k))
        s=s.replace(k,f'        <th class="col-{c} m-{m}">{ad}<span class="date">({AY[dil][ay]} 26)</span></th>\n'+k)
    cols=re.findall(r'<th class="col-([\w-]+) m-',s); N=len(cols)+1
    h,b=s[:s.index('<tbody')],s[s.index('<tbody'):]; b,son=b[:b.index('</tbody>')],b[b.index('</tbody>'):]
    b=b.replace('colspan="53"',f'colspan="{N}"')
    gor=set()
    def satir(attr,ad,v,sabit=None):
        sv={c:say(x) for c,x in v.items()}; 
        w=sabit or (max((c for c in cols if c in v and c!='mythospre'),key=lambda c:sv[c]) if v else None)
        return '<tr>\n        <td%s>%s</td>'%(attr,ad)+''.join((f'<td class="best {bcls(c)}">{v[c]}</td>' if c==w else f'<td>{v[c]}</td>') if c in v else NA for c in cols)+'\n      </tr>'
    def isle(m):
        r=m[0]
        if 'colspan' in r: return r
        t=re.findall(r'<td([^>]*)>(.*?)</td>',r,re.S); assert len(t)==len(old)+1
        ad=t[0][1]; v={c:x[1] for c,x in zip(old,t[1:]) if 'mdash' not in x[1] and x[1].strip()}
        ek=EK.get(ad,{}); 
        if ad in EK: gor.add(ad)
        eskibest=[c for c,x in zip(old,t[1:]) if 'best' in x[0]]
        for c,x in ek.items():
            if c in v and say(v[c])!=say(x) and dil=='tr': print('DEGISTI',ad,c,v[c],'->',x)
            v[c]=x
        a=t[0][0]
        if ad in IPUCU: a=a[:-1]+IPUCU[ad][dil=='en']+'"'
        r2=satir(a,ad,v,eskibest[0] if eskibest and not ek else None)
        # ek yoksa birincilik aynen kalmali
        nb=re.findall(r'best',r2)
        if not ek and eskibest:
            w=[c for c,x in zip(cols,re.findall(r'<td([^>]*)>',r2)[1:]) if 'best' in x]
            if w!=eskibest and dil=='tr': print('best farki',ad,eskibest,w)
        ek2=''; ads=ad
        while True:
            y=[q for q in YENI if q[0]==ads]
            if not y: break
            q=y[0]; ek2+='\n      '+satir(f' data-tooltip="{q[4+(dil=="en")]}"',q[1+(dil=='en')],q[3]); ads=q[1]
        return r2+ek2
    b=re.sub(r'<tr.*?</tr>',isle,b,flags=re.S)
    assert gor==set(EK),set(EK)-gor
    bas=f'<tr class="section-row computer"><td colspan="{N}"><span class="bolum-yazi">'+('BAĞIMSIZ ÖLÇÜMLER (Artificial Analysis, Aralık 2026)' if dil=='tr' else 'INDEPENDENT MEASUREMENTS (Artificial Analysis, December 2026)')+'</span></td></tr>'
    for q in AAS:
        v=aarow(q[2],q[3]); 
        if dil=='tr': print(q[0],len(v))
        kn=' Kaynak: artificialanalysis.ai.' if dil=='tr' else ' Source: artificialanalysis.ai.'
        bas+=f'\n      '+satir(f' data-tooltip="{(q[4] if dil=="tr" else q[5])+kn}"',q[dil=='en'],v)
    b=b.replace('<tr class="section-row sw">',bas+'\n      <tr class="section-row sw">',1)
    h=h.replace('  thead th.col-gemini38 {',''.join(f'  thead th.col-{c} {{ color: {r}; }}\n' for c,r in RENK.items())+'  thead th.col-gemini38 {',1)
    s=h+b+son
    s,n=re.subn(r'var FLAG=\{[^}]*\}','var FLAG={'+','.join(f"'col-{c}':1" for c in FLAG)+'}',s); assert n==1
    open(f,'w',encoding='utf8',newline='').write(s)
    R=sum('colspan' not in x for x in re.findall(r'<tr.*?</tr>',b,re.S)); print(f,len(cols),'model',R,'satir')
s=open('index.html',encoding='utf8').read()
s,n=re.subn(r'var FLAG=\{[^}]*\}','var FLAG={'+','.join(f"'col-{c}':1" for c in FLAG)+'}',s); assert n==1
s=s.replace('52 model × 70',f'{len(cols)} model × {R}').replace('52 models × 70',f'{len(cols)} models × {R}')
open('index.html','w',encoding='utf8',newline='').write(s)
