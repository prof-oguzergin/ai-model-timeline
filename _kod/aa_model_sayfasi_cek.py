import re,json,glob,os,sys
F=['intelligenceIndex','hle','scicode','critpt','gpqa','terminalBench40','terminalBench41','gdpval','gdpvalNormalized','briefcase','frontierCode','ifbench']
def span(s,p):
    # obj containing p
    d=0;i=p
    while i>0:
        i-=1
        if s[i]=='}':d+=1
        elif s[i]=='{':
            if d==0:break
            d-=1
    b=i;d=0
    for j in range(b,min(len(s),b+60000)):
        if s[j]=='{':d+=1
        elif s[j]=='}':
            d-=1
            if d==0:return s[b:j+1]
    return ''
allk={}
rec={}
for f in sorted(glob.glob('m/*.html')):
    t=open(f,encoding='utf8',errors='replace').read().replace('\\"','"')
    for m in re.finditer(r'"slug":"([^"]+)"',t):
        o=span(t,m.start())
        if '"scicode"' not in o and '"critpt"' not in o and '"hle"' not in o: continue
        try:j=json.loads(o)
        except Exception as e: continue
        s=j['slug']; r=rec.setdefault(s,{})
        for k,v in j.items():
            if isinstance(v,(int,float,str)) and not isinstance(v,bool): r.setdefault(k,v)
json.dump(rec,open('aa_rec.json','w'),indent=0)
print(len(rec))
from collections import Counter
c=Counter(k for r in rec.values() for k in r)
print([ (k,n) for k,n in c.most_common(120)])
