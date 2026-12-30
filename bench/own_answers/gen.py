#!/usr/bin/env python3
"""Write answers with thinking through p36-server (stdlib only). Resumes: ids that are already in out.jsonl are skipped."""
import json,os,sys,time,urllib.request
P,O,URL=sys.argv[1:4];done={json.loads(l)['id'] for l in open(O)} if os.path.exists(O) else set()
for i,l in enumerate(open(P)):
    x=json.loads(l)
    if x['id'] in done: continue
    b=dict(model='q',messages=x['messages'],max_tokens=2600,temperature=0.8,top_p=0.95,seed=1000+i,chat_template_kwargs={'enable_thinking':True})
    t=time.time();q=urllib.request.Request(URL+'/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
    r=json.load(urllib.request.urlopen(q,timeout=300));c=r['choices'][0];m=c['message']
    x.update(reasoning=m.get('reasoning_content') or '',answer=m.get('content') or '',finish=c['finish_reason'],usage=r['usage'],secs=round(time.time()-t,1))
    open(O,'a').write(json.dumps(x,ensure_ascii=False)+'\n');print(i,x['id'],x['finish'],r['usage'].get('completion_tokens'),len(x['reasoning']),x['secs'],flush=True)
print('GEN_DONE',flush=True)
