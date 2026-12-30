#!/usr/bin/env python3
"""Prompts for the thinking test (eval) and the own-answer calibration (cal). Disjoint row ranges; none used by eval6, cal4a or cal21."""
import json,sys,os,random
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tests/step21'))
from make_cal21 import fetch
S=[ # domain, lang, dataset, config, split, eval start, cal start
 ('math','en','open-r1/OpenR1-Math-220k','default','train',5000,8000),
 ('code','en','iamtarun/python_code_instructions_18k_alpaca','default','train',9000,13000),
 ('chat','en','HuggingFaceH4/ultrachat_200k','default','train_sft',5000,9000),
 ('chat','pt','dominguesm/Canarim-Instruct-PTBR-Dataset','default','train',6000,9000),
 ('tools','en','NousResearch/hermes-function-calling-v1','func_calling','train',1200,1500),
 ('agentic','en','nebius/SWE-agent-trajectories','default','train',1000,1400)]
def msgs(ds,r):
    if 'OpenR1' in ds: return [{'role':'user','content':r['problem']}]
    if 'python_code' in ds: return [{'role':'user','content':r['instruction']+('\n\n'+r['input'] if r.get('input') else '')}]
    if 'ultrachat' in ds: return [{'role':'user','content':r['messages'][0]['content']}]
    if 'Canarim' in ds: return [{'role':'user','content':r['instruction']+('\n\n'+r['input'] if r.get('input') else '')}]
    if 'hermes' in ds:
        c=r['conversations'];o=[]
        for m in c:
            if m['from']=='gpt': break
            o.append({'role':{'system':'system','human':'user'}[m['from']],'content':m['value'][:6000]})
        return o
    t=r['trajectory'];o=[{'role':'system','content':(t[0].get('system_prompt') or t[0].get('text') or '')[:1500]}]
    u=[m for m in t[1:] if m['role']=='user'][:1]
    return o+[{'role':'user','content':u[0]['text'][:4000]}] if u else None
out=[]
for dom,lang,ds,cfg,sp,e0,c0 in S:
    for part,o0 in(('eval',e0),('cal',c0)):
        n=0;seen=set()
        for r in fetch(os.path.expanduser('~/bcq/think/cache'),ds,cfg,sp,o0,100)['rows']:
            m=msgs(ds,r['row'])
            if not m or m[-1]['role']!='user' or len(m[-1]['content'])<25: continue
            k=m[-1]['content'][:200]
            if k in seen: continue
            seen.add(k);n+=1;out.append(dict(id=f'{part}-{dom}-{lang}-{r["row_idx"]}',part=part,domain=dom,lang=lang,messages=m))
            if n==(12 if dom!='chat' else 8): break
        print(dom,lang,part,n)
# interleave domains so a partial run stays balanced
random.Random(0).shuffle(out)
open('prompts.jsonl','w').write(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out));print(len(out))
