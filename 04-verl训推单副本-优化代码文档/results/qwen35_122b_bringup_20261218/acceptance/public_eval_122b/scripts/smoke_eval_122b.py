#!/usr/bin/env python3
import json, time, urllib.request, urllib.error
BASE='http://127.0.0.1:38180/v1'
ADAPTER='/workspace/learning/pp3-single-opt/output/acc122b-kv2625-3bstyle18-nofilter-mb6densefp8-pp900-save50-resume200-ep3-pool8x1-20261225-011814/global_step_500/actor/model/huggingface/adapter'
def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())
def post(url, obj, timeout=600):
    data=json.dumps(obj, ensure_ascii=False).encode()
    req=urllib.request.Request(url, data=data, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw=r.read().decode('utf-8','replace')
    try:
        return json.loads(raw)
    except Exception:
        return {'text': raw}
t0=time.time(); last=None
while time.time()-t0 < 1800:
    try:
        models=get(BASE+'/models', 10)
        break
    except Exception as e:
        last=e; models=None; time.sleep(5)
if models is None: raise SystemExit(f'health timeout: {last!r}')
print('[smoke] initial models', json.dumps(models, ensure_ascii=False)[:800], flush=True)
payload={'model':'base','messages':[{'role':'system','content':'解下面的数学题。请逐步推理，写出关键计算过程，最终答案写入 \\boxed{} 中。'},{'role':'user','content':'What is 2+2? Give only the answer in boxed form.'}],'temperature':0.0,'top_p':1.0,'max_tokens':32,'seed':1,'stream':False,'chat_template_kwargs':{'enable_thinking':False}}
r_base=post(BASE+'/chat/completions', payload)
print('[smoke] base completion', json.dumps(r_base, ensure_ascii=False)[:1600], flush=True)
models2=get(BASE+'/models')
names=[m.get('id') for m in models2.get('data',[])]
load_resp=None
if 'step500' not in names:
    load_resp=post(BASE+'/load_lora_adapter', {'lora_name':'step500','lora_path':ADAPTER}, 1200)
    print('[smoke] load_lora_adapter', json.dumps(load_resp, ensure_ascii=False), flush=True)
models3=get(BASE+'/models')
print('[smoke] models after load', json.dumps(models3, ensure_ascii=False)[:1200], flush=True)
payload2=dict(payload); payload2['model']='step500'
r_ad=post(BASE+'/chat/completions', payload2)
print('[smoke] step500 completion', json.dumps(r_ad, ensure_ascii=False)[:1600], flush=True)
summary={'models_initial':models,'base_completion':r_base,'load_lora_adapter':load_resp,'models_after':models3,'step500_completion':r_ad}
open('/workspace/learning/pp3-single-opt/state/eval_public/smoke_result.json','w').write(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
print('[smoke] OK', flush=True)
