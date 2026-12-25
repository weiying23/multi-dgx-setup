#!/usr/bin/env python3
import argparse, json, os, subprocess, sys, time, urllib.request
BASE='http://127.0.0.1:38180/v1'
ADAPTER='/workspace/learning/pp3-single-opt/output/acc122b-kv2625-3bstyle18-nofilter-mb6densefp8-pp900-save50-resume200-ep3-pool8x1-20261225-011814/global_step_500/actor/model/huggingface/adapter'
CLIENT='/workspace/learning/pp3-single-opt/scripts/eval_public_vllm.py'
IN_ROOTS={'gsm8k':'/workspace/learning/rsi-q38/public-eval/gsm8k-test.q38.jsonl','math500':'/workspace/learning/rsi-q38/public-eval/math500-test.q38.jsonl'}
GRADERS={'gsm8k':'numeric','math500':'math_verify'}
MAXNEW={'gsm8k':768,'math500':1536}
def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())
def post(url, obj, timeout=1200):
    data=json.dumps(obj, ensure_ascii=False).encode()
    req=urllib.request.Request(url, data=data, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw=r.read().decode('utf-8','replace')
    try:
        return json.loads(raw)
    except Exception:
        return {'text': raw}
ap=argparse.ArgumentParser()
ap.add_argument('arm', choices=['base','step500'])
ap.add_argument('--datasets', default='gsm8k math500')
ap.add_argument('--reps', type=int, default=int(os.environ.get('REPS','1')))
ap.add_argument('--limit', type=int, default=int(os.environ.get('LIMIT','0')))
ap.add_argument('--sample', type=int, default=int(os.environ.get('SAMPLE','0')))
ap.add_argument('--concurrency', type=int, default=int(os.environ.get('CONCURRENCY','48')))
ap.add_argument('--out-root', default='/workspace/learning/pp3-single-opt/results/qwen35_122b_eval_public')
ap.add_argument('--skip-complete', action='store_true')
args=ap.parse_args()
# wait server
t0=time.time(); last=None
while time.time()-t0 < 1800:
    try:
        models=get(BASE+'/models',10); break
    except Exception as e:
        last=e; models=None; time.sleep(5)
if models is None: raise SystemExit(f'health timeout: {last!r}')
print('[orchestrator] models', [m.get('id') for m in models.get('data',[])], flush=True)
if args.arm=='step500':
    names=[m.get('id') for m in models.get('data',[])]
    if 'step500' not in names:
        resp=post(BASE+'/load_lora_adapter', {'lora_name':'step500','lora_path':ADAPTER})
        print('[orchestrator] load_lora_adapter', json.dumps(resp, ensure_ascii=False), flush=True)
        os.makedirs('/workspace/learning/pp3-single-opt/state/eval_public', exist_ok=True)
        open('/workspace/learning/pp3-single-opt/state/eval_public/lora_load_step500.json','w').write(json.dumps(resp, ensure_ascii=False, indent=2)+'\n')
        models=get(BASE+'/models')
    print('[orchestrator] models for adapter', [m.get('id') for m in models.get('data',[])], flush=True)
    if 'step500' not in [m.get('id') for m in models.get('data',[])]:
        raise SystemExit('adapter step500 missing from /models after load')
for ds in args.datasets.split():
    assert ds in IN_ROOTS
    outdir=os.path.join(args.out_root, args.arm, ds)
    os.makedirs(outdir, exist_ok=True)
    summary_path=os.path.join(outdir,'summary.json')
    inp=IN_ROOTS[ds]
    n_total=sum(1 for l in open(inp,encoding='utf-8') if l.strip())
    n_expected=args.sample if args.sample else (min(n_total, args.limit) if args.limit else n_total)
    if args.skip_complete and os.path.exists(summary_path):
        try:
            s=json.load(open(summary_path))
            if s.get('n')==n_expected and s.get('limit',0)==args.limit and int(s.get('reps',0))>=args.reps:
                print(f'[orchestrator] skip complete {args.arm} {ds} summary reps={s.get("reps")} n={s.get("n")}', flush=True)
                continue
        except Exception:
            pass
    cmd=[sys.executable, CLIENT, '--base-url', BASE, '--served-base-name', 'base', '--model-name', 'step500' if args.arm=='step500' else 'base',
         '--input', inp, '--grader', GRADERS[ds], '--output-dir', outdir, '--reps', str(args.reps),
         '--seed','20261205','--temperature','0.7','--top-p','0.9','--max-new-tokens',str(MAXNEW[ds]),
         '--max-model-len','2560','--concurrency',str(args.concurrency),'--enable-thinking','false']
    if args.limit: cmd += ['--limit',str(args.limit)]
    if args.sample: cmd += ['--sample',str(args.sample)]
    if args.arm=='step500':
        cmd += ['--adapter-name','step500','--adapter-path',ADAPTER]
    print('[orchestrator] RUN', ' '.join(cmd), flush=True)
    t=time.time()
    rc=subprocess.run(cmd).returncode
    print(f'[orchestrator] DONE arm={args.arm} dataset={ds} rc={rc} wall={time.time()-t:.1f}s', flush=True)
    if rc!=0: raise SystemExit(rc)
print(f'[orchestrator] ALL_DONE arm={args.arm}', flush=True)
