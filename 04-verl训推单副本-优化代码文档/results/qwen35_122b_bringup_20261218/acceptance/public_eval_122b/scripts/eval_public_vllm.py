#!/usr/bin/env python3
"""Evaluate Qwen3.5-122B base/LoRA adapter through native vLLM PP3 OpenAI HTTP API.

Frozen RSI public protocol: H0 messages from input jsonl, no shots, no retry,
enable_thinking=false, temperature=0.7, top_p=0.9, GSM max_new=768, MATH500 max_new=1536;
paired deterministic per-problem seeds base_seed*1000003+rep*1000003+index.
"""
import argparse, concurrent.futures, json, os, sys, threading, time, urllib.request, urllib.error
from collections import Counter
from pathlib import Path

REPO = Path('/workspace/learning/RSI-agent')
sys.path.insert(0, str(REPO))
from rsi import grade
from rsi.public_math_grade import grade_one as math_grade_one

def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]

def write_jsonl(p, rows):
    tmp = Path(str(p) + '.tmp')
    tmp.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    os.replace(tmp, p)

def post_json(url, obj, timeout=1800):
    data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))

def wait_health(base, timeout_s=1800):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(base + '/models', timeout=10) as r:
                j = json.loads(r.read().decode('utf-8'))
                return j
        except Exception as e:
            last = repr(e)
            time.sleep(5)
    raise RuntimeError(f'server health timeout: {last}')

def load_adapter(base, name, path):
    data = json.dumps({'lora_name': name, 'lora_path': path}, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(base + '/load_lora_adapter', data=data, headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read().decode('utf-8', 'replace')
    print(f'[eval] loaded adapter {name}: {raw}', flush=True)
    return raw

def unload_adapter(base, name):
    try:
        data = json.dumps({'lora_name': name}, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(base + '/unload_lora_adapter', data=data, headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode('utf-8', 'replace')
        print(f'[eval] unloaded adapter {name}: {raw}', flush=True)
    except Exception as e:
        print(f'[eval] unload failed {name}: {e}', flush=True)

def one_request(args, base, model_name, row, idx, rep, seed, orig_idx=None):
    prompt_row = row
    payload = {
        'model': model_name,
        'messages': row['messages'],
        'temperature': args.temperature,
        'top_p': args.top_p,
        'max_tokens': args.max_new_tokens,
        'seed': int(seed),
        'stream': False,
    }
    if args.enable_thinking is not None:
        payload['chat_template_kwargs'] = {'enable_thinking': args.enable_thinking}
    t0 = time.time()
    last = None
    for attempt in range(3):
        try:
            j = post_json(base + '/chat/completions', payload, timeout=args.request_timeout)
            choice = j['choices'][0]
            msg = choice['message']
            content = msg.get('content') or ''
            used_reasoning_fallback = False
            if not content and msg.get('reasoning_content'):
                content = msg.get('reasoning_content') or ''
                used_reasoning_fallback = True
            usage = j.get('usage') or {}
            out = dict(prompt_row)
            out['messages'] = list(prompt_row['messages']) + [{'role':'assistant','content':content}]
            out['response'] = content
            out['_index'] = int(idx)
            out['_orig_index'] = int(idx if orig_idx is None else orig_idx)
            out['_rep'] = int(rep)
            out['_seed'] = int(seed)
            out['_usage'] = usage
            out['_wall_s'] = round(time.time()-t0, 3)
            out['_attempts'] = attempt + 1
            out['_finish_reason'] = choice.get('finish_reason')
            out['_used_reasoning_fallback'] = used_reasoning_fallback
            return idx, out
        except Exception as e:
            last = e
            time.sleep(2 + attempt*3)
            # health check quickly
            try:
                wait_health(base, 5)
            except Exception:
                pass
    raise RuntimeError(f'request failed idx={idx} seed={seed}: {last}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:38180/v1')
    ap.add_argument('--served-base-name', default='base')
    ap.add_argument('--model-name', default='base')
    ap.add_argument('--adapter-name', default='')
    ap.add_argument('--adapter-path', default='')
    ap.add_argument('--input', required=True)
    ap.add_argument('--grader', choices=['numeric','math_verify'], required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261205)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top-p', type=float, default=0.9)
    ap.add_argument('--max-new-tokens', type=int, default=768)
    ap.add_argument('--max-model-len', type=int, default=2048)
    ap.add_argument('--concurrency', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0, help='optional first N sample subset (debug only)')
    ap.add_argument('--start-index', type=int, default=0)
    ap.add_argument('--sample', type=int, default=0, help='systematic center sample N across full dataset; seeds use original indices')
    ap.add_argument('--enable-thinking', default='false', choices=['true','false','none'])
    ap.add_argument('--request-timeout', type=float, default=1800.0)
    ap.add_argument('--skip-health', action='store_true')
    ap.add_argument('--load-adapter', action='store_true')
    ap.add_argument('--unload-adapter-after', action='store_true')
    args = ap.parse_args()
    args.enable_thinking = None if args.enable_thinking == 'none' else (args.enable_thinking == 'true')
    outdir = Path(args.output_dir); outdir.mkdir(parents=True, exist_ok=True)
    rows_all = read_jsonl(args.input)
    total_rows = len(rows_all)
    orig_indices = list(range(total_rows))
    subset_mode = 'full'
    if args.sample:
        n_sample = int(args.sample)
        if n_sample <= 0 or n_sample > total_rows:
            raise SystemExit(f'invalid --sample {n_sample} for {total_rows} rows')
        orig_indices = [int((k + 0.5) * total_rows / n_sample) for k in range(n_sample)]
        if len(set(orig_indices)) != len(orig_indices):
            raise SystemExit('non-unique systematic sample indices')
        rows = [rows_all[j] for j in orig_indices]
        subset_mode = 'systematic_center'
    elif args.start_index or args.limit:
        start = args.start_index
        end = (start + args.limit) if args.limit else total_rows
        orig_indices = list(range(start, min(end, total_rows)))
        rows = rows_all[start:min(end, total_rows)]
        subset_mode = 'contiguous_slice'
    else:
        rows = rows_all
    model_name = args.adapter_name if args.adapter_name else args.model_name
    harness = {
        'instruction_source': 'input jsonl messages (H0 system+user)', 'k_shots': 0, 'format_retry': 0,
        'self_consistency_k': 1, 'temperature': args.temperature, 'top_p': args.top_p,
        'max_new_tokens': args.max_new_tokens, 'max_model_len': args.max_model_len,
        'enable_thinking': args.enable_thinking, 'reps': args.reps, 'seed': args.seed,
        'seed_scheme': 'per_problem: seed*1000003+rep*1000003+original_row_index (paired deterministic)',
        'server_model_name': args.model_name, 'adapter_name': args.adapter_name or None,
        'adapter_path': args.adapter_path or None, 'n': len(rows), 'start_index': args.start_index,
        'full_dataset_n': total_rows, 'subset_mode': subset_mode,
        'subset_sampling': ('systematic_center index=floor((k+0.5)*N_full/N_sample), k=0..N_sample-1' if subset_mode == 'systematic_center' else subset_mode),
        'concurrency': args.concurrency,
    }
    write_jsonl(outdir / 'input.jsonl', rows)
    (outdir / 'sample_indices.json').write_text(json.dumps({'full_dataset_n': total_rows, 'subset_mode': subset_mode, 'orig_indices': orig_indices}, ensure_ascii=False, indent=2) + '\n')
    (outdir / 'harness.json').write_text(json.dumps(harness, ensure_ascii=False, indent=2) + '\n')
    base = args.base_url.rstrip('/')
    if not args.skip_health:
        print('[eval] /models:', json.dumps(wait_health(base), ensure_ascii=False)[:600], flush=True)
    if args.load_adapter:
        if not args.adapter_name or not args.adapter_path:
            raise SystemExit('load-adapter requires --adapter-name and --adapter-path')
        load_adapter(base, args.adapter_name, args.adapter_path)
    all_grades = []
    for rep in range(args.reps):
        raw_path = outdir / f'raw-r{rep}.jsonl'
        partial_path = outdir / f'raw-r{rep}.partial.jsonl'
        done = {}
        if raw_path.exists():
            existing = read_jsonl(raw_path)
            if len(existing) == len(rows):
                print(f'[eval] reuse complete {raw_path}', flush=True)
                raw = existing
                done = {int(x.get('_index', i)): x for i, x in enumerate(raw)}
            else:
                raise RuntimeError(f'partial final raw refused {raw_path}: {len(existing)}/{len(rows)}')
        else:
            if partial_path.exists():
                try:
                    for x in read_jsonl(partial_path):
                        if '_index' in x: done[int(x['_index'])] = x
                except Exception:
                    done = {}
                print(f'[eval] resume {partial_path} have {len(done)}/{len(rows)}', flush=True)
            missing = [i for i in range(len(rows)) if i not in done]
            print(f'[eval] rep {rep} start missing={len(missing)}/{len(rows)} concurrency={args.concurrency}', flush=True)
            t0 = time.time(); errors = []; lock = threading.Lock(); completed = len(done)
            def work(i):
                seed = int(args.seed) * 1000003 + rep * 1000003 + orig_indices[i]
                return one_request(args, base, model_name, rows[i], i, rep, seed, orig_indices[i])
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = {ex.submit(work, i): i for i in missing}
                for fut in concurrent.futures.as_completed(futs):
                    i = futs[fut]
                    try:
                        idx, out = fut.result()
                        with lock:
                            done[idx] = out; completed += 1
                            if completed % 25 == 0 or completed == len(rows):
                                arr = [done[k] for k in sorted(done)]
                                write_jsonl(partial_path, arr)
                                el = time.time() - t0
                                print(f'[eval] rep{rep} progress {completed}/{len(rows)} elapsed={el:.0f}s rate={completed/max(el,1e-9):.2f}/s', flush=True)
                    except Exception as e:
                        errors.append((i, repr(e)))
                        print(f'[eval] ERROR idx={i}: {e}', flush=True)
            if errors:
                raise RuntimeError(f'rep {rep} failed {len(errors)} requests; first={errors[0]}')
            raw = [done[i] for i in range(len(rows))]
            write_jsonl(raw_path, raw)
            try: partial_path.unlink()
            except FileNotFoundError: pass
            print(f'[eval] rep {rep} complete raw={raw_path} wall={time.time()-t0:.1f}s', flush=True)
        rep_grades = []
        for i, (gold, out) in enumerate(zip(rows, raw)):
            if out.get('messages', [])[:-1] != gold['messages']:
                # compare only original message fields to avoid serialization differences
                if out.get('_index') != i:
                    raise RuntimeError(f'row mismatch {i}')
            result = (grade.grade_one if args.grader == 'numeric' else math_grade_one)(str(gold['solution']), out.get('response',''))
            rep_grades.append({'id': gold.get('id', str(i)), 'rep': rep, 'correct': result['correct'],
                               'extracted': result.get('extracted'), 'flags': result.get('flags')})
        write_jsonl(outdir / f'grades-r{rep}.jsonl', rep_grades)
        all_grades.append(rep_grades)
        print(f'[eval] rep={rep} {json.dumps(grade.summarize(rep_grades), ensure_ascii=False)}', flush=True)
    per_problem = []
    for i, row in enumerate(rows):
        vals = [int(all_grades[r][i]['correct']) for r in range(args.reps)]
        per_problem.append({'id': row.get('id', str(i)), 'correct_by_rep': vals, 'mean_accuracy': sum(vals)/len(vals)})
    write_jsonl(outdir / 'per_problem.jsonl', per_problem)
    flat = [x for rg in all_grades for x in rg]
    summary = {
        'split': f'custom:{Path(args.input).name}', 'n': len(rows), 'full_dataset_n': total_rows, 'reps': args.reps,
        'start_index': args.start_index, 'limit': args.limit, 'sample': args.sample, 'subset_mode': subset_mode,
        'sample_indices_file': 'sample_indices.json',
        'accuracy_avg_at_reps': sum(x['mean_accuracy'] for x in per_problem)/len(rows),
        'attempt_metrics': grade.summarize(flat),
        'adapter': args.adapter_path or None, 'adapter_name': args.adapter_name or None,
        'model': args.model_name, 'grader': args.grader, 'model_type': 'qwen3_5_moe',
        'template': 'qwen3_8', 'harness': harness, 'vllm_engine_kwargs': None,
        'raw_files': [f'raw-r{r}.jsonl' for r in range(args.reps)],
    }
    (outdir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.unload_adapter_after and args.adapter_name:
        unload_adapter(base, args.adapter_name)

if __name__ == '__main__':
    main()
