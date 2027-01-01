"""Timed practice and isolated token checks. The adapter only sees due requests."""
import argparse
import gc
import json
import math
import runpy
from pathlib import Path
from time import perf_counter, sleep, time_ns
from types import SimpleNamespace

import torch
import transformers

ROOT = Path(__file__).resolve().parent
adapter = runpy.run_path(str(ROOT / 'submission.py'))
Engine, make_engine = adapter['Engine'], adapter['make_engine']
checks = runpy.run_path(str(ROOT / 'review.py'))
MODEL_ID = 'Qwen/Qwen2.5-1.5B'
REVISION = checks['REVISION']

WARM = [dict(request_id="w"+str(i), arrival_ms=0, prompt_ids=[t]*n, output_tokens=3)
        for i,(t,n) in enumerate(((17,32),(21,160)))]

def _p95(values):
    return sorted(values)[math.ceil(len(values)*.95)-1]

class _LocalBaseline(Engine):
    """FIFO up to eight, all decoders, full model, no prefix cache."""
    def __init__(self, ctx):
        super().__init__(ctx, limit_decode=False)

    def _restore(self, r):
        pass

    def _store(self, r):
        pass

    def _forward(self, r, ids, intermediate=False):
        return super()._forward(r, ids, intermediate=False)


def replay(ctx, variant, rows, pressure=False, test_factory=None):
    torch.cuda.synchronize()
    creation_start = perf_counter()
    engine = _LocalBaseline(ctx) if variant == 'baseline' else (make_engine(ctx, variant) if test_factory is None else test_factory(ctx))
    torch.cuda.synchronize()
    factory_ms = 1000*(perf_counter()-creation_start)
    if engine.has_work() or engine.entries or engine.stats or engine.size:
        raise RuntimeError("Fresh engine retained state")
    steady = {r['request_id'] for r in rows if pressure and r['steady']}
    offsets = {r['request_id']:r['arrival_ms'] for r in rows}
    assert len(rows) == len(offsets)
    if pressure:
        assert len(steady) == 4
    scheduled = {k:v for k,v in offsets.items() if not pressure or k in steady}
    tokens = {k:[] for k in offsets}
    commits = {k:[] for k in offsets}
    first = {}
    pending = list(rows)
    triggered = False
    def emit(k, token):
        nonlocal triggered
        stamp = (perf_counter()-start)*1000
        if k not in scheduled or stamp < scheduled[k] or type(token) is not int:
            raise ValueError('Invalid token or premature commit')
        if k in emitted:
            raise ValueError('Unexpected second commit for one request in this step')
        emitted.add(k)
        if not tokens[k]:
            # Both counters are incremented just after the callback.
            first[k] = engine.stats['prefill_forwards']+engine.stats['decode_forwards']+1
        tokens[k].append(token)
        commits[k].append(stamp)
        if not triggered and k in steady and len(tokens[k])==4:
            triggered=True
            for other,delay in offsets.items():
                if other not in steady:
                    scheduled[other]=stamp+delay
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    while pending or engine.has_work():
        now = 1000*(perf_counter()-start)
        if now > 90000:
            raise RuntimeError('Replay exceeded 90 seconds')
        due = [r for r in pending if scheduled.get(r['request_id'],math.inf)<=now]
        if due:
            pending = [r for r in pending if scheduled.get(r['request_id'],math.inf)>now]
            due.sort(key=lambda r:scheduled[r['request_id']])
        elif not engine.has_work():
            if not any(r['request_id'] in scheduled for r in pending):
                raise RuntimeError('No progress before trigger')
            sleep(.0005)
            continue
        batch = [dict(request_id=r['request_id'], arrival_ms=scheduled[r['request_id']],
                      prompt_ids=r['prompt_ids'],output_tokens=r['output_tokens']) for r in due]
        emitted = set()
        engine.step(batch,emit)
    torch.cuda.synchronize()
    assert all(len(tokens[r['request_id']])==r['output_tokens'] for r in rows)
    span = max(t[-1] for t in commits.values())-min(scheduled.values())
    if span > 90000:
        raise TimeoutError("Deadline exceeded")
    maxima = {k:max((b-a for a,b in zip(t,t[1:])),default=0.) for k,t in commits.items()}
    decodes = sum(r['output_tokens']-1 for r in rows)
    stats = engine.stats
    if stats['peak_active']>8 or stats['decode_forwards']!=decodes:
        raise RuntimeError('Decode count or active cap mismatch')
    if stats['segmented_decodes']!=(decodes if variant in ('optimized','ablation') else 0):
        raise RuntimeError('Unexpected decoder coverage')
    full=sum(len(r['prompt_ids'])//128 for r in rows)-stats['chunks_reused']
    if full<0 or stats['graph_prefill_chunks']!=(full if variant=='optimized' else 0):
        raise RuntimeError('Unexpected segmented prefill coverage')
    tails=sum(len(r['prompt_ids'])>1 and len(r['prompt_ids'])%128==1 for r in rows)
    if stats['one_tail']!=(tails if variant=='optimized' else 0):
        raise RuntimeError('One-token prefill coverage mismatch')
    return dict(factory_ms=factory_ms,token_ids=tokens,commit_ms=commits,scheduled_arrival_ms=scheduled,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                first_calls=first,last_first=max(first.values()),stats=dict(engine.stats),
                ttft_ms=_p95([t[0]-scheduled[k] for k,t in commits.items()]),makespan_ms=span,
                worst_any_ms=max(maxima.values()),
                itg_ms=_p95([maxima[k] for k in steady]) if pressure else None)


def _environment(ctx):
    rev = getattr(ctx.target.config, '_commit_hash', None) or getattr(ctx, 'target_revision', None)
    if rev != REVISION:
        raise ValueError(f'Expected the measured model revision, got {rev!r}')
    if ctx.max_active != 8 or ctx.target.training or ctx.target.dtype != torch.float16:
        raise ValueError('Use the evaluation-mode FP16 model and eight active slots.')
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
               transformers=str(transformers.__version__), target_revision=rev)
    print('Environment', env, flush=True)
    return env


def load_context():
    if not torch.cuda.is_available():
        raise RuntimeError('Choose a Colab T4 runtime first.')
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float16, attn_implementation='sdpa'
    ).to('cuda').eval()
    return SimpleNamespace(target=model, device='cuda', max_active=8,
                           eos_id=model.config.eos_token_id, target_revision=REVISION)


@torch.inference_mode()
def oracle(ctx, rows, vectors=None):
    """Untimed independent target-only reference, one isolated request at a time."""
    answers = {}
    for row in rows:
        kv = None
        prompt = row['prompt_ids']
        def call(ids, previous):
            x = torch.tensor([list(ids)], device=ctx.device, dtype=torch.long)
            reply = ctx.target(input_ids=x, past_key_values=previous, use_cache=True)
            return reply.past_key_values, reply.logits[0,-1]
        for i in range(0,len(prompt),128):
            kv, logits = call(prompt[i:i+128], kv)
        if vectors is not None:
            vectors[row['request_id']]=[logits.detach().clone()]
        tokens = [int(logits.argmax().item())]
        for _ in range(1,row['output_tokens']):
            kv, logits = call(tokens[-1:], kv)
            if vectors is not None:
                vectors[row['request_id']].append(logits.detach().clone())
            tokens.append(int(logits.argmax().item()))
        answers[row['request_id']] = tokens
    return answers


def _cases(inputs):
    # Practice examples for the live walkthrough, derived from public requests.
    burst = [dict(r, output_tokens=6) for r in inputs['burst'][:4]]
    steady = [dict(r,output_tokens=14) for r in inputs['pressure'] if r['steady']]
    other = [dict(r,output_tokens=5) for r in inputs['pressure'] if not r['steady']][:2]
    base = other[0]['prompt_ids']
    edges = []
    for i,n in enumerate((768,128,129,127,256,257,255,1,512,768,384,129)):
        ids = list(base[:n])
        if i in (6,9):
            ids[127] = (ids[127]+1) % 1000
        edges.append(dict(request_id=f'edge-{i}', prompt_ids=ids, arrival_ms=0 if i<10 else 317,
                          output_tokens=(20,14,64,18,12,7,5,1,1,6,2,5)[i]))
    return [('mini_burst',burst,False),('mini_pressure',steady+other,True),
            ('prefix_and_queue',edges,False)]


def smoke(ctx, inputs):
    env = _environment(ctx)
    data = dict(environment=env, cases={})
    for name,rows,pressure in _cases(inputs):
        expected = oracle(ctx, rows)
        result = data['cases'][name] = dict(rows=rows)
        for variant in ('ablation','optimized'):
            engine = make_engine(ctx,variant)
            if engine.has_work() or engine.size or engine.entries or engine.stats:
                raise ValueError('Nonempty initial state')
            del engine
            raw = replay(ctx,variant,rows,pressure)
            m = checks['measure'](rows,raw,expected,pressure)
            stats = raw['stats']
            if stats.get('max_pause',0) > 3 or stats['peak_active'] > 8 or stats.get('peak_snapshot_bytes',0) > 192*2**20:
                raise ValueError('State budget exceeded')
            if name == 'prefix_and_queue' and not stats.get('chunks_reused',0):
                raise ValueError('Expected prefix reuse on the edge test')
            result[variant] = raw
            print(f"{name} {variant}  exact {m['exact']}/{len(rows)}  "
                  f"reused {stats.get('chunks_reused',0)}  deferred {stats.get('deferred_decodes',0)}  paced {stats.get('paced_steps',0)}",
                  flush=True)
    if not any(block['optimized']['stats'].get('deferred_decodes',0) for block in data['cases'].values()):
        print('No deferrals on the smoke workloads. Inspect a public replay to see this decision.')
    checks['save'](ROOT/'results/smoke.json',data)
    print('Smoke checks passed. Saved full token IDs and timestamps.')
    return data


def run_public(ctx, inputs, refs=None):
    env = _environment(ctx)
    if 'T4' not in env['gpu'] or env['torch'] != '2.12.0+cu126' or env['transformers'] != '5.15.1':
        raise RuntimeError('Use the pinned T4 environment for report timings.')
    tags, names = checks['VARIANTS'], checks['PUBLIC']
    practice = dict(environment=env, workloads={n:{v:{'trials':[]} for v in tags} for n in names})
    if refs is None:
        print('Computing isolated greedy outputs for the requests before timing.',flush=True)
        refs = {n:oracle(ctx,inputs[n]) for n in names}
    history = []
    out = ROOT/'results'
    checks['save'](out/'isolated.json',refs)
    checkpoint = out/f'checkpoint_{time_ns()}.json'
    for i in range(3):
        order = tags[i:] + tags[:i]
        for n in (names if i%2==0 else names[::-1]):
            for v in (order if n=='burst' else order[::-1]):
                print(f'[{len(history)+1}/18] {n} trial {i+1} {v}',end='  ',flush=True)
                gc.collect()
                warm = replay(ctx,v,WARM)
                raw = replay(ctx,v,inputs[n],pressure=n=='pressure')
                history.append(dict(workload=n,trial=i+1,variant=v,record=raw,warm_factory_ms=warm["factory_ms"]))
                checks['save'](checkpoint,dict(environment=env,history=history))
                m = checks['measure'](inputs[n],raw,refs[n],n=='pressure')
                trial = {k:raw[k] for k in checks['RAW_KEYS']}
                practice['workloads'][n][v]['trials'].append(trial)
                print(f"exact {m['exact']}/{len(inputs[n])}  primary {m['itg_ms' if n=='pressure' else 'ttft_ms']:.2f} ms  span {m['makespan_ms']:.1f} ms  setup {raw['factory_ms']:.1f} ms  prefill graph chunks {raw['stats'].get('graph_prefill_chunks',0)}",flush=True)
    report = checks['analyze'](practice,inputs)
    path = out/'practice.json'
    if path.exists():
        (out/f'practice_before_{time_ns()}.json').write_bytes(path.read_bytes())
    checks['save'](path,practice)
    checks['save'](out/'review.json',report)
    from statistics import median
    summary = {}
    for name in names:
        summary[name] = {}
        for tag in tags:
            rr = [x['record'] for x in history if x['workload']==name and x['variant']==tag]
            info = report[name][tag]
            values = summary[name][tag] = dict(
                factory_ms=median(r['factory_ms'] for r in rr),
                span_plus_factory_ms=median(r['factory_ms']+r['makespan_ms'] for r in rr),
                ttft_ms=info['ttft_ms'], peak_mib=info['peak_mib'],
                worst_any_ms=info['worst_any_ms'],
                segmented_decodes=[r['stats'].get('segmented_decodes',0) for r in rr])
            print(name,tag,'median setup ms',round(values['factory_ms'],2),
                  'peak MiB',round(info['peak_mib'],1),
                  'median worst gap ms',round(info['worst_any_ms'],1),
                  'segmented decodes',values['segmented_decodes'])
    checks['save'](out/'setup_and_counters.json',summary)
    print('Saved',path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='Run small correctness checks only')
    args = parser.parse_args()
    rows = json.loads((ROOT/'public-inputs.json').read_text())
    ctx = load_context()
    if args.smoke:
        smoke(ctx,rows)
    else:
        report = run_public(ctx,rows)
        if not all(report[n]['vs_baseline']['guards_pass'] for n in checks['PUBLIC']):
            raise SystemExit('Local guard failed. Raw records preserved.')
