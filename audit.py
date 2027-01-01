"""Offline, read-only audit of practice and its corresponding T4 checkpoint. No GPU required."""
from pathlib import Path
from statistics import median
from itertools import product
import math
import json

root = Path(__file__).resolve().parent
results = root/'results'
variants = ('baseline','ablation','optimized')
families = ('burst','pressure')

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def nonnegative(x):
    return type(x) in (float,int) and math.isfinite(x) and x>=0

def p95(values):
    seq=sorted(values)
    return seq[(95*len(seq)-1)//100]

def measure(trace, rows, expected, pressure, variant):
    ids={r['request_id'] for r in rows}
    times=trace['commit_ms']
    tokens=trace['token_ids']
    arrivals=trace['scheduled_arrival_ms']
    check(len(ids)==len(rows) and ids==set(tokens)==set(times)==set(arrivals)==set(expected),'ID mismatch')
    check(tokens==expected,'Token sequences differ')
    streams={r['request_id'] for r in rows if pressure and r['steady']}
    check(len(streams)==(4 if pressure else 0),'Wrong number of steady streams')
    trigger=min((times[k][3] for k in streams),default=0.)
    maxima={}
    for row in rows:
        k=row['request_id']
        release=row['arrival_ms']+(0 if k in streams else trigger)
        check(nonnegative(arrivals[k]) and arrivals[k]==release,f'Release mismatch {k}')
        ts=times[k]
        check(len(tokens[k])==len(ts)==row['output_tokens'],f'Length mismatch {k}')
        check(all(type(t)==int and t>=0 for t in tokens[k]),'Invalid ID')
        check(all(nonnegative(t) for t in ts) and ts[0]>=release,'Invalid commit or premature token')
        gaps=[b-a for a,b in zip(ts,ts[1:])]
        check(all(g>0 for g in gaps),'Out of order commits')
        maxima[k]=max(gaps,default=0.)
    peak=trace['peak_allocated_mib']
    check(nonnegative(peak) and peak>0,'Invalid peak')
    worst=max(maxima,key=maxima.get)
    span=max(t[-1] for t in times.values())-min(arrivals.values())
    check(0<span<=90000,'Invalid span')
    metrics=dict(exact=len(rows),makespan_ms=span,peak_allocated_mib=peak,
                 ttft_ms=p95(times[k][0]-arrivals[k] for k in ids),
                 itg_ms=p95(maxima[k] for k in streams) if pressure else None,
                 worst_any_ms=maxima[worst],worst_request=worst,
                 worst_is_steady=(worst in streams) if pressure else None)
    for key in ('makespan_ms','ttft_ms','itg_ms','worst_any_ms'):
        check(metrics[key]==trace[key],f'Checkpoint metric {key}')
    s=trace['stats']
    check(0<s['peak_active']<=8 and 0<=s.get('peak_snapshot_bytes',0)<=192*2**20,'State bounds')
    decodes=sum(r['output_tokens']-1 for r in rows)
    chunks=sum((len(r['prompt_ids'])+127)//128 for r in rows)
    check(s['decode_forwards']==decodes and s['prefill_forwards']+s.get('chunks_reused',0)==chunks,'Forward counts')
    check(s.get('segmented_decodes',0)==(decodes if variant in ('optimized','ablation') else 0),'Segmented decode coverage')
    full=sum(len(r['prompt_ids'])//128 for r in rows)-s.get('chunks_reused',0)
    check(full>0 and s.get('graph_prefill_chunks',0)==(full if variant=='optimized' else 0),'Prefill coverage')
    tails=sum(len(r['prompt_ids'])>1 and len(r['prompt_ids'])%128==1 for r in rows)
    check(s.get('one_tail',0)==(tails if variant=='optimized' else 0),'Tail coverage')
    check(set(trace['first_calls'])==ids and max(trace['first_calls'].values())==trace['last_first'],'First calls')
    check(nonnegative(trace['factory_ms']),'Invalid setup time')
    return metrics

def audit():
    inputs=read(root/'public-inputs.json')
    for name,rows in inputs.items():
        tails=sum(len(r['prompt_ids'])>1 and len(r['prompt_ids'])%128==1 for r in rows)
        check(tails==0,'Unexpected input coverage')
    canary=read(root/'public_oracle.json')
    practice=read(results/'practice.json')
    isolated=read(results/'isolated.json')
    review=read(results/'review.json')
    counters=read(results/'setup_and_counters.json')
    files=sorted(results.glob('checkpoint_*.json'), reverse=True)
    check(files, 'Missing practice checkpoint')
    checkpt=read(files[0])
    print('Checking latest checkpoint', files[0].name)
    check(canary['target']=='Qwen/Qwen2.5-1.5B' and canary['dtype']=='float16','Wrong target')
    check(canary['revision']=='8faed761d45a263340a0528343f099c05c9a4323','Wrong revision')
    check((canary['gpu'],canary['torch'],canary['transformers'])==
          ('Tesla T4','2.12.0+cu126','5.15.1'),'Wrong environment')
    env={k:canary[k] for k in ('gpu','torch','transformers')}
    env['target_revision']=canary['revision']
    check(env==practice['environment']==checkpt['environment'],'Environment mismatch')
    records={(r['workload'],r['variant'],r['trial']):r['record'] for r in checkpt['history']}
    check(len(checkpt['history'])==18 and set(records)==set(product(families,variants,range(1,4))),'Missing or duplicate trial')
    check(all(nonnegative(r['warm_factory_ms']) for r in checkpt['history']),'Invalid warmup factory duration')
    check(set(practice['workloads'])==set(families),'Workload keys')
    total=0
    for name in families:
        rows=inputs[name]
        primary='ttft_ms' if name=='burst' else 'itg_ms'
        check(set(practice['workloads'][name])==set(variants),'Variant keys')
        calc={}
        for variant in variants:
            raw=practice['workloads'][name][variant]['trials']
            check(len(raw)==3,'Trial count')
            runs=[records[name,variant,i] for i in range(1,4)]
            measures=[]
            for trial,r in zip(raw,runs):
                check(trial=={k:r[k] for k in ('token_ids','scheduled_arrival_ms','commit_ms','peak_allocated_mib')},'Raw records differ')
                measures.append(measure(r,rows,isolated[name],name=='pressure',variant))
                total+=sum(map(len,trial['token_ids'].values()))
            z={k:median(m[k] for m in measures) for k in ('ttft_ms','makespan_ms','worst_any_ms',primary)}
            z.update(exact_requests=sum(m['exact'] for m in measures),trials=measures,
                     peak_mib=max(m['peak_allocated_mib'] for m in measures))
            check(z==review[name][variant],f'Review mismatch {name} {variant}')
            calc[variant]=z
            setup=dict(factory_ms=median(r['factory_ms'] for r in runs),
                       span_plus_factory_ms=median(r['factory_ms']+r['makespan_ms'] for r in runs),
                       ttft_ms=z['ttft_ms'],peak_mib=z['peak_mib'],worst_any_ms=z['worst_any_ms'],
                       segmented_decodes=[r['stats'].get('segmented_decodes',0) for r in runs])
            check(setup==counters[name][variant],'Setup or counters differ')
        def commit_order(raw):
            events=sorted((stamp,k) for k,ts in raw['commit_ms'].items() for stamp in ts)
            return [k for stamp,k in events]
        pairs=[(records[name,'optimized',i],records[name,'ablation',i]) for i in range(1,4)]
        print(name,'same chronological commit order vs ablation',sum(commit_order(a)==commit_order(b) for a,b in pairs),'/ 3')
        def by_request(v):
            trials=[records[name,v,i] for i in range(1,4)]
            return {k:median(t['commit_ms'][k][0]-t['scheduled_arrival_ms'][k] for t in trials) for k in isolated[name]}
        opt=by_request('optimized')
        base=by_request('baseline')
        print(name,'median first-token wait improved for',sum(opt[k]<base[k] for k in opt),'of',len(opt),'requests')
        print('Median TTFT changes in ms', {k:round(opt[k]-base[k],2) for k in opt})
        for other in ('baseline','ablation'):
            x,y=calc[other],calc['optimized']
            pairs=[a[primary]/b[primary] for a,b in zip(x['trials'],y['trials'])]
            comp=dict(speedup=x[primary]/y[primary],wins=sum(p>1 for p in pairs),
                      span_ratio=y['makespan_ms']/x['makespan_ms'],ttft_ratio=y['ttft_ms']/x['ttft_ms'])
            if other=='baseline':
                comp['guards_pass']=comp['span_ratio']<=1.25 and (name=='burst' or comp['ttft_ratio']<=1.25)
                print(name,'baseline guards',comp['guards_pass'])
            check(comp==review[name]['vs_'+other],'Comparison summary differs')
            print(f"{name} vs {other}  {x[primary]:.3f} -> {y[primary]:.3f} ms  {comp['speedup']:.4f}x  paired {[round(v,4) for v in pairs]}")
    print(f"18 public replays, {sum(len(r['token_ids']) for r in records.values())} complete sequences, {total} token IDs matched saved isolated answers.")
    print("All record checks passed. This is an offline comparison with saved references.")


if __name__=='__main__':
    audit()
