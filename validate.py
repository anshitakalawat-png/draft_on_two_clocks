"""Regenerate public records and verify them before exporting a measurement table."""
import csv
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import torch
import practice as p
import audit
from review import PUBLIC, VARIANTS, require, save, measure

ROOT=Path(__file__).resolve().parent
out=ROOT/'results'/'validation.json'
roles=dict(baseline='local full-model baseline',ablation='eager prefill and segmented decode',
           optimized='segmented prefill and decode')

def read(path):
    return (json.loads(path.read_text(encoding='utf-8')))

@torch.inference_mode()
def bitwise(ctx,name,rows,record):
    vectors={}
    refs=p.oracle(ctx,rows,vectors=vectors)
    counts=record['checked_by_request']={k:0 for k in refs}
    class Check(p.adapter['OneTail']):
        def _commit(self,r,y,emit):
            super()._commit(r,y,emit)
            k=r['id']
            i=counts[k]
            x=vectors[k][i]
            require(x.dtype==y.dtype==torch.float16 and x.shape==y.shape,'Logit type or shape changed')
            if not torch.equal(x.contiguous().view(torch.int16),y.contiguous().view(torch.int16)):
                record['first_drift']=dict(request=k,token_index=i+1,expected=refs[k][i],observed=r['last'],
                                           maximum_error=str((x.float()-y.float()).abs().max().item()))
                raise RuntimeError('Logit drift before timing '+str(record['first_drift']))
            counts[k]+=1
    raw=p.replay(ctx,'optimized',rows,pressure=name=='pressure',test_factory=Check)
    measure(rows,raw,refs,name=='pressure')
    require(counts=={k:len(v) for k,v in refs.items()},'Incomplete precheck')
    record.update(vectors=sum(counts.values()),stats=raw['stats'])
    require(raw['stats'].get('graph_prefill_chunks',0)>0,'No full prefill graph used')
    vectors.clear()
    print(name,'bitwise equal',record['vectors'],'output vectors. Full chunks replayed',raw['stats']['graph_prefill_chunks'],flush=True)
    return refs


def export(inputs,report,history):
    path=ROOT/'results'/'measurements.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['workload','variant','exact_requests','total_requests','exact_fraction',
            'makespan_ms','p95_ttft_ms','p95_worst_steady_gap_ms','peak_allocated_mib_max',
            'factory_ms','worst_gap_all_ms','full_graph_chunks','segmented_decodes','reused_chunks'])
        for name in PUBLIC:
            for variant in VARIANTS:
                r=report[name][variant]
                trials=[x['record'] for x in history if x['workload']==name and x['variant']==variant]
                total=len(trials)*len(inputs[name])
                counters=[median(t['stats'].get(k,0) for t in trials) for k in
                          ('graph_prefill_chunks','segmented_decodes','chunks_reused')]
                w.writerow([name,variant,r['exact_requests'],total,r['exact_requests']/total,
                    r['makespan_ms'],r['ttft_ms'],r.get('itg_ms',''),r['peak_mib'],
                    median(t['factory_ms'] for t in trials),r['worst_any_ms'],*counters])
    print('Table saved',path)

def main(log):
    print('Public practice on one T4. Warmup and setup are outside timed replays.')
    print('Ablation uses eager prefill. Both candidate variants retain segmented decode.')
    log['hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.iterdir()
                   if f.is_file() and f.suffix in ('.py','.json') and f!=out}
    canary=read(ROOT/'public_oracle.json')
    ctx=p.load_context()
    env=log['environment']=p._environment(ctx)
    require(all(env[k]==canary[k] for k in ('gpu','torch','transformers')) and
            env['target_revision']==canary['revision'] and p.MODEL_ID==canary['target'],'Unexpected environment')
    log['stage']='canary'
    row=canary['request']
    key=row['request_id']
    ref={key:canary['expected_token_ids']}
    log['canary']={'isolated':p.oracle(ctx,[row])[key]}
    require(log['canary']['isolated']==ref[key],'Isolated canary differs')
    for v in VARIANTS:
        raw=p.replay(ctx,v,[row])
        log['canary'][v]=raw['token_ids'][key]
        measure([row],raw,ref,False)
    print('Official canary exact for isolated Qwen and all three engines.')
    inputs=read(ROOT/'public-inputs.json')
    refs={}
    log['precheck']={}
    for name in PUBLIC:
        print('Checking all optimized logits before timing',name,flush=True)
        log['stage']='check_'+name
        rec=log['precheck'][name]={}
        save(out,log)
        refs[name]=bitwise(ctx,name,inputs[name],rec)
        gc.collect()
    log['stage']='timing'
    save(out,log)
    report=p.run_public(ctx,inputs,refs)
    log['stage']='audit'
    checkpoint=max((ROOT/'results').glob('checkpoint_*.json'))
    history=read(checkpoint)['history']
    audit.audit()
    log['guards']={n:report[n]['vs_baseline']['guards_pass'] for n in PUBLIC}
    export(inputs,report,history)
    require(all(log['guards'].values()),'Local guard failed. Keep the raw records for review.')
    log.update(stage='complete',status='pass')
    print('PASS | 18/18 public replays verified. Local practice only.')
    print('The team still needs to add report.pdf and submit the public URL and commit SHA.')

if __name__=='__main__':
    log=dict(status='running',stage='load',variants=roles)
    try:
        main(log)
    except BaseException as err:
        log.update(status='stopped',error=repr(err))
        raise
    finally:
        save(out,log)
        print('RESULT',log['status'],log['stage'],out,flush=True)
