"""Offline audit of public practice timestamps. Only the Python standard library is needed."""
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
REVISION = '8faed761d45a263340a0528343f099c05c9a4323'
PUBLIC = ('burst', 'pressure')
VARIANTS = ('baseline', 'ablation', 'optimized')
RAW_KEYS = ('token_ids', 'scheduled_arrival_ms', 'commit_ms', 'peak_allocated_mib')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8')
    tmp.replace(path)


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values))-1]


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def measure(rows, trial, expected, pressure):
    keys = {r['request_id'] for r in rows}
    require(len(keys) == len(rows) and set(expected) == keys, 'Request ID mismatch')
    require(all(set(trial[k]) == keys for k in RAW_KEYS[:3]), 'Missing or extra request')
    require(number(trial['peak_allocated_mib']), 'Invalid peak memory')
    times, releases = trial['commit_ms'], trial['scheduled_arrival_ms']
    for r in rows:
        k = r['request_id']
        ids = trial['token_ids'][k]
        ts = times[k]
        require(len(ts) == len(ids) == r['output_tokens'], f'Length mismatch for {k}')
        require(all(type(t) is int and t >= 0 for t in ids), f'Invalid token ID for {k}')
        if ids != expected[k]:
            i = next((i for i,(x,y) in enumerate(zip(ids, expected[k])) if x != y),
                     min(len(ids),len(expected[k])))
            raise ValueError(f'{k} differs at token {i+1}')
        require(number(releases[k]) and all(number(t) for t in ts), f'Invalid time for {k}')
        require(ts[0] >= releases[k] and ts == sorted(ts), f'Invalid chronology for {k}')
    steady = {r['request_id'] for r in rows if pressure and r['steady']}
    if pressure:
        require(len(steady) == 4, 'Expected four designated streams')
    trigger = min((times[k][3] for k in steady), default=0.)
    for r in rows:
        k = r['request_id']
        due = r['arrival_ms'] + (trigger if pressure and k not in steady else 0.)
        require(abs(due-releases[k]) < 1e-6, f'Incorrect scheduled release for {k}')
    maxima = {k:max((b-a for a,b in zip(ts,ts[1:])), default=0.) for k,ts in times.items()}
    worst = max(maxima, key=maxima.get)
    span = max(ts[-1] for ts in times.values()) - min(releases.values())
    require(0 < span <= 90000, 'Invalid makespan or deadline exceeded')
    return dict(exact=len(keys), makespan_ms=span, peak_allocated_mib=trial['peak_allocated_mib'],
                ttft_ms=p95([ts[0]-releases[k] for k,ts in times.items()]),
                itg_ms=p95([maxima[k] for k in steady]) if steady else None,
                worst_any_ms=maxima[worst], worst_request=worst,
                worst_is_steady=worst in steady if pressure else None)


def analyze(data, inputs, verbose=True):
    env = data['environment']
    require(all(env.get(k) for k in ('gpu','torch','transformers','target_revision')), 'Incomplete environment')
    require(env['target_revision'] == REVISION, 'Target revision differs from the pinned model')
    report = {}
    for name in PUBLIC:
        block, rows = data['workloads'][name], inputs[name]
        ref = block['baseline']['trials'][0]['token_ids']
        metric = 'itg_ms' if name == 'pressure' else 'ttft_ms'
        out = report[name] = {}
        for tag in VARIANTS:
            trials = block[tag]['trials']
            require(len(trials) == 3, f'Need three trials for {name} {tag}')
            measured = [measure(rows,r,ref,name=='pressure') for r in trials]
            m = {k:median([r[k] for r in measured]) for k in ('makespan_ms','ttft_ms','worst_any_ms',metric)}
            m.update(trials=measured, peak_mib=max(r['peak_allocated_mib'] for r in measured),
                     exact_requests=sum(r['exact'] for r in measured))
            out[tag] = m
        v = out['optimized']
        for tag in ('baseline','ablation'):
            b = out[tag]
            ratio = v['makespan_ms']/b['makespan_ms']
            ttft = v['ttft_ms']/b['ttft_ms']
            wins = sum(x[metric] < y[metric] for x,y in zip(v['trials'],b['trials']))
            c = out['vs_'+tag] = dict(speedup=b[metric]/v[metric], wins=wins,
                                      span_ratio=ratio, ttft_ratio=ttft)
            if tag == 'baseline':
                c['guards_pass'] = ratio <= 1.25 and (name != 'pressure' or ttft <= 1.25)
        if verbose:
            c = out['vs_baseline']
            print(f"{name.upper()}  {metric} {out['baseline'][metric]:.1f} -> {v[metric]:.1f} ms  "
                  f"{c['speedup']:.3f}x  wins {c['wins']}/3  guards {c['guards_pass']}")
            print(f"  Optimized vs ablation {out['vs_ablation']['speedup']:.3f}x  "
                  f"median worst gap (all) {v['worst_any_ms']:.1f} ms  "
                  f"worst requests {[r['worst_request'] for r in v['trials']]}")
    return report


if __name__ == '__main__':
    review = analyze(json.loads((ROOT/'results/practice.json').read_text()),
                     json.loads((ROOT/'public-inputs.json').read_text()))
    save(ROOT/'results/review.json', review)
    print('Checked 18 runs against the first baseline token lists.')
