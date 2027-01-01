"""Inference adapter. Each factory call owns its queue and KV snapshots."""
from collections import Counter, OrderedDict, deque
import torch
import inspect
from transformers import DynamicCache


class Engine:
    def __init__(self, context, limit_decode):
        self.model = context.target
        self.device = context.device
        self.max_active = min(8, context.max_active)
        self.limit_decode = limit_decode
        self.waiting = deque()
        self.active = []
        self.entries = OrderedDict()
        self.size = 0
        self.limit = 192 * 2**20
        self.tick = 0
        self.stats = Counter()

    def has_work(self):
        return bool(self.active or self.waiting)

    def _store(self, r):
        # Only fully processed, aligned prompt blocks are registered.
        # Pinned DynamicLayer extends by rebinding, so keep the old tensors.
        refs = tuple((layer.keys, layer.values) for layer in r['cache'].layers)
        size = sum(x.untyped_storage().nbytes() for pair in refs for x in pair)
        if size > self.limit:
            return
        key = r['id']
        if key in self.entries:
            self.size -= self.entries.pop(key)[2]
        while self.size + size > self.limit or len(self.entries) >= 32:
            self.size -= self.entries.popitem(last=False)[1][2]
            self.stats['evictions'] += 1
        self.entries[key] = r['prompt'][:r['pos']], refs, size
        self.size += size
        self.stats['peak_snapshot_bytes'] = max(self.stats['peak_snapshot_bytes'], self.size)

    def _restore(self, r):
        # Leave the last chunk for a real full-model call, even on a full match.
        prompt = r['prompt']
        for n in range((len(prompt)-1)//128*128, 0, -128):
            prefix = prompt[:n]
            for key, (tokens, refs, _) in self.entries.items():
                if tokens[:n] != prefix:
                    continue
                cache = DynamicCache(config=self.model.config)
                for i, (k, v) in enumerate(refs):
                    cache.update(k[..., :n, :].clone(), v[..., :n, :].clone(), i)
                r['cache'], r['pos'] = cache, n
                self.entries.move_to_end(key)
                self.stats['chunks_reused'] += n // 128
                return

    def _forward(self, r, ids, intermediate=False):
        x = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        fn = self.model.model if intermediate else self.model
        out = fn(input_ids=x, past_key_values=r['cache'], use_cache=True)
        r['cache'] = out.past_key_values
        if not intermediate:
            return out.logits[0, -1]

    def _commit(self, r, logits, emit):
        token = int(logits.argmax().item())
        emit(r['id'], token)
        r['last'] = token
        r['left'] -= 1
        r['served'] = self.tick

    def _select(self, ready, pending):
        # With pending prompts, give the oldest half of the window a token
        # every step. Others may skip one step, never two in a row.
        # Apply the same rule to every request, regardless of ID or release time.
        width = max(1, self.max_active // 2)
        if not self.limit_decode or not pending or len(ready) <= width:
            return ready
        selected = ready[:width] + [r for r in ready[width:] if self.tick - r['served'] >= 2]
        self.stats['deferred_decodes'] += len(ready) - len(selected)
        return selected

    @torch.inference_mode()
    def step(self, arrivals, emit):
        self.tick += 1
        for a in arrivals:
            self.waiting.append(dict(id=a['request_id'], prompt=tuple(a['prompt_ids']),
                                     left=a['output_tokens'], cache=None, pos=0,
                                     last=None, served=0))
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.popleft())
        self.stats['peak_active'] = max(self.stats['peak_active'], len(self.active))
        ready = [r for r in self.active if r['last'] is not None]
        p = next((r for r in self.active if r['last'] is None), None)
        for r in self._select(ready, p is not None or bool(self.waiting)):
            self._commit(r, self._forward(r, [r['last']]), emit)
            self.stats['decode_forwards'] += 1
        if p is not None:
            if p['pos'] == 0:
                self._restore(p)
            start = p['pos']
            end = min(start + 128, len(p['prompt']))
            final = end == len(p['prompt'])
            logits = self._forward(p, p['prompt'][start:end], intermediate=not final)
            p['pos'] = end
            if final:
                self._commit(p, logits, emit)
            self.stats['prefill_forwards'] += 1
            if end % 128 == 0:
                self._store(p)
        self.active = [r for r in self.active if r['left'] > 0]


class V6(Engine):
    def __init__(self, ctx):
        super().__init__(ctx, limit_decode=True)

    def _select(self, ready, pending):
        selected = super()._select(ready, pending)
        if not self.waiting or len(selected) == len(ready):
            return selected
        width = max(1, self.max_active // 2)
        # The oldest group is served every step. Among the remainder,
        # serve at least half (rounded down) while the queue is backed up.
        due = len(selected) - width
        extra = (len(ready) - width) // 2 - due
        if extra <= 0:
            return selected
        chosen = {r['id'] for r in selected}
        candidates = sorted((r for r in ready if r['id'] not in chosen),
                            key=lambda r: r['left'])
        self.stats['deferred_decodes'] -= extra
        self.stats['additional_decodes'] += extra
        # Preserve the order of every mandatory decode, then use spare slots.
        return selected + candidates[:extra]



def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Decoder:
    """One serial workspace shared by requests. The growing KV stays request-local."""
    def __init__(self,ctx):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        self.rope=apply_rotary_pos_emb
        self.sdpa=sdpa_attention_forward
        self.target=ctx.target
        self.base=ctx.target.model
        self.layers=list(self.base.layers)
        self.dev=ctx.device
        self.graphs=[]
        self.host=torch.empty(2,dtype=torch.long,pin_memory=True)
        self.args=torch.zeros(2,dtype=torch.long,device=self.dev)
        self.info=[]
        self.hold=[]
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self._build()
        self.stream.synchronize()

    def _piece(self,fn):
        for _ in range(3):
            fn()
        self.stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=self.stream):
            result=fn()
        self.graphs.append(graph)
        self.hold.append(result)
        graph.replay()
        return result

    def project(self,i,h,rot):
        layer=self.layers[i]
        z=layer.input_layernorm(h)
        a=layer.self_attn
        shape=(1,1,-1,a.head_dim)
        q=a.q_proj(z).view(*shape).transpose(1,2)
        k=a.k_proj(z).view(*shape).transpose(1,2)
        v=a.v_proj(z).view(*shape).transpose(1,2)
        q,k=self.rope(q,k,*rot)
        return q,k,v

    def _build(self):
        def start():
            h=self.base.embed_tokens(self.args[:1].view(1,1))
            rot=self.base.rotary_emb(h,self.args[1:].view(1,1))
            return h,rot,self.project(0,h,rot)
        h,rot,qkv=self._piece(start)
        for i,layer in enumerate(self.layers):
            a=layer.self_attn
            q,k,v=qkv
            # HF attention returns [batch, query length, num heads, head dim].
            buf=q.new_zeros((1,1,q.shape[1],q.shape[-1]))
            self.info.append((a,q,k,v,buf,a.scaling))
            def finish(layer=layer,i=i,h=h,buf=buf):
                att=layer.self_attn.o_proj(buf.reshape(1,1,-1))
                x=h+att
                x=x+layer.mlp(layer.post_attention_layernorm(x))
                if i+1<len(self.layers):
                    return x,self.project(i+1,x,rot)
                return self.target.lm_head(self.base.norm(x))[0,-1]
            out=self._piece(finish)
            if i+1<len(self.layers):
                h,qkv=out
            else:
                self.logits=out
        require(len(self.graphs)==len(self.layers)+1,'Graph count mismatch')

    def decode(self,token,position,cache):
        self.host[0]=token
        self.host[1]=position
        self.args.copy_(self.host,non_blocking=True)
        self.graphs[0].replay()
        for i,(a,q,k,v,buf,scale) in enumerate(self.info):
            keys,values=cache.update(k,v,i)
            if keys.shape[2]!=position+1 or values.shape[2]!=position+1:
                raise RuntimeError(f'Layer {i} cache length mismatch at position {position}')
            # One query, no future keys. Use the installed HF SDPA path with actual lengths.
            attended,_=self.sdpa(a,q,keys,values,attention_mask=None,dropout=0.0,
                                 scaling=scale,is_causal=False)
            buf.copy_(attended)
            self.graphs[i+1].replay()
        return self.logits

class SplitEngine(V6):
    def __init__(self,ctx,decoder):
        super().__init__(ctx)
        self.decoder=decoder

    def _forward(self,r,ids,intermediate=False):
        if r['last'] is None:
            return super()._forward(r,ids,intermediate)
        require(len(ids)==1 and not intermediate,'Expected single token decode')
        pos=r.get('next_pos',len(r['prompt']))
        result=self.decoder.decode(ids[0],pos,r['cache'])
        r['next_pos']=pos+1
        self.stats['segmented_decodes']+=1
        return result


def masks_and_rotations(ctx):
    # All timed calls use one unpadded, causal sequence. Ask the pinned backbone
    # for its exact mask and positional tensors at each real full-chunk offset.
    base=ctx.target.model
    templates=[]
    def record(module,args,kwargs):
        if args:
            bound=inspect.signature(module.forward).bind_partial(*args,**kwargs)
            kwargs={**kwargs,**bound.arguments}
        mask=kwargs.get('attention_mask')
        rotation=kwargs.get('position_embeddings')
        if rotation is None:
            # Recreate the regular position IDs if the hook did not expose the tuple.
            start=len(templates)*128
            pos=torch.arange(start,start+128,device=ctx.device,dtype=torch.long).unsqueeze(0)
            rotation=base.rotary_emb(base.embed_tokens(x),pos)
        require(len(rotation)==2,'Unexpected rotary interface')
        templates.append((None if mask is None else mask.detach().clone(),
                          tuple(v.detach().clone() for v in rotation)))
    handle=base.layers[0].self_attn.register_forward_pre_hook(record,with_kwargs=True)
    try:
        cache=None
        x=torch.zeros((1,128),device=ctx.device,dtype=torch.long)
        for offset in range(0,768,128):
            out=base(input_ids=x,past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            require(len(templates)==offset//128+1,'Failed to observe attention inputs')
            mask=templates[-1][0]
            require(mask is not None or offset==0,'Missing causal prefix mask')
            if mask is not None:
                require(tuple(mask.shape[-2:])==(128,offset+128),'Unexpected mask dimensions')
    finally:
        handle.remove()
    return dict(zip(range(0,768,128),templates,strict=True))


class SegmentedPrompt(Decoder):
    """Only fixed-shape arithmetic is captured. KV ownership and attention are eager."""
    def __init__(self,ctx):
        self.templates=masks_and_rotations(ctx)
        super().__init__(ctx)

    def project(self,i,h,rot):
        layer=self.layers[i]
        z=layer.input_layernorm(h)
        a=layer.self_attn
        shape=(1,128,-1,a.head_dim)
        q=a.q_proj(z).view(*shape).transpose(1,2)
        k=a.k_proj(z).view(*shape).transpose(1,2)
        v=a.v_proj(z).view(*shape).transpose(1,2)
        q,k=self.rope(q,k,*rot)
        return q,k,v

    def _build(self):
        self.ids=torch.zeros((1,128),dtype=torch.long,device=self.dev)
        self.rot=tuple(t.clone() for t in self.templates[0][1])
        def start():
            h=self.base.embed_tokens(self.ids)
            return h,self.project(0,h,self.rot)
        h,qkv=self._piece(start)
        for i,layer in enumerate(self.layers):
            a=layer.self_attn
            q,k,v=qkv
            buf=q.new_zeros((1,128,q.shape[1],q.shape[-1]))
            self.info.append((a,q,k,v,buf,a.scaling))
            def finish(layer=layer,i=i,h=h,buf=buf):
                x=h+layer.self_attn.o_proj(buf.reshape(1,128,-1))
                x=x+layer.mlp(layer.post_attention_layernorm(x))
                if i+1<len(self.layers):
                    return x,self.project(i+1,x,self.rot)
                return self.base.norm(x)
            out=self._piece(finish)
            if i+1<len(self.layers):
                h,qkv=out
            else:
                self.hidden=out
        require(len(self.graphs)==len(self.layers)+1,'Missing prefill pieces')

    def apply(self,ids,cache,offset):
        require(len(ids)==128 and (cache is None)==(offset==0),'Wrong chunk or cache')
        mask,rotation=self.templates[offset]
        for dst,src in zip(self.rot,rotation,strict=True):
            dst.copy_(src)
        self.ids.copy_(torch.tensor([list(ids)],device=self.dev,dtype=torch.long))
        if cache is None:
            cache=DynamicCache(config=self.target.config)
        self.graphs[0].replay()
        for i,(a,q,k,v,buf,scale) in enumerate(self.info):
            # Clone before handing graph output to the request, even for the first block.
            keys,values=cache.update(k.clone(),v.clone(),i)
            require(keys.shape[-2]==values.shape[-2]==offset+128,'Append length mismatch')
            y,_=self.sdpa(a,q,keys,values,attention_mask=mask,dropout=0.0,
                          scaling=scale,is_causal=(mask is None))
            buf.copy_(y)
            self.graphs[i+1].replay()
        return self.hidden,cache


class Probe(SplitEngine):
    def __init__(self,ctx):
        super().__init__(ctx,Decoder(ctx))
        self.prefiller=SegmentedPrompt(ctx)

    def _forward(self,r,ids,intermediate=False):
        if r['last'] is not None or len(ids)!=128:
            return super()._forward(r,ids,intermediate)
        h,r['cache']=self.prefiller.apply(ids,r['cache'],r['pos'])
        self.stats['graph_prefill_chunks']+=1
        if not intermediate:
            return self.model.lm_head(h)[0,-1]


class OneTail(Probe):
    """Reuse the one-position graph for a prompt ending just after a full chunk."""
    def _forward(self,r,ids,intermediate=False):
        if r['last'] is None and len(ids)==1 and r['pos']>0:
            pos=r['pos']
            require(r['cache'] is not None and not intermediate and pos+1==len(r['prompt']),
                    'Invalid single-position prefill')
            # Same query, position and request KV as a one-token model call.
            # The caller advances pos and records the first token as usual.
            logits=self.decoder.decode(ids[0],pos,r['cache'])
            self.stats['one_tail']+=1
            return logits
        return super()._forward(r,ids,intermediate)


@torch.inference_mode()
def make_engine(context, variant):
    """Ablate graph replay during prefill. Both variants share the decoder and scheduler."""
    if variant == 'ablation':
        return SplitEngine(context, Decoder(context))
    if variant == 'optimized':
        return OneTail(context)
    raise ValueError(variant)
