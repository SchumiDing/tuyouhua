"""Replay a saved candidate's full validation and fixed training prefix on the original number of ranks."""
import argparse
import json
import os
from pathlib import Path
import sys
import torch
import torch.distributed as dist
import yaml


@torch.inference_mode()
def verify(run):
    sys.path.insert(0, str(run / 'source'))
    from model import build_model
    from model.e047.memory import RowShard, ngrams
    from recipes.e047.data import batches
    from recipes.e047.train import batch_loss
    cfg=yaml.safe_load((run/'config.resolved.yaml').read_text())
    receipt=json.loads((run/'summary.json').read_text())
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    dist.init_process_group('nccl',device_id=device)
    world = dist.get_world_size()
    assert cfg['world_size'] == world and world in (2, 4)
    ck=run/'checkpoints'
    def load(name):
        return torch.load(ck/name,map_location='cpu',mmap=True,weights_only=True)
    dense=load('dense.pt')
    owner=load(f'rows-rank{rank}.pt')
    assert owner['step']==dense['step']==receipt['steps'] and owner['rank']==rank and owner['world']==world
    core=build_model({'model_type': 'e047', **cfg}).to(device).eval()
    core.load_state_dict(dense['model'])
    if getattr(core,'fast_eval_ce',False):
        core.fast_eval_ce=False
    if hasattr(core,'set_window_phase'):
        core.set_window_phase(receipt['steps'],cfg)
    shards=[]
    for rows,dim,state in zip(cfg['rows'],cfg['dims'],owner['tables'],strict=True):
        shard=RowShard(rows,dim,dist.group.WORLD,device,cfg['seed'])
        shard.weight.copy_(state['weight'])
        shards.append(shard)
    params=sum(p.numel() for p in core.parameters())+sum(r*d for r,d in zip(cfg['rows'],cfg['dims']))
    assert params==receipt['parameters']==cfg['expected_parameters'] and 500_000_000<params<2_000_000_000
    counts = getattr(core, 'continuations', None)
    stored = sum(b.numel() for b in counts.buffers()) if counts is not None else 0
    assert params+stored<2_000_000_000
    del dense,owner,state
    total=cfg['validation_tokens']
    length=cfg['validation_length']
    micro=cfg['validation_micro_batch']
    assert total==10420224 and length==2048
    assert total % (world * length * micro) == 0
    result=dict(step=receipt['steps'],parameters=params,continuation_state_scalars=stored,targets_per_split=total)
    for split,name in [('val','fineweb_val_000000.bin'),('train_prefix','fineweb_train_000001.bin')]:
        data=batches([Path(cfg['data'])/name],micro,length,rank,world,device)
        nll=torch.zeros((),dtype=torch.float64,device=device)
        for _ in range(total//(world*length*micro)):
            x,y=next(data)
            nll+=batch_loss(core,shards,x,y,cfg).double()*y.numel()
        dist.all_reduce(nll)
        result[split+'_loss']=nll.item()/total
    assert abs(result['val_loss']-receipt['val_loss'])<1e-5
    x,y=next(batches([Path(cfg['data'])/'fineweb_train_000001.bin'],1,256,rank,world,device))
    features=[s(k,v) for s,(k,v) in zip(shards,ngrams(x,cfg['eos'],cfg['rows']))]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits=core(x,features)
        direct=torch.nn.functional.cross_entropy(logits.float().flatten(0,1),y.flatten())
        internal=core(x,features,y)
    check=torch.abs(direct-internal)
    dist.all_reduce(check,op=dist.ReduceOp.MAX)
    assert logits.shape==(*x.shape,50257) and check.item()<.005
    result['full_logits_nll_probe_max_difference']=check.item()
    if rank==0:
        print(result,flush=True)
        (run/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    dist.destroy_process_group()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    verify(parser.parse_args().run.resolve())
