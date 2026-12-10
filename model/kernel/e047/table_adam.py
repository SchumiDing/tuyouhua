"""Apply AdamW to every table row, using a sparse map for the current gradient."""
import math
import torch
import triton
import triton.language as tl
from ...e047.memory import RowAdam


@triton.jit
def _update(weight, first, second, slots, gradient, size, dim:tl.constexpr,
            lr, gain, eps, beta1:tl.constexpr, beta2:tl.constexpr, decay:tl.constexpr,
            block:tl.constexpr):
    i=tl.program_id(0)*block+tl.arange(0,block)
    mask=i<size
    slot=tl.load(slots+i//dim,mask=mask,other=-1).to(tl.int64)
    grad=tl.load(gradient+slot*dim+i%dim,mask=mask & (slot>=0),other=0.).to(tl.float32)
    m=tl.load(first+i,mask=mask,other=0.)*beta1+grad*(1-beta1)
    v=tl.load(second+i,mask=mask,other=0.)*beta2+grad*grad*(1-beta2)
    w=tl.load(weight+i,mask=mask,other=0.)
    update=gain*m/(tl.sqrt(v)+eps)
    tl.store(first+i,m,mask=mask)
    tl.store(second+i,v,mask=mask)
    tl.store(weight+i,w*(1-lr*decay)-lr*update,mask=mask)


def update(weight, m, v, slots, gradient, step, lr, beta1, beta2, eps, decay):
    bc2=math.sqrt(1-beta2**step)
    gain=bc2/(1-beta1**step)
    _update[(triton.cdiv(weight.numel(),4096),)](weight,m,v,slots,gradient,weight.numel(),weight.size(1),
                        lr,gain,eps*bc2,beta1,beta2,decay,4096,num_warps=8)


class GlobalRowAdam(RowAdam):
    def __init__(self, shard, cfg):
        super().__init__(shard, cfg['table_beta1'])
        self.beta2=cfg['table_beta2']
        self.eps=cfg.get('table_eps',1e-8)
        self.decay=cfg.get('table_wd',0.)
        self.global_step=0
        self.slot=torch.full_like(self.t,-1)

    @torch.no_grad()
    def step(self, lr):
        w=self.shard.weight
        sparse=w.grad.coalesce()
        idx=sparse.indices()[0]
        grad=(sparse.values()/self.shard.world).contiguous()
        self.t[idx]+=1
        self.global_step+=1
        self.slot[idx]=torch.arange(idx.numel(),device=idx.device,dtype=self.slot.dtype)
        update(w,self.m,self.v,self.slot,grad,self.global_step,lr,self.beta1,self.beta2,self.eps,self.decay)
        self.slot[idx]=-1
        w.grad=None
        return idx.numel()
