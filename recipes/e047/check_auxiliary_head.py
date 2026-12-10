"""Check summed FP8 loss and derivatives for softcap and multiple targets."""
import argparse

import torch
from torch.nn import functional as F
from model.kernel.e047.fused_head import FusedHeadLoss

def main(block_scale=False):
    torch.manual_seed(123)
    h=torch.randn(256,128,device='cuda',dtype=torch.bfloat16).requires_grad_()
    w=(torch.randn(512,128,device='cuda')*.18).requires_grad_()
    y=torch.randint(512,(256,),device='cuda')
    alt=torch.randint(512,(256,2),device='cuda')
    mix=torch.rand(256,2,device='cuda')*.2
    ids=torch.stack((y,alt[:,0]),dim=-1)
    bonuses=torch.rand(256,2,device='cuda').requires_grad_()
    cap=3.
    primary=[]
    actual=FusedHeadLoss.apply(h,w,y,128,None,ids,bonuses,cap,alt,mix,primary,block_scale)/y.numel()
    z=(((h @ w.bfloat16().T).float()/cap).tanh()*cap).bfloat16()
    z=z.scatter_add(1,ids,bonuses.bfloat16()).float().log_softmax(1)
    expected=((-z.gather(1,y[:,None]).flatten())*(1-mix.sum(1))-(z.gather(1,alt)*mix).sum(1)).mean()
    torch.testing.assert_close(actual,expected,atol=.02,rtol=.005)
    torch.testing.assert_close(torch.stack(primary).sum()/y.numel(),-z.gather(1,y[:,None]).mean(),atol=.02,rtol=.005)
    actual_grads=torch.autograd.grad(actual,(h,w,bonuses))
    ref_grads=torch.autograd.grad(expected,(h,w,bonuses))
    for grad,ref,tol in zip(actual_grads,ref_grads,(.13,.13,.01)):
        error=((grad.float()-ref.float()).norm()/ref.float().norm()).item()
        assert error < tol,(error,tol)
    print('Softcap, two auxiliary targets, and copy-logit gradients verified.')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--block128', action='store_true')
    main(parser.parse_args().block128)
