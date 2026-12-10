"""Compare e053's projection bank layout and staged forward/backward on one GPU."""
import torch

from model.e053 import network as net
from model.e053.config import CONFIG
from recipes.e053.train import make_model


def make(staged):
    net.STAGED_BACKWARD = net.SPLIT_BANKS = staged
    model, _ = make_model()
    return model


def check():
    seq = torch.arange(2048, device=net.device, dtype=torch.int32) % 1024
    cu = torch.tensor([0, 512, 1024, 1536, 2048], device=net.device, dtype=torch.int32)
    targets = seq.roll(-1).long()
    bi = net.get_bigram_hash(seq)
    cfg = net.ForwardScheduleConfig(torch.tensor([1.0, .5, .25], device=net.device), 128, 384)
    candidates = torch.arange(1024, device=net.device)
    phrase = torch.randn((len(seq), CONFIG["trigram_dim"]), device=net.device, dtype=torch.bfloat16)

    base, split = make(False), make(True)
    state = base.state_dict()
    staged_state = split.state_dict()
    assert state.keys() == staged_state.keys()
    for name, tensor in state.items():
        assert torch.equal(tensor, staged_state[name]), name
    split.load_state_dict(state, strict=True)
    base.load_state_dict(staged_state, strict=True)

    def forward(model, staged):
        net.STAGED_BACKWARD = staged
        context = phrase.detach().requires_grad_()
        loss = model(seq, targets, cu, bi, cfg, context, candidates)
        (loss / len(seq)).backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        if staged:
            for name in ("mlp_bank", "attn_bank"):
                grads[name] = torch.cat((grads[name], grads.pop(name + "_tail")), dim=0)
        grads["phrase"] = context.grad
        return loss, grads

    first, g1 = forward(base, False)
    second, g2 = forward(split, True)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    relative_error = {}
    for name, grad in g1.items():
        lhs, rhs = grad.float(), g2[name].float()
        error = ((lhs - rhs).norm() / lhs.norm().clamp_min(1e-12)).item()
        assert error <= .015, (name, error)
        relative_error[name] = error
    print("loss", first.item() / len(seq), "max relative gradient L2", max(relative_error.values()))
    print("checkpoint round-trip and staged gradient comparison passed")


if __name__ == "__main__":
    try:
        check()
    finally:
        net.dist.destroy_process_group()
