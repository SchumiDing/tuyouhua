import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def rotate(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class Block(nn.Module):
    def __init__(self, width, heads, ff, window=None, matched_window=False, trunk_fp8=False, experts=1):
        super().__init__()
        self.window = window
        self.matched_window = matched_window
        self.heads = heads
        if window is None:
            self.pre = nn.RMSNorm(width, eps=1e-6)
            self.post = nn.RMSNorm(width, eps=1e-6)
        else:
            from liger_kernel.transformers.rms_norm import LigerRMSNorm
            self.pre = LigerRMSNorm(width, eps=1e-6, in_place=False)
            self.post = LigerRMSNorm(width, eps=1e-6, in_place=False)
        if trunk_fp8:
            from transformer_engine.pytorch import Linear
            from functools import partial
            linear = partial(Linear, device='cpu', params_dtype=torch.float32)
        else:
            linear = nn.Linear
        self.qkv = linear(width, 3 * width, bias=False)
        self.out = linear(width, width, bias=False)
        if window == 0:
            self.pre = self.qkv = self.out = None
        self.up = linear(width, ff, bias=False)
        self.down = linear(ff, width, bias=False)
        self.extra_up = nn.ModuleList(linear(width, ff, bias=False) for _ in range(experts-1))
        self.extra_down = nn.ModuleList(linear(ff, width, bias=False) for _ in range(experts-1))

    def attention(self, x, cos, sin, value=None, boundaries=None):
        batch, length, width = x.shape
        packed = self.qkv(self.pre(x)).view(batch, length, 3, self.heads, -1)
        if self.window is not None:
            from ..kernel.e047.attention import PackedRotary
            from flash_attn import flash_attn_qkvpacked_func
            if value is not None:
                q, k, v = packed.unbind(2)
                packed = torch.stack((q, k, v + value.reshape_as(v)), dim=2)
            packed = PackedRotary.apply(packed, cos, sin)
            window = self.window if self.training or self.matched_window else length
            if boundaries is None:
                attended = flash_attn_qkvpacked_func(packed, causal=True, window_size=(window-1, 0))
            else:
                from flash_attn import flash_attn_varlen_qkvpacked_func
                attended = flash_attn_varlen_qkvpacked_func(
                    packed.flatten(0, 1), boundaries, length, causal=True, window_size=(window-1, 0))
            return self.out(attended.reshape(batch, length, width))
        q, k, v = packed.permute(2, 0, 3, 1, 4)
        q = rotate(F.rms_norm(q, (q.size(-1),), eps=1e-6), cos, sin)
        k = rotate(F.rms_norm(k, (k.size(-1),), eps=1e-6), cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(attn.transpose(1, 2).reshape(batch, length, width))

    def feed_forward(self, x, up, down):
        mixed = up(x)
        if self.window is not None and x.is_cuda and x.numel():
            from ..kernel.e047.attention import SquaredReLU
            activated = SquaredReLU.apply(mixed)
        else:
            activated = mixed.relu().square()
        return down(activated)

    def forward(self, x, cos, sin, value=None, boundaries=None, routes=None):
        if self.window != 0:
            x = x + self.attention(x, cos, sin, value, boundaries)
        normalized = self.post(x)
        if not self.extra_up:
            return x + self.feed_forward(normalized, self.up, self.down)
        flat = normalized.flatten(0,1)
        merged = torch.zeros_like(flat)
        for expert,(up,down) in enumerate(zip((self.up,*self.extra_up),(self.down,*self.extra_down))):
            take = (routes==expert).flatten().nonzero().flatten()
            update = self.feed_forward(flat.index_select(0,take),up,down)
            merged.index_copy_(0,take,update.to(merged.dtype))
        return x + merged.reshape_as(x)


class DenseCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, heads = cfg['width'], cfg['heads']
        self.embed = nn.Embedding(cfg['vocab'], width)
        self.projections = nn.ModuleList(nn.Linear(d, width, bias=False) for d in cfg['dims'])
        self.gates = nn.Parameter(torch.zeros(2))
        windows = cfg.get('attention_windows', [None]*cfg['layers'])
        assert len(windows) == cfg['layers']
        self.routed_layers = cfg.get('routed_layers', [])
        self.experts = cfg.get('hash_experts', 1)
        self.blocks = nn.ModuleList(Block(width, heads, cfg['ff'], w, cfg.get('matched_window', False),
                                          cfg.get('trunk_fp8', False), self.experts if i in self.routed_layers else 1)
                                    for i,w in enumerate(windows))
        self.value_layers = cfg.get('value_layers', [])
        if self.value_layers:
            assert all(windows[i] for i in self.value_layers)
            self.values = nn.Embedding(cfg['vocab'], width)
            groups = cfg.get('value_group_ids', [0]*len(self.value_layers))
            assert len(groups)==len(self.value_layers) and set(groups) <= {0,1}
            self.value_group_ids = groups
            self.second_values = nn.Embedding(cfg['vocab'], width) if 1 in groups else None
            self.value_mix = nn.Parameter(torch.ones(len(self.value_layers)))
        self.norm = nn.RMSNorm(width, eps=1e-6)
        output_width = cfg.get('output_width', width)
        self.output_projection = nn.Linear(width, output_width, bias=False) if output_width != width else None
        self.head = nn.Linear(output_width, cfg['vocab'], bias=False)
        self.adaptive_head = None
        if cfg.get('adaptive_cutoffs'):
            from .adaptive_head import AdaptiveHead
            assert not cfg.get('sample_size') and not cfg.get('auxiliary_start_weight') and not cfg.get('auxiliary_token_points') and not cfg.get('auxiliary_step_points')
            self.adaptive_head = AdaptiveHead(output_width, cfg['vocab'], cfg['adaptive_cutoffs'], cfg.get('logit_cap',0.))
        self.fast_residual = cfg.get('fast_residual', False)
        self.memory_readout = cfg.get('memory_readout', False)
        if self.memory_readout:
            self.read_values = nn.ModuleList(nn.Linear(d, width, bias=False) for d in cfg['dims'])
            self.read_gates = nn.Linear(width, len(cfg['dims']))
        self.bigram_readout = None
        if cfg.get('bigram_readout'):
            self.bigram_readout = nn.Linear(cfg['dims'][0], width, bias=False)
            self.bigram_read_gate = nn.Linear(width, 1)
        self.continuations = None
        if cfg.get('continuation_rows'):
            from .continuations import ContinuationTable
            orders = cfg.get('continuation_orders',[2,3])
            self.continuations = ContinuationTable(cfg['continuation_rows'], cfg['vocab'], cfg['eos'],
                                                    orders, cfg.get('continuation_protect',False))
            self.continuation_gate = nn.Linear(width, len(orders))
        self.copy_gate = nn.Linear(width, 2) if cfg.get('local_copy') else None
        self.document_attention = cfg.get('document_attention', False)
        self.eos = cfg.get('eos')
        self.sample_size = cfg.get('sample_size', 0)
        if self.sample_size:
            self.register_buffer('token_counts', torch.zeros(cfg['vocab']), persistent=False)
        if self.fast_residual:
            self.input_mix = nn.Parameter(torch.full((len(self.blocks),), 0.10))
            self.skip_mix = nn.Parameter(torch.full((len(self.blocks)//2,), 0.25))
            self.bigram_mix = nn.Parameter(torch.tensor(0.25))
        self.auxiliary_weight = 0.
        self.auxiliary_second = None
        self.primary_loss = None
        self.logit_cap = cfg.get('logit_cap', 0.)
        self.fast_eval_ce = cfg.get('fast_eval_ce',False)
        self.chunk = cfg['ce_chunk']
        self.head_mode = cfg.get('head_mode', 'native')
        if self.head_mode not in ('native', 'bf16_padded', 'fp8_padded', 'fp8_fused_ce'):
            raise ValueError(f'Unknown head mode: {self.head_mode}')
        head_backend = cfg.get('fp8_head_backend', 'tensorwise')
        if head_backend not in ('tensorwise', 'block128'):
            raise ValueError(f'Unknown FP8 head backend: {head_backend}')
        if head_backend == 'block128' and (self.head_mode != 'fp8_fused_ce' or self.adaptive_head is not None):
            raise ValueError('Block-scale FP8 requires the full-vocabulary fused head')
        self.block_scale_head = head_backend == 'block128'
        head_dim = width // heads
        positions = torch.arange(max(cfg['length'], cfg['validation_length']))
        active = int(head_dim * cfg.get('rotary_fraction', 1.))
        assert active > 0 and active % 2 == 0
        frequencies = cfg.get('rotary_base', 10000) ** (-torch.arange(0, active, 2) / active)
        angles = torch.outer(positions, F.pad(frequencies, (0, (head_dim-active)//2)))
        self.register_buffer('cos', angles.cos().bfloat16(), persistent=False)
        self.register_buffer('sin', angles.sin().bfloat16(), persistent=False)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)

        if self.continuations is not None:
            nn.init.zeros_(self.continuation_gate.weight)
            nn.init.constant_(self.continuation_gate.bias, -1.)
        if self.bigram_readout is not None:
            nn.init.zeros_(self.bigram_read_gate.weight)
            nn.init.constant_(self.bigram_read_gate.bias, -2.2)
        if self.memory_readout:
            nn.init.zeros_(self.read_gates.weight)
            nn.init.zeros_(self.read_gates.bias)
        if self.copy_gate is not None:
            nn.init.zeros_(self.copy_gate.weight)
            nn.init.constant_(self.copy_gate.bias, -0.8)
        if self.fast_residual:
            for block in self.blocks:
                if block.out is not None:
                    nn.init.zeros_(block.out.weight)
                nn.init.zeros_(block.down.weight)
                for down in block.extra_down:
                    nn.init.zeros_(down.weight)
            nn.init.zeros_(self.head.weight)

    def set_window_phase(self, step, cfg):
        if 'full_windows_after' in cfg and step > cfg['full_windows_after']:
            for block in self.blocks:
                if block.window:
                    block.window = cfg['validation_length']

    def prepare_head(self):
        if self.head_mode == 'native':
            return None
        rows = self.head.out_features
        weight = F.pad(self.head.weight.bfloat16(), (0, 0, 0, (-rows) % 16))
        if self.head_mode == 'fp8_padded' and self.training:
            from fp8_head import quantize
            w8, scale = quantize(weight, torch.float8_e4m3fn)
            return weight, (w8, w8.T.contiguous().T, scale)
        return weight, None

    def project(self, h, prepared):
        if prepared is None:
            return self.head(h)
        weight, quantized = prepared
        h = h.bfloat16()
        if quantized is None:
            logits = F.linear(h, weight)
        else:
            from ..kernel.e047.fp8_head import FP8Projection
            flat = h.reshape(-1, h.size(-1))
            logits = FP8Projection.apply(flat, weight, *quantized).view(*h.shape[:-1], -1)
        logits = logits[..., :self.head.out_features]
        if self.logit_cap:
            logits = ((logits.float()/self.logit_cap).tanh()*self.logit_cap).to(logits.dtype)
        return logits

    def _ce(self, h, y, prepared=None):
        return F.cross_entropy(self.project(h, prepared).float(), y, reduction='sum')

    def document_offsets(self, ids):
        if not self.document_attention:
            return None
        starts = ids.eq(self.eos)
        starts[:, 0] = True
        offsets = starts.flatten().nonzero().flatten().int()
        return torch.cat((offsets, offsets.new_tensor([ids.numel()])))

    def forward(self, ids, features, targets=None, *, boundaries=None, auxiliary=None):
        x = self.embed(ids).bfloat16()
        injections = [proj(feat) for proj, feat in zip(self.projections, features)]
        for gate, feat in zip(self.gates.sigmoid(), injections):
            x = x + gate * feat
        if self.fast_residual:
            x = x0 = F.rms_norm(x, (x.size(-1),), eps=1e-6)
            skips = []
        if boundaries is None:
            boundaries = self.document_offsets(ids)
        if self.value_layers:
            values = [self.values(ids).bfloat16()]
            if self.second_values is not None:
                values.append(self.second_values(ids).bfloat16())
        for i, block in enumerate(self.blocks):
            if self.fast_residual:
                x = x + self.input_mix[i].to(x.dtype) * x0
                if i >= len(self.blocks) - len(self.skip_mix):
                    x = x + self.skip_mix[len(self.blocks)-1-i].to(x.dtype) * skips.pop()
            value = None
            if i in self.value_layers:
                slot = self.value_layers.index(i)
                source = values[self.value_group_ids[slot]]
                value = source * self.value_mix[slot].to(source.dtype)
            routes = None
            if i in self.routed_layers:
                # Routing depends only on the current input ID and layer; it is unchanged at inference.
                hashed = ((ids+1) * (2654435761+i*2246822519)) & 0xffffffff
                routes = (hashed*self.experts) >> 32
            x = block(x, self.cos[:ids.size(1)], self.sin[:ids.size(1)], value, boundaries, routes)
            if self.fast_residual and i < len(self.skip_mix):
                skips.append(x)
        if self.fast_residual:
            x = x + self.bigram_mix.to(x.dtype) * F.rms_norm(injections[0], (x.size(-1),), eps=1e-6)
        if self.memory_readout:
            query = F.rms_norm(x, (x.size(-1),), eps=1e-6)
            gates = self.read_gates(query).sigmoid()
            read = torch.zeros_like(query)
            for i, (projection, feat) in enumerate(zip(self.read_values, features)):
                read = read + gates[..., i:i+1] * F.rms_norm(projection(feat), (x.size(-1),), eps=1e-6)
            x = query + read
        if self.bigram_readout is not None:
            query = F.rms_norm(x, (x.size(-1),), eps=1e-6)
            memory = self.bigram_readout(features[0])
            memory = F.rms_norm(memory, (x.size(-1),), eps=1e-6)
            x = query + self.bigram_read_gate(query).sigmoid() * memory
        h = self.norm(x)
        copy_ids = bonuses = None
        if self.copy_gate is not None:
            from ..kernel.e047.local_copy import copy_candidates
            copy_ids, valid = copy_candidates(ids, self.eos, self.head.out_features)
            bonuses = self.copy_gate(h).float().sigmoid() * 6 * valid
        if self.continuations is not None:
            labels, confidence = self.continuations(ids)
            boost = self.continuation_gate(h).float().sigmoid() * confidence * 3
            if bonuses is None:
                copy_ids, bonuses = labels, boost
            else:
                copy_ids, bonuses = torch.cat((copy_ids,labels),-1), torch.cat((bonuses,boost),-1)
        if self.output_projection is not None:
            h = self.output_projection(h)
            h = F.rms_norm(h, (h.size(-1),), eps=1e-6)
        if targets is None:
            if self.adaptive_head is not None:
                return self.adaptive_head.log_probs(h, self.head.weight, copy_ids, bonuses)
            logits = self.project(h, self.prepare_head())
            if bonuses is not None:
                logits.scatter_add_(-1, copy_ids, bonuses.to(logits.dtype))
            return logits
        if bonuses is not None:
            copy_ids, bonuses = copy_ids.flatten(0,1), bonuses.flatten(0,1)
        aux_ids = aux_mix = None
        if self.training and (auxiliary is not None or self.auxiliary_weight or self.auxiliary_second):
            next1 = F.pad(targets[:,1:], (0,1), value=self.eos)
            next2 = F.pad(targets[:,2:], (0,2), value=self.eos)
            pos = torch.arange(targets.size(1),device=targets.device)
            valid1 = targets.ne(self.eos) & (pos+1 < targets.size(1))
            valid2 = valid1 & next1.ne(self.eos) & (pos+2 < targets.size(1))
            aux_ids = torch.stack((next1,next2),-1).reshape(-1,2)
            if auxiliary is None:
                first = self.auxiliary_weight
                second = self.auxiliary_second if self.auxiliary_second is not None else first * .4
            else:
                first, second = auxiliary.unbind()
            aux_mix = torch.stack((valid1.float() * first, valid2.float() * second), -1).reshape(-1, 2)
            aux_mix /= 1 + aux_mix.sum(1,keepdim=True)
        return self.loss_from_hidden(h.flatten(0, 1), targets.reshape(-1), copy_ids, bonuses, aux_ids, aux_mix)

    def loss_from_hidden(self, hidden, targets, copy_ids=None, bonuses=None, aux_ids=None, aux_mix=None):
        if self.adaptive_head is not None:
            return self.adaptive_head.loss(hidden, self.head.weight, targets, self.chunk, copy_ids, bonuses,
                                           self.training and self.head_mode == 'fp8_fused_ce')
        if self.training and self.head_mode == 'fp8_fused_ce':
            from ..kernel.e047.fused_head import FusedHeadLoss
            weight = self.head.weight
            bias = None
            if self.sample_size:
                with torch.no_grad():
                    counts = torch.bincount(targets, minlength=weight.size(0))
                    self.token_counts.add_(counts)
                    required = counts.bool()
                    if aux_ids is not None:
                        required[aux_ids.flatten()] = True
                    if copy_ids is not None:
                        required[copy_ids.flatten()] = True
                    required[self.token_counts.topk(2048).indices] = True
                    count = int(required.sum())
                    size = self.sample_size
                    if count + 256 < size < weight.size(0):
                        scores = torch.rand_like(self.token_counts) + required.float()*2
                        ids = scores.topk(size, sorted=False).indices
                        lookup = torch.empty_like(counts)
                        lookup[ids] = torch.arange(size, device=ids.device)
                        targets = lookup[targets]
                        if aux_ids is not None:
                            aux_ids = lookup[aux_ids]
                        if copy_ids is not None:
                            copy_ids = lookup[copy_ids]
                        correction = math.log((weight.size(0)-count)/(size-count))
                        bias = (~required[ids]).to(torch.float32)*correction
                if bias is not None:
                    weight = weight.index_select(0, ids)
            primary = [] if aux_ids is not None else None
            loss = FusedHeadLoss.apply(hidden, weight, targets, self.chunk, bias, copy_ids, bonuses,
                                       self.logit_cap, aux_ids, aux_mix, primary, self.block_scale_head) / targets.numel()
            self.primary_loss = torch.stack(primary).sum()/targets.numel() if primary else None
            return loss
        prepared = self.prepare_head()
        parts = []
        if self.fast_eval_ce and not self.training and hidden.is_cuda:
            from ..kernel.e047.fused_head import eval_ce
            for i in range(0,hidden.shape[0],self.chunk):
                sl=slice(i,i+self.chunk)
                ids=None if copy_ids is None else copy_ids[sl]
                bump=None if bonuses is None else bonuses[sl]
                parts.append(eval_ce(hidden[sl],prepared[0],targets[sl],self.head.out_features,self.logit_cap,ids,bump))
            return torch.stack(parts).sum()/targets.numel()
        if bonuses is not None:
            for i in range(0, hidden.size(0), self.chunk):
                sl = slice(i, i+self.chunk)
                logits = self.project(hidden[sl], prepared)
                logits.scatter_add_(1, copy_ids[sl], bonuses[sl].to(logits.dtype))
                parts.append(F.cross_entropy(logits.float(), targets[sl], reduction='sum'))
            return torch.stack(parts).sum() / targets.numel()
        for hs, ys in zip(hidden.split(self.chunk), targets.split(self.chunk)):
            loss = checkpoint(self._ce, hs, ys, prepared, use_reentrant=False) if self.training else self._ce(hs, ys, prepared)
            parts.append(loss)
        return torch.stack(parts).sum() / targets.numel()
