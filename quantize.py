import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import InvertedResidual


def round_ste(x):
    return (x.round() - x).detach() + x


def grad_scale(x, g):
    return (x - x * g).detach() + x * g


def storable_scale(s, scale_bits=16):
    if scale_bits == 16:
        s = s.abs().clamp_min(2.0 ** -24)
        return s + (s.half().float() - s).detach()
    return s.abs().clamp_min(1e-12)


def signed_qmax(bits):
    return 2 ** (bits - 1) - 1


@torch.no_grad()
def init_weight_scale(w, bits, per_channel=True, clip='mse', grid=100):
    qmax = signed_qmax(bits)
    wf = w.detach().float()
    flat = wf.reshape(wf.shape[0], -1) if per_channel else wf.reshape(1, -1)
    amax = flat.abs().amax(dim=1).clamp_min(1e-12)
    best_s = amax / qmax
    if clip == 'max':
        return best_s
    best_err = torch.full_like(amax, float('inf'))
    for ratio in torch.linspace(1.0, 0.1, grid).tolist():
        s = amax * ratio / qmax
        q = torch.clamp(torch.round(flat / s[:, None]), -qmax, qmax) * s[:, None]
        err = (q - flat).pow(2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s, best_s)
    return best_s


def fake_quant_weight_ptq(w, bits, per_channel=True, scale_bits=16, clip='mse'):
    qmax = signed_qmax(bits)
    s = storable_scale(init_weight_scale(w, bits, per_channel, clip), scale_bits)
    s = s.view(-1, *([1] * (w.dim() - 1)))
    return torch.clamp(torch.round(w / s), -qmax, qmax) * s


class QuantLayer(nn.Module):

    def __init__(self, layer, bits=8, per_channel=True, scale_bits=16, clip='mse'):
        super().__init__()
        assert bits >= 32 or 2 <= bits <= 8, f'weight bits must be 2..8 (or 32), got {bits}'
        self.layer = layer
        self.bits = bits
        self.per_channel = per_channel
        self.scale_bits = scale_bits
        if bits < 32:
            self.scale = nn.Parameter(init_weight_scale(layer.weight.data, bits, per_channel, clip))

    def stored_scale(self):
        return storable_scale(self.scale, self.scale_bits)

    def quant_weight(self):
        w = self.layer.weight
        qmax = signed_qmax(self.bits)
        s = self.stored_scale()
        if torch.is_grad_enabled() and self.scale.requires_grad:
            n = (w[0].numel() if self.per_channel else w.numel())
            s = grad_scale(s, 1.0 / math.sqrt(n * qmax))
        s = s.view(-1, *([1] * (w.dim() - 1)))
        return round_ste(torch.clamp(w / s, -qmax, qmax)) * s

    def forward(self, x):
        w, b = self.layer.weight, self.layer.bias
        if self.bits < 32:
            w = self.quant_weight()
            if b is not None:
                b = b.half().float()
        if isinstance(self.layer, nn.Conv2d):
            c = self.layer
            return F.conv2d(x, w, b, c.stride, c.padding, c.dilation, c.groups)
        return F.linear(x, w, b)


class ActQuant(nn.Module):
    def __init__(self, bits=8, calib='percentile', percentile=99.99):
        super().__init__()
        self.bits = bits
        self.calib = calib
        self.percentile = percentile
        self.mode = 'observe'
        self._lo, self._hi = [], []
        self.register_buffer('scale', torch.tensor(1.0))
        self.register_buffer('zero_point', torch.tensor(0.0))

    @property
    def levels(self):
        return 2 ** self.bits - 1

    @torch.no_grad()
    def _observe(self, x):
        x = x.detach().flatten().float()
        if self.calib == 'minmax':
            lo, hi = x.min().item(), x.max().item()
        else:
            if x.numel() > 200000:
                x = x[torch.randint(0, x.numel(), (200000,), device=x.device)]
            p = self.percentile / 100.0
            q = torch.quantile(x, torch.tensor([1.0 - p, p], device=x.device))
            lo, hi = q[0].item(), q[1].item()
        self._lo.append(lo)
        self._hi.append(hi)

    def freeze(self):
        if self._lo:
            if self.calib == 'minmax':
                lo, hi = min(self._lo), max(self._hi)
            else:                                   # average per-batch percentiles
                lo, hi = sum(self._lo) / len(self._lo), sum(self._hi) / len(self._hi)
            lo, hi = min(lo, 0.0), max(hi, 0.0)
            scale = torch.tensor(max((hi - lo) / self.levels, 1e-4)).half().float()   # FP16
            zp = torch.round(-lo / scale).clamp(0, self.levels)
            self.scale.fill_(scale.item())
            self.zero_point.fill_(zp.item())
        self._lo, self._hi = [], []
        self.mode = 'quant'

    def forward(self, x):
        if self.bits >= 32:
            return x
        if self.mode == 'observe':
            self._observe(x)
            return x
        s, zp = self.scale.float(), self.zero_point.float()
        q = torch.clamp(round_ste(x / s) + zp, 0, self.levels)
        return (q - zp) * s



# BatchNorm folding
@torch.no_grad()
def fold_conv_bn(conv, bn):
    std = torch.sqrt(bn.running_var + bn.eps)
    factor = bn.weight / std
    conv.weight.data = conv.weight.data * factor.view(-1, 1, 1, 1)

    old_bias = conv.bias.data if conv.bias is not None else torch.zeros_like(bn.running_mean)
    new_bias = bn.bias + (old_bias - bn.running_mean) * factor
    conv.bias = nn.Parameter(new_bias.clone())


def fold_bn(model):
    sequentials = [m for m in model.modules() if isinstance(m, nn.Sequential)]
    for seq in sequentials:
        for i in range(len(seq) - 1):
            if isinstance(seq[i], nn.Conv2d) and isinstance(seq[i + 1], nn.BatchNorm2d):
                fold_conv_bn(seq[i], seq[i + 1])
                seq[i + 1] = nn.Identity()
    return model



FIRST_LAYER = 'features.0.0'
LAST_LAYER = 'classifier.1'


def is_depthwise(conv):
    return conv.groups > 1 and conv.groups == conv.in_channels


def _swap(module, prefix, cfg):
    for name, child in list(module.named_children()):
        full_name = prefix + name
        if isinstance(child, (nn.Conv2d, nn.Linear)):
            default = cfg['dw_bits'] if isinstance(child, nn.Conv2d) and is_depthwise(child) else cfg['w_bits']
            bits = cfg['layer_bits'].get(full_name, default)
            setattr(module, name, QuantLayer(child, bits, cfg['per_channel'], cfg['scale_bits'], cfg['w_clip']))
        elif isinstance(child, nn.ReLU6):
            setattr(module, name, nn.Sequential(nn.ReLU6(), ActQuant(cfg['a_bits'], cfg['a_calib'])))
        else:
            _swap(child, full_name + '.', cfg)


def swap_to_quant_modules(model, w_bits=8, a_bits=8, dw_bits=None, per_channel=True, scale_bits=16,
                          a_calib='percentile', keep_first_last_8bit=True, w_clip='mse', layer_bits=None):
    layer_bits = dict(layer_bits or {})
    if keep_first_last_8bit:
        for name in (FIRST_LAYER, LAST_LAYER):
            layer_bits[name] = max(8, w_bits)
    cfg = {'w_bits': w_bits, 'a_bits': a_bits, 'dw_bits': dw_bits if dw_bits else w_bits,
           'per_channel': per_channel, 'scale_bits': scale_bits, 'a_calib': a_calib,
           'w_clip': w_clip, 'layer_bits': layer_bits}
    _swap(model, '', cfg)

    # activation quantizers after each projection and each residual sum
    for block in [m for m in model.modules() if isinstance(m, InvertedResidual)]:
        block.conv.append(ActQuant(a_bits, a_calib))
        if block.use_residual:
            block.out_quant = ActQuant(a_bits, a_calib)
    model.input_quant = ActQuant(8, a_calib)
    return model


@torch.no_grad()
def calibrate(model, loader, device):
    act_quants = [m for m in model.modules() if isinstance(m, ActQuant)]
    for aq in act_quants:
        aq.mode = 'observe'
        aq._lo, aq._hi = [], []

    model.eval()
    for x, _ in loader:
        model(x.to(device))

    for aq in act_quants:
        aq.freeze()



# Mixed precision
@torch.no_grad()
def subset_accuracy(model, loader, device, max_batches):
    model.eval()
    correct, total = 0, 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


@torch.no_grad()
def layer_sensitivity(model, loader, device, probe_bits=2, per_channel=True, clip='mse', max_batches=8):

    base = subset_accuracy(model, loader, device, max_batches)
    drops, sizes = {}, {}
    for name, m in model.named_modules():
        if not isinstance(m, (nn.Conv2d, nn.Linear)):
            continue
        original = m.weight.data.clone()
        m.weight.data = fake_quant_weight_ptq(original, probe_bits, per_channel, 16, clip)
        drops[name] = base - subset_accuracy(model, loader, device, max_batches)
        sizes[name] = original.numel()
        m.weight.data = original
        print(f'  sensitivity {name:30s} params {sizes[name]:7d}  drop {drops[name]:6.2f}%')
    return {'base_acc': base, 'probe_bits': probe_bits, 'drops': drops, 'sizes': sizes}


def load_or_compute_sensitivity(path, model, loader, device, **kwargs):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    sens = layer_sensitivity(model, loader, device, **kwargs)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(sens, f, indent=2)
    return sens


def assign_mixed_bits(sens, target_bits, low_bits, high_bits, exclude=()):
    names = [n for n in sens['drops'] if n not in exclude]
    sizes = sens['sizes']
    total = sum(sizes[n] for n in names)
    bits = {n: high_bits for n in names}

    def average_bits():
        return sum(bits[n] * sizes[n] for n in names) / total

    score = {n: max(sens['drops'][n], 0.0) / sizes[n] for n in names}
    for n in sorted(names, key=lambda n: score[n]):
        if average_bits() <= target_bits:
            break
        bits[n] = low_bits
    return bits



# Bit packing
def pack_bits(codes, bits):
    codes = codes.flatten().long()
    bit_pos = torch.arange(bits, device=codes.device)
    bit_matrix = (codes.unsqueeze(1) >> bit_pos) & 1
    flat = bit_matrix.flatten()
    pad = (-flat.numel()) % 8
    flat = torch.cat([flat, flat.new_zeros(pad)])
    byte_pos = torch.arange(8, device=codes.device)
    return (flat.view(-1, 8) << byte_pos).sum(dim=1).to(torch.uint8)


def unpack_bits(packed, bits, n):
    byte_pos = torch.arange(8, device=packed.device)
    flat = ((packed.long().unsqueeze(1) >> byte_pos) & 1).flatten()[: n * bits]
    bit_pos = torch.arange(bits, device=packed.device)
    return (flat.view(n, bits) << bit_pos).sum(dim=1)


class PackedLayer(nn.Module):
    def __init__(self, qlayer):
        super().__init__()
        layer = qlayer.layer
        w = layer.weight.detach()
        self.shape = tuple(w.shape)
        self.numel = w.numel()
        self.bits = qlayer.bits
        self.is_conv = isinstance(layer, nn.Conv2d)
        if self.is_conv:
            self.stride, self.padding = layer.stride, layer.padding
            self.dilation, self.groups = layer.dilation, layer.groups

        qmax = signed_qmax(self.bits)
        scale = qlayer.stored_scale().detach()
        s = scale.view(-1, *([1] * (w.dim() - 1)))
        codes = torch.clamp(torch.round(w / s), -qmax, qmax) + qmax
        dtype = torch.float16 if qlayer.scale_bits == 16 else torch.float32
        self.register_buffer('scale', scale.flatten().to(dtype))
        self.register_buffer('codes', pack_bits(codes, self.bits))
        bias = layer.bias.detach().half() if layer.bias is not None else None
        self.register_buffer('bias', bias)

    def get_weight(self):
        qmax = signed_qmax(self.bits)
        codes = unpack_bits(self.codes, self.bits, self.numel)
        w = (codes.float() - qmax).view(self.shape[0], -1) * self.scale.float().view(-1, 1)
        return w.view(self.shape)

    def forward(self, x):
        w = self.get_weight()
        b = self.bias.float() if self.bias is not None else None
        if self.is_conv:
            return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
        return F.linear(x, w, b)


def _pack(module):
    for name, child in list(module.named_children()):
        if isinstance(child, QuantLayer) and child.bits <= 8:
            setattr(module, name, PackedLayer(child))
        else:
            _pack(child)


@torch.no_grad()
def pack_model(qmodel):
    _pack(qmodel)
    for m in qmodel.modules():
        if isinstance(m, ActQuant):
            m.scale = m.scale.half()
            m.zero_point = m.zero_point.to(torch.uint8)
    return qmodel


def nbytes(t):
    return 0 if t is None else t.numel() * t.element_size()


def fp32_model_bytes(model):
    return sum(nbytes(t) for t in model.state_dict().values())


def fp32_weight_bytes(model):
    return sum(m.weight.numel() * 4 for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))


def average_weight_bits(qmodel):
    layers = [m for m in qmodel.modules() if isinstance(m, (QuantLayer, PackedLayer))]
    numel = lambda m: m.numel if isinstance(m, PackedLayer) else m.layer.weight.numel()
    return sum(m.bits * numel(m) for m in layers) / sum(numel(m) for m in layers)


def measured_size(packed_model):
    s = {'weight_codes': 0, 'weight_scales': 0, 'biases': 0, 'act_qparams': 0,
         'unpacked_fp32': 0, 'metadata': 0}
    for m in packed_model.modules():
        if isinstance(m, PackedLayer):
            s['weight_codes'] += nbytes(m.codes)
            s['weight_scales'] += nbytes(m.scale)
            s['biases'] += nbytes(m.bias)
            s['metadata'] += 1
        elif isinstance(m, QuantLayer):
            s['unpacked_fp32'] += nbytes(m.layer.weight) + nbytes(m.layer.bias)
        elif isinstance(m, ActQuant) and m.bits < 32:
            s['act_qparams'] += nbytes(m.scale) + nbytes(m.zero_point)
            s['metadata'] += 1

    tensor_bytes = sum(nbytes(t) for t in packed_model.state_dict().values())
    counted = sum(v for k, v in s.items() if k != 'metadata')
    assert counted == tensor_bytes, f'size accounting mismatch: {counted} vs {tensor_bytes}'

    s['overhead'] = s['weight_scales'] + s['biases'] + s['act_qparams'] + s['metadata']
    s['total'] = tensor_bytes + s['metadata']
    return s


@torch.no_grad()
def activation_memory(qmodel, device):
    records = []

    def hook(module, inputs, output):
        records.append((output.numel(), module.bits))

    handles = [m.register_forward_hook(hook) for m in qmodel.modules() if isinstance(m, ActQuant)]
    qmodel.eval()
    qmodel(torch.randn(1, 3, 32, 32, device=device))
    for h in handles:
        h.remove()

    fp32 = [n * 4 for n, b in records]
    quant = [(n * b + 7) // 8 + 3 for n, b in records]
    return {'num_tensors': len(records),
            'fp32_total': sum(fp32), 'quant_total': sum(quant),
            'fp32_largest': max(fp32), 'quant_largest': max(quant)}


def print_size_report(fp32_model_b, fp32_weight_b, size, act, avg_bits):
    mb = 1024 * 1024
    weight_b = size['weight_codes'] + size['weight_scales']
    print('=== Compression Summary (measured in-memory bytes) ===')
    print(f'FP32 model size (params + buffers): {fp32_model_b / mb:.3f} MB')
    print(f'Compressed model size:              {size["total"] / mb:.3f} MB')
    print(f'  packed weight codes : {size["weight_codes"] / mb:.3f} MB  (avg {avg_bits:.2f} bits/weight)')
    print(f'  weight scales (FP16): {size["weight_scales"] / 1024:.1f} KB')
    print(f'  biases (FP16)       : {size["biases"] / 1024:.1f} KB')
    print(f'  act scale+zero-point: {size["act_qparams"]} B')
    print(f'  metadata            : {size["metadata"]} B')
    print(f'Model compression ratio:      {fp32_model_b / size["total"]:.2f}x')
    print(f'Weight compression ratio:     {fp32_weight_b / weight_b:.2f}x')
    print(f'Activation memory (1 image):  {act["fp32_total"] / 1024:.1f} KB -> {act["quant_total"] / 1024:.1f} KB '
          f'({act["fp32_total"] / act["quant_total"]:.2f}x)')
    print(f'Largest activation tensor:    {act["fp32_largest"] / 1024:.1f} KB -> {act["quant_largest"] / 1024:.1f} KB')
    print('======================================================')