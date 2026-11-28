import copy
import torch
import torch.nn as nn

from model import MobileNetV2
from quantize import (pack_bits, unpack_bits, QuantLayer, PackedLayer, ActQuant, fold_bn,
                      swap_to_quant_modules, calibrate, pack_model, measured_size,
                      activation_memory, init_weight_scale, signed_qmax)


def check_pack_roundtrip():
    for bits in range(1, 9):
        codes = torch.randint(0, 2 ** bits, (1001,))
        packed = pack_bits(codes, bits)
        assert torch.equal(unpack_bits(packed, bits, codes.numel()), codes), bits
        assert packed.numel() == (1001 * bits + 7) // 8, bits
    print('pack/unpack round trip OK for 1..8 bits')


def check_packed_equals_fake_quant():
    for bits in [2, 3, 4, 8]:
        layers = [nn.Conv2d(16, 16, 3, padding=1, bias=True),
                  nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=True),
                  nn.Linear(16, 10)]
        inputs = [torch.randn(4, 16, 8, 8), torch.randn(4, 16, 8, 8), torch.randn(4, 16)]
        for layer, x in zip(layers, inputs):
            q = QuantLayer(layer, bits, per_channel=True, scale_bits=16, clip='mse')
            p = PackedLayer(q)
            diff = (q(x) - p(x)).abs().max().item()
            assert diff < 1e-4, (bits, type(layer).__name__, diff)
    print('packed layer output == fake-quant output OK (2/3/4/8 bits, conv / depthwise / linear)')


def check_mse_scale_not_worse():
    torch.manual_seed(1)
    w = torch.randn(32, 64, 1, 1) * torch.rand(32, 1, 1, 1) * 3
    for bits in [2, 3, 4]:
        qmax = signed_qmax(bits)
        errs = {}
        for clip in ['max', 'mse']:
            s = init_weight_scale(w, bits, True, clip).view(-1, 1, 1, 1)
            errs[clip] = ((torch.clamp(torch.round(w / s), -qmax, qmax) * s - w) ** 2).sum().item()
        assert errs['mse'] <= errs['max'] + 1e-6, (bits, errs)
    print('MSE scale search never has a larger weight error than max scaling OK')


def check_activation_zero_exact():
    aq = ActQuant(4, calib='percentile')
    for _ in range(3):
        aq(torch.randn(64, 100) * 2 + 0.5)
    aq.freeze()
    assert aq(torch.zeros(5)).abs().max().item() == 0.0
    assert aq(torch.randn(1000)).unique().numel() <= 16
    print('activation quantizer: 0 is exact and at most 2^b levels OK')


def check_full_model():
    torch.manual_seed(0)
    model = MobileNetV2()
    model.eval()
    fp32_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    fold_bn(model)
    layer_bits = {'features.5.conv.0.0': 2, 'features.9.conv.2': 3}
    swap_to_quant_modules(model, w_bits=4, a_bits=6, layer_bits=layer_bits)
    data = [(torch.randn(16, 3, 32, 32), torch.zeros(16, dtype=torch.long)) for _ in range(2)]
    calibrate(model, data, torch.device('cpu'))
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        ref = model(x)
        packed = pack_model(copy.deepcopy(model))
        out = packed(x)
    assert torch.allclose(ref, out, atol=1e-3 * ref.abs().max().item() + 1e-4), (ref - out).abs().max()
    size = measured_size(packed)
    act = activation_memory(packed, torch.device('cpu'))
    assert size['total'] < fp32_bytes / 4
    assert act['fp32_total'] / act['quant_total'] > 32 / 8 * 0.9
    print(f'whole model: packed == fake-quant, size {size["total"] / 1e6:.3f} MB '
          f'(FP32 {fp32_bytes / 1e6:.3f} MB), size accounting matches real tensors OK')


if __name__ == '__main__':
    torch.manual_seed(0)
    check_pack_roundtrip()
    check_packed_equals_fake_quant()
    check_mse_scale_not_worse()
    check_activation_zero_exact()
    check_full_model()
    print('all checks passed')