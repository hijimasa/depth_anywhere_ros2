#!/usr/bin/env python3
"""EG360 を ONNX にエクスポートするツール（TensorRT 化の前段）。

EG360 (https://github.com/denyingmxd/EG360) のコードと重みは同梱していないので、
先に clone しておくこと。動作確認の対象は commit eea6ab5。

ONNX / TensorRT に落としにくい演算（出力サイズが動的な adaptive_avg_pool2d、
unfold、replicate パディング、scaled_dot_product_attention）は、数値的に等価な
基本演算へスクリプト内で置き換える。元のモデルと出力が一致するかは自動検証する。

使い方（onnxruntime があれば ONNX の出力も検証する）:
    # numpy 2 が入ると NumPy 1.x でビルドした OpenCV が読めなくなるので固定する
    pip3 install "numpy<2" onnx onnxruntime
    git clone https://github.com/denyingmxd/EG360 /path/to/EG360
    python3 scripts/export_eg360_onnx.py --eg360-repo /path/to/EG360 --batch 2 \
        --image theta.jpg

Jetson 上で TensorRT エンジンに変換（エンジンは実行する実機で作ること）:
    /usr/src/tensorrt/bin/trtexec --onnx=eg360_512x1024_b2.onnx \
        --saveEngine=eg360_512x1024_b2_fp16.engine --fp16

推論時の入力:
    equi: (B,3,H,W)   ImageNet 正規化済み equirectangular 画像（RGB）。cube 入力は不要
出力:
    depth: (B,1,H,W)  視差 [1/m]。距離 [m] = 1 / depth
                      （名前は infer_multi の TRTBackend に合わせている）
"""
import argparse
import os
import pathlib
import sys
import types
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FP16_MAX = 65504.0


class EG360Export(nn.Module):
    """公開ラッパ EDA360 の後処理（除算とオフセット）だけを付けた推論用モデル。

    EDA360 は入力を 512x1024 に固定しているため、内側のネットワークを直接使う。
    """

    def __init__(self, wrapper):
        super().__init__()
        self.net = wrapper.model
        self.division = wrapper.zipdepth_division
        self.eps = wrapper.output_eps

    def forward(self, equi):
        return self.net(equi) / self.division + self.eps


def load_eg360(repo, ckpt_path):
    sys.path.insert(0, repo)
    from model.eda360 import EDA360

    # チェックポイントには学習時の argparse 引数が入っている。任意コード実行を避けるため
    # weights_only=True のまま、必要な型だけを許可して読む
    with torch.serialization.safe_globals([argparse.Namespace, pathlib.PosixPath]):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    wrapper = EDA360(ckpt["height"], ckpt["width"], ckpt["args"])
    wrapper.load_state_dict(
        {k: v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}, strict=True)
    wrapper.eval()
    wrapper.model.fuse_for_inference()  # RepVGG の分岐を 1 つの 3x3 conv に融合
    return EG360Export(wrapper).eval()


def cross_scale_forward(self, x_high, x_low):
    """MinimalCrossScale: 解像度比は常に 2 なので固定倍率で書ける"""
    low_up = F.interpolate(self.low_to_high(x_low), scale_factor=2.0, mode="nearest")
    high_down = F.avg_pool2d(self.high_to_low(x_high), 2)
    return x_high + low_up * 0.3, x_low + high_down * 0.3


def light_fusion_forward(self, x_high, x_low):
    """UltraLightFusion: 同上"""
    x_low = F.interpolate(x_low, scale_factor=2.0, mode="bilinear", align_corners=False)
    return self.act(self.bn(self.proj_high(x_high) + self.proj_low(x_low)))


def convex_upsample_unfold(self, feat, depth):
    """FastConvexUpsample: unfold を one-hot カーネルの conv に置き換える"""
    b, _, h, w = (int(s) for s in depth.shape)
    s = self.scale
    mask = self.mask_pred(feat).view(b, 9, s * s, h, w)
    mask = F.softmax(mask / self.temperature, dim=1)

    # replicate パディング (1px)
    pad = torch.cat((depth[:, :, :1], depth, depth[:, :, -1:]), dim=2)
    pad = torch.cat((pad[..., :1], pad, pad[..., -1:]), dim=3)
    kernel = torch.eye(9, dtype=depth.dtype, device=depth.device).view(9, 1, 3, 3)
    neighbors = F.conv2d(pad, kernel).view(b, 9, 1, h, w)

    up = (mask * neighbors).sum(1)
    return F.pixel_shuffle(up.view(b, s * s, h, w), s)


def explicit_attention(q, k, v, attn_mask=None, dropout_p=0.0):
    """scaled_dot_product_attention の等価実装（スケールを定数にする）"""
    logits = torch.matmul(q, k.transpose(-2, -1)) * (int(q.shape[-1]) ** -0.5)
    if attn_mask is not None:
        logits = logits + attn_mask
    return torch.matmul(F.softmax(logits, dim=-1), v)


def pad_erp_sliced(x):
    """pad_erp の等価実装。トレース中は shape がテンソルになり torch.roll に渡せないため、
    半周シフトを整数位置のスライスと結合で書く"""
    half = int(x.shape[-1]) // 2  # 幅は偶数なので右シフトと左シフトは同じ

    def roll_half(row):
        return torch.cat((row[..., half:], row[..., :half]), dim=-1)

    padded = torch.cat((roll_half(x[:, :, :1]), x, roll_half(x[:, :, -1:])), dim=-2)
    return torch.cat((padded[..., -1:], padded, padded[..., :1]), dim=-1)


def make_exportable(export_net, height, width):
    """エクスポートしにくいモジュールを等価な実装に差し替える"""
    replaced = {"MinimalCrossScale": 0, "UltraLightFusion": 0,
                "FastConvexUpsample": 0, "SpatialAttentionBlock": 0}
    for m in export_net.modules():
        name = type(m).__name__
        if name not in replaced:
            continue
        replaced[name] += 1
        if name == "MinimalCrossScale":
            m.forward = types.MethodType(cross_scale_forward, m)
        elif name == "UltraLightFusion":
            m.forward = types.MethodType(light_fusion_forward, m)
        elif name == "FastConvexUpsample":
            m._forward_unfold = types.MethodType(convex_upsample_unfold, m)
        else:
            # 球面距離バイアスは解像度が決まれば定数。C3 (1/16) → C4 (1/32) の注意機構
            bias = m.distance_bias((height // 16, width // 16), (height // 32, width // 32),
                                   torch.device("cpu"), torch.float32).detach()
            m.distance_bias = lambda *_args, _bias=bias: _bias
    missing = [k for k, n in replaced.items() if n == 0]
    if missing:
        raise RuntimeError(f"差し替え対象が見つからない: {missing}（EG360 の版が違う可能性）")


def make_input(image_path, batch, height, width):
    if image_path is None:
        torch.manual_seed(0)
        return torch.randn(batch, 3, height, width)
    import cv2
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"画像を読めない: {image_path}")
    rgb = cv2.cvtColor(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_BGR2RGB)
    chw = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(chw)).unsqueeze(0).repeat(batch, 1, 1, 1)


def watch_layernorm(net, peak):
    """LayerNorm 内部の二乗の最大値を記録する（FP16 でのオーバーフロー予測用）"""
    def hook(_module, inputs):
        x = inputs[0]
        peak[0] = max(peak[0], (x - x.mean(-1, keepdim=True)).pow(2).max().item())
    return [m.register_forward_pre_hook(hook)
            for m in net.modules() if isinstance(m, nn.LayerNorm)]


def check_onnx(out_path, equi, ref):
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime が無いため ONNX の出力検証は省略")
        return
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"equi": equi.numpy()})[0]
    diff = np.abs(out - ref.numpy()).max()
    print(f"ONNX Runtime と PyTorch の最大差: {diff:.2e} [1/m]")
    if not diff < 1e-3:
        raise RuntimeError("ONNX の出力検証に失敗")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eg360-repo", required=True, help="clone した EG360 のパス")
    ap.add_argument("--ckpt", default=None,
                    help="既定は <eg360-repo>/checkpoints/eda360.pth")
    ap.add_argument("--height", type=int, default=512,
                    help="学習時解像度は 512x1024。下げると画質が落ちる")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2, help="カメラ台数に合わせる")
    ap.add_argument("--image", default=None,
                    help="検証に使う全方位画像。省略時は乱数で検証する")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    h, w, b = args.height, args.width, args.batch
    if h % 32 or w != 2 * h:
        ap.error("height は 32 の倍数、width は height の 2 倍にすること")
    repo = os.path.abspath(args.eg360_repo)
    ckpt = args.ckpt or os.path.join(repo, "checkpoints", "eda360.pth")
    out_path = args.output or f"eg360_{h}x{w}_b{b}.onnx"

    net = load_eg360(repo, ckpt)
    equi = make_input(args.image, b, h, w)

    with torch.no_grad():
        peak = [0.0]
        hooks = watch_layernorm(net, peak)
        ref = net(equi)
        for hook in hooks:
            hook.remove()

        make_exportable(net, h, w)
        last_fusion = sys.modules["model.last_fusion"]
        with mock.patch.object(F, "scaled_dot_product_attention", explicit_attention), \
                mock.patch.object(last_fusion, "pad_erp", pad_erp_sliced):
            out = net(equi)
            max_diff = (ref - out).abs().max().item()
            print(f"差し替え版とオリジナルの最大差: {max_diff:.2e} [1/m] "
                  f"(出力範囲 {ref.min().item():.3f}〜{ref.max().item():.3f})")
            if not max_diff < 1e-4:
                raise RuntimeError("等価変換の検証に失敗")

            # LayerNormalization 演算子 (opset 17) を避け、基本演算に分解させる
            torch.onnx.export(net, (equi,), out_path,
                              input_names=["equi"], output_names=["depth"],
                              opset_version=16, dynamo=False)

    print(f"LayerNorm 内部の二乗の最大値: {peak[0]:.1f} (FP16 の上限 {FP16_MAX:.0f})")
    if peak[0] > FP16_MAX:
        print("警告: FP16 エンジンではオーバーフローする恐れがある。出力を FP32 と比較すること")
    if args.image is None:
        print("注意: 乱数入力での検証。FP16 の判定には --image で実画像を渡すこと")

    check_onnx(out_path, equi, ref)
    print(f"エクスポート完了: {out_path}")
    print("次のステップ (Jetson 上):")
    print(f"  /usr/src/tensorrt/bin/trtexec --onnx={out_path} "
          f"--saveEngine=eg360_{h}x{w}_b{b}_fp16.engine --fp16")


if __name__ == "__main__":
    main()
