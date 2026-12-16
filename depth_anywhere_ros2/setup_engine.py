#!/usr/bin/env python3
"""infer_multi 用の TensorRT エンジンを準備するコマンド。

ONNX への変換と trtexec によるエンジン作成をまとめて行う。使えるエンジンが既にあれば
何もしない。エンジンは GPU と TensorRT の版に固有なので、ノードを動かす環境で実行すること。

    ros2 run depth_anywhere_ros2 setup_engine --model EG360 \
        --output /home/tkg/eg360_384x768_b2_fp16.engine

- --output には launch の trt_engine_path と同じパスを渡す。コンテナで使う場合は、
  コンテナを消しても残る場所（マウントしたディレクトリ）にすること。
- ONNX はエンジンと同じディレクトリに残す。次回以降はそれを使うのでネットワーク不要。
  別の PC で変換した ONNX を同じ名前で置いておいてもよい。
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
from importlib import metadata

# モデルごとの既定解像度 (height, width)
DEFAULT_SIZE = {'EG360': (384, 768), 'UniFuse': (256, 512)}

EG360_URL = 'https://github.com/denyingmxd/EG360'
EG360_COMMIT = 'eea6ab5206e93a35c1cb79887a9568194a5f5897'  # 動作確認済みの版
CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'depth_anywhere_ros2')

# numpy 2 だと NumPy 1.x でビルドした OpenCV が読めなくなる
EXPORT_PACKAGES = ['numpy<2', 'onnx', 'onnxruntime']
MIN_TORCH = (2, 5)  # エクスポートスクリプトが使う API の都合


class SetupError(RuntimeError):
    """利用者に対処を伝えて終了するためのエラー。"""


def base_name(model, height, width, batch):
    """ONNX とエンジンに共通するファイル名の幹。"""
    return f'{model.lower()}_{height}x{width}_b{batch}'


def setup_command(model, height, width, batch, engine_path):
    """エンジンを用意するためのコマンド文字列（エラーメッセージ用）。"""
    return (f'ros2 run depth_anywhere_ros2 setup_engine --model {model} '
            f'--height {height} --width {width} --batch {batch} '
            f'--output {shlex.quote(engine_path)}')


def run(cmd, **kwargs):
    """コマンドを表示して実行する。失敗したら SetupError。"""
    print('+ ' + ' '.join(shlex.quote(c) for c in cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, **kwargs)
    except FileNotFoundError:
        raise SetupError(f'コマンドが見つからない: {cmd[0]}') from None
    except subprocess.CalledProcessError as e:
        raise SetupError(f'コマンドが失敗した (終了コード {e.returncode}): {cmd[0]}') from None


def sha256(path):
    """ファイルの SHA-256。"""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensorrt_version():
    """ノードが使う TensorRT の版。"""
    try:
        import tensorrt
    except ImportError:
        raise SetupError('Python の tensorrt を読み込めない。'
                         'ノードを動かす環境（Jetson 実機）で実行すること') from None
    return tensorrt.__version__


def stale_reason(engine_path, onnx_path, expected):
    """エンジンを作り直す理由を返す。そのまま使えるなら None。"""
    if not os.path.isfile(engine_path):
        return 'エンジンがない'
    try:
        with open(engine_path + '.json', encoding='utf-8') as f:
            record = json.load(f)
    except (OSError, ValueError):
        return '作成時の記録がない'
    for key, value in expected.items():
        if record.get(key) != value:
            return f'{key} が変わった ({record.get(key)} → {value})'
    if os.path.isfile(onnx_path) and record.get('onnx_sha256') != sha256(onnx_path):
        return 'ONNX が更新された'
    return None


def fetch_eg360():
    """EG360 を動作確認済みの版で取得し、そのパスを返す。"""
    repo = os.path.join(CACHE_DIR, 'EG360')
    if not os.path.isdir(os.path.join(repo, '.git')):
        os.makedirs(CACHE_DIR, exist_ok=True)
        run(['git', 'clone', EG360_URL, repo])
    run(['git', '-C', repo, 'checkout', '--quiet', EG360_COMMIT])
    return repo


def export_onnx(model, height, width, batch, onnx_path):
    """PyTorch モデルを ONNX に変換する。"""
    from ament_index_python.packages import get_package_share_directory

    try:
        torch_version = metadata.version('torch')
    except metadata.PackageNotFoundError:
        raise SetupError('PyTorch がない') from None
    if tuple(int(v) for v in torch_version.split('.')[:2]) < MIN_TORCH:
        raise SetupError(f'PyTorch {torch_version} では変換できない（2.5 以降が必要）')

    share = get_package_share_directory('depth_anywhere_ros2')
    if model == 'EG360':
        cmd = [os.path.join(share, 'scripts', 'export_eg360_onnx.py'),
               '--eg360-repo', fetch_eg360()]
    else:
        cmd = [os.path.join(share, 'scripts', 'export_unifuse_onnx.py'),
               '--ckpt', os.path.join(share, 'ckpt', 'UniFuse_SpatialAudioGen.pth')]

    with tempfile.TemporaryDirectory(prefix='setup_engine_') as tmp:
        env = dict(os.environ)
        if any(importlib.util.find_spec(m) is None for m in ('onnx', 'onnxruntime')):
            # 普段の環境を変えないよう、一時ディレクトリに入れて変換時だけ参照する
            libs = os.path.join(tmp, 'libs')
            run([sys.executable, '-m', 'pip', 'install', '--quiet', '--target', libs,
                 *EXPORT_PACKAGES])
            env['PYTHONPATH'] = os.pathsep.join(
                p for p in (libs, env.get('PYTHONPATH')) if p)
        part = onnx_path + '.part'
        run([sys.executable, *cmd, '--height', str(height), '--width', str(width),
             '--batch', str(batch), '-o', part], env=env)
        os.replace(part, onnx_path)


def build_engine(trtexec, onnx_path, engine_path, record):
    """エンジンを作る。途中で失敗しても既存のエンジンは壊さない。"""
    part = engine_path + '.part'
    run([trtexec, f'--onnx={onnx_path}', f'--saveEngine={part}', '--fp16'])
    if not os.path.isfile(part):
        raise SetupError('trtexec は終了したがエンジンが作られていない')
    # 記録は最後に書く。途中で止まった場合は「記録なし」となり次回作り直される
    record_path = engine_path + '.json'
    if os.path.exists(record_path):
        os.remove(record_path)
    os.replace(part, engine_path)
    with open(record_path, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)


def parse_args(argv=None):
    """コマンドライン引数を解釈し、省略値を埋める。"""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=sorted(DEFAULT_SIZE), default='EG360')
    ap.add_argument('--height', type=int, help='既定は EG360: 384, UniFuse: 256')
    ap.add_argument('--width', type=int, help='既定は height の 2 倍')
    ap.add_argument('--batch', type=int, default=2, help='カメラ台数')
    ap.add_argument('--output', help='エンジンのパス。既定はホームディレクトリ直下')
    ap.add_argument('--trtexec', default='/usr/src/tensorrt/bin/trtexec')
    ap.add_argument('--force', action='store_true', help='ONNX から作り直す')
    args = ap.parse_args(argv)
    args.height = args.height or DEFAULT_SIZE[args.model][0]
    args.width = args.width or args.height * 2
    name = base_name(args.model, args.height, args.width, args.batch)
    args.output = os.path.abspath(os.path.expanduser(args.output or f'~/{name}_fp16.engine'))
    args.onnx = os.path.join(os.path.dirname(args.output), name + '.onnx')
    return args


def prepare(args):
    """必要なものだけを作る。"""
    expected = {'model': args.model, 'height': args.height, 'width': args.width,
                'batch': args.batch, 'tensorrt': tensorrt_version()}
    reason = '--force 指定' if args.force else stale_reason(args.output, args.onnx, expected)
    if reason is None:
        print(f'使えるエンジンがある: {args.output}')
        return
    print(f'エンジンを作成する（理由: {reason}）')
    if not os.path.isfile(args.trtexec):
        raise SetupError(f'trtexec がない: {args.trtexec}（--trtexec で指定できる）')
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    if os.path.isfile(args.onnx) and not args.force:
        print(f'既存の ONNX を使う: {args.onnx}')
    else:
        try:
            export_onnx(args.model, args.height, args.width, args.batch, args.onnx)
        except SetupError as e:
            raise SetupError(
                f'ONNX への変換に失敗: {e}\n'
                f'この環境で変換できない場合は、別の PC で scripts/export_*_onnx.py を使って'
                f'変換し、次の場所に置いて再実行すること:\n  {args.onnx}') from None

    print('エンジンを作成中（数分かかる）')
    build_engine(args.trtexec, args.onnx, args.output,
                 {**expected, 'onnx_sha256': sha256(args.onnx)})
    print(f'完了: {args.output}\nlaunch の trt_engine_path にこのパスを指定すること')


def main():
    """エントリポイント。"""
    try:
        prepare(parse_args())
    except SetupError as e:
        print(f'エラー: {e}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
