"""setup_engine の作り直し判定とファイルの扱いのテスト（偽の trtexec を使う）。"""
import json
import os
import sys
import types

from depth_anywhere_ros2 import setup_engine as se
import pytest

FAKE_TRTEXEC = """#!/bin/sh
for a in "$@"; do case "$a" in --saveEngine=*) out="${a#--saveEngine=}";; esac; done
echo run >> "$(dirname "$0")/calls"
[ -e "$(dirname "$0")/fail" ] && { echo broken > "$out"; exit 3; }
echo engine > "$out"
"""


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """偽の TensorRT 環境と、ONNX を置いた出力先を用意する。"""
    trt = types.SimpleNamespace(__version__='8.5.2')
    monkeypatch.setitem(sys.modules, 'tensorrt', trt)
    trtexec = tmp_path / 'trtexec'
    trtexec.write_text(FAKE_TRTEXEC)
    trtexec.chmod(0o755)
    out = tmp_path / 'out dir' / 'my.engine'
    out.parent.mkdir()
    onnx = out.parent / 'eg360_384x768_b2.onnx'
    onnx.write_text('onnx')

    def run(*extra):
        se.prepare(se.parse_args(['--trtexec', str(trtexec), '--output', str(out), *extra]))

    def calls():
        path = tmp_path / 'calls'
        return len(path.read_text().split()) if path.exists() else 0

    return types.SimpleNamespace(trt=trt, out=out, onnx=onnx, run=run, calls=calls,
                                 fail=tmp_path / 'fail')


def test_builds_once(setup):
    """初回だけ作り、2回目は何もしない。"""
    setup.run()
    setup.run()
    assert setup.calls() == 1
    assert setup.out.read_text() == 'engine\n'
    assert json.loads((setup.out.parent / 'my.engine.json').read_text())['tensorrt'] == '8.5.2'


def test_rebuilds_on_change(setup):
    """TensorRT の版や ONNX が変わったら作り直す。"""
    setup.run()
    setup.trt.__version__ = '10.3.0'
    setup.run()
    assert setup.calls() == 2
    setup.onnx.write_text('new onnx')
    setup.run()
    assert setup.calls() == 3


def test_existing_engine_without_onnx(setup):
    """ONNX を消しても、エンジンが有効なら作り直さない。"""
    setup.run()
    setup.onnx.unlink()
    setup.run()
    assert setup.calls() == 1


def test_unrecorded_engine_is_rebuilt(setup):
    """記録のないエンジン（手動で作ったもの）は作り直す。"""
    setup.out.write_text('manual')
    setup.run()
    assert setup.out.read_text() == 'engine\n'


def test_failure_keeps_old_engine(setup):
    """作成に失敗しても既存のエンジンは残る。"""
    setup.out.write_text('old')
    setup.fail.touch()
    with pytest.raises(se.SetupError, match='終了コード 3'):
        setup.run()
    assert setup.out.read_text() == 'old'


def test_export_failure_tells_where_to_put_onnx(setup, monkeypatch):
    """変換できないときは ONNX の置き場所を案内する。"""
    setup.onnx.unlink()

    def fail(*_args):
        raise se.SetupError('NG')
    monkeypatch.setattr(se, 'export_onnx', fail)
    with pytest.raises(se.SetupError, match='eg360_384x768_b2.onnx'):
        setup.run()
    assert setup.calls() == 0


def test_setup_command_roundtrip():
    """エラーメッセージのコマンドをそのまま実行できる。"""
    import shlex
    cmd = se.setup_command('UniFuse', 256, 512, 2, '/a b/x.engine')
    args = se.parse_args(shlex.split(cmd)[4:])
    assert (args.model, args.height, args.width, args.batch) == ('UniFuse', 256, 512, 2)
    assert args.output == '/a b/x.engine'
    assert os.path.basename(args.onnx) == 'unifuse_256x512_b2.onnx'
