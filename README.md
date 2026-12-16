# depth_anywhere_ros2

ROS 2 package for monocular depth estimation using Depth-Anywhere. This package provides ROS 2 interfaces for the [Depth-Anywhere](https://github.com/albert100121/Depth-Anywhere).

## Acknowledgment

This package is based on the [Depth-Anywhere](https://github.com/albert100121/Depth-Anywhere). The original implementation and research are credited to the authors of that work.

## Features

- Convert RGB images to depth maps using Depth-Anywhere
- ROS 2 interfaces for easy integration with other robotics components

## Installation

### Prerequisites

- ROS 2 (tested with Humble)
- CUDA-capable GPU (recommended)
- PyTorch
- OpenCV

### Steps

1. Clone this repository to your ROS 2 workspace:
    ```bash
    cd ~/your_ros2_ws/src
    git clone https://github.com/yourusername/depth_anywhere_ros2.git
    ```

2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3. Build the package:
    ```bash
    cd ~/your_ros2_ws
    colcon build --packages-select depth_anywhere_ros2
    ```

4. Source the workspace:
    ```bash
    source ~/your_ros2_ws/install/setup.bash
    ```

## Usage

### Launch the node (single camera)

```bash
ros2 run depth_anywhere_ros2 infer --ros-args -r image:=/image_topic -r points:=/points -p model_name:=UniFuse -p device:=cuda
```

### Launch the node (multi camera / batch inference)

複数カメラを1ノードで batch 推論する場合は `infer_multi` を使う（GPU利用効率が良い）。

```bash
ros2 run depth_anywhere_ros2 infer_multi --ros-args \
    -r image_0:=/theta1_image -r image_1:=/theta2_image \
    -r depth_0:=/theta1_depth -r depth_1:=/theta2_depth
```

### Parameters

- `model_name`: Depth-Anywhere model variant to use (`UniFuse`, `BiFuseV2`, `HoHoNet`, ``)
- `device`: Whether to use acceleration device (default: `cuda`)
- `equi_h` / `equi_w`: モデルの推論解像度。学習時の 512x1024 以外でも動く（256x512 で約4倍高速）
- `publish_depth`: 半径マップ (`sensor_msgs/Image`, 32FC1) を配信する（`tkg_tps_viewer_gl` の depth モード用）
- `publish_pointcloud`: 従来の `sensor_msgs/PointCloud2` を配信する
- `backend` (infer_multi のみ): `pytorch`（デフォルト）または `tensorrt`
- `trt_engine_path` (infer_multi のみ): TensorRT エンジンファイルのパス

### Topics

- **Subscribed**: image (`sensor_msgs/Image`)
- **Published**:
  - points (`sensor_msgs/PointCloud2`)
  - depth (`sensor_msgs/Image`, 32FC1): 各画素の視線方向に掛ける半径 [m]（`scale_factor / モデル出力`）

## TensorRT engine (optional)

`infer_multi` の `backend: tensorrt` を使うには、事前にエンジンを作成しておく。
ノード起動時に自動作成はしない（数分かかり、その間は深度が出ないため）。

**ノードを動かす環境（Jetson 実機）で**次を実行する。エンジンは GPU と TensorRT の版に固有で、
他のマシンで作ったものは使えない。

```bash
ros2 run depth_anywhere_ros2 setup_engine --model EG360 \
    --output /path/to/eg360_384x768_b2_fp16.engine
```

- `--output` には launch の `trt_engine_path` と同じパスを渡す。コンテナで使う場合は、
  コンテナを消しても残る場所（マウントしたディレクトリ）にすること。
- `--model` は `EG360`（既定 384x768）か `UniFuse`（既定 256x512）。解像度は `--height` / `--width`、
  カメラ台数は `--batch`（既定 2）で変える。
- 使えるエンジンがあれば何もしない。モデル・解像度・台数・TensorRT の版・ONNX のどれかが
  変わっていれば作り直す。**JetPack の更新後は再実行すること。** `--force` で ONNX から作り直す。
- ONNX はエンジンと同じディレクトリに残り（例: `eg360_384x768_b2.onnx`）、次回以降はそれを使う。
  ネットワークが必要なのは ONNX を作る初回だけ。
- ONNX 変換に必要なパッケージは一時ディレクトリに入れるので、普段の環境は変わらない。
- Jetson で ONNX に変換できない場合（PyTorch 2.5 以降が必要）は、別の PC で
  `scripts/export_eg360_onnx.py` / `scripts/export_unifuse_onnx.py` を使って変換し、
  上記の名前でエンジンと同じディレクトリに置いてから実行する。

作成したエンジンをノードに渡す:

```bash
ros2 run depth_anywhere_ros2 infer_multi --ros-args \
    -p model_name:=EG360 -p backend:=tensorrt \
    -p trt_engine_path:=/path/to/eg360_384x768_b2_fp16.engine \
    -p equi_h:=384 -p equi_w:=768 -p scale_factor:=1.0
```

エンジンがない場合や、形状がノードのパラメータ（`num_cameras`, `equi_h`, `equi_w`）と合わない場合は、
実行すべき `setup_engine` コマンドを表示して停止する。

### EG360 について (infer_multi のみ)

[EG360](https://github.com/denyingmxd/EG360) は UniFuse より軽い 360° 深度モデル。TensorRT 専用。
コードと重みは同梱せず、`setup_engine` が動作確認済みの版を `~/.cache/depth_anywhere_ros2` に取得する。

- モデル出力は視差 [1/m] なので `scale_factor` は 1.0 を基準にする（UniFuse 用の値は流用しない）。
  ただし距離の絶対値は解像度でも変わるため、ビューワの `depth_scale.auto` などでの較正が前提。
- `input_h` / `input_w` は配信する半径マップの解像度。256x512 のままでもモデルには元画像から
  直接縮小した `equi_h` x `equi_w` の画像が入る。

## License

This project is licensed under the same terms as the original Depth-Anywhere project. Please refer to the original repository for licensing information.

## References

- [Depth-Anywhere](https://github.com/albert100121/Depth-Anywhere): The original implementation this package is based on.