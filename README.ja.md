# 3DGS Training Pipeline — Rust / wgpu

[English](README.md) | **日本語**

Rustとwgpuで実装した、**デスクトップ向けの 3DGS 学習パイプライン**です。

CUDA や PyTorch などに依存せず、描画・損失計算・勾配計算・パラメータ更新を GPU 上で行います。

COLMAP で復元済みのカメラ情報・疎な3D点群と撮影画像を入力とし、学習済みの Gaussian を PLY ファイルに出力します。

GUI で学習を操作する Editor と、PLY ファイルを表示する Viewer も含まれます。

本プロジェクトは[Kerblらの3DGS研究（2023）](https://doi.org/10.1145/3592433)に基づく実装であり、原著者による公式実装ではありません。

<table>
  <tr>
    <td>
      <img src="./docs/wgpu-3d-gaussian-demo.gif" width="640" alt="3DGS demo">
    </td>
  </tr>
</table>

## 主な機能

- COLMAP データからの Gaussian の初期化
- 微分可能な GPU Renderer による描画と勾配計算
- L1・D-SSIM 損失、Adam、Adaptive Density Control による学習
- Subgroup や Workgroup Memory を活用した GPU 処理の最適化
- 学習画像のストリーミング読み込みと CPU・GPU キャッシュによる省メモリ化
- CLI・GUI による学習パラメータの設定
- Editor による学習操作、自由視点プレビュー、正解画像との比較、学習状況の可視化
- 学習済み Gaussian の PLY 出力
- デスクトップ Viewer による PLY の表示

## 動作環境・現状の対応範囲

- **Desktop専用**。Web版・モバイル版は提供していません。主な検証環境はApple Silicon搭載macOSです。
- **Rust edition 2024**に対応するRustツールチェーンとCargo。（Rust / Cargo 1.97.1 で動作確認済み）
- wgpuから[`SUBGROUP`機能](https://docs.rs/wgpu/latest/wgpu/struct.Features.html#associatedconstant.SUBGROUP)を利用できるGPUとドライバー。学習CLI・Editor・Viewerで必要です。
- 後述の形式で作成済みのCOLMAPデータセット。本アプリ内ではCOLMAPによるSfM復元や画像の歪み補正を実行しません。
- グラフィックスAPI基盤は**wgpu 30**です。学習・描画にCUDAやPyTorchは必要ありません。
- 色の学習は SH の DC 成分のみに対応しており、視線方向に依存する色の学習には対応していません。

### グラフィックスバックエンド

| OS | バックエンド |
|---|---|
| macOS | Metal |
| Windows | DirectX 12 |

### Windows 環境でのセットアップ

[DXC（DirectX Shader Compiler）](https://github.com/microsoft/DirectXShaderCompiler/releases) をダウンロードし、`dxc.exe` と関連 DLL が含まれるディレクトリを環境変数 `Path` に追加してください。

以下のコマンドで設定を確認できます。

```powershell
where.exe dxc.exe
where.exe dxcompiler.dll
dxc --version
```

## 入力データ

次の構成のCOLMAPシーンディレクトリを指定します。

```text
scene/
├── images/
│   ├── image_001.jpg
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

- 現在の学習ローダーが対応するカメラモデルは `PINHOLE` と `SIMPLE_PINHOLE` です。COLMAPでデータを準備する際は、歪み補正済み画像と、それに対応するPinholeカメラモデルを使用してください。
- 画像サイズはカメラ情報と一致する必要があり、使用する学習画像同士のサイズも統一する必要があります。
- `--max-views`を指定すると使用View数を制限できます。省略時はすべて読み込みます。
- `sparse/0`以下には、テキスト形式（`.txt`）ではなく**バイナリ形式のCOLMAPモデル**が必要です。

## ビルド

リポジトリ直下で実行します。

```bash
cargo build --release -p train -p viewer -p editor
```

## Editorで学習する

Rust / wgpu / egui で構成されたデスクトップエディタです。

GUIから学習設定・学習操作・プレビュー・PLY保存を行うことができます。

```bash
cargo run --release -p editor
```

1. **COLMAP directory**に、上記の構成で準備したシーンディレクトリを入力します。
2. 学習設定と**Output PLY**の保存先を確認します。
3. **Start new**で学習を開始します。

### 設定

CLIと同様に、学習ステップ数・学習率・D-SSIMの重み・Adaptive Density Controlの各設定を変更できます。

| 設定 | 既定値 | 内容 |
|---|---:|---|
| CPU image cache (images) | 4 | CPU側の学習画像キャッシュ数 |
| GPU training cache (images) | 2 | GPU側の学習画像キャッシュ数 |
| Resolution scale | 1.0 | 学習画像の解像度倍率 |
| Disable debug readback (including loss) | OFF | 毎ステップのLossのGPU Readbackを省略 |
| Seed | 42 | 乱数シード |
| Limit training views | OFF | 使用する学習View数の制限 |
| Output PLY | `trained.ply` | PLYファイルの保存先 |
| Auto-save on completion (next run) | ON | 学習完了時にPLYを自動保存 |

学習設定は学習開始前に変更してください。学習中・一時停止中は変更できません。
自動保存の設定と保存先は学習開始時に確定します。

また、保存先に同名のファイルが存在する場合は上書きします。

### 学習操作

| 操作 | 内容 |
|---|---|
| Start new | 新しい学習を開始 |
| Pause / Resume | モデル・Optimizer・乱数状態を保持して学習を一時停止／再開 |
| Stop | 学習を停止。モデルを保持し、プレビューと保存を継続可能 |
| Save PLY | 現在のモデルを指定したPLYファイルへ保存 |

PLYには学習済みGaussianのパラメータのみが保存されます。Optimizerなどの学習状態は保存されないため、PLYから学習を再開することはできません。

### ビューワ

学習中のGaussianをリアルタイムに確認できます。

| 操作・設定 | 内容 |
|---|---|
| Camera | 表示する学習カメラを選択 |
| Render / GT / Difference | 描画画像・正解画像・RGB絶対差を表示 |
| Free view | 自由視点からGaussianを描画 |
| Reset to selected camera | 選択した学習カメラの位置・向きに戻す |
| Refresh | プレビューを手動更新 |
| Steps/frame | 1フレームあたりの最大学習ステップ数 |
| Preview width | プレビュー画像の幅 |
| Preview interval | プレビューの更新ステップ間隔 |
| Gain | Difference表示における差分の強調倍率 |

Free viewでのカメラ操作は以下の通りです。

- ドラッグ：回転
- Shift＋ドラッグまたは右ドラッグ：パン
- スクロール：ズーム

GT / Differenceは学習カメラからの表示時に利用できます。

Preview widthはプレビューの解像度のみを変更します。学習画像の解像度を変更する場合は、設定のResolution scaleを使用してください。

### Training Monitor

学習中の以下の情報を確認できます。

- 学習ステップ数・進捗率
- 学習処理時間
- 現在の学習率
- Lossの推移
- Gaussian数の推移
- 平均学習Steps/sの推移
- Densification・Opacity Resetのイベント
- 追跡可能なGPUメモリ使用量の内訳
- CPU側の学習画像キャッシュの状態

History sampling intervalで学習履歴の記録間隔を変更できます。

Disable debug readbackを有効にした場合、Lossの値とグラフは表示されません。

なお、GPUメモリの表示はアプリケーションが追跡しているGPUリソースのサイズであり、実際のVRAM使用量全体を示すものではありません。

## CLIで3DGSを学習する

以下の`./data/scene`は**入力データ配置例**です。実際に準備したCOLMAPシーンのディレクトリに置き換えてください。

```bash
cargo run --release -p train --bin train_colmap -- ./data/scene ./output/scene
```

学習ステップ数、ログ間隔、使用View数を変更する例です。

```bash
cargo run --release -p train --bin train_colmap -- ./data/scene ./output/scene --steps 5000 --log-interval 50 --max-views 20 --seed 42
```

使用できる全オプションと現在の既定値を確認できます。

```bash
cargo run --release -p train --bin train_colmap -- --help
```

### CLIオプション

#### 学習・実行設定

| オプション | 既定値 | 説明 |
|---|---:|---|
| `--steps` | `30000` | 学習ステップ数 |
| `--log-interval` | `100` | ログ出力間隔（最終ステップは必ず出力） |
| `--seed` | `42` | 乱数Seed（10進数または`0x`付き16進数） |
| `--max-views` | 全件 | 使用するCOLMAPのView数の上限 |
| `--resolution-scale` | `1.0` | 学習画像の解像度倍率 |
| `--cpu-cache-images` | `4` | CPU側の学習画像キャッシュ数 |
| `--gpu-cache-images` | `2` | GPU側の学習画像キャッシュ数 |
| `--no-debug-readback` | 無効 | 毎ステップのLossのGPU Readbackを省略 |
| `--dssim-weight` | `0.2` | LossにおけるD-SSIMの重み |

#### 学習率

| オプション | 既定値 | 説明 |
|---|---:|---|
| `--color-lr` | `0.0025` | SHのDC成分の学習率 |
| `--opacity-lr` | `0.05` | 不透明度の学習率 |
| `--position-lr` | `0.00016` | 位置の初期学習率 |
| `--position-lr-final` | `0.0000016` | 位置の最終学習率 |
| `--position-lr-steps` | `30000` | 位置学習率の減衰期間 |
| `--scale-lr` | `0.005` | スケールの学習率 |
| `--rotation-lr` | `0.001` | 回転の学習率 |

**注意：** `--steps`と`--position-lr-steps`は独立した設定です。学習ステップ数を変更しても、位置学習率の減衰期間は自動では変更されません。

#### Adaptive Density Control

| オプション | 既定値 | 説明 |
|---|---:|---|
| `--densify-from` | `500` | Densificationの開始境界（このStepを含まない） |
| `--densify-until` | `15000` | DensificationとOpacity Resetの終了境界（このStepを含まない） |
| `--densify-interval` | `100` | Densification間隔（`0`で無効化） |
| `--opacity-reset-interval` | `3000` | Opacity Reset間隔（`0`で無効化） |
| `--gradient-threshold` | `0.0002` | Densificationの勾配しきい値 |
| `--percent-dense` | `0.01` | CloneとSplitの判定に使用する、シーンサイズに対する比率 |
| `--min-opacity` | `0.005` | Pruningの不透明度しきい値 |
| `--split-count` | `2` | Splitで生成する子Gaussian数 |
| `--opacity-reset-max` | `0.01` | Opacity Reset時の不透明度の上限 |

詳細と既定値は`--help`でも確認できます。

### 出力ファイル

指定した出力ディレクトリは自動作成され、次のファイルが保存されます。

```text
output/scene/
├── before.png   # 学習前：最初の学習Viewの描画
├── after.png    # 学習後：同じViewの描画
└── trained.ply  # 学習済み3D Gaussian（binary little-endian PLY）
```

PLYは**ポリゴンメッシュではなく、3D Gaussianの集合**です。

ターミナルにはLoss、Gaussian数、Densificationイベント、経過時間などが表示されます。`--no-debug-readback` を指定した場合は、Lossの値は出力されません。

現状のCLIには、中間Checkpointの保存・再開や、メッシュの自動出力はありません。

### 学習速度・メモリ使用量の調整

`--resolution-scale`で学習画像の解像度を変更できます。カメラの内部パラメータも解像度に合わせて補正されます。

`--cpu-cache-images`、`--gpu-cache-images`で、CPU・GPU側にキャッシュする学習画像数を調整できます。

また、`--no-debug-readback`を指定することで、毎ステップのLossのGPU Readbackと、それに伴う同期を省略できます。ただし、Lossのログは出力されなくなります。

```bash
cargo run --release -p train --bin train_colmap -- ./data/scene ./output/scene --resolution-scale 0.5 --cpu-cache-images 4 --gpu-cache-images 2 --no-debug-readback
```

この例では、学習画像の幅と高さをそれぞれ1/2にして学習します。

## Viewerで表示する

```bash
cargo run --release -p viewer -- ./output/scene/trained.ply
```

3DGS PLYを読み込み、表示します。カメラ操作はEditorのFree viewと同じです。

- ドラッグ：回転
- Shift＋ドラッグまたは右ドラッグ：パン
- スクロール：ズーム

## リポジトリ構成

```text
apps/
├── editor/      # egui製の学習Editor
├── train/       # 学習CLI・設定
└── viewer/      # Desktop用PLY Viewer
crates/
├── engine/      # wgpu・アプリ共通基盤
├── splat/       # Gaussian、Camera、PLY/COLMAPのI/O
├── dataset/     # COLMAP学習シーンの読み込み
└── backend/     # GPU描画、Optimizer、Densification、Training
```

## 謝辞

[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)の基礎研究を発表した**Bernhard Kerbl、Georgios Kopanas、Thomas Leimkühler、George Drettakis**の各氏に感謝します。

- [原著論文（ACM Transactions on Graphics、2023）](https://doi.org/10.1145/3592433)
- [原著者による公式実装](https://github.com/graphdeco-inria/gaussian-splatting)

また、GPU Radix SortのWGSL実装は、Mirco Werner氏の[VkRadixSort](https://github.com/MircoWerner/VkRadixSort)（MIT License）を参考に移植・改変しています。著作権・ライセンス表示は該当Shaderに保持しています。

学術発表での引用には原著論文をご利用ください。BibTeXは[公式リポジトリ](https://github.com/graphdeco-inria/gaussian-splatting#bibtex)に掲載されています。

## ライセンス

本プロジェクトの独自実装部分は **MIT License** で公開しています。

詳細は [LICENSE](LICENSE) を参照してください。

第三者のソースコードやデータセットには、それぞれのライセンス・利用条件が適用されます。
