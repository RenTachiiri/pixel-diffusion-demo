# ドット画像の拡散モデルデモ

夏の学校や講義スライドで使うための、小さな拡散モデルのデモです。

32x32 の白黒ドット画像だけを扱うので、GPUなしでも動きます。目的は高品質な画像生成ではなく、次の4点を視覚的に説明することです。

1. 画像にノイズを加えていく前向き拡散過程
2. 学習済みの逆過程による簡単な画像生成
3. 近距離の相関なら局所畳み込みでも再現しやすいこと
4. 遠距離の相関は、局所畳み込みだけだと落ちやすいこと

## まず見るもの

このリポジトリには、生成済みの画像とGIFを同梱します。そのため、GitHub上で `pixel_diffusion_demo.ipynb` を開くだけで、最初から図が表示されます。

主な出力は次の通りです。

- `outputs/forward_diffusion.gif`  
  きれいな画像に少しずつノイズを加える前向き拡散過程
- `outputs/cat_reverse_diffusion.gif`  
  学習済みモデルによる逆拡散過程
- `outputs/cat_generated_samples.png`  
  学習済みモデルから生成した猫顔ドット画像
- `outputs/near_paired_dots_alignment_histogram.png`  
  近距離ペアの高さがどれだけ揃うかを示すヒストグラム
- `outputs/paired_dots_alignment_histogram.png`  
  遠距離ペアの高さがどれだけ揃うかを示すヒストグラム

## 実行方法

通常実行では、同梱された学習済みモデルを読み込みます。つまり、見た人がその場で実行しても、長い学習は走りません。

```powershell
python pixel_diffusion_demo.py
```

学習済みモデルは `checkpoints/` に入っています。実行すると、そのモデルからサンプルを生成し直して `outputs/` を更新します。

## インストール

必要なものは最小限です。

```powershell
python -m pip install torch numpy matplotlib pillow
```

ノートブックを自分のPCで開いて実行したい場合だけ、Jupyterも入れてください。

```powershell
python -m pip install jupyterlab ipykernel
```

## 再学習したい場合

チェックポイントを作り直したい場合だけ、`--train` を付けます。

```powershell
python pixel_diffusion_demo.py --train
```

短い確認だけなら次を使います。

```powershell
python pixel_diffusion_demo.py --train --quick
```

## 近距離と遠距離の比較

まず、近い2点が同じ高さに並ぶデータを作ります。この場合、2点の関係はひとつの局所パターンとして見えます。

```text
近い2点の y 座標が一致する
```

この近距離ペアは、局所畳み込みだけの小さなデノイザでも比較的再現できます。

次に、左側の点と右側の点が必ず同じ高さにあるデータを作ります。

```text
左の点の y 座標 = 右の点の y 座標
```

局所的に見ると、どの画像にも「小さい黒い点」が2つあるだけです。しかし、本当の制約は「離れた2点の高さが一致する」という大域的な相関です。

この遠距離ペアでは、点らしい局所構造は生成できても、左右の高さの一致はかなり弱くなります。これは、

> 見た目がそれっぽいことと、物理的に重要な相関を再現していることは違う

という話につなげるための、おもちゃ模型です。

## ファイル構成

- `pixel_diffusion_demo.ipynb`  
  GitHubで見るためのノートブック。既存の出力画像を表示し、実行時は学習済みモデルを使います。
- `pixel_diffusion_demo.py`  
  データ生成、モデル定義、学習、サンプリング、図の保存を含む本体です。
- `checkpoints/`  
  学習済みモデルを保存します。
- `outputs/`  
  GIFやPNGなどの表示用出力を保存します。
- `make_notebook.py`  
  ノートブックを再生成するためのスクリプトです。
