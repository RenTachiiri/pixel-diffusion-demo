"""Generate the public notebook without requiring nbformat."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).with_name("pixel_diffusion_demo.ipynb")


def markdown_cell(text: str) -> dict:
    clean_text = textwrap.dedent(text).strip()
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in clean_text.splitlines()],
    }


def code_cell(code: str) -> dict:
    clean_code = textwrap.dedent(code).strip()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in clean_code.splitlines()],
    }


cells = [
    markdown_cell(
        """
        # ドット画像の拡散モデルデモ

        このノートブックは、拡散モデルの基本を小さな白黒ドット画像で説明するためのデモです。

        扱う内容は次の4つです。

        1. 画像にノイズを加えていく前向き拡散過程
        2. 学習済みモデルによる簡単な画像生成
        3. 近距離の相関なら局所畳み込みでも再現しやすい例
        4. 遠距離の相関は局所畳み込みだけだと落ちやすい例

        画像とGIFはこのリポジトリに同梱しているので、GitHub上で開くだけでも下の図が表示されます。
        """
    ),
    markdown_cell(
        """
        ## 1. 前向き拡散過程

        きれいなドット画像に少しずつガウスノイズを加えると、最終的にはほとんどノイズだけの画像になります。

        <img src="outputs/forward_diffusion.gif" alt="前向き拡散過程" width="360">
        """
    ),
    markdown_cell(
        """
        ## 2. 学習済みモデルによる画像生成

        次は、事前に学習しておいた小さな拡散モデルの生成例です。

        <img src="outputs/cat_reverse_diffusion.gif" alt="逆拡散過程" width="360">

        学習データは次のような猫顔のドット画像です。

        <img src="outputs/cat_training_examples.png" alt="学習データ" width="640">

        学習済みモデルから生成したサンプルは次のようになります。

        <img src="outputs/cat_generated_samples.png" alt="生成サンプル" width="640">
        """
    ),
    markdown_cell(
        """
        ## 3. 近距離相関は学習しやすい

        まず、近い2点が同じ高さに並ぶデータを考えます。これは局所的に見ても「横に並んだ点のペア」として見えるので、局所畳み込みでも扱いやすい相関です。

        ```text
        近い2点の y 座標が一致する
        ```

        <img src="outputs/near_paired_data_examples.png" alt="近距離ペアデータ" width="640">

        比較用に、高さをそろえない独立ベースラインも用意します。これは「失敗例」ではなく、相関がない場合の基準です。

        <img src="outputs/near_independent_baseline_examples.png" alt="近距離の独立ベースライン" width="640">

        同じ小さな局所畳み込みデノイザで生成したサンプルです。完全ではありませんが、同じ高さに並ぶ局所パターンがかなり残ります。

        <img src="outputs/near_paired_dots_local_diffusion_samples.png" alt="近距離ペアの生成例" width="640">

        ヒストグラムでも、生成サンプルは差が0付近に比較的集まります。

        <img src="outputs/near_paired_dots_alignment_histogram.png" alt="近距離相関のヒストグラム" width="560">
        """
    ),
    markdown_cell(
        """
        ## 4. 遠距離相関は落ちやすい

        次に、左側の点と右側の点が必ず同じ高さにあるデータを作ります。

        ```text
        左の点の y 座標 = 右の点の y 座標
        ```

        局所的に見ると、どの画像にも小さな点があるだけです。しかし本当に再現したいのは、離れた2点の高さが一致するという大域的な相関です。

        <img src="outputs/paired_data_examples.png" alt="遠距離ペアデータ" width="640">

        比較用の独立ベースラインでは、左右の高さはそろえていません。

        <img src="outputs/independent_baseline_examples.png" alt="遠距離の独立ベースライン" width="640">

        局所畳み込みだけの小さなデノイザで生成すると、点らしい見た目は出ますが、左右の高さの一致はかなり弱くなります。

        <img src="outputs/paired_dots_local_diffusion_samples.png" alt="遠距離ペアの生成例" width="640">

        下のヒストグラムでは、真のデータは差が0に集中します。一方、局所畳み込みデノイザのサンプルは分布が広がります。

        <img src="outputs/paired_dots_alignment_histogram.png" alt="遠距離相関のヒストグラム" width="560">
        """
    ),
    markdown_cell(
        """
        ## 学習済みモデルを使って実行する

        次のセルを実行すると、`checkpoints/` に入っている学習済みモデルを読み込み、サンプルを生成し直します。

        長い学習は走りません。
        """
    ),
    code_cell(
        """
        from argparse import Namespace

        import pixel_diffusion_demo as demo

        args = Namespace(
            output_dir="outputs",
            checkpoint_dir="checkpoints",
            seed=7,
            dataset_size=512,
            dot_dataset_size=1024,
            forward_frames=36,
            sample_count=64,
        )

        metrics = demo.run_from_checkpoints(args)
        metrics
        """
    ),
    markdown_cell(
        """
        ## ニューラルネットワークの構成

        使っているネットワークは、小さな畳み込みデノイザです。入力はノイズが加わった 32x32 画像と拡散時刻です。出力は「ノイズを取り除いた元画像」の予測です。

        - 3x3 畳み込み
        - GroupNorm
        - SiLU 活性化関数
        - 残差ブロック
        - 拡散時刻をMLPで埋め込み、特徴マップに足す

        猫顔生成では、画像の絶対位置を覚えやすくするために x, y 座標チャンネルも入力しています。近距離ペアと遠距離ペアの比較では、距離の違いを見やすくするために、どちらも座標チャンネルなしの局所畳み込みデノイザを使っています。
        """
    ),
    markdown_cell(
        """
        ## 再学習したい場合

        チェックポイントを作り直す場合だけ、次のように実行します。

        ```powershell
        python pixel_diffusion_demo.py --train
        ```

        短い確認だけなら次を使います。

        ```powershell
        python pixel_diffusion_demo.py --train --quick
        ```
        """
    ),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {NOTEBOOK_PATH}")
