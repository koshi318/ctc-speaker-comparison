# 研究室PCのPython仮想環境を作る

## 目標のフォルダ構成

```text
~/ctc-research/
├── .venv/                     # 研究室PC上の仮想環境（GitHubには保存しない）
└── ctc-speaker-comparison/    # GitHubの実験コード
```

**注意**：GitHubにコミットするのは手順書と準備用スクリプトだけです．`.venv` は研究室PC上で生成します．

## 1. コードの配置

研究室PCにGitが入っていない場合は，[GitHubのCode → Download ZIP](https://github.com/koshi318/ctc-speaker-comparison) でコードを取得して展開します．

端末で次を実行：

```bash
mkdir -p ~/ctc-research
```

展開したフォルダを `~/ctc-research/ctc-speaker-comparison` に移してください．
ZIPのフォルダ名が `ctc-speaker-comparison-main` の場合は，ファイルマネージャーで名前を変更してOKです．

## 2. 仮想環境を作る

```bash
cd ~/ctc-research/ctc-speaker-comparison
bash setup_lab_env.sh
```

このスクリプトは `~/ctc-research/.venv` を生成します．

## 3. 仮想環境を有効化する

```bash
source ~/ctc-research/.venv/bin/activate
python --version
```

端末に `(.venv)` と表示されれば有効化済みです．次にPyTorchなどのインストールへ進みます．

**GPUに関する注意**：GTX 1080 Ti（compute capability 6.1）では，対応するPyTorchビルドの選択が必要です．このセットアップ用スクリプトはPyTorchを勝手にインストールしません．GPUへの対応確認ができてからインストールしてください．

**GitなしでもOK**：ZIPを再ダウンロードして更新することはできますが，既存フォルダの自分のデータや学習済みモデルを上書きしないようにしてください．
