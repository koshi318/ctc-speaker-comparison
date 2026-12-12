# 男女50発話によるCTC音素誤り率比較

教科書のCTCモデルで，**学習に使った女性話者の未学習50文**と，**同じ50文を読んだ男性話者**を比較する実験．

## 事前条件

- Python + PyTorch / NumPy / SciPy / matplotlib / PyYAML / Python SoX等が利用可能であること．
- 原著者の `00prepare` → `01compute_features` → `05ctc` の通常手順で，JSUTを準備すること．
- 本Forkでは `05ctc/01_get_token.py` と `05ctc/02_train_ctc.py` を `train_large` （学習4,500発話）へ変更済み．
- `05ctc/02_train_ctc.py` を実行し，`05ctc/exp_train_large/phone_model_ctc/best_model.pt` を生成すること．
- `03_decode_ctc.py` と `04_scoring.py` は変更する必要がない．今回の50発話比較は下記の専用スクリプトで行う．
- Python標準の `wave` で読み取れる**モノラル・16-bit PCM・非圧縮WAV**で男性50文を用意すること．サンプリング周波数は **44.1kHz，48kHzまたは16kHz**．24-bitやステレオの場合はLogic Pro等で16-bitモノラルに書き出し直すこと．
- `BASIC5000_0001` ～ `BASIC5000_0050` と同じ文を，番号を合わせて**一文ごとに**録音すること．発話内容を変更した場合は元のラベルは流用できない．

## 男性の録音ファイルの配置（研究室PC）

GitHubには録音データは入れない．USBから次のようにコピーする．

```text
ctc-speaker-comparison/
└── data/
    └── male_recordings/
        ├── MALE_0001.wav
        ├── MALE_0002.wav
        ├── ...
        └── MALE_0050.wav
```

`data/` は既存の `.gitignore` によりGit管理対象外．

## 実行手順

**リポジトリのルート（`ctc-speaker-comparison/`）から実行：**

```bash
# ① データ準備（GitHubの教科書コードを実行）
cd 00prepare
python3 00download_data.py
python3 01prepare_wav.py
python3 02prepare_label.py
python3 03subset_data.py

# ② FBank + 学習時の平均・標準偏差
cd ../01compute_features
python3 01_compute_fbank.py
python3 02_compute_mean_std.py

# ③ 音素IDを作りCTC学習
cd ../05ctc
python3 01_get_token.py
python3 02_train_ctc.py

# ④ 男女50発話の評価専用処理（男性録音を配置した後）
cd ..
python3 05ctc/prepare_eval.py
python3 05ctc/evaluate_speakers.py
python3 05ctc/compare_results.py
```

**注意**：教科書のダウンロードURLは古い可能性がある．学習前の環境設定や依存関係の導入が必要になる場合がある．今回の追加コードは研究室GPU/データ上でのエンドツーエンド実行をまだ検証していない．

## 今回追加した3ファイル

| ファイル | 内容 |
|---|---|
| `05ctc/prepare_eval.py` | 既存の `test` 特徴量から女性1〜50番を抽出．男性録音を16kHzに変換，元コードと同じ40次元FBankを抽出，女性の同じ文の音素IDを男性IDにコピー |
| `05ctc/evaluate_speakers.py` | 同じ `best_model.pt` と学習時の特徴量正規化値で，女性・男性の各50発話をCTC Greedy decoding |
| `05ctc/compare_results.py` | 各発話の置換・削除・挿入誤りを集計し `PER=(S+D+I)/N*100` を算出 |

## 出力先

```text
05ctc/exp_train_large/eval_speakers/
  female/
    hypothesis.txt
    reference.txt
    result.txt
    utterance_results.csv
  male/
    hypothesis.txt
    reference.txt
    result.txt
    utterance_results.csv
  comparison.csv
```

## 実験結果の解釈

女性側は学習話者の未使用文，男性側は未知話者による別環境録音である．差は話者の既知・未知，個人差，録音機材・環境にも依存するため，「性別のみの効果」とは結論できない．
