# ARIA 0.1 の出典と利用条件

- 自作の推論・検証コードには [0BSD](LICENSE) を適用します。
- ARIAの配布者が権利を持つ学習済み重み、説明文、自作の会話例および集計には [CC0 1.0](weights/LICENSE) を適用します。商用利用、変更、再配布について独自の追加条件を設けません。
- 第三者のデータ、依存ライブラリ、第三者が権利を持つ生成内容には上記の許諾は及びません。学習元の条件は下記のとおりです。原文や加工データは配布していません。出典は学習元を示すもので、提供者の推薦を意味しません。

## 事前学習

- 青空文庫（n.d.）．[青空文庫](https://www.aozora.gr.jp/)．[収録ファイルの取り扱い規準](https://www.aozora.gr.jp/guide/kijyunn.html)．
- GLOBIS University. (n.d.). [aozorabunko-clean](https://huggingface.co/datasets/globis-university/aozorabunko-clean/tree/42a9c9c0f1d67e6a5554d9bea4201973dc9b049c) [Data set]. Hugging Face. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

上記加工版から新字新仮名、著者区分、作品・人物の著作権フラグなしを条件に選別し、正規化、著者単位の分割、作品内で257バイトずつの切り出しを行いました。学習用16万窓のSHA-256は 724e88df96a450f9539e81895089cf3e40b469d2a4b47f9eb74234118a038348 です。

## 会話学習

- alfredplpl. (n.d.). [Meguru-30M Japanese Dialogues 10K](https://huggingface.co/datasets/alfredplpl/meguru-30m-japanese-dialogues-10k/tree/3e5d4b507e01c279d05ec4fbb4c3a22741521e87) [Data set]. Hugging Face. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

Short版の2往復会話を分割し、長さ等で選別して独自合成例と混合しました。学習例には重複提示を含みます。学習JSONLのSHA-256は 441c6ae2195ec1c8a429d70191396eb22d14c98a2319a9ac2d87ea78d9349fee です。Meguru-30Mのモデル重みは使用していません。

## 実験記録

ARIA研究プロジェクト（2026年12月27日）．日本語会話SFT比較実験［5周目の生成原票抜粋・評価集計］．[会話例](examples.json)・[集計](evaluation.csv)．
