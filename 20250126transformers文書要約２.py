import nltk
from transformers import pipeline, AutoTokenizer
import re

# NLTKのpunktをダウンロード
nltk.download("punkt")

def preprocess_text(text):
    """テキストを前処理する関数"""
    text = re.sub(r"\s+", " ", text)  # 連続した空白を1つにする
    text = re.sub(r"[^\w\s,.!?]", "", text)  # 特殊文字を削除
    return text.strip()

def split_into_chunks(text, max_tokens, tokenizer):
    """トークン数に基づいてテキストを分割する関数"""
    from nltk.tokenize import sent_tokenize

    sentences = sent_tokenize(text)  # 文単位で分割
    chunks = []
    current_chunk = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = tokenizer.encode(sentence, add_special_tokens=False)

        if current_tokens + len(sentence_tokens) <= max_tokens:
            # 現在のチャンクに文を追加
            current_chunk.append(sentence)
            current_tokens += len(sentence_tokens)
        else:
            # チャンクが最大トークン数を超えた場合、新しいチャンクを作成
            if current_chunk:  # 空でない場合のみ追加
                chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_tokens = 0

            # 文が1つで最大トークン数を超える場合、文自体を分割
            while len(sentence_tokens) > max_tokens:
                split_point = max_tokens - current_tokens
                chunks.append(tokenizer.decode(sentence_tokens[:split_point], skip_special_tokens=True))
                sentence_tokens = sentence_tokens[split_point:]
                current_tokens = 0

            # 残りのトークンを新しいチャンクに追加
            if sentence_tokens:
                current_chunk.append(tokenizer.decode(sentence_tokens, skip_special_tokens=True))
                current_tokens += len(sentence_tokens)

    # 最後のチャンクを追加
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def main():
    """メイン関数"""
    # ユーザーに入力を求める
    text = input("要約したい文章を入力してください:\n")
    if not text.strip():
        print("エラー: 要約対象の文章が空です。正しい文章を入力してください。")
        return

    try:
        max_length = int(input("要約の最大文字数を入力してください（例: 400）: "))
        min_length = int(input("要約の最小文字数を入力してください（例: 350）: "))

        if max_length <= 0 or min_length <= 0:
            print("エラー: 最大文字数と最小文字数は正の整数である必要があります。")
            return
        if min_length > max_length:
            print("エラー: 最小文字数は最大文字数より小さくなければなりません。")
            return

    except ValueError:
        print("エラー: 数値を入力してください。")
        return

    # モデルとトークナイザーを初期化
    model_name = "sonoisa/t5-base-japanese"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    summarizer = pipeline("summarization", model=model_name)

    # 入力テキストを前処理
    text = preprocess_text(text)

    # トークン数確認と分割
    max_tokens = 512  # モデルのトークン制限
    chunks = split_into_chunks(text, max_tokens, tokenizer)

    print(f"\nチャンク数: {len(chunks)}")
    summaries = []

    # 各チャンクを要約
    for i, chunk in enumerate(chunks):
        print(f"\nチャンク {i+1}/{len(chunks)} (トークン数: {len(tokenizer.encode(chunk))}) を処理中...")
        try:
            summary = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)
            summaries.append(summary[0]["summary_text"])
        except Exception as e:
            print(f"エラーが発生しました（チャンク {i+1}）: {str(e)}")
            summaries.append("")

    # 結果を結合して出力
    final_summary = " ".join(summaries).strip()
    print("\n要約結果:")
    print(final_summary)

if __name__ == "__main__":
    main()
