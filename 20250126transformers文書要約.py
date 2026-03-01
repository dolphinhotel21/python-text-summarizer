from transformers import pipeline

def main():
    # ユーザーに入力を求める
    text = input("要約したい文章を入力してください:\n")
    if not text.strip():
        print("エラー: 要約対象の文章が空です。正しい文章を入力してください。")
        return

    try:
        max_length = int(input("要約の最大文字数を入力してください（例: 50）: "))
        min_length = int(input("要約の最小文字数を入力してください（例: 25）: "))

        if max_length <= 0 or min_length <= 0:
            print("エラー: 最大文字数と最小文字数は正の整数である必要があります。")
            return
        if min_length > max_length:
            print("エラー: 最小文字数は最大文字数より小さくなければなりません。")
            return

    except ValueError:
        print("エラー: 数値を入力してください。")
        return

    # 事前学習済みモデルを使用して要約
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

    try:
        result = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        print("\n要約結果:")
        print(result[0]["summary_text"])
    except Exception as e:
        print(f"エラーが発生しました: {str(e)}")

if __name__ == "__main__":
    main()
