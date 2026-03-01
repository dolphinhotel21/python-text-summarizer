from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

def summarize_text(input_text, max_length=100, min_length=50):
    """
    入力テキストを要約する関数。

    Parameters:
        input_text (str): 要約したい長文テキスト
        max_length (int): 各要約チャンクの最大トークン数
        min_length (int): 各要約チャンクの最小トークン数

    Returns:
        str: 要約結果
    """
    model_name = "sonoisa/t5-base-japanese"  # 日本語T5モデル
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # トークンの最大長（チャンク分割用）
    max_tokens = 512
    inputs = tokenizer.encode(input_text, return_tensors="pt", truncation=False)
    total_tokens = len(inputs[0])

    # チャンクに分割
    chunks = [inputs[0][i:i + max_tokens] for i in range(0, total_tokens, max_tokens)]
    print(f"チャンク数: {len(chunks)}")

    summaries = []
    for i, chunk in enumerate(chunks):
        print(f"チャンク {i + 1}/{len(chunks)} (トークン数: {len(chunk)}) を処理中...")
        inputs_chunk = tokenizer.decode(chunk, skip_special_tokens=True)

        # 要約の生成
        input_ids = tokenizer(
            f"summarize: {inputs_chunk}",
            return_tensors="pt",
            truncation=True,
            max_length=max_tokens
        ).input_ids
        outputs = model.generate(
            input_ids,
            max_length=max_length,
            min_length=min_length,
            num_beams=4,  # ビームサーチ
            no_repeat_ngram_size=2,  # 繰り返し防止
            early_stopping=True  # 早期終了
        )

        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        summaries.append(summary)

    # 全体の要約を結合
    final_summary = " ".join(summaries)
    return final_summary


if __name__ == "__main__":
    # ユーザー入力
    input_text = input("要約したい文章を入力してください:\n")
    max_length = int(input("要約の最大文字数を入力してください（例: 100）: "))
    min_length = int(input("要約の最小文字数を入力してください（例: 50）: "))

    # 要約の実行
    summary = summarize_text(input_text, max_length=max_length, min_length=min_length)
    print("\n要約結果:\n", summary)

