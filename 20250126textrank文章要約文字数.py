from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

def summarize_with_character_limit(text, char_limit):
    """
    指定された文字数内で要約を生成します。
    """
    parser = PlaintextParser.from_string(text, Tokenizer("japanese"))
    summarizer = TextRankSummarizer()

    # 一度要約を文単位で取得（十分多めの文数を設定）
    sentences = summarizer(parser.document, 10)

    # 文字数で調整
    summary = ""
    for sentence in sentences:
        if len(summary) + len(str(sentence)) <= char_limit:
            summary += str(sentence) + " "
        else:
            break

    return summary.strip()

if __name__ == "__main__":
    # ユーザーに入力を求める
    text = input("要約したい文章を入力してください:\n")
    char_limit = int(input("要約する文字数を入力してください: "))

    # 要約を生成
    result = summarize_with_character_limit(text, char_limit)

    # 結果を出力
    print("\n要約結果:")
    print(result)
