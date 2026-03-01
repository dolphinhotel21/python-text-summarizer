from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

# ユーザーにテキストを入力してもらう
text = input("文章を入力してください:\n")

# 要約する文数を指定
num_sentences = int(input("要約する文の数を入力してください: "))

# Textrankを使った要約
parser = PlaintextParser.from_string(text, Tokenizer("japanese"))
summarizer = TextRankSummarizer()
summary = summarizer(parser.document, num_sentences)

# 結果を表示
print("\n要約:")
for sentence in summary:
    print(sentence)
