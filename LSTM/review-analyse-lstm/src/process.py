# 数据预处理
import pandas as pd
from sklearn.model_selection import train_test_split
from tokenizer import JiebaTokenizer
import config


def process():
    print("开始处理数据！")

    # 1.读取文件
    df = pd.read_csv(config.RAW_DATA_DIR / "online_shopping_10_cats.csv", usecols=["label", "review"],
                     encoding="utf-8").dropna().sample(frac=0.1)

    # 2.划分数据集
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"])

    # 3.构建词表
    # [<unk>, 做, 父母, 一定, .....]
    JiebaTokenizer.build_vocab(train_df['review'].tolist(), config.MODELS_DIR / "vocab.txt")

    # 4.创建Tokenizer
    # {"<unk>": 0, "做": 1, "父母": 2, "一定": 3, ......}
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / "vocab.txt")

    # 计算序列长度
    # print(train_df['review'].apply(lambda x: len(tokenizer.tokenize(x))).quantile(0.95))

    # 5.构建训练集
    # review 每个句子的 index
    # label   review
    # 1       [1,2,3,4,5,6,7,8,9]
    # 1       [10,11,5,12,13,8,14]
    # 1       [10,15,16,17,18,19]
    train_df['review'] = train_df['review'].apply(lambda sentence: tokenizer.encode(sentence, config.SEQ_LEN))

    # 6.保存训练集
    train_df.to_json(config.PROCESSED_DATA_DIR / "train.jsonl", orient="records", lines=True)

    # 7.构建测试集
    test_df['review'] = test_df['review'].apply(lambda sentence: tokenizer.encode(sentence, config.SEQ_LEN))

    # 8.保存测试集
    test_df.to_json(config.PROCESSED_DATA_DIR / "test.jsonl", orient="records", lines=True)

    print("数据处理完毕！")


if __name__ == '__main__':
    process()
