import torch
from nltk.translate.bleu_score import corpus_bleu

import config
from model import TranslationModel
from dataset import get_dataloader
from predict import predict_batch
from tokenizer import ChineseTokenizer, EnglishTokenizer
from tqdm import tqdm


def evaluate(model, test_dataloader, device, en_tokenizer):
    predictions = []
    # predictions: [[*,*,*,英文id],[*,*,*,英文id],[*,*,英文id]]
    references = []
    # references: [[[*,*,*,英文id]],[[*,*,*,英文id]],[[*,*,*,英文id]]]
    for inputs, targets in tqdm(test_dataloader, desc="评估"):
        inputs = inputs.to(device)
        # inputs.shape: [batch_size, seq_len]
        targets = targets.tolist()
        # targets.shape: [batch_size,seq_len] [[<sos>,*,*,*,<eos>], [<sos>,*,*,<eos>,pad], [<sos>,*,<eos>,pad,pad]]
        batch_result = predict_batch(model, inputs, en_tokenizer)
        # batch_result: [[*,*,*,英文id],[*,*,*,英文id],[*,*,*,英文id]]

        predictions.extend(batch_result)

        references.extend([[target[1: target.index(en_tokenizer.eos_token_index)]] for target in targets])

    return corpus_bleu(references, predictions)


def run_evaluate():
    # 准备工作
    # 1.确定训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2.加载词表
    zh_tokenizer = ChineseTokenizer.from_vocab(config.MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(config.MODELS_DIR / 'en_vocab.txt')
    print("词表加载成功！")

    # 3.模型
    model = TranslationModel(zh_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.vocab_size, en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "best.pt"))
    print("模型加载成功！")

    # 4.数据集
    test_dataloader = get_dataloader(train=False)
    print("数据加载成功！")

    # 5.评估逻辑
    bleu = evaluate(model, test_dataloader, device, en_tokenizer)
    print("评估结果")
    print(f"bleu: {bleu}")


if __name__ == '__main__':
    run_evaluate()
