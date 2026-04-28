import torch
from tqdm import tqdm

import config
from model import InputMethodModel
from dataset import get_dataloader
from predict import predict_batch
from tokenizer import JiebaTokenizer


def evaluate(model, test_dataloader, device):
    top1_acc_count = 0
    top5_acc_count = 0
    total_count = 0

    model.eval()

    for inputs, targets in tqdm(test_dataloader, desc="评估"):
        inputs = inputs.to(device)
        targets = targets.tolist()

        top5_indexes_list = predict_batch(model, inputs)

        for top5_indexes, target in zip(top5_indexes_list, targets):
            total_count += 1
            if target == top5_indexes[0]:
                top1_acc_count += 1
            if target in top5_indexes:
                top5_acc_count += 1
    return top1_acc_count / total_count, top5_acc_count / total_count


def run_evaluate():
    # 准备工作
    # 1.确定训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2.加载词表
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / "vocab.txt")
    print("词表加载成功！")

    # 3.模型
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "best.pth"))
    print("模型加载成功！")

    # 4.数据集
    test_dataloader = get_dataloader(train=False)
    print("数据加载成功！")

    # 5.评估逻辑
    top1_acc, top5_acc = evaluate(model, test_dataloader, device)
    print("评估结果")
    print(f"top1_acc:{top1_acc}")
    print(f"top5_acc:{top5_acc}")


if __name__ == '__main__':
    run_evaluate()
