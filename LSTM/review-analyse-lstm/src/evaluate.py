import torch
import config
from model import ReviewAnalyzeModel
from dataset import get_dataloader
from predict import predict_batch
from tokenizer import JiebaTokenizer
from tqdm import tqdm


def evaluate(model, test_dataloader, device):
    total_count = 0
    correct_count = 0
    for inputs, targets in tqdm(test_dataloader, desc="评估"):
        inputs = inputs.to(device)
        targets = targets.tolist()

        batch_result = predict_batch(model, inputs)

        for result, target in zip(batch_result, targets):
            result = 1 if result > 0.5 else 0
            if result == target:
                correct_count += 1
            total_count += 1
    return correct_count / total_count


def run_evaluate():
    # 准备工作
    # 1.确定训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2.加载词表
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR / "vocab.txt")
    print("词表加载成功！")

    # 3.模型
    model = ReviewAnalyzeModel(vocab_size=tokenizer.vocab_size, padding_index=tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "best.pt"))
    print("模型加载成功！")

    # 4.数据集
    test_dataloader = get_dataloader(train=False)
    print("数据加载成功！")

    # 5.评估逻辑
    acc = evaluate(model, test_dataloader, device)
    print("评估结果")
    print(f"acc: {acc}")


if __name__ == '__main__':
    run_evaluate()
