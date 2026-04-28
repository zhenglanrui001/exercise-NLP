import torch
import config
from model import TranslationModel
from tokenizer import ChineseTokenizer, EnglishTokenizer


def predict_batch(model, inputs, en_tokenizer):
    """
    批量预测
    :param model: 模型
    :param inputs: 输入,shape:[batch_size,seq_len]
    :return: 预测结果,shape:[batch_size], [[*,*,*,英文id],[*,*,*,英文id],[*,*,*,英文id]]
    """
    model.eval()
    with torch.no_grad():
        # encoder
        src_pad_mask = (inputs == model.zh_embedding.padding_idx)
        memory = model.encode(src=inputs, src_pad_mask=src_pad_mask)
        # memory.shape: [batch_size, src_seq_len, d_model]

        # decoder
        batch_size = inputs.shape[0]
        device = inputs.device

        decoder_input = torch.full([batch_size, 1], en_tokenizer.sos_token_index, device=device)
        # decoder_input.shape: [batch_size, tgt_seq_len]

        # 预测结果缓存
        generated = []

        # 记录每个样本是否已经生成结束符
        is_finished = torch.full([batch_size], False, device=device)

        # 自回归生成
        for i in range(config.MAX_SEQ_LENGTH):
            # decoder
            tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1])
            decoder_output = model.decode(tgt=decoder_input, memory=memory, tgt_mask=tgt_mask, memory_pad_mask=src_pad_mask)
            # decoder_output.shape: [batch_size, tgt_seq_len, en_vocab_size]

            # 保存预测结果
            next_token_indexes = torch.argmax(decoder_output[:, -1, :], dim=-1, keepdim=True)
            # next_token_indexes.shape: [batch_size, 1]
            generated.append(next_token_indexes)

            # 更新输入
            decoder_input = torch.cat([decoder_input, next_token_indexes], dim=-1)

            # 判断是否结束 <eos>
            is_finished |= (next_token_indexes.squeeze(1) == en_tokenizer.eos_token_index)
            if is_finished.all():
                break

        # 处理预测结果
        # generated: [tensor([batch_size, 1])]
        generated_tensor = torch.cat(generated, dim=1)
        # generated_tensor.shape: [batch_size, seq_len]
        generated_list = generated_tensor.tolist()
        # generated_list.shape: [[*,*,*,eos,英文id],[*,*,*,eos,英文id],[*,*,*,英文id]]

        # 去掉 <eos>之后的 token id
        for index, sentence in enumerate(generated_list):
            if en_tokenizer.eos_token_index in sentence:
                eos_pos = sentence.index(en_tokenizer.eos_token_index)
                generated_list[index] = sentence[:eos_pos]
        # generated_list.shape: [[*,*,*,英文id],[*,*,*,英文id],[*,*,*,英文id]]

    return generated_list


def predict(text, model, zh_tokenizer, en_tokenizer, device):
    # 1.输入处理
    indexes = zh_tokenizer.encode(text)
    input_tensor = torch.tensor([indexes], dtype=torch.long)
    input_tensor = input_tensor.to(device)

    # 2.预测逻辑
    batch_result = predict_batch(model, input_tensor, en_tokenizer)

    return en_tokenizer.decode(batch_result[0])


def run_predict():
    # 准备工作
    # 1.确定训练设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2.分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(config.MODELS_DIR / 'en_vocab.txt')
    print("分词器加载成功！")

    # 3.模型
    model = TranslationModel(zh_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.vocab_size, en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "best.pt"))
    print("模型加载成功！")

    print("欢迎使用中英翻译模型（输入q或quit退出）")
    while True:
        user_input = input("中文: ")
        if user_input in ["q", "quit"]:
            print("欢迎下次使用!")
            break
        if user_input.strip() == "":
            print("请输入内容")
            continue

        result = predict(user_input, model, zh_tokenizer, en_tokenizer, device)

        print(f"英文:{result}")


if __name__ == '__main__':
    run_predict()
