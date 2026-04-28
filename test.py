libraries = [
    "torch",
    "jieba",
    "gensim",
    "transformers",
    "datasets",
    "tensorboard"
]

for lib in libraries:
    try:
        __import__(lib)
        print(lib, "安装成功")
    except ImportError:
        print(lib, "未安装")

import torch

device = torch.device("cuda")

x = torch.rand(3,3).to(device)

print(x)
print(x.device)