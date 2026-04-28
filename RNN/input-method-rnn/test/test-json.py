import pandas as pd

dfjo = pd.DataFrame(
    dict(A=range(1, 4), B=range(4, 7), C=range(7, 10)),    # 字典 A: [1,2,3]
    columns=list("ABC"),  # 列
    index=list("xyz")     # 行
)

print(dfjo)

dfjo.to_json("df.json", orient="records", lines=True)