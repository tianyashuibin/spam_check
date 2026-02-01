import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.model_selection import train_test_split
import pandas as pd

# 1. 从 CSV 文件加载数据集
# 文件名: comment_label.csv, 需要包含 "text" 和 "label" 两列
# label 1: 违规引流, label 0: 正常评论
csv_path = "comment_label.csv"

df = pd.read_csv(csv_path)

# 2. 初始化分词器和模型
# 这里直接从本地目录加载已经下载好的预训练模型和分词器
base_model_dir = "./spam_model_base"
tokenizer = AutoTokenizer.from_pretrained(base_model_dir)


# 3. 数据预处理函数
def tokenize_function(texts: list[str]):
    return tokenizer(texts, padding="max_length", truncation=True, max_length=128)


# 划分训练集和验证集
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"], df["label"], test_size=0.2
)


# 构建 Dataset 对象
class CommentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx: int):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self) -> int:
        return len(self.labels)


train_dataset = CommentDataset(tokenize_function(list(train_texts)), list(train_labels))
val_dataset = CommentDataset(tokenize_function(list(val_texts)), list(val_labels))

# 4. 加载模型 (num_labels=2 代表 二分类：正常 vs 违规)
model = AutoModelForSequenceClassification.from_pretrained(base_model_dir, num_labels=2)

# 5. 配置训练参数
training_args = TrainingArguments(
    output_dir="./results",  # 模型保存路径
    num_train_epochs=3,  # 训练轮数
    per_device_train_batch_size=8,  # 批处理大小
    eval_strategy="epoch",  # 每轮结束后评估
    save_strategy="epoch",
    learning_rate=2e-5,  # 学习率要小，避免破坏预训练特征
    weight_decay=0.01,  # 权重衰减
    report_to="none",  # 避免弃用警告，可设置为 tensorboard 或 wandb
)

# 6. 启动训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()

# 7. 保存最终模型
model.save_pretrained("./spam_model_final")
tokenizer.save_pretrained("./spam_model_final")
