"""Bert layer probes from cell 11 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

def main():
    # --- 1. 数据加载与预处理 ---
    print("Loading data...")
    fake_df = pd.read_csv(DATA_DIR / "politifact" / "politifact_fake.csv")
    real_df = pd.read_csv(DATA_DIR / "politifact" / "politifact_real.csv")

    # 假设文本列名为 'title' (如果你的csv里是 'text' 请修改此处)
    # 论文中提到严格采用 Title-only 设置
    fake_df['text_input'] = fake_df['title']
    real_df['text_input'] = real_df['title']

    fake_df['label'] = 1 # 假新闻为1
    real_df['label'] = 0 # 真新闻为0

    # 合并数据并打乱
    df = pd.concat([fake_df, real_df]).sample(frac=1, random_state=42).reset_index(drop=True)

    # 为了演示速度，这里可以取子集测试。跑全量时请注释下一行。
    # df = df.head(500)

    texts = df['text_input'].astype(str).tolist()
    labels = df['label'].tolist()

    # --- 2. 加载 BERT (开启隐藏层输出) ---
    print("Loading BERT model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)
    # 关键设置：output_hidden_states=True 允许我们获取所有12层的输出
    model = BertModel.from_pretrained(BERT_MODEL, use_safetensors=True, output_hidden_states=True)
    model.to(device)
    model.eval()

    # --- 3. 提取每一层的 [CLS] 特征 ---
    # hidden_states 包含 13 个张量: [Embedding层, Layer1, Layer2, ..., Layer12]
    layer_features = {i: [] for i in range(1, 13)}

    print("Extracting layer-wise features...")
    batch_size = 16
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=40, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            all_hidden_states = outputs.hidden_states

            # 遍历第 1 到第 12 层
            for layer_idx in range(1, 13):
                # 取出 [CLS] token (索引为 0) 作为整个序列的表征
                cls_embeddings = all_hidden_states[layer_idx][:, 0, :].cpu().numpy()
                layer_features[layer_idx].extend(cls_embeddings)

    # --- 4. 训练线性探针 (Linear Probes) ---
    print("Training linear probes for each layer...")
    layer_accuracies = []

    for layer_idx in range(1, 13):
        X = np.array(layer_features[layer_idx])
        y = np.array(labels)

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # 探针实验的核心：冻结特征，只训练一个极其简单的线性分类器
        # 我们使用 Logistic Regression，因为它就是一个无隐层的线性模型
        probe = LogisticRegression(max_iter=1000, random_state=42)
        probe.fit(X_train, y_train)

        preds = probe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        layer_accuracies.append(acc)
        print(f"Layer {layer_idx} Probe Accuracy: {acc:.4f}")

    # --- 5. 绘制探针准确率曲线 ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 13), layer_accuracies, marker='o', linestyle='-', color='b')
    plt.title('Layer-wise Probing Accuracy on PolitiFact (Fake vs Real)')
    plt.xlabel('BERT Layer')
    plt.ylabel('Linear Probe Accuracy')
    plt.xticks(range(1, 13))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axvline(x=6, color='r', linestyle='--', label='BerMamba Truncation Point (Layer 6)')
    plt.legend()
    run_dir = OUTPUT_ROOT / "explain" / "bert_layer_probes"
    run_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(run_dir / "bert_layer_probes.png", dpi=300, bbox_inches="tight")
    plt.close()
    pd.DataFrame({"layer": range(1, 13), "accuracy": layer_accuracies}).to_csv(
        run_dir / "layer_probe_accuracy.csv", index=False
    )


if __name__ == "__main__":
    main()
