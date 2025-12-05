import pandas as pd
import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel
import torch.nn as nn

class TextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=256):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 标签映射
        self.stance_map = {'against': 0, 'neutral': 1, 'favor': 2}
        self.intent_map = {'no': 0, 'yes': 1}
        self.fairness_map = {'unfair': 0, 'fair': 1}
        self.harmfulness_map = {'harmful': 0, 'neutral': 1, 'beneficial': 2}
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = row['text']
        
        # 编码文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 获取标签
        stance = self.stance_map.get(row['stance'], -1)
        intent = self.intent_map.get(row['intent'], -1)
        fairness = self.fairness_map.get(row['fairness'], -1)
        harmfulness = self.harmfulness_map.get(row['harmfulness'], -1)
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'stance': torch.tensor(stance, dtype=torch.long),
            'intent': torch.tensor(intent, dtype=torch.long),
            'fairness': torch.tensor(fairness, dtype=torch.long),
            'harmfulness': torch.tensor(harmfulness, dtype=torch.long)
        }

def load_and_preprocess_data():
    # 定义文件路径
    data_dir = "data/"
    train_path = os.path.join(data_dir, "train.csv")
    val_path = os.path.join(data_dir, "val.csv")
    test_path = os.path.join(data_dir, "test1.csv")
    topics_path = os.path.join(data_dir, "news_topic1.json")
    docs_path = os.path.join(data_dir, "news_docs.json")
    
    # 加载CSV数据
    print("加载CSV数据...")
    train_df = pd.read_csv(train_path, sep='\t', header=None, 
                          names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    test_df = pd.read_csv(test_path, sep='\t', header=None, 
                         names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    val_df = pd.read_csv(val_path, sep=',', header=None, 
                        names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    
    # 加载JSON数据
    print("加载JSON数据...")
    with open(topics_path, 'r', encoding='utf-8') as f:
        topics = json.load(f)
    
    with open(docs_path, 'r', encoding='utf-8') as f:
        docs_data = json.load(f)
    
    # 将主题和文档内容整合到数据框中
    def get_text_content(row_id):
        # 将ID转换为字符串，因为JSON键是字符串
        str_id = str(row_id)
        
        # 获取主题文本
        topic_text = topics.get(str_id, "unknown topic")
        
        # 获取文档内容
        doc_content = ""
        if str_id in docs_data:
            doc_content = docs_data[str_id].get("content", "no content available")
        
        # 合并主题和内容
        combined_text = f"{topic_text} {doc_content}"
        return combined_text
    
    print("整合文本内容...")
    train_df['text'] = train_df['id'].apply(get_text_content)
    val_df['text'] = val_df['id'].apply(get_text_content)
    test_df['text'] = test_df['id'].apply(get_text_content)
    
    # 数据统计
    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")
    print(f"验证集大小: {len(val_df)}")
    print("训练集标签分布:")
    print(train_df['harmfulness'].value_counts())
    
    return train_df, test_df, val_df

class MultiViewExtractor(nn.Module):
    def __init__(self, input_dim, num_heads, hidden_dim, output_dim, dropout=0.1):
        super(MultiViewExtractor, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=input_dim, 
            num_heads=num_heads, 
            dropout=dropout,
            batch_first=True
        )
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        self.layer_norm2 = nn.LayerNorm(output_dim)
        
    def forward(self, x, attention_mask=None):
        # 多头注意力
        attn_output, _ = self.multihead_attn(x, x, x, key_padding_mask=attention_mask)
        x = self.layer_norm1(x + attn_output)
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        output = self.layer_norm2(ff_output)
        
        return output

class MultiViewRoBERTaModel(nn.Module):
    def __init__(self, roberta_model, hidden_size=768, num_heads=8, dropout=0.1):
        super(MultiViewRoBERTaModel, self).__init__()
        self.roberta = roberta_model
        
        # 三个多视图提取器
        self.belief_extractor = MultiViewExtractor(
            input_dim=hidden_size, 
            num_heads=num_heads, 
            hidden_dim=hidden_size//2, 
            output_dim=hidden_size//4,
            dropout=dropout
        )
        self.desire_extractor = MultiViewExtractor(
            input_dim=hidden_size, 
            num_heads=num_heads, 
            hidden_dim=hidden_size//2, 
            output_dim=hidden_size//4,
            dropout=dropout
        )
        self.plan_extractor = MultiViewExtractor(
            input_dim=hidden_size, 
            num_heads=num_heads, 
            hidden_dim=hidden_size//2, 
            output_dim=hidden_size//4,
            dropout=dropout
        )
        
        # 分类器
        self.stance_classifier = nn.Linear(hidden_size//4, 3)  # against, neutral, favor
        self.intent_classifier = nn.Linear(hidden_size//4, 2)  # no, yes
        self.harmfulness_classifier = nn.Linear(hidden_size//4, 3)  # harmful, neutral, beneficial
        
    def forward(self, input_ids, attention_mask):
        # RoBERTa特征提取
        roberta_output = self.roberta(
            input_ids=input_ids, 
            attention_mask=attention_mask
        )
        # 使用[CLS] token的特征
        cls_features = roberta_output.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        
        # 扩展维度以匹配MultiViewExtractor的输入要求
        cls_features_expanded = cls_features.unsqueeze(1)  # [batch_size, 1, hidden_size]
        
        # 多视图特征提取
        belief_features = self.belief_extractor(cls_features_expanded)
        desire_features = self.desire_extractor(cls_features_expanded)
        plan_features = self.plan_extractor(cls_features_expanded)
        
        # 全局平均池化
        belief_features = belief_features.mean(dim=1)
        desire_features = desire_features.mean(dim=1)
        plan_features = plan_features.mean(dim=1)
        
        # 分类
        stance_logits = self.stance_classifier(belief_features)
        intent_logits = self.intent_classifier(desire_features)
        harmfulness_logits = self.harmfulness_classifier(plan_features)
        
        return {
            'stance': stance_logits,
            'intent': intent_logits,
            'harmfulness': harmfulness_logits,
            'belief_features': belief_features,
            'desire_features': desire_features,
            'plan_features': plan_features
        }
    
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

def train_model(model, train_loader, val_loader, optimizer, scheduler, device, num_epochs=10):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            stance_labels = batch['stance'].to(device)
            intent_labels = batch['intent'].to(device)
            harmfulness_labels = batch['harmfulness'].to(device)
            
            outputs = model(input_ids, attention_mask)
            
            # 计算多任务损失
            loss_stance = criterion(outputs['stance'], stance_labels)
            loss_intent = criterion(outputs['intent'], intent_labels)
            loss_harmfulness = criterion(outputs['harmfulness'], harmfulness_labels)
            
            total_loss_batch = loss_stance + loss_intent + loss_harmfulness
            total_loss_batch.backward()
            
            optimizer.step()
            scheduler.step()
            
            total_loss += total_loss_batch.item()
        
        avg_train_loss = total_loss / len(train_loader)
        
        # 验证阶段
        val_loss, val_metrics = evaluate_model(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
        print(f"Val Metrics: {val_metrics}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'outputs/best_model.pth')
    
    print("训练完成!")

def evaluate_model(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0
    all_stance_preds = []
    all_stance_labels = []
    all_intent_preds = []
    all_intent_labels = []
    all_harmfulness_preds = []
    all_harmfulness_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            stance_labels = batch['stance'].to(device)
            intent_labels = batch['intent'].to(device)
            harmfulness_labels = batch['harmfulness'].to(device)
            
            outputs = model(input_ids, attention_mask)
            
            # 计算损失
            loss_stance = criterion(outputs['stance'], stance_labels)
            loss_intent = criterion(outputs['intent'], intent_labels)
            loss_harmfulness = criterion(outputs['harmfulness'], harmfulness_labels)
            
            total_loss_batch = loss_stance + loss_intent + loss_harmfulness
            total_loss += total_loss_batch.item()
            
            # 获取预测结果
            _, stance_preds = torch.max(outputs['stance'], 1)
            _, intent_preds = torch.max(outputs['intent'], 1)
            _, harmfulness_preds = torch.max(outputs['harmfulness'], 1)
            
            all_stance_preds.extend(stance_preds.cpu().numpy())
            all_stance_labels.extend(stance_labels.cpu().numpy())
            all_intent_preds.extend(intent_preds.cpu().numpy())
            all_intent_labels.extend(intent_labels.cpu().numpy())
            all_harmfulness_preds.extend(harmfulness_preds.cpu().numpy())
            all_harmfulness_labels.extend(harmfulness_labels.cpu().numpy())
    
    avg_loss = total_loss / len(data_loader)
    
    # 计算指标
    stance_acc = accuracy_score(all_stance_labels, all_stance_preds)
    intent_acc = accuracy_score(all_intent_labels, all_intent_preds)
    harmfulness_acc = accuracy_score(all_harmfulness_labels, all_harmfulness_preds)
    
    stance_f1 = f1_score(all_stance_labels, all_stance_preds, average='weighted')
    intent_f1 = f1_score(all_intent_labels, all_intent_preds, average='weighted')
    harmfulness_f1 = f1_score(all_harmfulness_labels, all_harmfulness_preds, average='weighted')
    
    metrics = {
        'stance_accuracy': stance_acc,
        'intent_accuracy': intent_acc,
        'harmfulness_accuracy': harmfulness_acc,
        'stance_f1': stance_f1,
        'intent_f1': intent_f1,
        'harmfulness_f1': harmfulness_f1
    }
    
    return avg_loss, metrics
def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载和预处理数据
    train_df, test_df, val_df = load_and_preprocess_data()
    
    # 初始化tokenizer和模型
    tokenizer = RobertaTokenizer.from_pretrained('models/roberta')
    roberta_model = RobertaModel.from_pretrained('models/roberta')
    
    # 创建数据集和数据加载器
    train_dataset = TextDataset(train_df, tokenizer)
    val_dataset = TextDataset(val_df, tokenizer)
    test_dataset = TextDataset(test_df, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # 初始化模型
    model = MultiViewRoBERTaModel(roberta_model)
    
    # 设置优化器和学习率调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * 10  # 10个epoch
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, total_iters=total_steps)
    
    # 训练模型
    train_model(
        model, 
        train_loader, 
        val_loader, 
        optimizer, 
        scheduler, 
        device, 
        num_epochs=10
    )
    
    # 加载最佳模型并在测试集上评估
    model.load_state_dict(torch.load('outputs/best_model.pth'))
    criterion = nn.CrossEntropyLoss()
    test_loss, test_metrics = evaluate_model(model, test_loader, criterion, device)
    
    print(f"测试集结果: {test_metrics}")
    
    # 保存结果
    with open('outputs/results.txt', 'w') as f:
        f.write(f"测试集损失: {test_loss}\n")
        f.write(f"测试集指标: {test_metrics}\n")
    
    print("完成!")

if __name__ == "__main__":
    main()