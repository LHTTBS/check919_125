import pandas as pd
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np

# 设置模型路径
model_path = "C:/Users/LHTBS/Desktop/check919/models/chinese-roberta-wwm-ext"

class TextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=256):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 根据实际数据调整标签映射
        self.stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
        self.fairness_map = {'Tinted': 0, 'Fairness': 1}
        self.harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
        
        # Intent是多标签分类，需要特殊处理
        self.intent_labels = ['Political_interest', 'Economic_interest', 
                             'Psychological_fulfillment', 'Public_interest']
        
    def __len__(self):
        return len(self.data)
    
    def encode_intent(self, intent_str):
        """将多标签intent编码为二进制向量"""
        if pd.isna(intent_str):
            return [0] * len(self.intent_labels)
        
        intent_list = str(intent_str).split('&')
        encoding = [0] * len(self.intent_labels)
        
        for i, label in enumerate(self.intent_labels):
            if label in intent_list:
                encoding[i] = 1
                
        return encoding
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = str(row['text']) if 'text' in row else "default text"
        
        # 编码文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 获取标签
        stance = self.stance_map.get(str(row['stance']), 1)  # 默认Neither
        fairness = self.fairness_map.get(str(row['fairness']), 0)  # 默认Tinted
        harmfulness = self.harmfulness_map.get(str(row['harmfulness']), 0)  # 默认Harmful
        intent = self.encode_intent(row['intent'])
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'stance': torch.tensor(stance, dtype=torch.long),
            'intent': torch.tensor(intent, dtype=torch.float),  # 多标签使用float
            'fairness': torch.tensor(fairness, dtype=torch.long),
            'harmfulness': torch.tensor(harmfulness, dtype=torch.long)
        }

class MultiViewExtractor(nn.Module):
    """多视图特征提取器 - 三个独立的多头注意力机制"""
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
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        self.layer_norm2 = nn.LayerNorm(output_dim)
        
    def forward(self, x, attention_mask=None):
        # 多头注意力机制
        attn_output, attn_weights = self.multihead_attn(x, x, x, 
                                                       key_padding_mask=attention_mask)
        x = self.layer_norm1(x + attn_output)
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        output = self.layer_norm2(x + ff_output)
        
        return output, attn_weights

class MultiViewBERTModel(nn.Module):
    """基于BERT的多视图模型 - 三个独立任务"""
    def __init__(self, bert_model, hidden_size=768, num_heads=8, dropout=0.3):
        super(MultiViewBERTModel, self).__init__()
        self.bert = bert_model
        
        # 三个独立的多头注意力机制 - 对应三个任务
        # 1. Belief Multi-View Extractor (用于Stance分类)
        self.belief_extractor = MultiViewExtractor(
            input_dim=hidden_size, 
            num_heads=num_heads, 
            hidden_dim=512, 
            output_dim=256,
            dropout=dropout
        )
        
        # 2. Desire Multi-View Extractor (用于Intent多标签分类)
        self.desire_extractor = MultiViewExtractor(
            input_dim=hidden_size, 
            num_heads=num_heads, 
            hidden_dim=512, 
            output_dim=256,
            dropout=dropout
        )
        
        # 3. Plan Multi-View Extractor (用于Harmfulness分类)
        self.plan_extractor = MultiViewExtractor(
            input_dim=hidden_size, 
            num_heads=num_heads, 
            hidden_dim=512, 
            output_dim=256,
            dropout=dropout
        )
        
        # 分类器头
        self.stance_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3)  # Against, Neither, Favor
        )
        
        self.intent_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 4)  # 4个intent标签
        )
        
        self.harmfulness_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)  # Harmful, Unharmful
        )
        
        # Fairness分类器（可选）
        self.fairness_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)  # Tinted, Fairness
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input_ids, attention_mask):
        # BERT特征提取
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # 使用[CLS] token的特征
        cls_features = bert_output.last_hidden_state[:, 0, :]
        cls_features_expanded = cls_features.unsqueeze(1)
        
        # 三个独立的多视图特征提取
        belief_features, belief_attn = self.belief_extractor(cls_features_expanded)
        desire_features, desire_attn = self.desire_extractor(cls_features_expanded)
        plan_features, plan_attn = self.plan_extractor(cls_features_expanded)
        
        # 全局池化
        belief_features = belief_features.mean(dim=1)
        desire_features = desire_features.mean(dim=1)
        plan_features = plan_features.mean(dim=1)
        
        # 应用dropout
        belief_features = self.dropout(belief_features)
        desire_features = self.dropout(desire_features)
        plan_features = self.dropout(plan_features)
        
        # 分类预测
        stance_logits = self.stance_classifier(belief_features)
        intent_logits = self.intent_classifier(desire_features)
        harmfulness_logits = self.harmfulness_classifier(plan_features)
        fairness_logits = self.fairness_classifier(plan_features)  # 可选
        
        return {
            'stance': stance_logits,
            'intent': intent_logits,
            'harmfulness': harmfulness_logits,
            'fairness': fairness_logits,
            'belief_features': belief_features,
            'desire_features': desire_features,
            'plan_features': plan_features
        }

def load_and_preprocess_data():
    """加载和预处理数据"""
    data_dir = "data/"
    
    # 加载CSV数据
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), sep='\t', header=None,
                          names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"), sep=',', header=None,
                        names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    test_df = pd.read_csv(os.path.join(data_dir, "test1.csv"), sep='\t', header=None,
                         names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    
    # 加载JSON数据并整合文本
    def load_json_data():
        topics_path = os.path.join(data_dir, "news_topic1.json")
        docs_path = os.path.join(data_dir, "news_docs.json")
        
        topics_data = {}
        docs_data = {}
        
        if os.path.exists(topics_path):
            with open(topics_path, 'r', encoding='utf-8') as f:
                topics_data = json.load(f)
        
        if os.path.exists(docs_path):
            with open(docs_path, 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
        
        return topics_data, docs_data
    
    topics_data, docs_data = load_json_data()
    
    def get_text_content(row_id):
        str_id = str(row_id)
        topic_text = topics_data.get(str_id, "unknown topic")
        doc_content = docs_data.get(str_id, {}).get("content", "no content available")
        return f"{topic_text} {doc_content}"
    
    # 为数据框添加文本列
    train_df['text'] = train_df['id'].apply(get_text_content)
    val_df['text'] = val_df['id'].apply(get_text_content)
    test_df['text'] = test_df['id'].apply(get_text_content)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    return train_df, val_df, test_df

def train_model(model, train_loader, val_loader, device, num_epochs=20):
    """训练模型"""
    model.to(device)
    
    # 多任务损失函数
    criterion_stance = nn.CrossEntropyLoss()
    criterion_intent = nn.BCEWithLogitsLoss()  # 多标签分类使用BCE
    criterion_harmfulness = nn.CrossEntropyLoss()
    criterion_fairness = nn.CrossEntropyLoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            # 移动到设备
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            stance_labels = batch['stance'].to(device)
            intent_labels = batch['intent'].to(device)
            harmfulness_labels = batch['harmfulness'].to(device)
            fairness_labels = batch['fairness'].to(device)
            
            # 前向传播
            outputs = model(input_ids, attention_mask)
            
            # 计算多任务损失
            loss_stance = criterion_stance(outputs['stance'], stance_labels)
            loss_intent = criterion_intent(outputs['intent'], intent_labels)
            loss_harmfulness = criterion_harmfulness(outputs['harmfulness'], harmfulness_labels)
            loss_fairness = criterion_fairness(outputs['fairness'], fairness_labels)
            
            # 加权组合损失
            total_loss_batch = (loss_stance + loss_intent + loss_harmfulness + loss_fairness)
            total_loss_batch.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += total_loss_batch.item()
        
        scheduler.step()
        
        # 验证阶段
        val_loss, val_metrics = evaluate_model(model, val_loader, device)
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {total_loss/len(train_loader):.4f}, Val Loss: {val_loss:.4f}")
        print(f"Val Metrics: {val_metrics}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'outputs/best_model.pth')
            print("保存最佳模型!")
    
    print("训练完成!")

def evaluate_model(model, data_loader, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    
    criterion_stance = nn.CrossEntropyLoss()
    criterion_intent = nn.BCEWithLogitsLoss()
    criterion_harmfulness = nn.CrossEntropyLoss()
    criterion_fairness = nn.CrossEntropyLoss()
    
    all_predictions = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
    all_labels = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            stance_labels = batch['stance'].to(device)
            intent_labels = batch['intent'].to(device)
            harmfulness_labels = batch['harmfulness'].to(device)
            fairness_labels = batch['fairness'].to(device)
            
            outputs = model(input_ids, attention_mask)
            
            # 计算损失
            loss_stance = criterion_stance(outputs['stance'], stance_labels)
            loss_intent = criterion_intent(outputs['intent'], intent_labels)
            loss_harmfulness = criterion_harmfulness(outputs['harmfulness'], harmfulness_labels)
            loss_fairness = criterion_fairness(outputs['fairness'], fairness_labels)
            
            total_loss_batch = (loss_stance + loss_intent + loss_harmfulness + loss_fairness)
            total_loss += total_loss_batch.item()
            
            # 收集预测和标签
            all_predictions['stance'].extend(torch.argmax(outputs['stance'], 1).cpu().numpy())
            all_labels['stance'].extend(stance_labels.cpu().numpy())
            
            all_predictions['harmfulness'].extend(torch.argmax(outputs['harmfulness'], 1).cpu().numpy())
            all_labels['harmfulness'].extend(harmfulness_labels.cpu().numpy())
            
            all_predictions['fairness'].extend(torch.argmax(outputs['fairness'], 1).cpu().numpy())
            all_labels['fairness'].extend(fairness_labels.cpu().numpy())
            
            # Intent是多标签分类，需要特殊处理
            intent_preds = (torch.sigmoid(outputs['intent']) > 0.5).int().cpu().numpy()
            all_predictions['intent'].extend(intent_preds)
            all_labels['intent'].extend(intent_labels.cpu().numpy())
    
    # 计算指标
    metrics = {}
    for task in ['stance', 'harmfulness', 'fairness']:
        metrics[f'{task}_accuracy'] = accuracy_score(all_labels[task], all_predictions[task])
        metrics[f'{task}_f1'] = f1_score(all_labels[task], all_predictions[task], average='weighted')
    
    # Intent的多标签指标
    intent_accuracy = np.mean(np.all(
        np.array(all_predictions['intent']) == np.array(all_labels['intent']), axis=1
    ))
    metrics['intent_exact_match'] = intent_accuracy
    
    avg_loss = total_loss / len(data_loader)
    return avg_loss, metrics

def main():
    """主函数"""
    # 检查设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 检查模型文件
    required_files = ["pytorch_model.bin", "config.json", "vocab.txt"]
    model_path = "C:/Users/LHTBS/Desktop/check919/models/chinese-roberta-wwm-ext"
    
    print("检查模型文件...")
    for file in required_files:
        file_path = os.path.join(model_path, file)
        if os.path.exists(file_path):
            print(f"✓ 找到文件: {file}")
        else:
            print(f"✗ 缺少文件: {file}")
    
    try:
        # 加载tokenizer和模型
        print("加载模型...")
        tokenizer = BertTokenizer.from_pretrained(model_path)
        bert_model = BertModel.from_pretrained(model_path)
        print("模型加载成功!")
        
        # 加载数据
        train_df, val_df, test_df = load_and_preprocess_data()
        
        # 创建数据集
        train_dataset = TextDataset(train_df, tokenizer)
        val_dataset = TextDataset(val_df, tokenizer)
        test_dataset = TextDataset(test_df, tokenizer)
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        
        # 创建模型
        model = MultiViewBERTModel(bert_model)
        
        # 确保输出目录存在
        os.makedirs('outputs', exist_ok=True)
        
        # 训练模型
        train_model(model, train_loader, val_loader, device, num_epochs=20)
        
        # 加载最佳模型并测试
        model.load_state_dict(torch.load('outputs/best_model.pth'))
        test_loss, test_metrics = evaluate_model(model, test_loader, device)
        
        print(f"\n测试集结果:")
        print(f"测试损失: {test_loss:.4f}")
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        # 保存结果
        with open('outputs/results.txt', 'w', encoding='utf-8') as f:
            f.write("多视图BERT模型测试结果\n")
            f.write("="*50 + "\n")
            f.write(f"测试损失: {test_loss:.4f}\n")
            for metric, value in test_metrics.items():
                f.write(f"{metric}: {value:.4f}\n")
        
        print("\n完成! 结果已保存到 outputs/results.txt")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()