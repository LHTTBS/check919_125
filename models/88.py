import pandas as pd
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
from typing import Dict, List, Tuple
import time
from sklearn.utils.class_weight import compute_class_weight

# 设置模型路径
model_path = "C:/Users/LHTBS/Desktop/check919/models/chinese-roberta-wwm-ext"

class TextDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=256):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 标签映射
        self.stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
        self.fairness_map = {'Tinted': 0, 'Fairness': 1}
        self.harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
        
        # Intent是多标签分类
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
            'intent': torch.tensor(intent, dtype=torch.float),
            'fairness': torch.tensor(fairness, dtype=torch.long),
            'harmfulness': torch.tensor(harmfulness, dtype=torch.long)
        }

class OptimizedMultiScaleFeatureExtractor(nn.Module):
    """优化版多尺度特征提取器 - 增加更多尺度和残差连接"""
    def __init__(self, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(OptimizedMultiScaleFeatureExtractor, self).__init__()
        
        # 增加更多尺度的卷积核
        self.conv1 = nn.Conv1d(input_dim, 80, kernel_size=1, padding=0)   # 单词语义
        self.conv2 = nn.Conv1d(input_dim, 80, kernel_size=2, padding=1)   # 二元关系
        self.conv3 = nn.Conv1d(input_dim, 80, kernel_size=3, padding=1)   # 三元短语
        self.conv4 = nn.Conv1d(input_dim, 80, kernel_size=5, padding=2)   # 短句模式
        self.conv5 = nn.Conv1d(input_dim, 80, kernel_size=7, padding=3)   # 长距离依赖
        
        # 残差连接
        self.residual = nn.Sequential(
            nn.Conv1d(input_dim, 400, kernel_size=1),  # 1x1卷积调整维度
            nn.BatchNorm1d(400)
        )
        
        # 改进的特征融合网络
        self.fusion = nn.Sequential(
            nn.Linear(400, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),  # 添加批归一化
            nn.Linear(512, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入形状: [batch_size, seq_len, hidden_size]
        x_input = x.transpose(1, 2)  # [batch_size, hidden_size, seq_len]
        
        # 多尺度卷积
        feat1 = F.relu(self.conv1(x_input))  # 单词语义
        feat2 = F.relu(self.conv2(x_input))  # 二元关系  
        feat3 = F.relu(self.conv3(x_input))  # 三元短语
        feat4 = F.relu(self.conv4(x_input))  # 短句模式
        feat5 = F.relu(self.conv5(x_input))  # 长距离依赖
        
        # 全局池化
        pool1 = F.adaptive_avg_pool1d(feat1, 1).squeeze(-1)
        pool2 = F.adaptive_avg_pool1d(feat2, 1).squeeze(-1)
        pool3 = F.adaptive_avg_pool1d(feat3, 1).squeeze(-1)
        pool4 = F.adaptive_avg_pool1d(feat4, 1).squeeze(-1)
        pool5 = F.adaptive_avg_pool1d(feat5, 1).squeeze(-1)
        
        # 拼接特征 + 残差连接
        multi_scale = torch.cat([pool1, pool2, pool3, pool4, pool5], dim=1)
        residual = F.adaptive_avg_pool1d(self.residual(x_input), 1).squeeze(-1)
        
        # 特征融合
        fused = self.fusion(multi_scale + residual)  # 残差连接
        return fused

class TaskAwareMultiScaleExtractor(nn.Module):
    """任务感知的多尺度特征提取器 - 针对不同任务优化"""
    def __init__(self, input_dim=768, output_dim=256, task_type="multitask"):
        super().__init__()
        
        if task_type == "stance":
            # 立场分析：关注情感和观点表达
            self.convs = nn.ModuleList([
                nn.Conv1d(input_dim, 64, 2, padding=1),  # 情感词对
                nn.Conv1d(input_dim, 64, 3, padding=1),  # 程度修饰
                nn.Conv1d(input_dim, 64, 5, padding=2),  # 观点句式
            ])
            fusion_dim = 192
            
        elif task_type == "intent":
            # 意图分析：关注动机和目的
            self.convs = nn.ModuleList([
                nn.Conv1d(input_dim, 80, 1, padding=0),  # 关键词
                nn.Conv1d(input_dim, 80, 3, padding=1),  # 意图短语
                nn.Conv1d(input_dim, 80, 5, padding=2),  # 复杂意图
                nn.Conv1d(input_dim, 80, 7, padding=3),  # 长距离依赖
            ])
            fusion_dim = 320
            
        elif task_type == "harmfulness":
            # 有害性分析：关注敏感内容
            self.convs = nn.ModuleList([
                nn.Conv1d(input_dim, 72, 2, padding=1),  # 敏感词对
                nn.Conv1d(input_dim, 72, 4, padding=2),  # 敏感表达
                nn.Conv1d(input_dim, 72, 6, padding=3),  # 上下文模式
            ])
            fusion_dim = 216
            
        else:  # multitask
            # 多任务通用配置
            self.convs = nn.ModuleList([
                nn.Conv1d(input_dim, 64, 2, padding=1),
                nn.Conv1d(input_dim, 64, 3, padding=1), 
                nn.Conv1d(input_dim, 64, 5, padding=2),
                nn.Conv1d(input_dim, 64, 7, padding=3),
            ])
            fusion_dim = 256
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.BatchNorm1d(512),
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_input = x.transpose(1, 2)
        features = []
        
        for conv in self.convs:
            feat = F.relu(conv(x_input))
            pooled = F.adaptive_avg_pool1d(feat, 1).squeeze(-1)
            features.append(pooled)
        
        multi_scale = torch.cat(features, dim=1)
        return self.fusion(multi_scale)

class EnhancedDifferentiatedFeatureExtractor(nn.Module):
    """增强版差异化特征提取器 - 添加注意力机制"""
    def __init__(self, perspective_type: str, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(EnhancedDifferentiatedFeatureExtractor, self).__init__()
        self.perspective_type = perspective_type
        
        if perspective_type == "belief":
            # 信念视角：更深网络 + 自注意力
            self.feature_net = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, 384),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(384, output_dim),
            )
            self.attention = nn.MultiheadAttention(output_dim, 4, dropout=dropout)
            
        elif perspective_type == "desire":
            # 欲望视角：中等深度 + 通道注意力
            self.feature_net = nn.Sequential(
                nn.Linear(input_dim, 448),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(448, output_dim),
            )
            self.channel_attention = nn.Sequential(
                nn.Linear(output_dim, output_dim // 4),
                nn.ReLU(),
                nn.Linear(output_dim // 4, output_dim),
                nn.Sigmoid()
            )
        else:  # plan
            # 计划视角：更浅网络 + 残差连接
            self.feature_net = nn.Sequential(
                nn.Linear(input_dim, 320),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(320, output_dim),
            )
            self.residual = nn.Linear(input_dim, output_dim)
        
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.perspective_type == "belief":
            features = self.feature_net(x)
            # 自注意力增强
            features_attn = features.unsqueeze(1)
            attended, _ = self.attention(features_attn, features_attn, features_attn)
            features = features + attended.squeeze(1)
            
        elif self.perspective_type == "desire":
            features = self.feature_net(x)
            # 通道注意力
            attention_weights = self.channel_attention(features)
            features = features * attention_weights
            
        else:  # plan
            base_features = self.feature_net(x)
            residual_features = self.residual(x)
            features = base_features + residual_features
        
        features = self.layer_norm(features)
        return self.dropout(features)

class EnhancedIntentClassifier(nn.Module):
    """增强的意图分类器 - 专门处理多标签分类"""
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.2):
        super(EnhancedIntentClassifier, self).__init__()
        
        # 更深的网络结构来处理多标签关系
        self.intent_net = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_intents)
        )
        
        # 添加注意力机制来捕捉标签间的关系
        self.attention = nn.MultiheadAttention(
            embed_dim=num_intents, 
            num_heads=2,
            dropout=dropout,
            batch_first=True
        )
        
        # 标签相关性矩阵
        self.label_correlation = nn.Parameter(torch.eye(num_intents))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 基础意图分类
        intent_logits = self.intent_net(x)
        
        # 应用标签相关性
        intent_logits = torch.matmul(intent_logits, self.label_correlation)
        
        # 使用自注意力捕捉标签间关系
        intent_logits_reshaped = intent_logits.unsqueeze(1)  # [batch_size, 1, num_intents]
        attended_logits, _ = self.attention(
            intent_logits_reshaped, 
            intent_logits_reshaped, 
            intent_logits_reshaped
        )
        attended_logits = attended_logits.squeeze(1)
        
        return attended_logits

class AdvancedGatedIntentAggregator(nn.Module):
    """高级门控意图聚合器 - 动态权重学习"""
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.1):
        super(AdvancedGatedIntentAggregator, self).__init__()
        
        # 多层次门控机制
        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 3),  # 3个视角的权重
            nn.Softmax(dim=1)
        )
        
        # 特征融合网络
        self.fusion_network = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )
        
        # 使用增强的意图分类器
        self.intent_classifier = EnhancedIntentClassifier(feature_dim, num_intents, dropout)
        
    def forward(self, belief_features: torch.Tensor, desire_features: torch.Tensor, 
                plan_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        # 拼接所有视角特征
        concatenated = torch.cat([belief_features, desire_features, plan_features], dim=1)
        
        # 计算门控权重
        gate_weights = self.gate_network(concatenated)  # [batch_size, 3]
        
        # 应用门控权重的加权融合
        weighted_belief = belief_features * gate_weights[:, 0:1]
        weighted_desire = desire_features * gate_weights[:, 1:2]
        weighted_plan = plan_features * gate_weights[:, 2:3]
        
        # 拼接加权特征
        weighted_concatenated = torch.cat([weighted_belief, weighted_desire, weighted_plan], dim=1)
        
        # 特征融合
        fused_features = self.fusion_network(weighted_concatenated)
        
        # 意图分类
        intent_logits = self.intent_classifier(fused_features)
        
        return {
            'intent_logits': intent_logits,
            'fused_features': fused_features,
            'gate_weights': gate_weights  # 返回门控权重用于分析
        }

class OptimizedDMINTModel(nn.Module):
    """优化版DMINT模型 - 集成所有改进"""
    def __init__(self, bert_model, hidden_size: int = 768, feature_dim: int = 256, dropout: float = 0.3):
        super(OptimizedDMINTModel, self).__init__()
        
        self.bert = bert_model
        
        # 使用优化版多尺度特征提取器
        self.multi_scale_extractor = OptimizedMultiScaleFeatureExtractor(hidden_size, feature_dim, dropout)
        
        # 使用增强版差异化特征提取器
        self.belief_extractor = EnhancedDifferentiatedFeatureExtractor("belief", hidden_size, feature_dim, dropout)
        self.desire_extractor = EnhancedDifferentiatedFeatureExtractor("desire", hidden_size, feature_dim, dropout)
        self.plan_extractor = EnhancedDifferentiatedFeatureExtractor("plan", hidden_size, feature_dim, dropout)
        
        # 使用高级门控意图聚合器
        self.intent_aggregator = AdvancedGatedIntentAggregator(feature_dim, 4, dropout)
        
        # 任务特定的分类器 - 增加深度和批归一化
        self.stance_classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3)  # Against, Neither, Favor
        )
        
        self.harmfulness_classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)  # Harmful, Unharmful
        )
        
        self.fairness_classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)  # Tinted, Fairness
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        # BERT特征提取 - 获取序列输出和CLS输出
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = bert_output.last_hidden_state  # [batch_size, seq_len, hidden_size]
        cls_features = bert_output.pooler_output  # [batch_size, hidden_size]
        
        # 多尺度特征提取（基于序列输出）
        multi_scale_features = self.multi_scale_extractor(sequence_output)
        
        # 三个视角的特征提取（基于CLS特征）
        belief_features = self.belief_extractor(cls_features)
        desire_features = self.desire_extractor(cls_features)
        plan_features = self.plan_extractor(cls_features)
        
        # 应用dropout
        belief_features = self.dropout(belief_features)
        desire_features = self.dropout(desire_features)
        plan_features = self.dropout(plan_features)
        multi_scale_features = self.dropout(multi_scale_features)
        
        # 门控意图聚合
        intent_output = self.intent_aggregator(belief_features, desire_features, plan_features)
        fused_features = intent_output['fused_features']
        intent_logits = intent_output['intent_logits']
        
        # 任务分类 - 结合多尺度特征和视角特征
        stance_input = torch.cat([multi_scale_features, belief_features], dim=1)
        stance_logits = self.stance_classifier(stance_input)
        
        harmfulness_input = torch.cat([multi_scale_features, plan_features], dim=1)
        harmfulness_logits = self.harmfulness_classifier(harmfulness_input)
        
        fairness_logits = self.fairness_classifier(fused_features)
        
        return {
            'stance': stance_logits,
            'intent': intent_logits,
            'harmfulness': harmfulness_logits,
            'fairness': fairness_logits,
            'belief_features': belief_features,
            'desire_features': desire_features,
            'plan_features': plan_features,
            'multi_scale_features': multi_scale_features,
            'gate_weights': intent_output['gate_weights']  # 返回门控权重
        }

def compute_intent_class_weights(train_df):
    """计算多标签分类的类别权重"""
    intent_labels = ['Political_interest', 'Economic_interest', 
                    'Psychological_fulfillment', 'Public_interest']
    
    # 统计每个标签的出现次数
    label_counts = [0] * len(intent_labels)
    total_samples = len(train_df)
    
    for idx, row in train_df.iterrows():
        intent_str = str(row['intent'])
        if pd.isna(intent_str):
            continue
            
        intent_list = intent_str.split('&')
        for i, label in enumerate(intent_labels):
            if label in intent_list:
                label_counts[i] += 1
    
    # 计算权重：样本总数 / (类别数 * 类别出现次数)
    # 使用平滑处理避免除零
    weights = []
    for count in label_counts:
        if count > 0:
            weight = total_samples / (len(intent_labels) * count)
        else:
            weight = 1.0  # 如果某个标签没有出现，使用默认权重
        weights.append(weight)
    
    print(f"Intent标签分布: {dict(zip(intent_labels, label_counts))}")
    print(f"Intent类别权重: {dict(zip(intent_labels, [f'{w:.2f}' for w in weights]))}")
    
    return torch.tensor(weights, dtype=torch.float)

def load_and_preprocess_data():
    """加载和预处理数据"""
    data_dir = "data/"
    
    # 修复：统一使用逗号分隔符
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), sep=',', header=None,
                          names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"), sep=',', header=None,
                        names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    test_df = pd.read_csv(os.path.join(data_dir, "test1.csv"), sep=',', header=None,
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
        """优化文本内容获取"""
        str_id = str(row_id)
        topic_text = topics_data.get(str_id, "unknown topic")
        
        # 如果有文档数据，使用文档内容；否则只使用标题
        doc_content = ""
        if docs_data and str_id in docs_data:
            doc_content = docs_data.get(str_id, {}).get("content", "")
        
        # 如果内容为空，至少使用标题
        if not doc_content.strip():
            return topic_text
        else:
            return f"{topic_text} {doc_content}"
    
    # 为数据框添加文本列
    train_df['text'] = train_df['id'].apply(get_text_content)
    val_df['text'] = val_df['id'].apply(get_text_content)
    test_df['text'] = test_df['id'].apply(get_text_content)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    # 打印标签分布
    print("\n训练集标签分布:")
    print(f"Stance: {train_df['stance'].value_counts().to_dict()}")
    print(f"Intent样本分布: {train_df['intent'].value_counts().head(10).to_dict()}")
    print(f"Fairness: {train_df['fairness'].value_counts().to_dict()}")
    print(f"Harmfulness: {train_df['harmfulness'].value_counts().to_dict()}")
    
    return train_df, val_df, test_df

class AdvancedDMINTTrainer:
    """高级训练器 - 集成多种优化策略"""
    def __init__(self, model, train_loader, val_loader, device, num_epochs=8, intent_class_weights=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        
        # 损失函数 - 为多标签分类使用带权重的BCE
        self.criterion_stance = nn.CrossEntropyLoss()
        
        # 为多标签分类使用带权重的BCEWithLogitsLoss
        if intent_class_weights is not None:
            self.criterion_intent = nn.BCEWithLogitsLoss(pos_weight=intent_class_weights.to(device))
            print(f"使用加权的多标签损失函数，权重: {intent_class_weights}")
        else:
            self.criterion_intent = nn.BCEWithLogitsLoss()
            
        self.criterion_harmfulness = nn.CrossEntropyLoss()
        self.criterion_fairness = nn.CrossEntropyLoss()
        
        # 优化器 - 使用更大的学习率
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=2e-5,
            weight_decay=0.01
        )
        
        # 学习率调度器 - 使用余弦退火
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        self.best_val_loss = float('inf')
        self.best_intent_f1 = 0.0
        self.patience = 10
        self.counter = 0
        self.start_time = time.time()
        
        # 训练历史记录
        self.train_history = {
            'loss': [], 'stance_acc': [], 'intent_f1': [],
            'harmfulness_acc': [], 'fairness_acc': []
        }
        
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        total_batches = len(self.train_loader)
        
        epoch_start_time = time.time()
        
        for batch_idx, batch in enumerate(self.train_loader):
            batch_start_time = time.time()
            
            self.optimizer.zero_grad()
            
            # 移动数据到设备
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            stance_labels = batch['stance'].to(self.device)
            intent_labels = batch['intent'].to(self.device)
            harmfulness_labels = batch['harmfulness'].to(self.device)
            fairness_labels = batch['fairness'].to(self.device)
            
            # 前向传播
            outputs = self.model(input_ids, attention_mask)
            
            # 计算多任务损失
            loss_stance = self.criterion_stance(outputs['stance'], stance_labels)
            loss_intent = self.criterion_intent(outputs['intent'], intent_labels)
            loss_harmfulness = self.criterion_harmfulness(outputs['harmfulness'], harmfulness_labels)
            loss_fairness = self.criterion_fairness(outputs['fairness'], fairness_labels)
            
            # 动态权重调整 - 基于任务难度
            total_loss_batch = (1.5 * loss_stance + 3.0 * loss_intent + 
                              1.2 * loss_harmfulness + 1.2 * loss_fairness)
            total_loss_batch.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += total_loss_batch.item()
            
            # 每10个batch打印一次进度
            if batch_idx % 10 == 0:
                progress = (batch_idx / total_batches) * 100
                batch_time = time.time() - batch_start_time
                
                print(f'  Batch {batch_idx}/{total_batches} ({progress:.1f}%), '
                      f'Loss: {total_loss_batch.item():.4f}, '
                      f'Intent Loss: {loss_intent.item():.4f}, '
                      f'Batch Time: {batch_time:.2f}s')
        
        epoch_time = time.time() - epoch_start_time
        avg_loss = total_loss / total_batches
        return avg_loss, epoch_time
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        total_batches = len(self.val_loader)
        
        all_predictions = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
        all_labels = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
        
        with torch.no_grad():
            for batch in self.val_loader:
                # 移动数据到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                stance_labels = batch['stance'].to(self.device)
                intent_labels = batch['intent'].to(self.device)
                harmfulness_labels = batch['harmfulness'].to(self.device)
                fairness_labels = batch['fairness'].to(self.device)
                
                # 前向传播
                outputs = self.model(input_ids, attention_mask)
                
                # 计算损失
                loss_stance = self.criterion_stance(outputs['stance'], stance_labels)
                loss_intent = self.criterion_intent(outputs['intent'], intent_labels)
                loss_harmfulness = self.criterion_harmfulness(outputs['harmfulness'], harmfulness_labels)
                loss_fairness = self.criterion_fairness(outputs['fairness'], fairness_labels)
                
                total_loss_batch = (1.5 * loss_stance + 3.0 * loss_intent + 
                                  1.2 * loss_harmfulness + 1.2 * loss_fairness)
                total_loss += total_loss_batch.item()
                
                # 收集预测结果
                all_predictions['stance'].extend(torch.argmax(outputs['stance'], 1).cpu().numpy())
                all_labels['stance'].extend(stance_labels.cpu().numpy())
                
                all_predictions['harmfulness'].extend(torch.argmax(outputs['harmfulness'], 1).cpu().numpy())
                all_labels['harmfulness'].extend(harmfulness_labels.cpu().numpy())
                
                all_predictions['fairness'].extend(torch.argmax(outputs['fairness'], 1).cpu().numpy())
                all_labels['fairness'].extend(fairness_labels.cpu().numpy())
                
                # Intent多标签分类 - 使用自适应阈值
                intent_probs = torch.sigmoid(outputs['intent'])
                k = max(1, int(intent_labels.sum(dim=1).float().mean().item()))
                intent_preds = torch.zeros_like(intent_probs)
                for i in range(intent_probs.size(0)):
                    topk_indices = torch.topk(intent_probs[i], k).indices
                    intent_preds[i, topk_indices] = 1
                
                all_predictions['intent'].extend(intent_preds.cpu().numpy())
                all_labels['intent'].extend(intent_labels.cpu().numpy())
        
        # 计算指标
        metrics = {}
        for task in ['stance', 'harmfulness', 'fairness']:
            metrics[f'{task}_accuracy'] = accuracy_score(all_labels[task], all_predictions[task])
            metrics[f'{task}_f1'] = f1_score(all_labels[task], all_predictions[task], average='weighted')
        
        # Intent的多标签指标
        try:
            intent_labels_array = np.array(all_labels['intent'])
            intent_predictions_array = np.array(all_predictions['intent'])
            
            # 精确匹配准确率
            intent_accuracy = np.mean(np.all(
                intent_predictions_array == intent_labels_array, axis=1
            ))
            metrics['intent_exact_match'] = float(intent_accuracy)
            
            # 计算macro F1
            metrics['intent_macro_f1'] = f1_score(
                intent_labels_array, 
                intent_predictions_array, 
                average='macro',
                zero_division=0
            )
            
            # 计算每个intent标签的F1
            intent_f1_scores = f1_score(intent_labels_array, intent_predictions_array, average=None, zero_division=0)
            for i, label in enumerate(['Political', 'Economic', 'Psychological', 'Public']):
                metrics[f'intent_{label}_f1'] = float(intent_f1_scores[i])
                
        except Exception as e:
            print(f"计算intent指标时出错: {e}")
            metrics['intent_exact_match'] = 0.0
            metrics['intent_macro_f1'] = 0.0
            for label in ['Political', 'Economic', 'Psychological', 'Public']:
                metrics[f'intent_{label}_f1'] = 0.0
        
        avg_loss = total_loss / total_batches
        return avg_loss, metrics
        
    def train(self):
        """完整训练过程"""
        print("开始训练优化版DMINT模型...")
        total_start_time = time.time()
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            print("-" * 50)
            
            train_loss, epoch_time = self.train_epoch(epoch + 1)
            val_loss, val_metrics = self.validate()
            
            self.scheduler.step()
            
            # 更新训练历史
            self.train_history['loss'].append(train_loss)
            self.train_history['stance_acc'].append(val_metrics['stance_accuracy'])
            self.train_history['intent_f1'].append(val_metrics['intent_macro_f1'])
            self.train_history['harmfulness_acc'].append(val_metrics['harmfulness_accuracy'])
            self.train_history['fairness_acc'].append(val_metrics['fairness_accuracy'])
            
            # 计算总训练时间
            total_time = time.time() - total_start_time
            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            
            print(f"\nEpoch {epoch+1} 完成:")
            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证损失: {val_loss:.4f}")
            print(f"  当前学习率: {self.optimizer.param_groups[0]['lr']:.2e}")
            print(f"  Epoch时间: {epoch_time/60:.1f}分钟")
            print(f"  总训练时间: {hours}小时{minutes}分钟")
            print(f"  验证指标:")
            for metric, value in val_metrics.items():
                print(f"    {metric}: {value:.4f}")
            
            # 早停机制 - 基于intent F1分数
            current_intent_f1 = val_metrics['intent_macro_f1']
            if current_intent_f1 > self.best_intent_f1:
                self.best_intent_f1 = current_intent_f1
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'best_intent_f1': self.best_intent_f1,
                    'train_history': self.train_history
                }, 'outputs/best_optimized_dmint_model.pth')
                print("✓ 保存最佳模型! (基于intent F1)")
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"⚠ 早停: {self.patience} 个epoch意图F1分数未提升")
                    break
            
            print("=" * 60)
        
        # 保存训练历史
        history_df = pd.DataFrame(self.train_history)
        history_df.to_csv('outputs/training_history.csv', index=False)
        print("训练历史已保存到 outputs/training_history.csv")

def main():
    """主函数"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 检查模型文件
    model_path = "C:/Users/LHTBS/Desktop/check919/models/chinese-roberta-wwm-ext"
    
    try:
        # 加载tokenizer和模型
        print("加载模型...")
        tokenizer = BertTokenizer.from_pretrained(model_path)
        bert_model = BertModel.from_pretrained(model_path)
        print("模型加载成功!")
        
        # 加载数据
        train_df, val_df, test_df = load_and_preprocess_data()
        
        # 计算多标签分类的类别权重
        intent_class_weights = compute_intent_class_weights(train_df)
        
        # 创建数据集
        train_dataset = TextDataset(train_df, tokenizer)
        val_dataset = TextDataset(val_df, tokenizer)
        test_dataset = TextDataset(test_df, tokenizer)
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)
        
        print(f"训练集batch数量: {len(train_loader)}")
        print(f"验证集batch数量: {len(val_loader)}")
        print(f"测试集batch数量: {len(test_loader)}")
        
        # 创建优化版DMINT模型
        model = OptimizedDMINTModel(bert_model)
        model = model.to(device)
        print("优化版DMINT模型创建成功!")
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        
        # 确保输出目录存在
        os.makedirs('outputs', exist_ok=True)
        
        # 训练模型 - 使用类别权重
        trainer = AdvancedDMINTTrainer(
            model, train_loader, val_loader, device, 
            num_epochs=8,  # 增加训练轮数
            intent_class_weights=intent_class_weights
        )
        trainer.train()
        
        # 加载最佳模型并测试
        print("\n加载最佳模型进行测试...")
        checkpoint = torch.load('outputs/best_optimized_dmint_model.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 测试模型
        model.eval()
        test_predictions = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
        test_labels = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
        gate_weights = []  # 收集门控权重
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                stance_labels = batch['stance'].to(device)
                intent_labels = batch['intent'].to(device)
                harmfulness_labels = batch['harmfulness'].to(device)
                fairness_labels = batch['fairness'].to(device)
                
                outputs = model(input_ids, attention_mask)
                
                test_predictions['stance'].extend(torch.argmax(outputs['stance'], 1).cpu().numpy())
                test_labels['stance'].extend(stance_labels.cpu().numpy())
                
                test_predictions['harmfulness'].extend(torch.argmax(outputs['harmfulness'], 1).cpu().numpy())
                test_labels['harmfulness'].extend(harmfulness_labels.cpu().numpy())
                
                test_predictions['fairness'].extend(torch.argmax(outputs['fairness'], 1).cpu().numpy())
                test_labels['fairness'].extend(fairness_labels.cpu().numpy())
                
                # Intent多标签分类 - 使用自适应阈值
                intent_probs = torch.sigmoid(outputs['intent'])
                k = max(1, int(intent_labels.sum(dim=1).float().mean().item()))
                intent_preds = torch.zeros_like(intent_probs)
                for i in range(intent_probs.size(0)):
                    topk_indices = torch.topk(intent_probs[i], k).indices
                    intent_preds[i, topk_indices] = 1
                
                test_predictions['intent'].extend(intent_preds.cpu().numpy())
                test_labels['intent'].extend(intent_labels.cpu().numpy())
                
                # 收集门控权重
                gate_weights.extend(outputs['gate_weights'].cpu().numpy())
        
        # 分析门控权重
        gate_weights = np.array(gate_weights)
        avg_gate_weights = np.mean(gate_weights, axis=0)
        print(f"\n平均门控权重 - 信念: {avg_gate_weights[0]:.4f}, 欲望: {avg_gate_weights[1]:.4f}, 计划: {avg_gate_weights[2]:.4f}")
        
        # 计算测试指标
        print("\n" + "="*50)
        print("测试集结果:")
        print("="*50)
        
        for task in ['stance', 'harmfulness', 'fairness']:
            acc = accuracy_score(test_labels[task], test_predictions[task])
            f1 = f1_score(test_labels[task], test_predictions[task], average='weighted')
            print(f"{task}: 准确率={acc:.4f}, F1={f1:.4f}")
        
        intent_acc = np.mean(np.all(
            np.array(test_predictions['intent']) == np.array(test_labels['intent']), axis=1
        ))
        intent_macro_f1 = f1_score(test_labels['intent'], test_predictions['intent'], average='macro')
        intent_micro_f1 = f1_score(test_labels['intent'], test_predictions['intent'], average='micro')
        
        print(f"intent: 精确匹配={intent_acc:.4f}, F1-macro={intent_macro_f1:.4f}, F1-micro={intent_micro_f1:.4f}")
        
        # 保存详细结果
        with open('outputs/optimized_final_results.txt', 'w', encoding='utf-8') as f:
            f.write("优化版DMINT模型最终测试结果\n")
            f.write("="*50 + "\n")
            f.write(f"训练最佳epoch: {checkpoint['epoch']}\n")
            f.write(f"最佳intent F1: {checkpoint['best_intent_f1']:.4f}\n")
            f.write(f"平均门控权重 - 信念: {avg_gate_weights[0]:.4f}, 欲望: {avg_gate_weights[1]:.4f}, 计划: {avg_gate_weights[2]:.4f}\n\n")
            
            for task in ['stance', 'harmfulness', 'fairness']:
                acc = accuracy_score(test_labels[task], test_predictions[task])
                f1 = f1_score(test_labels[task], test_predictions[task], average='weighted')
                f.write(f"{task}:\n")
                f.write(f"  准确率: {acc:.4f}\n")
                f.write(f"  F1分数: {f1:.4f}\n")
                f.write(f"  分类报告:\n")
                f.write(classification_report(test_labels[task], test_predictions[task]))
                f.write("\n")
            
            f.write(f"intent:\n")
            f.write(f"  精确匹配: {intent_acc:.4f}\n")
            f.write(f"  F1-macro: {intent_macro_f1:.4f}\n")
            f.write(f"  F1-micro: {intent_micro_f1:.4f}\n")
        
        print("\n训练完成! 详细结果已保存到 outputs/optimized_final_results.txt")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()