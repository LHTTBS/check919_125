"""
Fourteen_mindspore.py - 增强版DMINT模型，融合评论数据(MindSpore版本)
在Thirteen版基础上增加评论数据，从数据种类层面提高训练效果
"""

import pandas as pd
import json
import os
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.dataset import Dataset, GeneratorDataset, transforms
from mindspore.nn import Cell
from mindspore.common.initializer import Normal
from mindspore.train import Model, Callback
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.nn.learning_rate_schedule import LearningRateSchedule
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
from typing import Dict, List, Tuple
import time
from collections import Counter, deque
import math

# 设置设备
ms.set_context(mode=ms.GRAPH_MODE, device_target="GPU" if ms.get_context("device_target") == "GPU" else "CPU")
device = ms.get_context("device_target")

# 设置模型路径
MODEL_PATH = "models/chinese-roberta-wwm-ext"

class WarmupPolyLR(LearningRateSchedule):
    """Warmup + 多项式衰减学习率调度器"""
    
    def __init__(self, total_epochs, steps_per_epoch, warmup_epochs=2, poly_exp=0.9, min_lr=1e-6, base_lr=2e-5):
        super(WarmupPolyLR, self).__init__()
        self.total_steps = total_epochs * steps_per_epoch
        self.warmup_steps = warmup_epochs * steps_per_epoch
        self.poly_exp = poly_exp
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.cast = ops.Cast()
        
    def construct(self, global_step):
        global_step = self.cast(global_step, ms.float32)
        
        if global_step <= self.warmup_steps:
            # Warmup阶段：线性增加
            lr_scale = global_step / self.warmup_steps
            new_lr = self.base_lr * lr_scale
        else:
            # 多项式衰减
            progress = (global_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr_scale = (1.0 - progress) ** self.poly_exp
            new_lr = ops.maximum(self.base_lr * lr_scale, self.min_lr)
        
        return new_lr

class EnhancedTextDataset:
    """增强版文本数据集，添加评论数据和平衡处理"""
    
    def __init__(self, dataframe, tokenizer, max_length=256, phase="train"):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.phase = phase
        
        # 标签映射
        self.stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
        self.fairness_map = {'Tinted': 0, 'Fairness': 1}
        self.harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
        
        # Intent是多标签分类
        self.intent_labels = ['Political_interest', 'Economic_interest', 
                             'Psychological_fulfillment', 'Public_interest']
        
        # 加载评论数据
        self.id_post_mapping, self.post_data = self.load_comment_data()
        
        # 分析数据分布
        self.analyze_data_distribution()
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 获取基础文本
        base_text = str(row['text']) if 'text' in row else "default text"
        
        # 获取增强文本（包含评论）
        enhanced_text = self.get_enhanced_text(row['id'], base_text)
        
        # 编码文本
        encoding = self.tokenizer(
            enhanced_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='np'
        )
        
        # 获取标签 - 添加容错处理
        stance = self.stance_map.get(str(row['stance']), 1)  # 默认Neither
        fairness = self.fairness_map.get(str(row['fairness']), 0)  # 默认Tinted
        harmfulness = self.harmfulness_map.get(str(row['harmfulness']), 0)  # 默认Harmful
        intent = self.encode_intent(row['intent'])
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'stance': np.array(stance, dtype=np.int32),
            'intent': np.array(intent, dtype=np.float32),
            'fairness': np.array(fairness, dtype=np.int32),
            'harmfulness': np.array(harmfulness, dtype=np.int32),
            'text_length': np.array(len(enhanced_text), dtype=np.int32)
        }
    
    def load_comment_data(self):
        """加载评论相关数据"""
        data_dir = "data/"
        
        # 加载id_post_pair映射
        id_post_path = os.path.join(data_dir, "id_post_pair.json")
        id_post_mapping = {}
        if os.path.exists(id_post_path):
            with open(id_post_path, 'r', encoding='utf-8') as f:
                id_post_mapping = json.load(f)
            print(f"加载了 {len(id_post_mapping)} 个ID到帖子的映射")
        
        # 加载帖子数据
        post_path = os.path.join(data_dir, "post.json")
        post_data = {}
        if os.path.exists(post_path):
            with open(post_path, 'r', encoding='utf-8') as f:
                posts = json.load(f)
                for post in posts:
                    post_data[post['pid']] = post
            print(f"加载了 {len(post_data)} 个帖子数据")
        
        # 加载帖子文档数据（备用）
        post_docs_path = os.path.join(data_dir, "post_docs.json")
        post_docs_data = {}
        if os.path.exists(post_docs_path):
            with open(post_docs_path, 'r', encoding='utf-8') as f:
                post_docs = json.load(f)
                for doc in post_docs:
                    post_docs_data[doc['post_id']] = doc
            print(f"加载了 {len(post_docs_data)} 个帖子文档数据")
        
        return id_post_mapping, post_data
    
    def get_comment_tree_text(self, post_id):
        """获取帖子及其评论树的完整文本"""
        if post_id not in self.post_data:
            return ""
        
        # 使用BFS遍历评论树
        all_texts = []
        queue = deque([post_id])
        
        while queue:
            current_pid = queue.popleft()
            if current_pid in self.post_data:
                post = self.post_data[current_pid]
                # 添加当前帖子/评论的文本
                if 'content' in post and post['content']:
                    all_texts.append(post['content'])
                
                # 添加子评论
                if 'child' in post:
                    for child_pid in post['child']:
                        queue.append(child_pid)
        
        return " ".join(all_texts)
    
    def get_enhanced_text(self, row_id, original_text):
        """获取增强的文本（原始文本 + 评论数据）"""
        str_id = str(row_id)
        
        # 如果ID在映射中，获取对应的帖子ID
        if str_id in self.id_post_mapping:
            post_id = self.id_post_mapping[str_id]
            comment_text = self.get_comment_tree_text(post_id)
            
            if comment_text:
                # 合并原始文本和评论文本
                enhanced_text = f"{original_text} [评论上下文] {comment_text}"
                return enhanced_text[:5000]  # 限制总长度
        
        return original_text
    
    def analyze_data_distribution(self):
        """分析数据分布，识别问题"""
        print(f"\n=== {self.phase}集数据分布分析 ===")
        
        # Stance分布
        stance_counts = Counter(self.data['stance'])
        print(f"Stance分布: {dict(stance_counts)}")
        
        # Intent分布分析
        intent_label_counts = [0] * len(self.intent_labels)
        intent_combinations = Counter()
        
        for idx, row in self.data.iterrows():
            intent_str = str(row['intent'])
            if pd.isna(intent_str):
                continue
                
            intent_list = intent_str.split('&')
            intent_combinations[intent_str] += 1
            
            for i, label in enumerate(self.intent_labels):
                if label in intent_list:
                    intent_label_counts[i] += 1
        
        print(f"Intent标签分布: {dict(zip(self.intent_labels, intent_label_counts))}")
        print(f"前5个Intent组合: {intent_combinations.most_common(5)}")
        
        # 特别关注Psychological_fulfillment
        psych_idx = self.intent_labels.index('Psychological_fulfillment')
        psych_count = intent_label_counts[psych_idx]
        print(f"Psychological_fulfillment样本数: {psych_count} (占比: {psych_count/len(self.data)*100:.2f}%)")
        
        # Fairness分布
        fairness_counts = Counter(self.data['fairness'])
        print(f"Fairness分布: {dict(fairness_counts)}")
        
        # Harmfulness分布
        harmfulness_counts = Counter(self.data['harmfulness'])
        print(f"Harmfulness分布: {dict(harmfulness_counts)}")
        
        # 分析评论数据覆盖情况
        comment_coverage = 0
        for idx, row in self.data.iterrows():
            str_id = str(row['id'])
            if str_id in self.id_post_mapping:
                comment_coverage += 1
        
        print(f"评论数据覆盖: {comment_coverage}/{len(self.data)} ({comment_coverage/len(self.data)*100:.2f}%)")
    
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

class OptimizedMultiScaleFeatureExtractor(Cell):
    """优化版多尺度特征提取器"""
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(OptimizedMultiScaleFeatureExtractor, self).__init__()
        
        # 多尺度卷积层
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=1, padding=0, pad_mode='pad')   # 单词语义
        self.conv2 = nn.Conv1d(input_dim, 64, kernel_size=2, padding=1, pad_mode='pad')   # 二元关系
        self.conv3 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1, pad_mode='pad')   # 三元短语
        self.conv4 = nn.Conv1d(input_dim, 64, kernel_size=5, padding=2, pad_mode='pad')   # 短句模式
        self.conv5 = nn.Conv1d(input_dim, 64, kernel_size=7, padding=3, pad_mode='pad')   # 长距离依赖
        
        # 残差连接
        self.residual = nn.SequentialCell(
            nn.Conv1d(input_dim, 320, kernel_size=1, pad_mode='pad'),
            nn.BatchNorm1d(320)
        )
        
        # 特征融合网络
        self.fusion = nn.SequentialCell(
            nn.Dense(320, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Dense(512, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm((output_dim,))
        )
        
        self.relu = nn.ReLU()
        self.adaptive_avg_pool1d = ops.AdaptiveAvgPool1D(1)
        self.squeeze = ops.Squeeze(-1)
        self.cat = ops.Concat(1)
    
    def construct(self, x: ms.Tensor) -> ms.Tensor:
        # 转置为卷积需要的格式 [batch_size, hidden_size, seq_len]
        x_input = ops.transpose(x, (0, 2, 1))
        
        # 多尺度卷积
        feat1 = self.relu(self.conv1(x_input))
        feat2 = self.relu(self.conv2(x_input))
        feat3 = self.relu(self.conv3(x_input))
        feat4 = self.relu(self.conv4(x_input))
        feat5 = self.relu(self.conv5(x_input))
        
        # 全局平均池化
        pool1 = self.squeeze(self.adaptive_avg_pool1d(feat1))
        pool2 = self.squeeze(self.adaptive_avg_pool1d(feat2))
        pool3 = self.squeeze(self.adaptive_avg_pool1d(feat3))
        pool4 = self.squeeze(self.adaptive_avg_pool1d(feat4))
        pool5 = self.squeeze(self.adaptive_avg_pool1d(feat5))
        
        # 拼接多尺度特征 + 残差连接
        multi_scale_features = self.cat([pool1, pool2, pool3, pool4, pool5])
        residual_features = self.squeeze(self.adaptive_avg_pool1d(self.residual(x_input)))
        
        # 特征融合
        fused_features = self.fusion(multi_scale_features + residual_features)
        
        return fused_features

class EnhancedDifferentiatedFeatureExtractor(Cell):
    """增强版差异化特征提取器"""
    
    def __init__(self, perspective_type: str, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(EnhancedDifferentiatedFeatureExtractor, self).__init__()
        self.perspective_type = perspective_type
        
        if perspective_type == "belief":
            # 信念视角：更深网络 + 自注意力
            self.feature_net = nn.SequentialCell(
                nn.Dense(input_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(512, 384),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(384, output_dim),
            )
            self.attention = nn.MultiheadAttention(output_dim, 4, dropout=dropout, batch_first=True)
            
        elif perspective_type == "desire":
            # 欲望视角：中等深度 + 通道注意力
            self.feature_net = nn.SequentialCell(
                nn.Dense(input_dim, 448),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(448, output_dim),
            )
            self.channel_attention = nn.SequentialCell(
                nn.Dense(output_dim, output_dim // 4),
                nn.ReLU(),
                nn.Dense(output_dim // 4, output_dim),
                nn.Sigmoid()
            )
        else:  # plan
            # 计划视角：更浅网络 + 残差连接
            self.feature_net = nn.SequentialCell(
                nn.Dense(input_dim, 320),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(320, output_dim),
            )
            self.residual = nn.Dense(input_dim, output_dim)
        
        self.layer_norm = nn.LayerNorm((output_dim,))
        self.dropout = nn.Dropout(dropout)
        self.unsqueeze = ops.Unsqueeze(1)
        self.squeeze = ops.Squeeze(1)
    
    def construct(self, x: ms.Tensor) -> ms.Tensor:
        if self.perspective_type == "belief":
            features = self.feature_net(x)
            # 自注意力增强
            features_attn = self.unsqueeze(features)
            attended, _ = self.attention(features_attn, features_attn, features_attn)
            features = features + self.squeeze(attended)
            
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

class CorrelationEnhancedIntentClassifier(Cell):
    """相关性增强的意图分类器 - 专门解决Psychological_fulfillment问题"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.2):
        super(CorrelationEnhancedIntentClassifier, self).__init__()
        
        # 为Psychological_fulfillment创建专用路径
        self.psych_special_head = nn.SequentialCell(
            nn.Dense(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),  # 更少的dropout
            nn.Dense(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Dense(64, 1)
        )
        
        # 其他意图的共享网络
        self.shared_net = nn.SequentialCell(
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, num_intents - 1)  # 除了Psychological_fulfillment
        )
        
        # 标签相关性矩阵 - 可学习参数
        self.label_correlation = ms.Parameter(ms.Tensor(np.eye(num_intents), ms.float32))
        
        # 注意力机制捕捉标签间关系
        self.attention = nn.MultiheadAttention(
            embed_dim=num_intents, 
            num_heads=2,
            dropout=dropout,
            batch_first=True
        )
        
        self.num_intents = num_intents
        self.cat = ops.Concat(1)
        self.unsqueeze = ops.Unsqueeze(1)
        self.squeeze = ops.Squeeze(1)
    
    def construct(self, x: ms.Tensor) -> ms.Tensor:
        batch_size = x.shape[0]
        
        # Psychological_fulfillment专用预测
        psych_logit = self.psych_special_head(x)  # [batch_size, 1]
        
        # 其他意图的共享预测
        other_logits = self.shared_net(x)  # [batch_size, num_intents-1]
        
        # 合并所有logits
        intent_logits = self.cat([other_logits[:, :1], psych_logit, other_logits[:, 1:]])
        
        # 应用标签相关性矩阵
        correlated_logits = ops.matmul(intent_logits, self.label_correlation)
        
        # 使用注意力机制进一步建模标签关系
        logits_reshaped = self.unsqueeze(correlated_logits)  # [batch_size, 1, num_intents]
        attended_logits, _ = self.attention(logits_reshaped, logits_reshaped, logits_reshaped)
        attended_logits = self.squeeze(attended_logits)
        
        # 残差连接
        final_logits = correlated_logits + 0.3 * attended_logits
        
        return final_logits

class EnhancedFairnessClassifier(Cell):
    """增强版公平性分类器"""
    
    def __init__(self, feature_dim: int = 256, dropout: float = 0.2):
        super(EnhancedFairnessClassifier, self).__init__()
        
        # 更深的网络结构来捕捉公平性特征
        self.fairness_net = nn.SequentialCell(
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(64, 2)  # Tinted, Fairness
        )
        
        # 注意力机制聚焦关键特征
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        self.unsqueeze = ops.Unsqueeze(1)
        self.squeeze = ops.Squeeze(1)
    
    def construct(self, x: ms.Tensor) -> ms.Tensor:
        # 使用注意力机制增强特征
        x_reshaped = self.unsqueeze(x)  # [batch_size, 1, feature_dim]
        attended_x, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        attended_x = self.squeeze(attended_x)
        
        # 残差连接
        enhanced_features = x + 0.2 * attended_x
        
        # 分类
        fairness_logits = self.fairness_net(enhanced_features)
        
        return fairness_logits

class AdvancedGatedIntentAggregator(Cell):
    """高级门控意图聚合器"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.1):
        super(AdvancedGatedIntentAggregator, self).__init__()
        
        # 多层次门控机制
        self.gate_network = nn.SequentialCell(
            nn.Dense(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(feature_dim, 3),  # 3个视角的权重
            nn.Softmax(axis=1)
        )
        
        # 特征融合网络
        self.fusion_network = nn.SequentialCell(
            nn.Dense(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(feature_dim * 2),
            nn.Dense(feature_dim * 2, feature_dim),
            nn.LayerNorm((feature_dim,))
        )
        
        # 使用相关性增强的意图分类器
        self.intent_classifier = CorrelationEnhancedIntentClassifier(feature_dim, num_intents, dropout)
        
        self.cat = ops.Concat(1)
    
    def construct(self, belief_features: ms.Tensor, desire_features: ms.Tensor, 
                plan_features: ms.Tensor) -> Dict[str, ms.Tensor]:
        
        # 拼接所有视角特征
        concatenated = self.cat([belief_features, desire_features, plan_features])
        
        # 计算门控权重
        gate_weights = self.gate_network(concatenated)  # [batch_size, 3]
        
        # 应用门控权重的加权融合
        weighted_belief = belief_features * gate_weights[:, 0:1]
        weighted_desire = desire_features * gate_weights[:, 1:2]
        weighted_plan = plan_features * gate_weights[:, 2:3]
        
        # 拼接加权特征
        weighted_concatenated = self.cat([weighted_belief, weighted_desire, weighted_plan])
        
        # 特征融合
        fused_features = self.fusion_network(weighted_concatenated)
        
        # 意图分类
        intent_logits = self.intent_classifier(fused_features)
        
        return {
            'intent_logits': intent_logits,
            'fused_features': fused_features,
            'gate_weights': gate_weights
        }

class FourteenDMINTModel(Cell):
    """Fourteen版DMINT模型 - 融合评论数据和所有优化"""
    
    def __init__(self, bert_model, hidden_size: int = 768, feature_dim: int = 256, dropout: float = 0.3):
        super(FourteenDMINTModel, self).__init__()
        
        self.bert = bert_model
        
        # 使用优化版多尺度特征提取器
        self.multi_scale_extractor = OptimizedMultiScaleFeatureExtractor(hidden_size, feature_dim, dropout)
        
        # 使用增强版差异化特征提取器
        self.belief_extractor = EnhancedDifferentiatedFeatureExtractor("belief", hidden_size, feature_dim, dropout)
        self.desire_extractor = EnhancedDifferentiatedFeatureExtractor("desire", hidden_size, feature_dim, dropout)
        self.plan_extractor = EnhancedDifferentiatedFeatureExtractor("plan", hidden_size, feature_dim, dropout)
        
        # 使用高级门控意图聚合器
        self.intent_aggregator = AdvancedGatedIntentAggregator(feature_dim, 4, dropout)
        
        # 任务特定的分类器
        self.stance_classifier = nn.SequentialCell(
            nn.Dense(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, 3)  # Against, Neither, Favor
        )
        
        self.harmfulness_classifier = nn.SequentialCell(
            nn.Dense(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, 2)  # Harmful, Unharmful
        )
        
        # 使用增强版公平性分类器
        self.fairness_classifier = EnhancedFairnessClassifier(feature_dim, dropout)
        
        self.dropout = nn.Dropout(dropout)
        self.cat = ops.Concat(1)
    
    def construct(self, input_ids: ms.Tensor, attention_mask: ms.Tensor) -> Dict[str, ms.Tensor]:
        # BERT特征提取
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = bert_output.last_hidden_state
        cls_features = bert_output.pooler_output
        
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
        stance_input = self.cat([multi_scale_features, belief_features])
        stance_logits = self.stance_classifier(stance_input)
        
        harmfulness_input = self.cat([multi_scale_features, plan_features])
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
            'gate_weights': intent_output['gate_weights']
        }

class DMINTLossCell(Cell):
    """自定义损失函数Cell"""
    def __init__(self, network, intent_class_weights=None):
        super(DMINTLossCell, self).__init__(auto_prefix=False)
        self.network = network
        self.criterion_stance = nn.CrossEntropyLoss()
        if intent_class_weights is not None:
            self.criterion_intent = nn.BCEWithLogitsLoss(weight=intent_class_weights)
        else:
            self.criterion_intent = nn.BCEWithLogitsLoss()
        self.criterion_harmfulness = nn.CrossEntropyLoss()
        self.criterion_fairness = nn.CrossEntropyLoss()
        self.reduce_mean = ops.ReduceMean()

    def construct(self, input_ids, attention_mask, stance, intent, fairness, harmfulness):
        outputs = self.network(input_ids, attention_mask)
        
        loss_stance = self.criterion_stance(outputs['stance'], stance)
        loss_intent = self.criterion_intent(outputs['intent'], intent)
        loss_harmfulness = self.criterion_harmfulness(outputs['harmfulness'], harmfulness)
        loss_fairness = self.criterion_fairness(outputs['fairness'], fairness)
        
        # 动态权重调整
        total_loss = (1.2 * loss_stance + 2.5 * loss_intent + 
                     1.2 * loss_harmfulness + 1.8 * loss_fairness)
                     
        return total_loss

class EvalCallback(Callback):
    """自定义评估回调函数"""
    def __init__(self, model, eval_dataset, eval_per_epochs=1):
        self.model = model
        self.eval_dataset = eval_dataset
        self.eval_per_epochs = eval_per_epochs
        self.best_val_loss = float('inf')
        self.best_intent_f1 = 0.0
        self.best_psych_f1 = 0.0
        self.patience = 8
        self.counter = 0
        self.intent_labels = ['Political_interest', 'Economic_interest', 
                             'Psychological_fulfillment', 'Public_interest']

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        epoch = cb_params.cur_epoch_num
        
        if epoch % self.eval_per_epochs == 0:
            print(f"\n===== 开始第{epoch}轮评估 =====")
            self.model.set_train(False)
            
            total_loss = 0
            all_preds = {
                'stance': [], 'intent': [], 
                'harmfulness': [], 'fairness': []
            }
            all_labels = {
                'stance': [], 'intent': [], 
                'harmfulness': [], 'fairness': []
            }
            
            for data in self.eval_dataset.create_dict_iterator():
                input_ids = data['input_ids']
                attention_mask = data['attention_mask']
                stance = data['stance']
                intent = data['intent']
                fairness = data['fairness']
                harmfulness = data['harmfulness']
                
                outputs = self.model(input_ids, attention_mask)
                
                # 计算损失
                loss_stance = nn.CrossEntropyLoss()(outputs['stance'], stance)
                loss_intent = nn.BCEWithLogitsLoss()(outputs['intent'], intent)
                loss_harmfulness = nn.CrossEntropyLoss()(outputs['harmfulness'], harmfulness)
                loss_fairness = nn.CrossEntropyLoss()(outputs['fairness'], fairness)
                
                total_loss += (1.2 * loss_stance + 2.5 * loss_intent + 
                              1.2 * loss_harmfulness + 1.8 * loss_fairness).asnumpy()
                
                # 收集预测结果
                all_preds['stance'].extend(ops.Argmax(axis=1)(outputs['stance']).asnumpy())
                all_labels['stance'].extend(stance.asnumpy())
                
                # Intent使用0.5作为阈值
                intent_pred = ops.Sigmoid()(outputs['intent']) > 0.5
                all_preds['intent'].extend(intent_pred.asnumpy())
                all_labels['intent'].extend(intent.asnumpy())
                
                all_preds['harmfulness'].extend(ops.Argmax(axis=1)(outputs['harmfulness']).asnumpy())
                all_labels['harmfulness'].extend(harmfulness.asnumpy())
                
                all_preds['fairness'].extend(ops.Argmax(axis=1)(outputs['fairness']).asnumpy())
                all_labels['fairness'].extend(fairness.asnumpy())
            
            # 计算评估指标
            avg_loss = total_loss / len(self.eval_dataset)
            stance_acc = accuracy_score(all_labels['stance'], all_preds['stance'])
            harmfulness_acc = accuracy_score(all_labels['harmfulness'], all_preds['harmfulness'])
            fairness_acc = accuracy_score(all_labels['fairness'], all_preds['fairness'])
            
            # Intent的F1分数
            intent_f1_micro = f1_score(all_labels['intent'], all_preds['intent'], average='micro')
            intent_f1_macro = f1_score(all_labels['intent'], all_preds['intent'], average='macro')
            
            # 单独计算Psychological_fulfillment的F1
            psych_idx = self.intent_labels.index('Psychological_fulfillment')
            psych_preds = [p[psych_idx] for p in all_preds['intent']]
            psych_labels = [l[psych_idx] for l in all_labels['intent']]
            psych_f1 = f1_score(psych_labels, psych_preds)
            
            print(f"验证集平均损失: {avg_loss:.4f}")
            print(f"Stance准确率: {stance_acc:.4f}")
            print(f"Harmfulness准确率: {harmfulness_acc:.4f}")
            print(f"Fairness准确率: {fairness_acc:.4f}")
            print(f"Intent F1(micro): {intent_f1_micro:.4f}, F1(macro): {intent_f1_macro:.4f}")
            print(f"Psychological_fulfillment F1: {psych_f1:.4f}")
            
            # 早停机制
            if avg_loss < self.best_val_loss:
                self.best_val_loss = avg_loss
                self.best_intent_f1 = intent_f1_macro
                self.best_psych_f1 = psych_f1
                self.counter = 0
                print(f"更新最佳模型，最佳验证损失: {self.best_val_loss:.4f}")
            else:
                self.counter += 1
                print(f"早停计数器: {self.counter}/{self.patience}")
                if self.counter >= self.patience:
                    print(f"早停触发，停止训练")
                    run_context.request_stop()
            
            self.model.set_train(True)

def compute_enhanced_class_weights(train_df):
    """计算增强的类别权重，特别优化Psychological_fulfillment"""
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
    
    print(f"Intent标签分布: {dict(zip(intent_labels, label_counts))}")
    
    # 特别处理Psychological_fulfillment
    psych_idx = intent_labels.index('Psychological_fulfillment')
    psych_count = label_counts[psych_idx]
    
    # 动态权重调整策略
    base_weights = []
    for i, count in enumerate(label_counts):
        if count > 0:
            if i == psych_idx and psych_count < 500:  # Psychological_fulfillment样本过少
                # 给予更高的权重
                weight = total_samples / (len(intent_labels) * count) * 3.0
                print(f"Psychological_fulfillment样本过少({psych_count})，应用3倍权重: {weight:.2f}")
            else:
                weight = total_samples / (len(intent_labels) * count)
        else:
            weight = 1.0
        base_weights.append(weight)
    
    print(f"增强后Intent类别权重: {dict(zip(intent_labels, [f'{w:.2f}' for w in base_weights]))}")
    
    return ms.Tensor(base_weights, dtype=ms.float32)

def load_and_preprocess_data():
    """加载和预处理数据，包含评论数据"""
    data_dir = "data/"
    
    # 加载CSV数据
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
    
    def get_base_text_content(row_id):
        """获取基础文本内容（不包含评论）"""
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
    
    # 为数据框添加基础文本列（后续会在EnhancedTextDataset中增强）
    train_df['text'] = train_df['id'].apply(get_base_text_content)
    val_df['text'] = val_df['id'].apply(get_base_text_content)
    test_df['text'] = test_df['id'].apply(get_base_text_content)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    return train_df, val_df, test_df

def run_training():
    """运行训练流程"""
    # 加载和预处理数据
    train_df, val_df, test_df = load_and_preprocess_data()
    
    # 加载分词器
    from mindnlp.transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    
    # 创建数据集
    train_dataset = EnhancedTextDataset(train_df, tokenizer, max_length=256, phase="train")
    val_dataset = EnhancedTextDataset(val_df, tokenizer, max_length=256, phase="val")
    test_dataset = EnhancedTextDataset(test_df, tokenizer, max_length=256, phase="test")
    
    # 转换为MindSpore数据集
    def create_ms_dataset(dataset, batch_size=16, shuffle=True):
        generator_dataset = GeneratorDataset(dataset, 
                                           column_names=['input_ids', 'attention_mask', 'stance', 
                                                        'intent', 'fairness', 'harmfulness', 'text_length'])
        if shuffle:
            generator_dataset = generator_dataset.shuffle(buffer_size=len(dataset))
        return generator_dataset.batch(batch_size)
    
    batch_size = 16
    train_ms_dataset = create_ms_dataset(train_dataset, batch_size=batch_size, shuffle=True)
    val_ms_dataset = create_ms_dataset(val_dataset, batch_size=batch_size, shuffle=False)
    test_ms_dataset = create_ms_dataset(test_dataset, batch_size=batch_size, shuffle=False)
    
    # 计算类别权重
    intent_class_weights = compute_enhanced_class_weights(train_df)
    
    # 加载预训练BERT模型
    from mindnlp.transformers import BertModel
    bert_model = BertModel.from_pretrained(MODEL_PATH)
    
    # 创建模型
    model = FourteenDMINTModel(bert_model, hidden_size=768, feature_dim=256, dropout=0.3)
    
    # 定义训练参数
    num_epochs = 10
    steps_per_epoch = train_ms_dataset.get_dataset_size()
    
    # 定义学习率调度器
    lr_schedule = WarmupPolyLR(
        total_epochs=num_epochs,
        steps_per_epoch=steps_per_epoch,
        warmup_epochs=2,
        poly_exp=0.9,
        min_lr=1e-6,
        base_lr=2e-5
    )
    
    # 定义优化器
    optimizer = nn.AdamW(
        model.trainable_params(),
        learning_rate=lr_schedule,
        weight_decay=0.01
    )
    
    # 定义损失网络
    loss_cell = DMINTLossCell(model, intent_class_weights)
    train_one_step_cell = nn.TrainOneStepCell(loss_cell, optimizer)
    train_one_step_cell.set_train()
    
    # 配置模型检查点
    config_ck = CheckpointConfig(save_checkpoint_steps=steps_per_epoch, keep_checkpoint_max=5)
    ckpoint_callback = ModelCheckpoint(prefix="fourteen_dmint", directory="./checkpoints", config=config_ck)
    
    # 定义评估模型
    eval_model = model
    
    # 定义评估回调
    eval_callback = EvalCallback(eval_model, val_ms_dataset)
    
    # 训练模型
    print("开始训练...")
    model = Model(train_one_step_cell)
    model.train(num_epochs, train_ms_dataset, 
               callbacks=[TimeMonitor(steps_per_epoch), LossMonitor(), ckpoint_callback, eval_callback],
               dataset_sink_mode=False)
    
    print("训练完成!")

if __name__ == "__main__":
    run_training()