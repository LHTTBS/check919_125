"""
Fourteen_mindspore_full.py - 增强版DMINT模型，融合评论数据（完整MindSpore版本）
在Thirteen版基础上增加评论数据，从数据种类层面提高训练效果
"""

import pandas as pd
import json
import os
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, context
from mindspore.dataset import GeneratorDataset
from mindspore.nn import Cell
from mindspore.train import Model, LossMonitor, TimeMonitor, Callback
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig
from mindspore.nn.optim import AdamWeightDecay
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
from typing import Dict, List, Tuple
import time
from collections import Counter, deque
import math
import sys
from datetime import datetime

# 设置设备
context.set_context(mode=context.GRAPH_MODE, device_target="GPU" if context.get_context("device_target") == "GPU" else "CPU")
device = context.get_context("device_target")
print(f"使用设备: {device}")

# 设置模型路径
MODEL_PATH = "models/chinese-roberta-wwm-ext"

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
            return_tensors='ms'
        )
        
        # 获取标签 - 添加容错处理
        stance = self.stance_map.get(str(row['stance']), 1)  # 默认Neither
        fairness = self.fairness_map.get(str(row['fairness']), 0)  # 默认Tinted
        harmfulness = self.harmfulness_map.get(str(row['harmfulness']), 0)  # 默认Harmful
        intent = self.encode_intent(row['intent'])
        
        return (
            encoding['input_ids'].flatten(),
            encoding['attention_mask'].flatten(),
            np.array(stance, dtype=np.int32),
            np.array(intent, dtype=np.float32),
            np.array(fairness, dtype=np.int32),
            np.array(harmfulness, dtype=np.int32)
        )
    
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
        else:
            print(f"警告: 未找到 {id_post_path}")
        
        # 加载帖子数据
        post_path = os.path.join(data_dir, "post.json")
        post_data = {}
        if os.path.exists(post_path):
            with open(post_path, 'r', encoding='utf-8') as f:
                posts = json.load(f)
                for post in posts:
                    post_data[post['pid']] = post
            print(f"加载了 {len(post_data)} 个帖子数据")
        else:
            print(f"警告: 未找到 {post_path}")
        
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

class OptimizedMultiScaleFeatureExtractor(nn.Cell):
    """优化版多尺度特征提取器"""
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(OptimizedMultiScaleFeatureExtractor, self).__init__()
        
        # 多尺度卷积层
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=1, padding=0, pad_mode='pad')
        self.conv2 = nn.Conv1d(input_dim, 64, kernel_size=2, padding=1, pad_mode='pad')
        self.conv3 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1, pad_mode='pad')
        self.conv4 = nn.Conv1d(input_dim, 64, kernel_size=5, padding=2, pad_mode='pad')
        self.conv5 = nn.Conv1d(input_dim, 64, kernel_size=7, padding=3, pad_mode='pad')
        
        # 残差连接
        self.residual = nn.SequentialCell([
            nn.Conv1d(input_dim, 320, kernel_size=1, pad_mode='pad'),
            nn.BatchNorm1d(320)
        ])
        
        # 特征融合网络
        self.fusion = nn.SequentialCell([
            nn.Dense(320, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Dense(512, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm((output_dim,))
        ])
        
        self.relu = nn.ReLU()
        self.squeeze = ops.Squeeze(-1)
        self.concat = ops.Concat(axis=1)
        self.transpose = ops.Transpose()
        
    def construct(self, x):
        # 转置为卷积需要的格式 [batch_size, hidden_size, seq_len]
        x_input = self.transpose(x, (0, 2, 1))
        
        # 多尺度卷积
        feat1 = self.relu(self.conv1(x_input))
        feat2 = self.relu(self.conv2(x_input))
        feat3 = self.relu(self.conv3(x_input))
        feat4 = self.relu(self.conv4(x_input))
        feat5 = self.relu(self.conv5(x_input))
        
        # 全局平均池化
        pool1 = self.squeeze(ops.adaptive_avg_pool1d(feat1, 1))
        pool2 = self.squeeze(ops.adaptive_avg_pool1d(feat2, 1))
        pool3 = self.squeeze(ops.adaptive_avg_pool1d(feat3, 1))
        pool4 = self.squeeze(ops.adaptive_avg_pool1d(feat4, 1))
        pool5 = self.squeeze(ops.adaptive_avg_pool1d(feat5, 1))
        
        # 拼接多尺度特征 + 残差连接
        multi_scale_features = self.concat([pool1, pool2, pool3, pool4, pool5])
        residual_features = self.squeeze(ops.adaptive_avg_pool1d(self.residual(x_input), 1))
        
        # 特征融合
        fused_features = self.fusion(multi_scale_features + residual_features)
        
        return fused_features

class EnhancedDifferentiatedFeatureExtractor(nn.Cell):
    """增强版差异化特征提取器"""
    
    def __init__(self, perspective_type: str, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(EnhancedDifferentiatedFeatureExtractor, self).__init__()
        self.perspective_type = perspective_type
        
        if perspective_type == "belief":
            # 信念视角：更深网络 + 自注意力
            self.feature_net = nn.SequentialCell([
                nn.Dense(input_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(512, 384),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(384, output_dim),
            ])
            self.attention = nn.MultiheadAttention(output_dim, 4, dropout=dropout, batch_first=True)
            
        elif perspective_type == "desire":
            # 欲望视角：中等深度 + 通道注意力
            self.feature_net = nn.SequentialCell([
                nn.Dense(input_dim, 448),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(448, output_dim),
            ])
            self.channel_attention = nn.SequentialCell([
                nn.Dense(output_dim, output_dim // 4),
                nn.ReLU(),
                nn.Dense(output_dim // 4, output_dim),
                nn.Sigmoid()
            ])
        else:  # plan
            # 计划视角：更浅网络 + 残差连接
            self.feature_net = nn.SequentialCell([
                nn.Dense(input_dim, 320),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Dense(320, output_dim),
            ])
            self.residual = nn.Dense(input_dim, output_dim)
        
        self.layer_norm = nn.LayerNorm((output_dim,))
        self.dropout = nn.Dropout(dropout)
        self.unsqueeze = ops.ExpandDims()
        self.squeeze = ops.Squeeze(1)
        
    def construct(self, x):
        if self.perspective_type == "belief":
            features = self.feature_net(x)
            # 自注意力增强
            features_attn = self.unsqueeze(features, 1)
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

class CorrelationEnhancedIntentClassifier(nn.Cell):
    """相关性增强的意图分类器 - 专门解决Psychological_fulfillment问题"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.2):
        super(CorrelationEnhancedIntentClassifier, self).__init__()
        
        # 为Psychological_fulfillment创建专用路径
        self.psych_special_head = nn.SequentialCell([
            nn.Dense(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Dense(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Dense(64, 1)
        ])
        
        # 其他意图的共享网络
        self.shared_net = nn.SequentialCell([
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, num_intents - 1)
        ])
        
        # 标签相关性矩阵 - 可学习参数
        self.label_correlation = ms.Parameter(Tensor(np.eye(num_intents, dtype=np.float32)))
        
        # 注意力机制捕捉标签间关系
        self.attention = nn.MultiheadAttention(num_intents, 2, dropout=dropout, batch_first=True)
        
        self.num_intents = num_intents
        self.concat = ops.Concat(axis=1)
        self.unsqueeze = ops.ExpandDims()
        self.squeeze = ops.Squeeze(1)
        
    def construct(self, x):
        # Psychological_fulfillment专用预测
        psych_logit = self.psych_special_head(x)  # [batch_size, 1]
        
        # 其他意图的共享预测
        other_logits = self.shared_net(x)  # [batch_size, num_intents-1]
        
        # 合并所有logits
        intent_logits = self.concat([other_logits[:, :1], psych_logit, other_logits[:, 1:]])
        
        # 应用标签相关性矩阵
        correlated_logits = ops.matmul(intent_logits, self.label_correlation)
        
        # 使用注意力机制进一步建模标签关系
        logits_reshaped = self.unsqueeze(correlated_logits, 1)
        attended_logits, _ = self.attention(logits_reshaped, logits_reshaped, logits_reshaped)
        attended_logits = self.squeeze(attended_logits)
        
        # 残差连接
        final_logits = correlated_logits + 0.3 * attended_logits
        
        return final_logits

class EnhancedFairnessClassifier(nn.Cell):
    """增强版公平性分类器"""
    
    def __init__(self, feature_dim: int = 256, dropout: float = 0.2):
        super(EnhancedFairnessClassifier, self).__init__()
        
        # 更深的网络结构来捕捉公平性特征
        self.fairness_net = nn.SequentialCell([
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(64, 2)
        ])
        
        # 注意力机制聚焦关键特征
        self.attention = nn.MultiheadAttention(feature_dim, 4, dropout=dropout, batch_first=True)
        
        self.unsqueeze = ops.ExpandDims()
        self.squeeze = ops.Squeeze(1)
        
    def construct(self, x):
        # 使用注意力机制增强特征
        x_reshaped = self.unsqueeze(x, 1)
        attended_x, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        attended_x = self.squeeze(attended_x)
        
        # 残差连接
        enhanced_features = x + 0.2 * attended_x
        
        # 分类
        fairness_logits = self.fairness_net(enhanced_features)
        
        return fairness_logits

class AdvancedGatedIntentAggregator(nn.Cell):
    """高级门控意图聚合器"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.1):
        super(AdvancedGatedIntentAggregator, self).__init__()
        
        # 多层次门控机制
        self.gate_network = nn.SequentialCell([
            nn.Dense(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(feature_dim, 3),
            nn.Softmax(axis=1)
        ])
        
        # 特征融合网络
        self.fusion_network = nn.SequentialCell([
            nn.Dense(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(feature_dim * 2),
            nn.Dense(feature_dim * 2, feature_dim),
            nn.LayerNorm((feature_dim,))
        ])
        
        # 使用相关性增强的意图分类器
        self.intent_classifier = CorrelationEnhancedIntentClassifier(feature_dim, num_intents, dropout)
        
        self.concat = ops.Concat(axis=1)
        
    def construct(self, belief_features, desire_features, plan_features):
        # 拼接所有视角特征
        concatenated = self.concat([belief_features, desire_features, plan_features])
        
        # 计算门控权重
        gate_weights = self.gate_network(concatenated)  # [batch_size, 3]
        
        # 应用门控权重的加权融合
        weighted_belief = belief_features * gate_weights[:, 0:1]
        weighted_desire = desire_features * gate_weights[:, 1:2]
        weighted_plan = plan_features * gate_weights[:, 2:3]
        
        # 拼接加权特征
        weighted_concatenated = self.concat([weighted_belief, weighted_desire, weighted_plan])
        
        # 特征融合
        fused_features = self.fusion_network(weighted_concatenated)
        
        # 意图分类
        intent_logits = self.intent_classifier(fused_features)
        
        return fused_features, intent_logits, gate_weights

class FourteenDMINTModel(nn.Cell):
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
        self.stance_classifier = nn.SequentialCell([
            nn.Dense(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, 3)
        ])
        
        self.harmfulness_classifier = nn.SequentialCell([
            nn.Dense(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Dense(128, 2)
        ])
        
        # 使用增强版公平性分类器
        self.fairness_classifier = EnhancedFairnessClassifier(feature_dim, dropout)
        
        self.dropout = nn.Dropout(dropout)
        self.concat = ops.Concat(axis=1)
        
    def construct(self, input_ids, attention_mask):
        # BERT特征提取
        bert_output = self.bert(input_ids, attention_mask=attention_mask)
        sequence_output = bert_output[0]
        cls_features = bert_output[1] if len(bert_output) > 1 else sequence_output[:, 0, :]
        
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
        fused_features, intent_logits, gate_weights = self.intent_aggregator(belief_features, desire_features, plan_features)
        
        # 任务分类 - 结合多尺度特征和视角特征
        stance_input = self.concat([multi_scale_features, belief_features])
        stance_logits = self.stance_classifier(stance_input)
        
        harmfulness_input = self.concat([multi_scale_features, plan_features])
        harmfulness_logits = self.harmfulness_classifier(harmfulness_input)
        
        fairness_logits = self.fairness_classifier(fused_features)
        
        return stance_logits, intent_logits, harmfulness_logits, fairness_logits

class DMINTLoss(nn.Cell):
    """DMINT多任务损失函数"""
    
    def __init__(self, intent_class_weights=None):
        super(DMINTLoss, self).__init__()
        self.criterion_stance = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        self.criterion_intent = nn.BCEWithLogitsLoss(reduction='mean')
        self.criterion_harmfulness = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        self.criterion_fairness = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        
        if intent_class_weights is not None:
            self.intent_class_weights = intent_class_weights
        else:
            self.intent_class_weights = None
        
    def construct(self, stance_logits, intent_logits, harmfulness_logits, fairness_logits,
                  stance_labels, intent_labels, harmfulness_labels, fairness_labels):
        
        # 调整标签维度
        stance_loss = self.criterion_stance(stance_logits, stance_labels)
        harmfulness_loss = self.criterion_harmfulness(harmfulness_logits, harmfulness_labels)
        fairness_loss = self.criterion_fairness(fairness_logits, fairness_labels)
        
        # Intent损失 - 如果有权重则应用
        if self.intent_class_weights is not None:
            # 应用类别权重
            weight_mask = ops.BroadcastTo(intent_logits.shape)(self.intent_class_weights.expand_dims(0))
            intent_loss = ops.ReduceMean()(self.criterion_intent(intent_logits, intent_labels) * weight_mask)
        else:
            intent_loss = self.criterion_intent(intent_logits, intent_labels)
        
        # 动态权重调整 - 特别关注intent和fairness
        total_loss = (1.2 * stance_loss + 2.5 * intent_loss + 
                     1.2 * harmfulness_loss + 1.8 * fairness_loss)
        
        return total_loss

class EvalCallback(Callback):
    """自定义评估回调函数"""
    
    def __init__(self, model, eval_dataset, intent_labels, device):
        super(EvalCallback, self).__init__()
        self.model = model
        self.eval_dataset = eval_dataset
        self.intent_labels = intent_labels
        self.device = device
        self.best_val_loss = float('inf')
        self.best_intent_f1 = 0.0
        self.best_psych_f1 = 0.0
        self.patience = 5
        self.counter = 0
        
    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        epoch = cb_params.cur_epoch_num
        
        print(f"\n===== 开始第{epoch}轮评估 =====")
        
        # 设置模型为评估模式
        self.model.set_train(False)
        
        all_predictions = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
        all_labels = {'stance': [], 'intent': [], 'harmfulness': [], 'fairness': []}
        
        # 用于计算损失的函数
        loss_func = DMINTLoss()
        total_loss = 0
        
        for data in self.eval_dataset.create_dict_iterator():
            input_ids = data['input_ids']
            attention_mask = data['attention_mask']
            stance_labels = data['stance']
            intent_labels = data['intent']
            fairness_labels = data['fairness']
            harmfulness_labels = data['harmfulness']
            
            # 前向传播
            stance_logits, intent_logits, harmfulness_logits, fairness_logits = self.model(input_ids, attention_mask)
            
            # 计算损失
            loss = loss_func(stance_logits, intent_logits, harmfulness_logits, fairness_logits,
                           stance_labels, intent_labels, harmfulness_labels, fairness_labels)
            total_loss += loss.asnumpy()
            
            # 收集预测结果
            all_predictions['stance'].extend(ops.argmax(stance_logits, axis=1).asnumpy())
            all_labels['stance'].extend(stance_labels.asnumpy())
            
            all_predictions['harmfulness'].extend(ops.argmax(harmfulness_logits, axis=1).asnumpy())
            all_labels['harmfulness'].extend(harmfulness_labels.asnumpy())
            
            all_predictions['fairness'].extend(ops.argmax(fairness_logits, axis=1).asnumpy())
            all_labels['fairness'].extend(fairness_labels.asnumpy())
            
            # Intent多标签分类 - 使用自适应阈值
            intent_probs = ops.sigmoid(intent_logits)
            intent_preds = (intent_probs > 0.3).asnumpy().astype(float)
            all_predictions['intent'].extend(intent_preds)
            all_labels['intent'].extend(intent_labels.asnumpy())
        
        # 计算指标
        avg_loss = total_loss / self.eval_dataset.get_dataset_size()
        
        metrics = {}
        for task in ['stance', 'harmfulness', 'fairness']:
            if len(all_labels[task]) > 0:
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
            intent_names = ['Political', 'Economic', 'Psychological', 'Public']
            for i, label in enumerate(intent_names):
                metrics[f'intent_{label}_f1'] = float(intent_f1_scores[i])
                
        except Exception as e:
            print(f"计算intent指标时出错: {e}")
            metrics['intent_exact_match'] = 0.0
            metrics['intent_macro_f1'] = 0.0
            for label in ['Political', 'Economic', 'Psychological', 'Public']:
                metrics[f'intent_{label}_f1'] = 0.0
        
        print(f"验证集平均损失: {avg_loss:.4f}")
        print(f"验证指标:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # 早停机制
        current_intent_f1 = metrics['intent_macro_f1']
        current_psych_f1 = metrics['intent_Psychological_f1']
        
        improvement = False
        if current_intent_f1 > self.best_intent_f1 + 0.005:
            self.best_intent_f1 = current_intent_f1
            improvement = True
            
        if current_psych_f1 > self.best_psych_f1 + 0.01:
            self.best_psych_f1 = current_psych_f1
            improvement = True
            print(f"🎉 Psychological_fulfillment F1提升到: {current_psych_f1:.4f}")
        
        if improvement:
            ms.save_checkpoint(self.model, 'outputs/fourteen_dmint_model_mindspore.ckpt')
            print("✓ 保存最佳模型!")
            self.counter = 0
        else:
            self.counter += 1
            print(f"早停计数器: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                print(f"⚠ 早停触发，停止训练")
                run_context.request_stop()
        
        # 恢复训练模式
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
    
    return Tensor(base_weights, dtype=ms.float32)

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
            print(f"加载新闻主题数据: {len(topics_data)} 条")
        else:
            print(f"警告: 未找到 {topics_path}")
        
        if os.path.exists(docs_path):
            with open(docs_path, 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
            print(f"加载新闻文档数据: {len(docs_data)} 条")
        else:
            print(f"警告: 未找到 {docs_path}")
        
        return topics_data, docs_data
    
    topics_data, docs_data = load_json_data()
    
    def get_base_text_content(row_id):
        """获取基础文本内容（不包含评论）"""
        str_id = str(row_id)
        topic_text = topics_data.get(str_id, "unknown topic") if topics_data else "unknown topic"
        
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

def create_dataset(dataframe, tokenizer, max_length=256, phase="train", batch_size=16, shuffle=True):
    """创建MindSpore数据集"""
    dataset = EnhancedTextDataset(dataframe, tokenizer, max_length, phase)
    
    def generator():
        for i in range(len(dataset)):
            yield dataset[i]
    
    column_names = ['input_ids', 'attention_mask', 'stance', 'intent', 'fairness', 'harmfulness']
    ms_dataset = GeneratorDataset(generator, column_names=column_names)
    
    if shuffle:
        ms_dataset = ms_dataset.shuffle(buffer_size=len(dataset))
    
    ms_dataset = ms_dataset.batch(batch_size)
    return ms_dataset

def main():
    """主函数"""
    try:
        # 确保输出目录存在
        os.makedirs('outputs', exist_ok=True)
        os.makedirs('checkpoints', exist_ok=True)
        
        # 加载tokenizer
        print("加载tokenizer...")
        try:
            from mindnlp.transformers import BertTokenizer
            tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
            print("Tokenizer加载成功!")
        except ImportError:
            print("错误: 需要安装mindnlp库，请运行: pip install mindnlp")
            return
        except Exception as e:
            print(f"加载tokenizer失败: {e}")
            print("请确保模型路径正确，并且已经下载了预训练模型")
            return
        
        # 加载数据
        print("加载数据...")
        train_df, val_df, test_df = load_and_preprocess_data()
        
        # 计算增强的类别权重
        print("计算类别权重...")
        intent_class_weights = compute_enhanced_class_weights(train_df)
        
        # 创建数据集
        batch_size = 16
        print("创建训练数据集...")
        train_dataset = create_dataset(train_df, tokenizer, phase="训练", batch_size=batch_size, shuffle=True)
        print("创建验证数据集...")
        val_dataset = create_dataset(val_df, tokenizer, phase="验证", batch_size=batch_size, shuffle=False)
        
        print(f"训练集batch数量: {train_dataset.get_dataset_size()}")
        print(f"验证集batch数量: {val_dataset.get_dataset_size()}")
        
        # 加载BERT模型
        print("加载BERT模型...")
        try:
            from mindnlp.transformers import BertModel
            bert_model = BertModel.from_pretrained(MODEL_PATH)
            print("BERT模型加载成功!")
        except Exception as e:
            print(f"加载BERT模型失败: {e}")
            return
        
        # 创建Fourteen版DMINT模型
        print("创建Fourteen版DMINT模型...")
        model = FourteenDMINTModel(bert_model)
        print("Fourteen版DMINT模型创建成功!")
        
        # 创建损失函数
        loss_fn = DMINTLoss(intent_class_weights)
        
        # 定义优化器
        optimizer = AdamWeightDecay(model.trainable_params(), 
                                   learning_rate=2e-5,
                                   weight_decay=0.01)
        
        # 创建评估回调
        eval_callback = EvalCallback(model, val_dataset, 
                                   intent_labels=['Political_interest', 'Economic_interest', 
                                                'Psychological_fulfillment', 'Public_interest'],
                                   device=device)
        
        # 创建模型检查点回调
        config_ck = CheckpointConfig(save_checkpoint_steps=train_dataset.get_dataset_size(), 
                                     keep_checkpoint_max=3)
        ckpoint_callback = ModelCheckpoint(prefix='fourteen_dmint',
                                           directory='./checkpoints',
                                           config=config_ck)
        
        # 创建训练网络
        net_with_loss = nn.WithLossCell(model, loss_fn)
        train_network = nn.TrainOneStepCell(net_with_loss, optimizer)
        train_network.set_train(True)
        
        # 创建Model实例
        model_train = Model(train_network)
        
        # 开始训练
        total_epochs = 10
        print(f"\n开始Fourteen版DMINT模型训练，总轮数: {total_epochs}")
        
        model_train.train(total_epochs, train_dataset, 
                         callbacks=[TimeMonitor(train_dataset.get_dataset_size()), 
                                  LossMonitor(), 
                                  ckpoint_callback,
                                  eval_callback],
                         dataset_sink_mode=False)
        
        print("\n训练完成! 模型已保存到 outputs/fourteen_dmint_model_mindspore.ckpt")
        
        # 保存最终模型
        ms.save_checkpoint(model, 'outputs/fourteen_dmint_model_final.ckpt')
        print("最终模型已保存到 outputs/fourteen_dmint_model_final.ckpt")
        
    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 创建日志目录
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建带时间戳的日志文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_log_mindspore_{timestamp}.txt")
    
    # 重定向标准输出到文件和控制台
    class Tee:
        def __init__(self, *files):
            self.files = files
        
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        
        def flush(self):
            for f in self.files:
                f.flush()
    
    # 打开日志文件
    log_f = open(log_file, 'w', encoding='utf-8')
    
    # 保存原始标准输出
    original_stdout = sys.stdout
    
    try:
        # 重定向标准输出到文件和控制台
        sys.stdout = Tee(original_stdout, log_f)
        
        print(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"日志文件: {log_file}")
        print("=" * 60)
        
        # 运行主函数
        main()
        
        print("=" * 60)
        print(f"训练结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 恢复标准输出并关闭文件
        sys.stdout = original_stdout
        log_f.close()
        print(f"日志已保存到: {log_file}")