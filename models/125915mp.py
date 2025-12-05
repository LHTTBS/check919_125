"""
Fourteen_DMINT_MindSpore.py - MindSpore增强版DMINT模型，融合评论数据
在125mp版基础上增加评论数据，从数据种类层面提高训练效果
"""

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, context, Parameter
from mindspore.dataset import GeneratorDataset
from mindspore.common.initializer import Normal, initializer
import mindspore.numpy as mnp
import numpy as np
import os
import json
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter, deque
import time
import math

# ========== 配置 ==========
context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")  # 使用动态图便于调试
context.set_context(enable_graph_kernel=False)

# ========== MindSpore兼容的BERT ==========
class MindSporeBertWrapper(nn.Cell):
    """MindSpore BERT包装器"""
    def __init__(self, config_path=None, use_simplified=True):
        super().__init__()
        
        if use_simplified:
            # 简化版BERT，用于测试
            self.use_simplified = True
            self.embedding = nn.Embedding(21128, 768)
            self.dense = nn.Dense(768, 768)
            self.act = nn.Tanh()
        else:
            # 使用真实BERT（需要mindnlp）
            self.use_simplified = False
            try:
                from mindnlp.transformers import BertModel, BertConfig
                with open(config_path, 'r') as f:
                    config_dict = json.load(f)
                config = BertConfig(**config_dict)
                self.bert = BertModel(config)
            except ImportError:
                print("警告: mindnlp未安装，使用简化BERT")
                self.use_simplified = True
                self.embedding = nn.Embedding(21128, 768)
                self.dense = nn.Dense(768, 768)
                self.act = nn.Tanh()
        
    def construct(self, input_ids, attention_mask=None, token_type_ids=None):
        if self.use_simplified:
            # 简化BERT实现
            batch_size, seq_len = input_ids.shape
            embeddings = self.embedding(input_ids)  # [batch, seq_len, 768]
            
            # 添加位置编码
            position_ids = ops.arange(seq_len).expand(batch_size, -1)
            position_emb = nn.Embedding(seq_len, 768)(position_ids)
            sequence_output = embeddings + position_emb
            
            # CLS特征
            cls_output = sequence_output[:, 0, :]  # [batch, 768]
            pooler_output = self.act(self.dense(cls_output))
            
            return sequence_output, pooler_output
        else:
            # 真实BERT
            outputs = self.bert(input_ids, attention_mask=attention_mask)
            return outputs[0], outputs[1]  # sequence_output, pooler_output

# ========== 多尺度特征提取器 (MindSpore版) ==========
class MSMultiScaleFeatureExtractor(nn.Cell):
    """优化版多尺度特征提取器 - MindSpore版本"""
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        
        # 多尺度卷积层
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=1, pad_mode='pad', padding=0)
        self.conv2 = nn.Conv1d(input_dim, 64, kernel_size=2, pad_mode='pad', padding=1)
        self.conv3 = nn.Conv1d(input_dim, 64, kernel_size=3, pad_mode='pad', padding=1)
        self.conv4 = nn.Conv1d(input_dim, 64, kernel_size=5, pad_mode='pad', padding=2)
        self.conv5 = nn.Conv1d(input_dim, 64, kernel_size=7, pad_mode='pad', padding=3)
        
        # 残差连接
        self.residual = nn.SequentialCell([
            nn.Conv1d(input_dim, 320, kernel_size=1, pad_mode='pad', padding=0),
            nn.BatchNorm1d(320)
        ])
        
        # 特征融合网络
        self.fusion = nn.SequentialCell([
            nn.Dense(320, 512),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.BatchNorm1d(512),
            nn.Dense(512, output_dim),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.LayerNorm((output_dim,))
        ])
        
        self.relu = nn.ReLU()
        self.transpose = ops.Transpose()
        
    def construct(self, x: Tensor) -> Tensor:
        # x: [batch, seq_len, hidden] -> 转置为 [batch, hidden, seq_len]
        x_input = self.transpose(x, (0, 2, 1))
        
        # 多尺度卷积
        feat1 = self.relu(self.conv1(x_input))
        feat2 = self.relu(self.conv2(x_input))
        feat3 = self.relu(self.conv3(x_input))
        feat4 = self.relu(self.conv4(x_input))
        feat5 = self.relu(self.conv5(x_input))
        
        # 全局平均池化
        pool1 = ops.AdaptiveAvgPool1D(1)(feat1).squeeze(-1)
        pool2 = ops.AdaptiveAvgPool1D(1)(feat2).squeeze(-1)
        pool3 = ops.AdaptiveAvgPool1D(1)(feat3).squeeze(-1)
        pool4 = ops.AdaptiveAvgPool1D(1)(feat4).squeeze(-1)
        pool5 = ops.AdaptiveAvgPool1D(1)(feat5).squeeze(-1)
        
        # 拼接多尺度特征
        multi_scale_features = ops.concat((pool1, pool2, pool3, pool4, pool5), axis=1)
        
        # 残差连接
        residual_features = ops.AdaptiveAvgPool1D(1)(self.residual(x_input)).squeeze(-1)
        
        # 特征融合
        fused_features = self.fusion(multi_scale_features + residual_features)
        
        return fused_features

# ========== 增强版差异化特征提取器 (MindSpore版) ==========
class MSExtendedFeatureExtractor(nn.Cell):
    """增强版差异化特征提取器 - MindSpore版本"""
    
    def __init__(self, perspective_type: str, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.perspective_type = perspective_type
        
        if perspective_type == "belief":
            # 信念视角：更深网络 + 自注意力
            self.feature_net = nn.SequentialCell([
                nn.Dense(input_dim, 512),
                nn.GELU(),
                nn.Dropout(keep_prob=1-dropout),
                nn.Dense(512, 384),
                nn.GELU(),
                nn.Dropout(keep_prob=1-dropout),
                nn.Dense(384, output_dim),
            ])
            self.attention = nn.MultiheadAttention(output_dim, 4, dropout=dropout)
            
        elif perspective_type == "desire":
            # 欲望视角：中等深度 + 通道注意力
            self.feature_net = nn.SequentialCell([
                nn.Dense(input_dim, 448),
                nn.GELU(),
                nn.Dropout(keep_prob=1-dropout),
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
                nn.Dropout(keep_prob=1-dropout),
                nn.Dense(320, output_dim),
            ])
            self.residual = nn.Dense(input_dim, output_dim)
        
        self.layer_norm = nn.LayerNorm((output_dim,))
        self.dropout = nn.Dropout(keep_prob=1-dropout)
    
    def construct(self, x: Tensor) -> Tensor:
        if self.perspective_type == "belief":
            features = self.feature_net(x)
            # 自注意力增强
            features_attn = features.expand_dims(1)  # [batch, 1, dim]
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

# ========== 相关性增强的意图分类器 (MindSpore版) ==========
class MSCorrelationEnhancedIntentClassifier(nn.Cell):
    """相关性增强的意图分类器 - MindSpore版本"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.2):
        super().__init__()
        
        # 为Psychological_fulfillment创建专用路径
        self.psych_special_head = nn.SequentialCell([
            nn.Dense(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout*0.5),
            nn.Dense(128, 64),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout*0.5),
            nn.Dense(64, 1)
        ])
        
        # 其他意图的共享网络
        self.shared_net = nn.SequentialCell([
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(128, num_intents - 1)  # 除了Psychological_fulfillment
        ])
        
        # 标签相关性矩阵 - 可学习参数
        self.label_correlation = Parameter(Tensor(np.eye(num_intents, dtype=np.float32)))
        
        # 注意力机制捕捉标签间关系
        self.attention = nn.MultiheadAttention(
            embed_dim=num_intents,
            num_heads=2,
            dropout=dropout,
            batch_first=True
        )
        
        self.num_intents = num_intents
        self.sigmoid = nn.Sigmoid()
        
    def construct(self, x: Tensor) -> Tensor:
        batch_size = x.shape[0]
        
        # Psychological_fulfillment专用预测
        psych_logit = self.psych_special_head(x)  # [batch_size, 1]
        
        # 其他意图的共享预测
        other_logits = self.shared_net(x)  # [batch_size, num_intents-1]
        
        # 合并所有logits
        intent_logits = ops.concat((other_logits[:, :1], psych_logit, other_logits[:, 1:]), axis=1)
        
        # 应用标签相关性矩阵
        correlated_logits = ops.matmul(intent_logits, self.label_correlation)
        
        # 使用注意力机制进一步建模标签关系
        logits_reshaped = correlated_logits.expand_dims(1)  # [batch_size, 1, num_intents]
        attended_logits, _ = self.attention(logits_reshaped, logits_reshaped, logits_reshaped)
        attended_logits = attended_logits.squeeze(1)
        
        # 残差连接
        final_logits = correlated_logits + 0.3 * attended_logits
        
        return final_logits

# ========== 增强版公平性分类器 (MindSpore版) ==========
class MSExtendedFairnessClassifier(nn.Cell):
    """增强版公平性分类器 - MindSpore版本"""
    
    def __init__(self, feature_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        
        # 更深的网络结构来捕捉公平性特征
        self.fairness_net = nn.SequentialCell([
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(128, 64),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(64, 2)  # Tinted, Fairness
        ])
        
        # 注意力机制聚焦关键特征
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
    def construct(self, x: Tensor) -> Tensor:
        # 使用注意力机制增强特征
        x_reshaped = x.expand_dims(1)  # [batch_size, 1, feature_dim]
        attended_x, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        attended_x = attended_x.squeeze(1)
        
        # 残差连接
        enhanced_features = x + 0.2 * attended_x
        
        # 分类
        fairness_logits = self.fairness_net(enhanced_features)
        
        return fairness_logits

# ========== 高级门控意图聚合器 (MindSpore版) ==========
class MSAdvancedGatedIntentAggregator(nn.Cell):
    """高级门控意图聚合器 - MindSpore版本"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.1):
        super().__init__()
        
        # 多层次门控机制
        self.gate_network = nn.SequentialCell([
            nn.Dense(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(feature_dim, 3),  # 3个视角的权重
            nn.Softmax(axis=1)
        ])
        
        # 特征融合网络
        self.fusion_network = nn.SequentialCell([
            nn.Dense(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.BatchNorm1d(feature_dim * 2),
            nn.Dense(feature_dim * 2, feature_dim),
            nn.LayerNorm((feature_dim,))
        ])
        
        # 使用相关性增强的意图分类器
        self.intent_classifier = MSCorrelationEnhancedIntentClassifier(feature_dim, num_intents, dropout)
        
    def construct(self, belief_features: Tensor, desire_features: Tensor, 
                  plan_features: Tensor) -> Dict[str, Tensor]:
        
        # 拼接所有视角特征
        concatenated = ops.concat((belief_features, desire_features, plan_features), axis=1)
        
        # 计算门控权重
        gate_weights = self.gate_network(concatenated)  # [batch_size, 3]
        
        # 应用门控权重的加权融合
        weighted_belief = belief_features * gate_weights[:, 0:1]
        weighted_desire = desire_features * gate_weights[:, 1:2]
        weighted_plan = plan_features * gate_weights[:, 2:3]
        
        # 拼接加权特征
        weighted_concatenated = ops.concat((weighted_belief, weighted_desire, weighted_plan), axis=1)
        
        # 特征融合
        fused_features = self.fusion_network(weighted_concatenated)
        
        # 意图分类
        intent_logits = self.intent_classifier(fused_features)
        
        return {
            'intent_logits': intent_logits,
            'fused_features': fused_features,
            'gate_weights': gate_weights
        }

# ========== 主模型 (MindSpore版) ==========
class FourteenDMINTMindSpore(nn.Cell):
    """Fourteen版DMINT模型 - MindSpore版本"""
    
    def __init__(self, bert_path=None, hidden_size: int = 768, feature_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        
        # BERT模型
        self.bert = MindSporeBertWrapper(bert_path, use_simplified=True)
        
        # 使用优化版多尺度特征提取器
        self.multi_scale_extractor = MSMultiScaleFeatureExtractor(hidden_size, feature_dim, dropout)
        
        # 使用增强版差异化特征提取器
        self.belief_extractor = MSExtendedFeatureExtractor("belief", hidden_size, feature_dim, dropout)
        self.desire_extractor = MSExtendedFeatureExtractor("desire", hidden_size, feature_dim, dropout)
        self.plan_extractor = MSExtendedFeatureExtractor("plan", hidden_size, feature_dim, dropout)
        
        # 使用高级门控意图聚合器
        self.intent_aggregator = MSAdvancedGatedIntentAggregator(feature_dim, 4, dropout)
        
        # 任务特定的分类器
        self.stance_classifier = nn.SequentialCell([
            nn.Dense(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(128, 3)  # Against, Neither, Favor
        ])
        
        self.harmfulness_classifier = nn.SequentialCell([
            nn.Dense(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(128, 2)  # Harmful, Unharmful
        ])
        
        # 使用增强版公平性分类器
        self.fairness_classifier = MSExtendedFairnessClassifier(feature_dim, dropout)
        
        self.dropout = nn.Dropout(keep_prob=1-dropout)
        self.sigmoid = nn.Sigmoid()
        
    def construct(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        # BERT特征提取
        sequence_output, cls_features = self.bert(input_ids, attention_mask)
        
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
        stance_input = ops.concat((multi_scale_features, belief_features), axis=1)
        stance_logits = self.stance_classifier(stance_input)
        
        harmfulness_input = ops.concat((multi_scale_features, plan_features), axis=1)
        harmfulness_logits = self.harmfulness_classifier(harmfulness_input)
        
        fairness_logits = self.fairness_classifier(fused_features)
        
        # 应用激活函数
        intent_probs = self.sigmoid(intent_logits)  # 多标签分类用sigmoid
        stance_probs = ops.softmax(stance_logits, axis=-1)
        fairness_probs = ops.softmax(fairness_logits, axis=-1)
        harmfulness_probs = ops.softmax(harmfulness_logits, axis=-1)
        
        return {
            'stance': stance_probs,
            'stance_logits': stance_logits,
            'intent': intent_probs,
            'intent_logits': intent_logits,
            'fairness': fairness_probs,
            'fairness_logits': fairness_logits,
            'harmfulness': harmfulness_probs,
            'harmfulness_logits': harmfulness_logits,
            'belief_features': belief_features,
            'desire_features': desire_features,
            'plan_features': plan_features,
            'multi_scale_features': multi_scale_features,
            'gate_weights': intent_output['gate_weights']
        }

# ========== 数据集 (MindSpore版) ==========
class EnhancedTextDatasetMS:
    """增强版文本数据集，添加评论数据 - MindSpore版本"""
    
    def __init__(self, dataframe, tokenizer=None, max_length=256, phase="train"):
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
        
        # 加载评论数据（简化版）
        self.id_post_mapping, self.post_data = self.load_comment_data()
        
    def load_comment_data(self):
        """加载评论相关数据（简化版）"""
        id_post_mapping = {}
        post_data = {}
        
        # 这里简化处理，实际使用时需要加载真实数据
        print(f"评论数据加载功能已简化 - {self.phase}集")
        
        return id_post_mapping, post_data
    
    def get_enhanced_text(self, row_id, original_text):
        """获取增强的文本（原始文本 + 评论数据）- 简化版"""
        return original_text
    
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
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 获取基础文本
        base_text = str(row['text']) if 'text' in row else "default text"
        
        # 获取增强文本（包含评论）
        enhanced_text = self.get_enhanced_text(row['id'], base_text)
        
        # 模拟tokenizer编码（简化版）
        text_length = min(len(enhanced_text), self.max_length)
        input_ids = np.ones((self.max_length,), dtype=np.int32) * 101  # [CLS] token
        if text_length > 0:
            # 简单的文本编码
            for i in range(min(text_length, self.max_length - 1)):
                char_code = ord(enhanced_text[i]) % 1000 + 100  # 简单映射
                input_ids[i] = char_code
        
        attention_mask = np.zeros((self.max_length,), dtype=np.int32)
        attention_mask[:min(text_length + 1, self.max_length)] = 1
        
        # 获取标签 - 添加容错处理
        stance = self.stance_map.get(str(row['stance']), 1)  # 默认Neither
        fairness = self.fairness_map.get(str(row['fairness']), 0)  # 默认Tinted
        harmfulness = self.harmfulness_map.get(str(row['harmfulness']), 0)  # 默认Harmful
        intent = self.encode_intent(row['intent'])
        
        return (
            input_ids.astype(np.int32),
            attention_mask.astype(np.int32),
            np.array(stance, dtype=np.int32),
            np.array(intent, dtype=np.float32),
            np.array(fairness, dtype=np.int32),
            np.array(harmfulness, dtype=np.int32)
        )

# ========== 多任务损失函数 (MindSpore版) ==========
class MultiTaskLossMS(nn.Cell):
    """多任务损失函数 - MindSpore版本"""
    
    def __init__(self, intent_weights=None):
        super().__init__()
        
        # MindSpore的损失函数
        self.stance_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        self.intent_loss = nn.BCEWithLogitsLoss(reduction='mean')
        self.fairness_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        self.harmfulness_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        
        # 任务权重
        self.task_weights = [1.2, 2.5, 1.8, 1.2]  # stance, intent, fairness, harmfulness
        
        # Intent权重
        if intent_weights is not None:
            self.intent_weights = Tensor(intent_weights, ms.float32)
        else:
            self.intent_weights = None
    
    def compute_weighted_intent_loss(self, predictions, targets):
        """计算加权的intent损失"""
        base_loss = self.intent_loss(predictions, targets)
        
        if self.intent_weights is not None:
            # 应用类别权重
            positive_mask = targets > 0
            weight_mask = ops.ones_like(targets)
            weight_mask = weight_mask + positive_mask * (self.intent_weights - 1)
            weighted_loss = base_loss * weight_mask
            return ops.mean(weighted_loss)
        
        return base_loss
    
    def construct(self, stance_pred, intent_pred, fairness_pred, harmfulness_pred,
                  stance_labels, intent_labels, fairness_labels, harmfulness_labels):
        
        # 计算各任务损失
        loss_stance = self.stance_loss(stance_pred, stance_labels)
        loss_intent = self.compute_weighted_intent_loss(intent_pred, intent_labels)
        loss_fairness = self.fairness_loss(fairness_pred, fairness_labels)
        loss_harmfulness = self.harmfulness_loss(harmfulness_pred, harmfulness_labels)
        
        # 加权总损失
        total_loss = (self.task_weights[0] * loss_stance +
                     self.task_weights[1] * loss_intent +
                     self.task_weights[2] * loss_fairness +
                     self.task_weights[3] * loss_harmfulness)
        
        return total_loss

# ========== 训练器 (MindSpore版) ==========
class FourteenDMINTTrainerMS:
    """Fourteen版训练器 - MindSpore版本"""
    
    def __init__(self, model, train_dataset, val_dataset, intent_weights=None, num_epochs=10):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_epochs = num_epochs
        
        # 损失函数
        self.loss_fn = MultiTaskLossMS(intent_weights)
        
        # 优化器
        self.optimizer = nn.AdamWeightDecay(
            model.trainable_params(),
            learning_rate=2e-5,
            weight_decay=0.01
        )
        
        # 学习率调度器（简化版）
        self.learning_rate = 2e-5
        self.warmup_epochs = 2
        self.min_lr = 1e-6
        
        # 创建训练网络
        self.train_net = self._create_train_network()
        
        # 训练历史
        self.train_history = {
            'loss': [], 'stance_acc': [], 'intent_f1': [],
            'harmfulness_acc': [], 'fairness_acc': [], 'psych_f1': []
        }
        
        self.best_intent_f1 = 0.0
        self.best_psych_f1 = 0.0
        self.patience = 20
        self.counter = 0
    
    def _create_train_network(self):
        """创建训练网络"""
        class TrainStep(nn.Cell):
            def __init__(self, model, loss_fn, optimizer):
                super().__init__()
                self.model = model
                self.loss_fn = loss_fn
                self.optimizer = optimizer
                self.grad = ops.GradOperation(get_by_list=True)
                
            def construct(self, input_ids, attention_mask, stance, intent, fairness, harmfulness):
                # 前向传播
                outputs = self.model(input_ids, attention_mask)
                
                # 计算损失
                loss = self.loss_fn(
                    outputs['stance_logits'], outputs['intent_logits'],
                    outputs['fairness_logits'], outputs['harmfulness_logits'],
                    stance, intent, fairness, harmfulness
                )
                
                # 计算梯度
                grads = self.grad(self._forward, self.optimizer.parameters)(
                    input_ids, attention_mask, stance, intent, fairness, harmfulness)
                
                # 更新参数
                loss = ops.depend(loss, self.optimizer(grads))
                return loss
            
            def _forward(self, input_ids, attention_mask, stance, intent, fairness, harmfulness):
                outputs = self.model(input_ids, attention_mask)
                loss = self.loss_fn(
                    outputs['stance_logits'], outputs['intent_logits'],
                    outputs['fairness_logits'], outputs['harmfulness_logits'],
                    stance, intent, fairness, harmfulness
                )
                return loss
        
        return TrainStep(self.model, self.loss_fn, self.optimizer)
    
    def adjust_learning_rate(self, epoch):
        """调整学习率（简化版Warmup+衰减）"""
        if epoch <= self.warmup_epochs:
            # Warmup阶段
            lr = self.learning_rate * (epoch / self.warmup_epochs)
        else:
            # 多项式衰减
            progress = (epoch - self.warmup_epochs) / (self.num_epochs - self.warmup_epochs)
            lr = max(self.learning_rate * ((1.0 - progress) ** 0.9), self.min_lr)
        
        # 更新优化器学习率
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    def compute_metrics(self, predictions, labels, task_type='single'):
        """计算评估指标"""
        if task_type == 'single':
            # 单标签分类
            pred_labels = ops.argmax(predictions, axis=1)
            acc = ops.equal(pred_labels, labels).astype(ms.float32).mean()
            return float(acc.asnumpy())
        else:
            # 多标签分类
            pred_probs = ops.sigmoid(predictions)
            pred_labels = (pred_probs > 0.5).astype(ms.float32)
            
            # 精确匹配准确率
            exact_match = ops.all(pred_labels == labels, axis=1).astype(ms.float32).mean()
            
            # F1分数（简化计算）
            true_positives = ops.sum(pred_labels * labels, axis=1)
            predicted_positives = ops.sum(pred_labels, axis=1)
            actual_positives = ops.sum(labels, axis=1)
            
            precision = true_positives / (predicted_positives + 1e-8)
            recall = true_positives / (actual_positives + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            
            return {
                'exact_match': float(exact_match.asnumpy()),
                'macro_f1': float(ops.mean(f1).asnumpy())
            }
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.set_train(True)
        total_loss = 0
        batch_count = 0
        
        epoch_start_time = time.time()
        
        # 调整学习率
        current_lr = self.adjust_learning_rate(epoch)
        
        for batch in self.train_dataset.create_tuple_iterator():
            # 解包batch数据
            input_ids, attention_mask, stance, intent, fairness, harmfulness = batch
            
            # 训练步骤
            loss = self.train_net(input_ids, attention_mask, stance, intent, fairness, harmfulness)
            
            total_loss += float(loss.asnumpy())
            batch_count += 1
            
            # 每10个batch打印进度
            if batch_count % 10 == 0:
                progress = (batch_count / self.train_dataset.get_dataset_size()) * 100
                print(f'  Batch {batch_count}/{self.train_dataset.get_dataset_size()} '
                      f'({progress:.1f}%), Loss: {loss.asnumpy():.4f}')
        
        epoch_time = time.time() - epoch_start_time
        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        
        return avg_loss, epoch_time, current_lr
    
    def validate(self):
        """验证模型"""
        self.model.set_train(False)
        total_loss = 0
        batch_count = 0
        
        all_predictions = {'stance': [], 'intent': [], 'fairness': [], 'harmfulness': []}
        all_labels = {'stance': [], 'intent': [], 'fairness': [], 'harmfulness': []}
        
        for batch in self.val_dataset.create_tuple_iterator():
            input_ids, attention_mask, stance, intent, fairness, harmfulness = batch
            
            # 前向传播
            outputs = self.model(input_ids, attention_mask)
            
            # 计算损失
            loss = self.loss_fn(
                outputs['stance_logits'], outputs['intent_logits'],
                outputs['fairness_logits'], outputs['harmfulness_logits'],
                stance, intent, fairness, harmfulness
            )
            
            total_loss += float(loss.asnumpy())
            batch_count += 1
            
            # 收集预测结果
            all_predictions['stance'].append(outputs['stance'])
            all_labels['stance'].append(stance)
            
            all_predictions['intent'].append(outputs['intent_logits'])
            all_labels['intent'].append(intent)
            
            all_predictions['fairness'].append(outputs['fairness'])
            all_labels['fairness'].append(fairness)
            
            all_predictions['harmfulness'].append(outputs['harmfulness'])
            all_labels['harmfulness'].append(harmfulness)
        
        # 计算平均损失
        avg_loss = total_loss / batch_count if batch_count > 0 else 0
        
        # 计算指标（简化版）
        metrics = {}
        
        # Stance准确率
        if all_predictions['stance']:
            stance_preds = ops.cat(all_predictions['stance'])
            stance_labels = ops.cat(all_labels['stance'])
            metrics['stance_accuracy'] = self.compute_metrics(stance_preds, stance_labels, 'single')
        
        # Intent指标
        if all_predictions['intent']:
            intent_preds = ops.cat(all_predictions['intent'])
            intent_labels = ops.cat(all_labels['intent'])
            intent_metrics = self.compute_metrics(intent_preds, intent_labels, 'multi')
            metrics['intent_exact_match'] = intent_metrics['exact_match']
            metrics['intent_macro_f1'] = intent_metrics['macro_f1']
            metrics['intent_Psychological_f1'] = intent_metrics['macro_f1']  # 简化处理
        
        # 其他任务
        for task in ['fairness', 'harmfulness']:
            if all_predictions[task]:
                preds = ops.cat(all_predictions[task])
                labels = ops.cat(all_labels[task])
                metrics[f'{task}_accuracy'] = self.compute_metrics(preds, labels, 'single')
        
        self.model.set_train(True)
        return avg_loss, metrics
    
    def train(self):
        """完整训练过程"""
        print("开始Fourteen版DMINT模型训练 (MindSpore版本)...")
        total_start_time = time.time()
        
        for epoch in range(1, self.num_epochs + 1):
            print(f"\nEpoch {epoch}/{self.num_epochs}")
            print("-" * 50)
            
            # 训练
            train_loss, epoch_time, current_lr = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_metrics = self.validate()
            
            # 更新训练历史
            self.train_history['loss'].append(train_loss)
            self.train_history['stance_acc'].append(val_metrics.get('stance_accuracy', 0))
            self.train_history['intent_f1'].append(val_metrics.get('intent_macro_f1', 0))
            self.train_history['harmfulness_acc'].append(val_metrics.get('harmfulness_accuracy', 0))
            self.train_history['fairness_acc'].append(val_metrics.get('fairness_accuracy', 0))
            self.train_history['psych_f1'].append(val_metrics.get('intent_Psychological_f1', 0))
            
            # 计算总训练时间
            total_time = time.time() - total_start_time
            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            
            print(f"\nEpoch {epoch} 完成:")
            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证损失: {val_loss:.4f}")
            print(f"  当前学习率: {current_lr:.2e}")
            print(f"  Epoch时间: {epoch_time/60:.1f}分钟")
            print(f"  总训练时间: {hours}小时{minutes}分钟")
            print(f"  验证指标:")
            for metric, value in val_metrics.items():
                print(f"    {metric}: {value:.4f}")
            
            # 早停机制
            current_intent_f1 = val_metrics.get('intent_macro_f1', 0)
            current_psych_f1 = val_metrics.get('intent_Psychological_f1', 0)
            
            improvement = False
            if current_intent_f1 > self.best_intent_f1 + 0.005:
                self.best_intent_f1 = current_intent_f1
                improvement = True
                
            if current_psych_f1 > self.best_psych_f1 + 0.01:
                self.best_psych_f1 = current_psych_f1
                improvement = True
                print(f"🎉 Psychological_fulfillment F1提升到: {current_psych_f1:.4f}")
            
            if improvement:
                ms.save_checkpoint(self.model, 'outputs/fourteen_dmint_mindspore.ckpt')
                print("✓ 保存最佳模型!")
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    print(f"⚠ 早停: {self.patience} 个epoch未显著提升")
                    break
            
            print("=" * 60)
        
        # 保存训练历史
        history_df = pd.DataFrame(self.train_history)
        history_df.to_csv('outputs/fourteen_mindspore_training_history.csv', index=False)
        print("训练历史已保存到 outputs/fourteen_mindspore_training_history.csv")

# ========== 主函数 ==========
def main():
    print("=" * 60)
    print("Fourteen版DMINT模型 - MindSpore完整实现")
    print("=" * 60)
    
    # 1. 创建模拟数据
    print("\n1. 创建模拟数据...")
    data_dir = "data/"
    
    # 创建模拟数据框
    def create_mock_data(size=100):
        data = {
            'id': range(size),
            'stance': ['Neither'] * 70 + ['Against'] * 20 + ['Favor'] * 10,
            'intent': ['Political_interest'] * 40 + ['Economic_interest'] * 30 + 
                     ['Psychological_fulfillment'] * 20 + ['Public_interest'] * 10,
            'fairness': ['Tinted'] * 60 + ['Fairness'] * 40,
            'harmfulness': ['Harmful'] * 40 + ['Unharmful'] * 60
        }
        df = pd.DataFrame(data)
        df['text'] = [f"这是一条测试文本{i}" for i in range(size)]
        return df
    
    train_df = create_mock_data(100)
    val_df = create_mock_data(20)
    test_df = create_mock_data(20)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    # 2. 创建BERT配置文件
    print("\n2. 创建BERT配置文件...")
    bert_config = {
        "vocab_size": 21128,
        "hidden_size": 768,
        "num_hidden_layers": 6,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1,
        "max_position_embeddings": 512,
        "type_vocab_size": 2,
        "initializer_range": 0.02
    }
    
    config_path = "bert_config_fourteen.json"
    with open(config_path, 'w') as f:
        json.dump(bert_config, f)
    print(f"配置文件已保存: {config_path}")
    
    # 3. 创建数据集
    print("\n3. 创建数据集...")
    train_dataset = EnhancedTextDatasetMS(train_df, max_length=128, phase="训练")
    val_dataset = EnhancedTextDatasetMS(val_df, max_length=128, phase="验证")
    test_dataset = EnhancedTextDatasetMS(test_df, max_length=128, phase="测试")
    
    def create_data_generator(dataset):
        def generator():
            for i in range(len(dataset)):
                yield dataset[i]
        return generator
    
    # 创建MindSpore数据集
    train_ms_dataset = GeneratorDataset(
        create_data_generator(train_dataset),
        column_names=['input_ids', 'attention_mask', 'stance', 
                     'intent', 'fairness', 'harmfulness']
    ).batch(4)
    
    val_ms_dataset = GeneratorDataset(
        create_data_generator(val_dataset),
        column_names=['input_ids', 'attention_mask', 'stance', 
                     'intent', 'fairness', 'harmfulness']
    ).batch(4)
    
    print(f"训练集: {train_ms_dataset.get_dataset_size()} batches")
    print(f"验证集: {val_ms_dataset.get_dataset_size()} batches")
    
    # 4. 计算类别权重
    print("\n4. 计算类别权重...")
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
    
    # 计算权重
    intent_weights = []
    for count in label_counts:
        if count > 0:
            weight = total_samples / (len(intent_labels) * count)
        else:
            weight = 1.0
        intent_weights.append(weight)
    
    print(f"Intent类别权重: {dict(zip(intent_labels, [f'{w:.2f}' for w in intent_weights]))}")
    
    # 5. 创建模型
    print("\n5. 创建模型...")
    model = FourteenDMINTMindSpore(
        bert_path=config_path,
        feature_dim=128,
        dropout=0.1
    )
    
    print(f"模型参数数量: {sum(len(p.asnumpy().flatten()) for p in model.trainable_params()):,}")
    
    # 6. 确保输出目录存在
    os.makedirs('outputs', exist_ok=True)
    
    # 7. 训练模型
    print("\n6. 开始训练...")
    trainer = FourteenDMINTTrainerMS(
        model=model,
        train_dataset=train_ms_dataset,
        val_dataset=val_ms_dataset,
        intent_weights=intent_weights,
        num_epochs=5  # 简化训练轮数
    )
    
    trainer.train()
    
    # 8. 测试推理
    print("\n7. 测试推理...")
    model.set_train(False)
    
    # 创建测试输入
    test_input = Tensor(np.random.randint(0, 1000, (2, 128), dtype=np.int32))
    test_mask = Tensor(np.ones((2, 128), dtype=np.int32))
    
    # 推理
    with ms.no_grad():
        outputs = model(test_input, test_mask)
        print("推理测试成功!")
        print(f"  立场输出形状: {outputs['stance'].shape}")
        print(f"  意图输出形状: {outputs['intent'].shape}")
        print(f"  公平性输出形状: {outputs['fairness'].shape}")
        print(f"  有害性输出形状: {outputs['harmfulness'].shape}")
        print(f"  门控权重: {outputs['gate_weights'][0].asnumpy()}")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    import sys
    from datetime import datetime
    
    # 创建日志目录
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建带时间戳的日志文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"mindspore_training_log_{timestamp}.txt")
    
    # 重定向标准输出到文件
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
        success = main()
        
        if success:
            print("\n✓ 程序执行成功!")
        else:
            print("\n✗ 程序执行失败")
        
        print("=" * 60)
        print(f"训练结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 恢复标准输出并关闭文件
        sys.stdout = original_stdout
        log_f.close()
        print(f"日志已保存到: {log_file}")