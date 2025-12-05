"""
DMINT_MindSpore_Complete.py - 完整MindSpore转换
"""

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor, context, dataset
from mindspore.dataset import GeneratorDataset
from mindspore.common.initializer import Normal
import mindspore.numpy as mnp
import numpy as np
import os
import json
import pandas as pd
from typing import Dict, List, Tuple
from collections import Counter, deque
from datetime import datetime

# ========== 配置 ==========
context.set_context(mode=context.GRAPH_MODE, device_target="CPU")  # 先使用CPU测试
context.set_context(enable_graph_kernel=False)  # 关闭图优化避免兼容性问题

# ========== MindSpore兼容的BERT ==========
from mindnlp.transformers import BertModel, BertTokenizer, BertConfig
class MindSporeBertWrapper(nn.Cell):
    """MindSpore BERT包装器"""
    def __init__(self, config_path):
        super().__init__()
        # 加载BERT配置
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        config = BertConfig(**config_dict)
        
        # 创建BERT模型
        self.bert = BertModel(config)
        
    def construct(self, input_ids, attention_mask=None, token_type_ids=None):
        # MindSpore BERT的输入格式
        if attention_mask is None:
            attention_mask = ops.ones_like(input_ids)
        
        # 获取BERT输出
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        
        # 返回与PyTorch相同的格式
        return outputs[0], outputs[1]  # sequence_output, pooler_output

# ========== 多尺度特征提取器 (MindSpore版本) ==========
class MSMultiScaleFeatureExtractor(nn.Cell):
    def __init__(self, input_dim=768, output_dim=256, dropout=0.1):
        super().__init__()
        
        # 多尺度卷积
        self.convs = nn.CellList([
            nn.Conv1d(input_dim, 64, kernel_size=k, padding=k//2, pad_mode='pad')
            for k in [1, 2, 3, 5, 7]
        ])
        
        # 残差连接
        self.residual = nn.SequentialCell([
            nn.Conv1d(input_dim, 320, kernel_size=1, pad_mode='pad'),
            nn.BatchNorm1d(320)
        ])
        
        # 特征融合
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
        self.concat = ops.Concat(axis=1)
        self.transpose = ops.Transpose()
        
    def construct(self, x):
        # x: [batch, seq_len, hidden]
        x_transposed = self.transpose(x, (0, 2, 1))  # [batch, hidden, seq_len]
        
        # 多尺度特征
        conv_features = []
        for conv in self.convs:
            feat = self.relu(conv(x_transposed))
            pooled = ops.AdaptiveAvgPool1D(1)(feat)  # [batch, channels, 1]
            pooled = pooled.squeeze(-1)  # [batch, channels]
            conv_features.append(pooled)
        
        # 拼接特征
        multi_scale = self.concat(conv_features)  # [batch, 320]
        
        # 残差
        residual = self.residual(x_transposed)
        residual = ops.AdaptiveAvgPool1D(1)(residual).squeeze(-1)
        
        # 融合
        combined = multi_scale + residual
        output = self.fusion(combined)
        
        return output

# ========== 意图分类器 (MindSpore版本) ==========
class MSIntentClassifier(nn.Cell):
    def __init__(self, feature_dim=256, num_intents=4, dropout=0.2):
        super().__init__()
        
        # 共享网络
        self.shared_net = nn.SequentialCell([
            nn.Dense(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.BatchNorm1d(256),
            nn.Dense(256, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(128, num_intents)
        ])
        
        # 标签相关性矩阵
        self.label_corr = ms.Parameter(Tensor(np.eye(num_intents, dtype=np.float32)))
        
    def construct(self, x):
        logits = self.shared_net(x)
        # 应用相关性矩阵
        correlated = ops.matmul(logits, self.label_corr)
        return correlated

# ========== 主模型 (MindSpore版本) ==========
class DMINTMindSporeModel(nn.Cell):
    def __init__(self, bert_path, feature_dim=256, dropout=0.3):
        super().__init__()
        
        # BERT模型
        self.bert = MindSporeBertWrapper(bert_path)
        
        # 多尺度特征提取
        self.multi_scale = MSMultiScaleFeatureExtractor(768, feature_dim, dropout)
        
        # 任务分类器
        self.stance_classifier = nn.SequentialCell([
            nn.Dense(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(128, 3)  # Against, Neither, Favor
        ])
        
        self.intent_classifier = MSIntentClassifier(feature_dim, 4, dropout)
        
        self.fairness_classifier = nn.SequentialCell([
            nn.Dense(feature_dim, 64),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(64, 2)  # Tinted, Fairness
        ])
        
        self.harmfulness_classifier = nn.SequentialCell([
            nn.Dense(feature_dim, 64),
            nn.GELU(),
            nn.Dropout(keep_prob=1-dropout),
            nn.Dense(64, 2)  # Harmful, Unharmful
        ])
        
    def construct(self, input_ids, attention_mask):
        # BERT编码
        sequence_output, pooler_output = self.bert(input_ids, attention_mask)
        
        # 多尺度特征
        features = self.multi_scale(sequence_output)
        
        # 多任务预测
        stance_logits = self.stance_classifier(features)
        intent_logits = self.intent_classifier(features)
        fairness_logits = self.fairness_classifier(features)
        harmfulness_logits = self.harmfulness_classifier(features)
        
        return stance_logits, intent_logits, fairness_logits, harmfulness_logits

# ========== 多任务损失函数 ==========
class MultiTaskLoss(nn.Cell):
    def __init__(self, intent_weights=None):
        super().__init__()
        self.stance_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        self.intent_loss = nn.BCEWithLogitsLoss(reduction='mean')
        self.fairness_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        self.harmfulness_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        
        if intent_weights is not None:
            self.intent_weights = Tensor(intent_weights, ms.float32)
        else:
            self.intent_weights = None
            
    def construct(self, stance_logits, intent_logits, fairness_logits, harmfulness_logits,
                  stance_labels, intent_labels, fairness_labels, harmfulness_labels):
        
        loss_stance = self.stance_loss(stance_logits, stance_labels)
        
        # Intent损失 - 处理类别不平衡
        if self.intent_weights is not None:
            # 应用权重
            weight_mask = intent_labels * self.intent_weights
            loss_intent = ops.reduce_mean(self.intent_loss(intent_logits, intent_labels) * weight_mask)
        else:
            loss_intent = self.intent_loss(intent_logits, intent_labels)
            
        loss_fairness = self.fairness_loss(fairness_logits, fairness_labels)
        loss_harmfulness = self.harmfulness_loss(harmfulness_logits, harmfulness_labels)
        
        # 平衡权重（与PyTorch版本一致）
        total_loss = (1.2 * loss_stance + 2.5 * loss_intent + 
                     1.2 * loss_harmfulness + 1.8 * loss_fairness)
        
        return total_loss

# ========== 数据集 ==========
class DMINTDataset:
    def __init__(self, dataframe, tokenizer, max_len=128, sample_size=None):
        self.data = dataframe
        if sample_size and len(dataframe) > sample_size:
            self.data = dataframe.sample(sample_size)
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        # 标签映射
        self.stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
        self.fairness_map = {'Tinted': 0, 'Fairness': 1}
        self.harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 文本
        text = str(row['text']) if 'text' in row else ""
        
        # 编码
        encoding = self.tokenizer(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='np'
        )
        
        # 标签
        stance = self.stance_map.get(str(row['stance']), 1)
        fairness = self.fairness_map.get(str(row['fairness']), 0)
        harmfulness = self.harmfulness_map.get(str(row['harmfulness']), 0)
        
        # Intent多标签
        intent_str = str(row['intent'])
        intent_labels = ['Political_interest', 'Economic_interest', 
                        'Psychological_fulfillment', 'Public_interest']
        intent = [0] * 4
        if not pd.isna(intent_str):
            intent_list = intent_str.split('&')
            for i, label in enumerate(intent_labels):
                if label in intent_list:
                    intent[i] = 1
        
        return (
            encoding['input_ids'][0],
            encoding['attention_mask'][0],
            np.array(stance, dtype=np.int32),
            np.array(intent, dtype=np.float32),
            np.array(fairness, dtype=np.int32),
            np.array(harmfulness, dtype=np.int32)
        )

# ========== 训练器 ==========
class DMINTTrainer:
    def __init__(self, model, train_dataset, val_dataset, intent_weights=None):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        # 损失函数
        self.loss_fn = MultiTaskLoss(intent_weights)
        
        # 优化器
        self.optimizer = nn.AdamWeightDecay(
            model.trainable_params(),
            learning_rate=2e-5,
            weight_decay=0.01
        )
        
        # 创建训练网络
        self.train_net = nn.TrainOneStepCell(self.loss_fn, self.optimizer)
        self.train_net.set_train(True)
        
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.set_train(True)
        total_loss = 0
        num_batches = 0
        
        for batch in self.train_dataset.create_tuple_iterator():
            # 前向传播和反向传播
            loss = self.train_net(*batch)
            total_loss += float(loss.asnumpy())
            num_batches += 1
            
            # 每10个batch打印进度
            if num_batches % 10 == 0:
                print(f"Epoch {epoch}, Batch {num_batches}, Loss: {loss.asnumpy():.4f}")
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        return avg_loss
    
    def validate(self):
        """验证"""
        self.model.set_train(False)
        total_loss = 0
        num_batches = 0
        
        with ms.no_grad():
            for batch in self.val_dataset.create_tuple_iterator():
                # 前向传播
                input_ids, attention_mask, stance, intent, fairness, harmfulness = batch
                stance_logits, intent_logits, fairness_logits, harmfulness_logits = self.model(input_ids, attention_mask)
                
                # 计算损失
                loss = self.loss_fn(stance_logits, intent_logits, fairness_logits, harmfulness_logits,
                                  stance, intent, fairness, harmfulness)
                total_loss += float(loss.asnumpy())
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        return avg_loss

# ========== 主函数 ==========
def main():
    print("=" * 60)
    print("DMINT模型 - MindSpore完整实现")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n1. 加载数据...")
    data_dir = "data/"
    
    try:
        # 加载CSV
        train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), 
                             sep=',', header=None,
                             names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
        
        # 只取少量数据测试
        train_df = train_df.head(100)
        
        # 添加文本列（简化版）
        train_df['text'] = [f"样本{i}的文本内容" for i in range(len(train_df))]
        
        print(f"训练数据: {len(train_df)} 条")
        
    except Exception as e:
        print(f"加载数据失败: {e}")
        print("使用模拟数据...")
        # 创建模拟数据
        data = {
            'id': range(100),
            'stance': ['Neither'] * 70 + ['Against'] * 20 + ['Favor'] * 10,
            'intent': ['Political_interest'] * 40 + ['Economic_interest'] * 30 + 
                     ['Psychological_fulfillment'] * 20 + ['Public_interest'] * 10,
            'fairness': ['Tinted'] * 60 + ['Fairness'] * 40,
            'harmfulness': ['Harmful'] * 40 + ['Unharmful'] * 60
        }
        train_df = pd.DataFrame(data)
        train_df['text'] = [f"这是一条测试文本{i}" for i in range(len(train_df))]
    
    # 2. 加载tokenizer
    print("\n2. 加载tokenizer...")
    try:
        tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    except:
        print("创建模拟tokenizer...")
        class MockTokenizer:
            def __call__(self, text, **kwargs):
                return {
                    'input_ids': np.ones((1, 128), dtype=np.int32),
                    'attention_mask': np.ones((1, 128), dtype=np.int32)
                }
        tokenizer = MockTokenizer()
    
    # 3. 创建数据集
    print("\n3. 创建数据集...")
    dataset = DMINTDataset(train_df, tokenizer, max_len=64, sample_size=80)
    
    def data_generator():
        for i in range(len(dataset)):
            yield dataset[i]
    
    ms_dataset = GeneratorDataset(data_generator, 
                                column_names=['input_ids', 'attention_mask', 'stance', 
                                            'intent', 'fairness', 'harmfulness'])
    ms_dataset = ms_dataset.batch(4)
    
    # 分割训练集和验证集
    train_size = int(0.8 * ms_dataset.get_dataset_size())
    train_ds = ms_dataset.take(train_size)
    val_ds = ms_dataset.skip(train_size)
    
    print(f"训练集: {train_size} batches")
    print(f"验证集: {ms_dataset.get_dataset_size() - train_size} batches")
    
    # 4. 创建模型
    print("\n4. 创建模型...")
    
    # 先创建一个简化的BERT配置文件
    bert_config = {
        "vocab_size": 21128,
        "hidden_size": 768,
        "num_hidden_layers": 6,  # 减少层数加速训练
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "hidden_dropout_prob": 0.1,
        "attention_probs_dropout_prob": 0.1,
        "max_position_embeddings": 512,
        "type_vocab_size": 2,
        "initializer_range": 0.02
    }
    
    # 保存配置文件
    config_path = "bert_config.json"
    with open(config_path, 'w') as f:
        json.dump(bert_config, f)
    
    # 创建模型
    model = DMINTMindSporeModel(config_path, feature_dim=128, dropout=0.1)
    
    # 5. 计算类别权重
    print("\n5. 计算类别权重...")
    intent_weights = [1.0, 1.0, 1.0, 1.0]  # 简化处理
    
    # 6. 训练
    print("\n6. 开始训练...")
    trainer = DMINTTrainer(model, train_ds, val_ds, intent_weights)
    
    num_epochs = 3
    for epoch in range(num_epochs):
        print(f"\n{'='*40}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"{'='*40}")
        
        # 训练
        train_loss = trainer.train_epoch(epoch+1)
        print(f"训练损失: {train_loss:.4f}")
        
        # 验证
        val_loss = trainer.validate()
        print(f"验证损失: {val_loss:.4f}")
    
    # 7. 保存模型
    print("\n7. 保存模型...")
    os.makedirs('outputs', exist_ok=True)
    ms.save_checkpoint(model, 'outputs/dmint_mindspore.ckpt')
    print("模型已保存到 outputs/dmint_mindspore.ckpt")
    
    # 8. 测试推理
    print("\n8. 测试推理...")
    model.set_train(False)
    
    # 测试数据
    test_input = Tensor(np.ones((2, 64), dtype=np.int32))
    test_mask = Tensor(np.ones((2, 64), dtype=np.int32))
    
    with ms.no_grad():
        stance, intent, fairness, harmfulness = model(test_input, test_mask)
        print("推理测试成功!")
        print(f"  立场输出形状: {stance.shape}")
        print(f"  意图输出形状: {intent.shape}")
        print(f"  公平性输出形状: {fairness.shape}")
        print(f"  有害性输出形状: {harmfulness.shape}")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n✓ 程序执行成功!")
        else:
            print("\n✗ 程序执行失败")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()