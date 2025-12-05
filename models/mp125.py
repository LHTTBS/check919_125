"""
Fourteen_mindspore_fixed.py - 修复版本，增强训练日志输出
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
context.set_context(mode=context.GRAPH_MODE, device_target="CPU")  # 使用CPU模式
device = context.get_context("device_target")
print(f"使用设备: {device}")

# 设置模型路径
MODEL_PATH = "models/chinese-roberta-wwm-ext"

class EnhancedTextDataset:
    """增强版文本数据集"""
    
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
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 获取基础文本
        base_text = str(row['text']) if 'text' in row else "default text"
        
        # 编码文本
        encoding = self.tokenizer(
            base_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='ms'
        )
        
        # 获取标签
        stance = self.stance_map.get(str(row['stance']), 1)
        fairness = self.fairness_map.get(str(row['fairness']), 0)
        harmfulness = self.harmfulness_map.get(str(row['harmfulness']), 0)
        intent = self.encode_intent(row['intent'])
        
        return (
            encoding['input_ids'].flatten(),
            encoding['attention_mask'].flatten(),
            np.array(stance, dtype=np.int32),
            np.array(intent, dtype=np.float32),
            np.array(fairness, dtype=np.int32),
            np.array(harmfulness, dtype=np.int32)
        )
    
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

class SimpleDMINTModel(nn.Cell):
    """简化版DMINT模型，用于快速验证"""
    
    def __init__(self, bert_model, hidden_size=768, num_classes=4):
        super(SimpleDMINTModel, self).__init__()
        self.bert = bert_model
        self.stance_classifier = nn.Dense(hidden_size, 3)
        self.intent_classifier = nn.Dense(hidden_size, num_classes)
        self.fairness_classifier = nn.Dense(hidden_size, 2)
        self.harmfulness_classifier = nn.Dense(hidden_size, 2)
        
    def construct(self, input_ids, attention_mask):
        bert_output = self.bert(input_ids, attention_mask=attention_mask)
        cls_features = bert_output[1] if len(bert_output) > 1 else bert_output[0][:, 0, :]
        
        stance_logits = self.stance_classifier(cls_features)
        intent_logits = self.intent_classifier(cls_features)
        fairness_logits = self.fairness_classifier(cls_features)
        harmfulness_logits = self.harmfulness_classifier(cls_features)
        
        return stance_logits, intent_logits, fairness_logits, harmfulness_logits

class SimpleTrainCallback(Callback):
    """简化训练回调，输出更多信息"""
    
    def __init__(self, per_print_times=1):
        super(SimpleTrainCallback, self).__init__()
        self.per_print_times = per_print_times
        self.step_count = 0
        self.epoch_count = 0
        self.loss_history = []
        
    def step_end(self, run_context):
        cb_params = run_context.original_args()
        loss = cb_params.net_outputs
        self.step_count += 1
        self.loss_history.append(float(loss))
        
        if self.step_count % self.per_print_times == 0:
            print(f"Step {self.step_count}, Loss: {loss:.4f}")
    
    def epoch_begin(self, run_context):
        cb_params = run_context.original_args()
        self.epoch_count = cb_params.cur_epoch_num
        print(f"\n{'='*60}")
        print(f"开始第 {self.epoch_count} 轮训练")
        print(f"{'='*60}")
    
    def epoch_end(self, run_context):
        if len(self.loss_history) > 0:
            avg_loss = np.mean(self.loss_history[-100:])  # 最近100步的平均损失
            print(f"第 {self.epoch_count} 轮训练完成，最近平均损失: {avg_loss:.4f}")
        else:
            print(f"第 {self.epoch_count} 轮训练完成")

def compute_class_weights(train_df):
    """计算类别权重"""
    intent_labels = ['Political_interest', 'Economic_interest', 
                    'Psychological_fulfillment', 'Public_interest']
    
    label_counts = [0] * len(intent_labels)
    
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
    total_samples = len(train_df)
    base_weights = []
    for count in label_counts:
        if count > 0:
            weight = total_samples / (len(intent_labels) * count)
        else:
            weight = 1.0
        base_weights.append(weight)
    
    return Tensor(base_weights, dtype=ms.float32)

def load_and_preprocess_data():
    """加载和预处理数据"""
    data_dir = "data/"
    
    # 加载CSV数据
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), sep=',', header=None,
                          names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    val_df = pd.read_csv(os.path.join(data_dir, "val.csv"), sep=',', header=None,
                        names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
    
    # 加载JSON数据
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
        """获取基础文本内容"""
        str_id = str(row_id)
        topic_text = topics_data.get(str_id, "unknown topic") if topics_data else "unknown topic"
        
        doc_content = ""
        if docs_data and str_id in docs_data:
            doc_content = docs_data.get(str_id, {}).get("content", "")
        
        if not doc_content.strip():
            return topic_text
        else:
            return f"{topic_text} {doc_content}"
    
    # 为数据框添加文本列
    train_df['text'] = train_df['id'].apply(get_base_text_content)
    val_df['text'] = val_df['id'].apply(get_base_text_content)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    
    return train_df, val_df

def create_dataset(dataframe, tokenizer, batch_size=8, shuffle=True):
    """创建MindSpore数据集"""
    
    def generator():
        for idx in range(len(dataframe)):
            row = dataframe.iloc[idx]
            
            # 获取基础文本
            base_text = str(row['text']) if 'text' in row else "default text"
            
            # 编码文本
            encoding = tokenizer(
                base_text,
                truncation=True,
                padding='max_length',
                max_length=128,  # 使用更短的序列加快训练
                return_tensors='np'
            )
            
            # 标签映射
            stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
            fairness_map = {'Tinted': 0, 'Fairness': 1}
            harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
            intent_labels = ['Political_interest', 'Economic_interest', 
                           'Psychological_fulfillment', 'Public_interest']
            
            # 获取标签
            stance = stance_map.get(str(row['stance']), 1)
            fairness = fairness_map.get(str(row['fairness']), 0)
            harmfulness = harmfulness_map.get(str(row['harmfulness']), 0)
            
            # 编码intent
            intent_str = str(row['intent'])
            intent = [0] * 4
            if not pd.isna(intent_str):
                intent_list = intent_str.split('&')
                for i, label in enumerate(intent_labels):
                    if label in intent_list:
                        intent[i] = 1
            
            yield (
                encoding['input_ids'].flatten(),
                encoding['attention_mask'].flatten(),
                np.array(stance, dtype=np.int32),
                np.array(intent, dtype=np.float32),
                np.array(fairness, dtype=np.int32),
                np.array(harmfulness, dtype=np.int32)
            )
    
    column_names = ['input_ids', 'attention_mask', 'stance', 'intent', 'fairness', 'harmfulness']
    ms_dataset = GeneratorDataset(generator, column_names=column_names)
    
    if shuffle:
        ms_dataset = ms_dataset.shuffle(buffer_size=1000)
    
    ms_dataset = ms_dataset.batch(batch_size)
    return ms_dataset

def main():
    """主函数"""
    try:
        print("=" * 60)
        print("开始简化版DMINT模型训练")
        print("=" * 60)
        
        # 确保输出目录存在
        os.makedirs('outputs', exist_ok=True)
        
        # 加载tokenizer
        print("\n1. 加载tokenizer...")
        from mindnlp.transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
        print("✓ Tokenizer加载成功")
        
        # 加载数据
        print("\n2. 加载数据...")
        train_df, val_df = load_and_preprocess_data()
        
        # 计算类别权重
        print("\n3. 计算类别权重...")
        intent_class_weights = compute_class_weights(train_df)
        print("✓ 类别权重计算完成")
        
        # 创建数据集
        print("\n4. 创建数据集...")
        batch_size = 8  # 使用较小的batch_size
        train_dataset = create_dataset(train_df, tokenizer, batch_size=batch_size, shuffle=True)
        val_dataset = create_dataset(val_df, tokenizer, batch_size=batch_size, shuffle=False)
        
        print(f"训练集batch数量: {train_dataset.get_dataset_size()}")
        print(f"验证集batch数量: {val_dataset.get_dataset_size()}")
        
        # 加载BERT模型
        print("\n5. 加载BERT模型...")
        from mindnlp.transformers import BertModel
        bert_model = BertModel.from_pretrained(MODEL_PATH)
        print("✓ BERT模型加载成功")
        
        # 创建模型
        print("\n6. 创建简化版DMINT模型...")
        model = SimpleDMINTModel(bert_model)
        print("✓ 模型创建成功")
        
        # 定义损失函数
        class MultiTaskLoss(nn.Cell):
            def __init__(self):
                super(MultiTaskLoss, self).__init__()
                self.stance_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
                self.intent_loss = nn.BCEWithLogitsLoss(reduction='mean')
                self.fairness_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
                self.harmfulness_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
            
            def construct(self, stance_logits, intent_logits, fairness_logits, harmfulness_logits,
                         stance_labels, intent_labels, fairness_labels, harmfulness_labels):
                
                stance_loss = self.stance_loss(stance_logits, stance_labels)
                intent_loss = self.intent_loss(intent_logits, intent_labels)
                fairness_loss = self.fairness_loss(fairness_logits, fairness_labels)
                harmfulness_loss = self.harmfulness_loss(harmfulness_logits, harmfulness_labels)
                
                # 总损失
                total_loss = stance_loss + intent_loss + fairness_loss + harmfulness_loss
                return total_loss
        
        loss_fn = MultiTaskLoss()
        
        # 定义优化器
        optimizer = AdamWeightDecay(model.trainable_params(), 
                                   learning_rate=2e-5,
                                   weight_decay=0.01)
        
        # 创建回调函数
        print("\n7. 设置训练回调...")
        simple_callback = SimpleTrainCallback(per_print_times=10)  # 每10步打印一次
        time_monitor = TimeMonitor()
        loss_monitor = LossMonitor()
        
        # 创建训练网络
        net_with_loss = nn.WithLossCell(model, loss_fn)
        train_network = nn.TrainOneStepCell(net_with_loss, optimizer)
        
        # 创建Model实例
        model_train = Model(train_network)
        
        # 开始训练
        print("\n8. 开始训练...")
        print("=" * 60)
        
        total_epochs = 3  # 先训练3轮测试
        model_train.train(total_epochs, train_dataset, 
                         callbacks=[time_monitor, loss_monitor, simple_callback],
                         dataset_sink_mode=False)  # 使用非下沉模式以便看到实时输出
        
        print("\n" + "=" * 60)
        print("训练完成!")
        print("=" * 60)
        
        # 保存模型
        ms.save_checkpoint(model, 'outputs/simple_dmint_model.ckpt')
        print("模型已保存到 outputs/simple_dmint_model.ckpt")
        
    except Exception as e:
        print(f"\n❌ 训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # 创建日志目录
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建带时间戳的日志文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"simple_training_log_{timestamp}.txt")
    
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
        
        # 运行主函数
        main()
        
        print(f"\n训练结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # 恢复标准输出并关闭文件
        sys.stdout = original_stdout
        log_f.close()
        print(f"\n日志已保存到: {log_file}")