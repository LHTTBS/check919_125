import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaModel
import json

# 加载数据
train_df = pd.read_csv('train.csv', sep='\t', header=None, 
                      names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
test_df = pd.read_csv('test1.csv', sep='\t', header=None, 
                     names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
val_df = pd.read_csv('val.csv', sep=',', header=None, 
                    names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])

# 加载主题和域名信息
with open('news_topic1.json', 'r') as f:
    topics = json.load(f)

with open('domains_info_all.json', 'r') as f:
    domains_info = json.load(f)

print(f"训练集大小: {len(train_df)}")
print(f"测试集大小: {len(test_df)}")
print(f"验证集大小: {len(val_df)}")
print(f"标签分布:\n{train_df['harmfulness'].value_counts()}")