import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "Embedding dimension must be divisible by number of heads"
        
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.fc_out = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        energy = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention = F.softmax(energy, dim=-1)
        
        out = torch.matmul(attention, V)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        
        out = self.fc_out(out)
        return out

class CNN1DProcessor(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 4, 5]):
        super(CNN1DProcessor, self).__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        # x shape: [batch_size, seq_len, features]
        x = x.transpose(1, 2)  # [batch_size, features, seq_len]
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x))
            pooled = self.pool(conv_out).squeeze(-1)
            conv_outputs.append(pooled)
            
        # Concatenate all convolutional features
        concatenated = torch.cat(conv_outputs, dim=1)
        return self.dropout(concatenated)

class HarmfulnessClassifier(nn.Module):
    def __init__(self, roberta_model, hidden_size=768, num_heads=12, cnn_out_channels=64, num_classes=2):
        super(HarmfulnessClassifier, self).__init__()
        self.roberta = roberta_model
        self.attention = MultiHeadSelfAttention(hidden_size, num_heads)
        self.cnn = CNN1DProcessor(hidden_size, cnn_out_channels)
        
        # 特征融合后的总维度
        total_features = hidden_size + hidden_size + cnn_out_channels * 3  # 3个卷积核
        
        self.classifier = nn.Sequential(
            nn.Linear(total_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, input_ids, attention_mask):
        # RoBERTa编码
        roberta_output = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = roberta_output.last_hidden_state  # [batch_size, seq_len, hidden_size]
        
        # 多头注意力
        attention_output = self.attention(sequence_output)
        attention_pooled = torch.mean(attention_output, dim=1)  # 全局平均池化
        
        # RoBERTa特征池化
        roberta_pooled = torch.mean(sequence_output, dim=1)
        
        # 一维卷积处理
        cnn_features = self.cnn(sequence_output)
        
        # 特征融合
        combined_features = torch.cat([roberta_pooled, attention_pooled, cnn_features], dim=1)
        
        # 分类
        logits = self.classifier(combined_features)
        return logits