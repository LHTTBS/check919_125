import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from model_definition import HarmfulnessClassifier
from data_loader import create_data_loaders
from data_preprocessing import load_and_preprocess_data
from transformers import RobertaModel

def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids, attention_mask)
            probs = torch.softmax(outputs, dim=1)
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=['Unharmful', 'Harmful'])
    
    print(f"测试集准确率: {accuracy:.4f}")
    print(f"测试集F1分数: {f1:.4f}")
    print(f"混淆矩阵:\n{cm}")
    print(f"分类报告:\n{report}")
    
    # 绘制混淆矩阵
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Unharmful', 'Harmful'],
                yticklabels=['Unharmful', 'Harmful'])
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.savefig('../outputs/confusion_matrix.png')
    plt.close()
    
    # 保存结果
    with open('../outputs/evaluation_results.txt', 'w') as f:
        f.write(f"测试集准确率: {accuracy:.4f}\n")
        f.write(f"测试集F1分数: {f1:.4f}\n")
        f.write(f"混淆矩阵:\n{cm}\n")
        f.write(f"分类报告:\n{report}\n")
    
    return all_probs, all_preds, all_labels

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    train_df, test_df, val_df, topics, domains_info = load_and_preprocess_data()
    
    # 创建数据加载器
    _, _, test_loader, _ = create_data_loaders(train_df, val_df, test_df, topics)
    
    # 加载RoBERTa模型
    roberta_model = RobertaModel.from_pretrained("../models/roberta")
    
    # 初始化分类模型
    model = HarmfulnessClassifier(roberta_model)
    
    # 加载训练好的权重
    model.load_state_dict(torch.load("../outputs/best_model.pth", map_location=device))
    model.to(device)
    
    # 评估模型
    print("开始评估模型...")
    evaluate_model(model, test_loader, device)
    print("评估完成，结果已保存到 ../outputs/")

if __name__ == "__main__":
    main()