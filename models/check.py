import pandas as pd
import json
import os
import numpy as np

def check_data_loading():
    """检查数据加载和标签映射的完整诊断脚本"""
    print("=== 开始数据加载诊断 ===\n")
    
    data_dir = "data/"
    
    # 1. 检查文件是否存在
    print("1. 检查数据文件是否存在:")
    files_to_check = [
        os.path.join(data_dir, "train.csv"),
        os.path.join(data_dir, "val.csv"), 
        os.path.join(data_dir, "test1.csv"),
        os.path.join(data_dir, "news_topic1.json"),
        os.path.join(data_dir, "news_docs.json")
    ]
    
    for file_path in files_to_check:
        exists = os.path.exists(file_path)
        print(f"   {file_path}: {'✓ 存在' if exists else '✗ 不存在'}")
        if exists:
            file_size = os.path.getsize(file_path)
            print(f"     文件大小: {file_size} 字节")
    
    print("\n" + "="*50)
    
    # 2. 检查CSV文件读取
    print("2. 检查CSV文件读取:")
    try:
        train_df = pd.read_csv(os.path.join(data_dir, "train.csv"), sep=',', header=None,
                              names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
        val_df = pd.read_csv(os.path.join(data_dir, "val.csv"), sep=',', header=None,
                            names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
        test_df = pd.read_csv(os.path.join(data_dir, "test1.csv"), sep=',', header=None,
                             names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
        
        print("  ✓ CSV文件读取成功")
        print(f"  训练集形状: {train_df.shape}")
        print(f"  验证集形状: {val_df.shape}")
        print(f"  测试集形状: {test_df.shape}")
        
    except Exception as e:
        print(f"  ✗ CSV文件读取失败: {e}")
        return
    
    print("\n" + "="*50)
    
    # 3. 检查原始数据标签
    print("3. 检查原始数据标签分布:")
    
    def check_label_distribution(df, dataset_name):
        print(f"\n  {dataset_name}标签分布:")
        print(f"    Stance唯一值: {df['stance'].unique().tolist()}")
        print(f"    Intent唯一值: {df['intent'].unique().tolist()[:10]}")  # 只显示前10个
        print(f"    Fairness唯一值: {df['fairness'].unique().tolist()}")
        print(f"    Harmfulness唯一值: {df['harmfulness'].unique().tolist()}")
        
        # 检查空值
        print(f"    空值统计:")
        for col in ['stance', 'intent', 'fairness', 'harmfulness']:
            null_count = df[col].isnull().sum()
            print(f"      {col}: {null_count} 个空值")
    
    check_label_distribution(train_df, "训练集")
    check_label_distribution(val_df, "验证集")
    check_label_distribution(test_df, "测试集")
    
    print("\n" + "="*50)
    
    # 4. 检查标签映射
    print("4. 检查标签映射:")
    
    # 定义标签映射
    stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
    fairness_map = {'Tinted': 0, 'Fairness': 1}
    harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
    
    def check_label_mapping(df, dataset_name):
        print(f"\n  {dataset_name}标签映射检查:")
        
        # 检查stance映射
        stance_values = df['stance'].unique()
        unmapped_stance = [v for v in stance_values if str(v) not in stance_map and str(v) != 'nan']
        if unmapped_stance:
            print(f"    ✗ Stance未映射的值: {unmapped_stance}")
        else:
            print(f"    ✓ Stance映射正常")
        
        # 检查fairness映射
        fairness_values = df['fairness'].unique()
        unmapped_fairness = [v for v in fairness_values if str(v) not in fairness_map and str(v) != 'nan']
        if unmapped_fairness:
            print(f"    ✗ Fairness未映射的值: {unmapped_fairness}")
        else:
            print(f"    ✓ Fairness映射正常")
        
        # 检查harmfulness映射
        harmfulness_values = df['harmfulness'].unique()
        unmapped_harmfulness = [v for v in harmfulness_values if str(v) not in harmfulness_map and str(v) != 'nan']
        if unmapped_harmfulness:
            print(f"    ✗ Harmfulness未映射的值: {unmapped_harmfulness}")
        else:
            print(f"    ✓ Harmfulness映射正常")
    
    check_label_mapping(train_df, "训练集")
    check_label_mapping(val_df, "验证集")
    check_label_mapping(test_df, "测试集")
    
    print("\n" + "="*50)
    
    # 5. 检查JSON数据加载
    print("5. 检查JSON数据加载:")
    
    def load_json_data():
        topics_path = os.path.join(data_dir, "news_topic1.json")
        docs_path = os.path.join(data_dir, "news_docs.json")
        
        topics_data = {}
        docs_data = {}
        
        if os.path.exists(topics_path):
            with open(topics_path, 'r', encoding='utf-8') as f:
                topics_data = json.load(f)
            print(f"  ✓ 加载主题数据: {len(topics_data)} 条记录")
        else:
            print(f"  ✗ 主题文件不存在")
        
        if os.path.exists(docs_path):
            with open(docs_path, 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
            print(f"  ✓ 加载文档数据: {len(docs_data)} 条记录")
        else:
            print(f"  ✗ 文档文件不存在")
        
        return topics_data, docs_data
    
    topics_data, docs_data = load_json_data()
    
    print("\n" + "="*50)
    
    # 6. 检查文本整合
    print("6. 检查文本整合:")
    
    def get_text_content(row_id, topics_data, docs_data):
        str_id = str(row_id)
        topic_text = topics_data.get(str_id, "unknown topic")
        
        doc_content = ""
        if docs_data and str_id in docs_data:
            doc_content = docs_data.get(str_id, {}).get("content", "")
        
        if not doc_content.strip():
            return topic_text
        else:
            return f"{topic_text} {doc_content}"
    
    # 为数据框添加文本列
    train_df['text'] = train_df['id'].apply(lambda x: get_text_content(x, topics_data, docs_data))
    val_df['text'] = val_df['id'].apply(lambda x: get_text_content(x, topics_data, docs_data))
    test_df['text'] = test_df['id'].apply(lambda x: get_text_content(x, topics_data, docs_data))
    
    # 检查文本内容
    print("\n  文本内容示例:")
    for i in range(min(5, len(train_df))):
        sample = train_df.iloc[i]
        text_preview = sample['text'][:100] + "..." if len(sample['text']) > 100 else sample['text']
        print(f"    样本 {i+1}:")
        print(f"      ID: {sample['id']}")
        print(f"      Stance: {sample['stance']}")
        print(f"      Intent: {sample['intent']}")
        print(f"      Fairness: {sample['fairness']}")
        print(f"      Harmfulness: {sample['harmfulness']}")
        print(f"      文本预览: {text_preview}")
        print()
    
    print("\n" + "="*50)
    
    # 7. 最终数据统计
    print("7. 最终数据统计:")
    
    def final_stats(df, name):
        print(f"\n  {name}:")
        print(f"    总样本数: {len(df)}")
        print(f"    文本长度统计:")
        text_lengths = df['text'].apply(len)
        print(f"      最短: {text_lengths.min()} 字符")
        print(f"      最长: {text_lengths.max()} 字符")
        print(f"      平均: {text_lengths.mean():.1f} 字符")
        
        # 标签分布
        print(f"    最终标签分布:")
        print(f"      Stance: {df['stance'].value_counts().to_dict()}")
        print(f"      Intent (前5): {df['intent'].value_counts().head().to_dict()}")
        print(f"      Fairness: {df['fairness'].value_counts().to_dict()}")
        print(f"      Harmfulness: {df['harmfulness'].value_counts().to_dict()}")
    
    final_stats(train_df, "训练集")
    final_stats(val_df, "验证集")
    final_stats(test_df, "测试集")
    
    print("\n" + "="*50)
    print("=== 数据检查完成 ===\n")
    
    # 8. 问题总结和建议
    print("8. 问题总结和建议:")
    
    issues = []
    
    # 检查标签多样性
    for df, name in [(train_df, "训练集"), (val_df, "验证集"), (test_df, "测试集")]:
        if len(df['stance'].unique()) < 2:
            issues.append(f"{name} Stance标签多样性不足")
        if len(df['fairness'].unique()) < 2:
            issues.append(f"{name} Fairness标签多样性不足")
        if len(df['harmfulness'].unique()) < 2:
            issues.append(f"{name} Harmfulness标签多样性不足")
    
    # 检查数据量
    if len(train_df) < 100:
        issues.append("训练集数据量过少，考虑使用完整数据集")
    
    if issues:
        print("  发现的问题:")
        for issue in issues:
            print(f"    ✗ {issue}")
    else:
        print("  ✓ 未发现明显问题")
    
    print("\n建议:")
    print("  1. 如果标签映射有问题，请检查标签映射字典")
    print("  2. 如果数据量过少，请使用完整数据集")
    print("  3. 如果JSON文件缺失，请确保文件路径正确")
    print("  4. 如果CSV格式有问题，请检查分隔符和列名")

if __name__ == "__main__":
    check_data_loading()