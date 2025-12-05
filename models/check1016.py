import pandas as pd
import json
import os
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

class DataChecker:
    """数据检查器 - 全面检查数据读取的各个环节"""
    
    def __init__(self, data_dir="data/"):
        self.data_dir = data_dir
        self.results = {}
        
    def check_directory_structure(self):
        """检查目录结构"""
        print("=" * 60)
        print("1. 检查目录结构")
        print("=" * 60)
        
        required_files = [
            "train.csv", "val.csv", "test1.csv",
            "news_topic1.json", "news_docs.json"
        ]
        
        existing_files = []
        missing_files = []
        
        for file in required_files:
            file_path = os.path.join(self.data_dir, file)
            if os.path.exists(file_path):
                existing_files.append(file)
                print(f"✓ 找到文件: {file}")
            else:
                missing_files.append(file)
                print(f"✗ 缺失文件: {file}")
        
        self.results['directory_structure'] = {
            'existing_files': existing_files,
            'missing_files': missing_files
        }
        
        return len(missing_files) == 0
    
    def check_csv_files(self):
        """检查CSV文件"""
        print("\n" + "=" * 60)
        print("2. 检查CSV文件")
        print("=" * 60)
        
        csv_files = {
            'train': 'train.csv',
            'val': 'val.csv', 
            'test': 'test1.csv'
        }
        
        csv_results = {}
        
        for name, file in csv_files.items():
            print(f"\n检查 {name} 数据:")
            file_path = os.path.join(self.data_dir, file)
            
            if not os.path.exists(file_path):
                print(f"  ✗ 文件不存在: {file}")
                csv_results[name] = {'status': 'missing', 'data': None}
                continue
            
            try:
                # 尝试不同的分隔符
                separators = [',', '\t', ';', '|']
                df = None
                used_separator = None
                
                for sep in separators:
                    try:
                        df = pd.read_csv(file_path, sep=sep, header=None, 
                                       names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
                        if len(df.columns) == 5 and len(df) > 0:
                            used_separator = sep
                            print(f"  ✓ 使用分隔符 '{sep}' 成功读取")
                            break
                    except:
                        continue
                
                if df is None or len(df.columns) != 5:
                    print(f"  ✗ 无法正确读取CSV文件: {file}")
                    csv_results[name] = {'status': 'read_error', 'data': None}
                    continue
                
                # 基本统计
                print(f"  ✓ 数据形状: {df.shape}")
                print(f"  ✓ 列名: {list(df.columns)}")
                
                # 检查缺失值
                missing_counts = df.isnull().sum()
                print(f"  ✓ 缺失值统计:")
                for col, count in missing_counts.items():
                    print(f"      {col}: {count} 个缺失值")
                
                # 检查数据类型
                print(f"  ✓ 数据类型:")
                for col, dtype in df.dtypes.items():
                    print(f"      {col}: {dtype}")
                
                # 检查标签分布
                print(f"  ✓ 标签分布:")
                for col in ['stance', 'intent', 'fairness', 'harmfulness']:
                    if col in df.columns:
                        value_counts = df[col].value_counts()
                        print(f"      {col}: {dict(value_counts)}")
                
                csv_results[name] = {
                    'status': 'success',
                    'data': df,
                    'shape': df.shape,
                    'missing_counts': missing_counts.to_dict(),
                    'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
                    'separator': used_separator
                }
                
            except Exception as e:
                print(f"  ✗ 读取CSV文件时出错: {e}")
                csv_results[name] = {'status': 'error', 'error': str(e)}
        
        self.results['csv_files'] = csv_results
        return all(result['status'] == 'success' for result in csv_results.values())
    
    def check_json_files(self):
        """检查JSON文件"""
        print("\n" + "=" * 60)
        print("3. 检查JSON文件")
        print("=" * 60)
        
        json_files = {
            'topics': 'news_topic1.json',
            'docs': 'news_docs.json'
        }
        
        json_results = {}
        
        for name, file in json_files.items():
            print(f"\n检查 {name} 数据:")
            file_path = os.path.join(self.data_dir, file)
            
            if not os.path.exists(file_path):
                print(f"  ✗ 文件不存在: {file}")
                json_results[name] = {'status': 'missing', 'data': None}
                continue
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                print(f"  ✓ 成功加载JSON数据")
                print(f"  ✓ 数据类型: {type(data)}")
                
                if isinstance(data, dict):
                    print(f"  ✓ 键数量: {len(data)}")
                    # 显示前5个键作为示例
                    sample_keys = list(data.keys())[:5]
                    print(f"  ✓ 示例键: {sample_keys}")
                    
                    # 检查值的类型
                    if len(data) > 0:
                        first_key = list(data.keys())[0]
                        first_value = data[first_key]
                        print(f"  ✓ 第一个值的类型: {type(first_value)}")
                        if isinstance(first_value, dict):
                            print(f"  ✓ 第一个值的键: {list(first_value.keys())}")
                
                json_results[name] = {
                    'status': 'success',
                    'data_type': type(data).__name__,
                    'size': len(data) if hasattr(data, '__len__') else 'N/A',
                    'sample_keys': sample_keys if 'sample_keys' in locals() else []
                }
                
            except Exception as e:
                print(f"  ✗ 读取JSON文件时出错: {e}")
                json_results[name] = {'status': 'error', 'error': str(e)}
        
        self.results['json_files'] = json_results
        return all(result['status'] == 'success' for result in json_results.values())
    
    def check_text_integration(self):
        """检查文本整合"""
        print("\n" + "=" * 60)
        print("4. 检查文本整合")
        print("=" * 60)
        
        # 加载JSON数据
        topics_data = {}
        docs_data = {}
        
        topics_path = os.path.join(self.data_dir, "news_topic1.json")
        docs_path = os.path.join(self.data_dir, "news_docs.json")
        
        if os.path.exists(topics_path):
            with open(topics_path, 'r', encoding='utf-8') as f:
                topics_data = json.load(f)
        
        if os.path.exists(docs_path):
            with open(docs_path, 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
        
        # 加载CSV数据
        train_df = self._load_csv_safe('train.csv')
        if train_df is None:
            print("✗ 无法加载训练数据，跳过文本整合检查")
            return False
        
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
        
        # 测试文本整合
        test_ids = train_df['id'].head(10).tolist()
        
        print("测试前10个样本的文本整合:")
        text_results = []
        
        for i, sample_id in enumerate(test_ids):
            text = get_text_content(sample_id)
            has_topic = str(sample_id) in topics_data
            has_doc = str(sample_id) in docs_data if docs_data else False
            text_length = len(text)
            
            print(f"  样本 {i+1}: ID={sample_id}, 长度={text_length}, "
                  f"有标题={has_topic}, 有文档={has_doc}")
            
            if text_length < 10:
                print(f"    ⚠ 警告: 文本过短: '{text}'")
            
            text_results.append({
                'id': sample_id,
                'text_length': text_length,
                'has_topic': has_topic,
                'has_doc': has_doc,
                'text_preview': text[:100] + "..." if len(text) > 100 else text
            })
        
        # 统计文本长度
        all_texts = [get_text_content(row_id) for row_id in train_df['id'].head(100)]  # 检查前100个样本
        text_lengths = [len(text) for text in all_texts]
        
        print(f"\n文本长度统计 (前100个样本):")
        print(f"  平均长度: {np.mean(text_lengths):.2f}")
        print(f"  最小长度: {np.min(text_lengths)}")
        print(f"  最大长度: {np.max(text_lengths)}")
        print(f"  零长度文本: {sum(1 for length in text_lengths if length == 0)}")
        
        self.results['text_integration'] = {
            'text_results': text_results,
            'text_stats': {
                'mean_length': np.mean(text_lengths),
                'min_length': np.min(text_lengths),
                'max_length': np.max(text_lengths),
                'zero_length_count': sum(1 for length in text_lengths if length == 0)
            }
        }
        
        return True
    
    def check_label_consistency(self):
        """检查标签一致性"""
        print("\n" + "=" * 60)
        print("5. 检查标签一致性")
        print("=" * 60)
        
        # 加载所有CSV数据
        datasets = {}
        for name in ['train', 'val', 'test']:
            file_name = f"{name}.csv" if name != 'test' else "test1.csv"
            df = self._load_csv_safe(file_name)
            if df is not None:
                datasets[name] = df
        
        if not datasets:
            print("✗ 没有可用的数据用于标签检查")
            return False
        
        label_results = {}
        
        for task in ['stance', 'fairness', 'harmfulness']:
            print(f"\n检查 {task} 标签:")
            
            task_results = {}
            all_values = set()
            
            for name, df in datasets.items():
                if task in df.columns:
                    unique_values = df[task].unique()
                    all_values.update(unique_values)
                    value_counts = df[task].value_counts()
                    
                    print(f"  {name}: {dict(value_counts)}")
                    task_results[name] = {
                        'unique_values': list(unique_values),
                        'value_counts': value_counts.to_dict()
                    }
            
            print(f"  所有数据集中的唯一值: {list(all_values)}")
            task_results['all_unique_values'] = list(all_values)
            
            label_results[task] = task_results
        
        # 检查intent标签
        print(f"\n检查 intent 标签:")
        intent_labels = ['Political_interest', 'Economic_interest', 
                        'Psychological_fulfillment', 'Public_interest']
        
        intent_results = {}
        
        for name, df in datasets.items():
            if 'intent' in df.columns:
                # 统计多标签组合
                intent_combinations = df['intent'].value_counts().head(10)
                print(f"  {name} 前10个intent组合:")
                for combo, count in intent_combinations.items():
                    print(f"    {combo}: {count}")
                
                # 统计单个标签出现次数
                label_counts = {label: 0 for label in intent_labels}
                total_with_intent = 0
                
                for intent_str in df['intent'].dropna():
                    total_with_intent += 1
                    intent_list = str(intent_str).split('&')
                    for label in intent_labels:
                        if label in intent_list:
                            label_counts[label] += 1
                
                print(f"  {name} 单个标签分布:")
                for label, count in label_counts.items():
                    percentage = (count / total_with_intent * 100) if total_with_intent > 0 else 0
                    print(f"    {label}: {count} ({percentage:.1f}%)")
                
                intent_results[name] = {
                    'top_combinations': intent_combinations.to_dict(),
                    'label_counts': label_counts,
                    'total_samples': total_with_intent
                }
        
        label_results['intent'] = intent_results
        self.results['label_consistency'] = label_results
        
        return True
    
    def check_dataset_creation(self):
        """检查数据集创建"""
        print("\n" + "=" * 60)
        print("6. 检查数据集创建")
        print("=" * 60)
        
        # 模拟数据集创建过程
        train_df = self._load_csv_safe('train.csv')
        if train_df is None:
            print("✗ 无法加载训练数据，跳过数据集创建检查")
            return False
        
        # 加载JSON数据
        topics_data = {}
        docs_data = {}
        
        topics_path = os.path.join(self.data_dir, "news_topic1.json")
        docs_path = os.path.join(self.data_dir, "news_docs.json")
        
        if os.path.exists(topics_path):
            with open(topics_path, 'r', encoding='utf-8') as f:
                topics_data = json.load(f)
        
        if os.path.exists(docs_path):
            with open(docs_path, 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
        
        def get_text_content(row_id):
            str_id = str(row_id)
            topic_text = topics_data.get(str_id, "unknown topic")
            doc_content = ""
            if docs_data and str_id in docs_data:
                doc_content = docs_data.get(str_id, {}).get("content", "")
            if not doc_content.strip():
                return topic_text
            else:
                return f"{topic_text} {doc_content}"
        
        # 添加文本列
        train_df['text'] = train_df['id'].apply(get_text_content)
        
        # 检查标签映射
        stance_map = {'Against': 0, 'Neither': 1, 'Favor': 2}
        fairness_map = {'Tinted': 0, 'Fairness': 1}
        harmfulness_map = {'Harmful': 0, 'Unharmful': 1}
        
        intent_labels = ['Political_interest', 'Economic_interest', 
                        'Psychological_fulfillment', 'Public_interest']
        
        def encode_intent(intent_str):
            if pd.isna(intent_str):
                return [0] * len(intent_labels)
            intent_list = str(intent_str).split('&')
            encoding = [0] * len(intent_labels)
            for i, label in enumerate(intent_labels):
                if label in intent_list:
                    encoding[i] = 1
            return encoding
        
        # 测试样本处理
        test_samples = train_df.head(5)
        
        print("测试前5个样本的数据集创建:")
        for idx, row in test_samples.iterrows():
            print(f"\n样本 {idx}:")
            print(f"  ID: {row['id']}")
            print(f"  文本长度: {len(row['text'])}")
            print(f"  Stance: {row['stance']} -> {stance_map.get(str(row['stance']), 1)}")
            print(f"  Fairness: {row['fairness']} -> {fairness_map.get(str(row['fairness']), 0)}")
            print(f"  Harmfulness: {row['harmfulness']} -> {harmfulness_map.get(str(row['harmfulness']), 0)}")
            intent_encoding = encode_intent(row['intent'])
            print(f"  Intent: {row['intent']} -> {intent_encoding}")
        
        # 检查缺失值处理
        print(f"\n标签映射测试:")
        test_cases = [
            ('Against', 'Against', stance_map),
            ('invalid', 'Neither', stance_map),  # 测试默认值
            ('Tinted', 'Tinted', fairness_map),
            ('Fairness', 'Fairness', fairness_map),
        ]
        
        for original, expected, mapping in test_cases:
            result = mapping.get(original, mapping.get('Neither' if mapping == stance_map else 'Tinted'))
            expected_result = mapping[expected]
            status = "✓" if result == expected_result else "✗"
            print(f"  {status} {original} -> {result} (期望: {expected_result})")
        
        self.results['dataset_creation'] = {
            'sample_processing': 'success',
            'label_mapping': 'success'
        }
        
        return True
    
    def _load_csv_safe(self, file_name):
        """安全加载CSV文件"""
        file_path = os.path.join(self.data_dir, file_name)
        if not os.path.exists(file_path):
            return None
        
        try:
            separators = [',', '\t', ';', '|']
            for sep in separators:
                try:
                    df = pd.read_csv(file_path, sep=sep, header=None,
                                   names=['id', 'stance', 'intent', 'fairness', 'harmfulness'])
                    if len(df.columns) == 5 and len(df) > 0:
                        return df
                except:
                    continue
        except:
            pass
        
        return None
    
    def generate_summary_report(self):
        """生成总结报告"""
        print("\n" + "=" * 60)
        print("数据检查总结报告")
        print("=" * 60)
        
        total_checks = 6
        passed_checks = 0
        
        checks = [
            ("目录结构", self.results.get('directory_structure', {}).get('missing_files', []) == []),
            ("CSV文件", all(result['status'] == 'success' for result in self.results.get('csv_files', {}).values())),
            ("JSON文件", all(result['status'] == 'success' for result in self.results.get('json_files', {}).values())),
            ("文本整合", 'text_integration' in self.results),
            ("标签一致性", 'label_consistency' in self.results),
            ("数据集创建", 'dataset_creation' in self.results)
        ]
        
        for check_name, status in checks:
            status_symbol = "✓" if status else "✗"
            print(f"{status_symbol} {check_name}")
            if status:
                passed_checks += 1
        
        print(f"\n总体结果: {passed_checks}/{total_checks} 项检查通过")
        
        if passed_checks == total_checks:
            print("🎉 所有检查通过！数据读取正常。")
        else:
            print("⚠ 存在一些问题，请查看上面的详细报告。")
            
            # 提供建议
            print("\n建议:")
            if self.results.get('directory_structure', {}).get('missing_files'):
                print("  - 请确保所有必需的数据文件都存在")
            
            csv_results = self.results.get('csv_files', {})
            if any(result['status'] != 'success' for result in csv_results.values()):
                print("  - 检查CSV文件格式和分隔符")
            
            json_results = self.results.get('json_files', {})
            if any(result['status'] != 'success' for result in json_results.values()):
                print("  - 检查JSON文件格式和编码")
            
            text_stats = self.results.get('text_integration', {}).get('text_stats', {})
            if text_stats.get('zero_length_count', 0) > 0:
                print("  - 存在零长度文本，检查文本整合逻辑")
    
    def create_visualizations(self):
        """创建数据可视化"""
        try:
            # 只在有数据的情况下创建可视化
            if 'csv_files' not in self.results:
                return
            
            train_data = self.results['csv_files'].get('train', {}).get('data')
            if train_data is None:
                return
            
            print("\n" + "=" * 60)
            print("创建数据可视化")
            print("=" * 60)
            
            # 设置图形
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('数据分布可视化', fontsize=16)
            
            # 1. Stance分布
            if 'stance' in train_data.columns:
                stance_counts = train_data['stance'].value_counts()
                axes[0, 0].bar(stance_counts.index, stance_counts.values)
                axes[0, 0].set_title('Stance分布')
                axes[0, 0].set_xlabel('Stance')
                axes[0, 0].set_ylabel('数量')
            
            # 2. Fairness分布
            if 'fairness' in train_data.columns:
                fairness_counts = train_data['fairness'].value_counts()
                axes[0, 1].pie(fairness_counts.values, labels=fairness_counts.index, autopct='%1.1f%%')
                axes[0, 1].set_title('Fairness分布')
            
            # 3. Harmfulness分布
            if 'harmfulness' in train_data.columns:
                harmfulness_counts = train_data['harmfulness'].value_counts()
                axes[1, 0].bar(harmfulness_counts.index, harmfulness_counts.values, color=['red', 'green'])
                axes[1, 0].set_title('Harmfulness分布')
                axes[1, 0].set_xlabel('Harmfulness')
                axes[1, 0].set_ylabel('数量')
            
            # 4. Intent标签分布（多标签）
            if 'intent' in train_data.columns:
                intent_labels = ['Political_interest', 'Economic_interest', 
                               'Psychological_fulfillment', 'Public_interest']
                label_counts = {label: 0 for label in intent_labels}
                
                for intent_str in train_data['intent'].dropna():
                    intent_list = str(intent_str).split('&')
                    for label in intent_labels:
                        if label in intent_list:
                            label_counts[label] += 1
                
                axes[1, 1].bar(label_counts.keys(), label_counts.values())
                axes[1, 1].set_title('Intent标签分布')
                axes[1, 1].set_xlabel('Intent标签')
                axes[1, 1].set_ylabel('出现次数')
                axes[1, 1].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.savefig('data_check_visualization.png', dpi=300, bbox_inches='tight')
            print("✓ 可视化图表已保存为 'data_check_visualization.png'")
            
        except Exception as e:
            print(f"创建可视化时出错: {e}")
    
    def run_all_checks(self):
        """运行所有检查"""
        print("开始数据检查...")
        print("数据目录:", os.path.abspath(self.data_dir))
        
        self.check_directory_structure()
        self.check_csv_files()
        self.check_json_files()
        self.check_text_integration()
        self.check_label_consistency()
        self.check_dataset_creation()
        
        self.generate_summary_report()
        self.create_visualizations()
        
        # 保存详细结果到文件
        self.save_detailed_report()
        
        return self.results
    
    def save_detailed_report(self):
        """保存详细报告到文件"""
        try:
            report = {
                'check_timestamp': pd.Timestamp.now().isoformat(),
                'data_directory': os.path.abspath(self.data_dir),
                'results': self.results
            }
            
            with open('data_check_report.json', 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            print("✓ 详细报告已保存为 'data_check_report.json'")
            
        except Exception as e:
            print(f"保存详细报告时出错: {e}")

def main():
    """主函数"""
    # 检查数据目录
    data_dir = "data/"
    if not os.path.exists(data_dir):
        print(f"错误: 数据目录 '{data_dir}' 不存在")
        print("请确保数据目录存在并包含以下文件:")
        print("  - train.csv, val.csv, test1.csv")
        print("  - news_topic1.json, news_docs.json")
        return
    
    # 运行检查
    checker = DataChecker(data_dir)
    results = checker.run_all_checks()
    
    print("\n检查完成！")

if __name__ == "__main__":
    main()