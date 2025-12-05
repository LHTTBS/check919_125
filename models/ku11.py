import pandas as pd
import json
import os
import numpy as np

class ComprehensiveDataChecker:
    """综合数据检查器 - 彻底验证数据读取的每个环节"""
    
    def __init__(self, data_dir="data/"):
        self.data_dir = data_dir
        self.results = {}
        
    def check_file_existence(self):
        """检查文件是否存在"""
        print("=" * 80)
        print("1. 文件存在性检查")
        print("=" * 80)
        
        required_files = {
            'train.csv': '训练集',
            'val.csv': '验证集', 
            'test1.csv': '测试集',
            'news_topic1.json': '新闻标题数据',
            'news_docs.json': '新闻文档数据'
        }
        
        for file, description in required_files.items():
            file_path = os.path.join(self.data_dir, file)
            exists = os.path.exists(file_path)
            status = "✓" if exists else "✗"
            print(f"{status} {description}: {file} {'存在' if exists else '缺失'}")
            
            if exists:
                file_size = os.path.getsize(file_path)
                print(f"    文件大小: {file_size} 字节")
        
        return all(os.path.exists(os.path.join(self.data_dir, f)) for f in required_files.keys())
    
    def check_csv_format(self):
        """检查CSV文件格式和分隔符"""
        print("\n" + "=" * 80)
        print("2. CSV文件格式检查")
        print("=" * 80)
        
        csv_files = {
            'train.csv': '训练集',
            'val.csv': '验证集', 
            'test1.csv': '测试集'
        }
        
        for file, description in csv_files.items():
            print(f"\n{description} ({file}):")
            print("-" * 40)
            
            file_path = os.path.join(self.data_dir, file)
            if not os.path.exists(file_path):
                continue
                
            # 读取原始内容
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            print(f"  总行数: {len(lines)}")
            print(f"  第一行内容: {repr(lines[0].strip())}")
            
            # 检测分隔符
            first_line = lines[0].strip()
            separators = [',', '\t', ';', '|']
            detected_sep = None
            
            for sep in separators:
                parts = first_line.split(sep)
                if len(parts) > 1:
                    detected_sep = sep
                    print(f"  检测到分隔符: '{repr(sep)}'，分割为 {len(parts)} 列")
                    break
            
            if not detected_sep:
                print("  警告: 未检测到标准分隔符")
                # 检查空格分隔
                parts = first_line.split()
                print(f"  空格分割: {len(parts)} 列")
                detected_sep = 'space'
            
            # 尝试用检测到的分隔符读取
            if detected_sep and detected_sep != 'space':
                try:
                    if detected_sep == '\t':
                        df = pd.read_csv(file_path, sep='\t', header=None)
                    else:
                        df = pd.read_csv(file_path, sep=detected_sep, header=None)
                    
                    print(f"  成功读取: {df.shape[0]} 行, {df.shape[1]} 列")
                    print(f"  前3行数据:")
                    for i in range(min(3, len(df))):
                        print(f"    行 {i+1}: {list(df.iloc[i])}")
                        
                except Exception as e:
                    print(f"  读取失败: {e}")
    
    def check_json_structure(self):
        """检查JSON文件结构"""
        print("\n" + "=" * 80)
        print("3. JSON文件结构检查")
        print("=" * 80)
        
        json_files = {
            'news_topic1.json': '新闻标题',
            'news_docs.json': '新闻文档'
        }
        
        for file, description in json_files.items():
            print(f"\n{description} ({file}):")
            print("-" * 40)
            
            file_path = os.path.join(self.data_dir, file)
            if not os.path.exists(file_path):
                continue
                
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                print(f"  数据类型: {type(data).__name__}")
                print(f"  数据大小: {len(data)}")
                
                if isinstance(data, dict):
                    keys = list(data.keys())
                    print(f"  键数量: {len(keys)}")
                    print(f"  前5个键: {keys[:5]}")
                    
                    # 检查键的格式
                    print("  键格式分析:")
                    sample_keys = keys[:10]
                    for key in sample_keys:
                        print(f"    '{key}' - 长度: {len(key)}, 纯数字: {key.isdigit()}")
                    
                    # 检查值的类型和内容
                    print("  值内容示例:")
                    for i, key in enumerate(sample_keys):
                        value = data[key]
                        if isinstance(value, str):
                            preview = value[:100] + "..." if len(value) > 100 else value
                            print(f"    {key}: {preview}")
                        elif isinstance(value, dict):
                            print(f"    {key}: 字典 - 键: {list(value.keys())}")
                            if 'content' in value:
                                content = value['content']
                                preview = content[:100] + "..." if len(content) > 100 else content
                                print(f"      内容预览: {preview}")
                
            except Exception as e:
                print(f"  读取JSON失败: {e}")
    
    def check_data_loading(self):
        """检查数据加载过程"""
        print("\n" + "=" * 80)
        print("4. 数据加载过程检查")
        print("=" * 80)
        
        # 加载CSV数据
        try:
            # 训练集 - 制表符分隔
            train_df = pd.read_csv(
                os.path.join(self.data_dir, "train.csv"), 
                sep='\t', 
                header=None,
                names=['id', 'stance', 'intent', 'fairness', 'harmfulness']
            )
            print("✓ 训练集加载成功")
            print(f"  形状: {train_df.shape}")
            print(f"  列名: {list(train_df.columns)}")
            
            # 验证集 - 逗号分隔
            val_df = pd.read_csv(
                os.path.join(self.data_dir, "val.csv"), 
                sep=',', 
                header=None,
                names=['id', 'stance', 'intent', 'fairness', 'harmfulness']
            )
            print("✓ 验证集加载成功")
            print(f"  形状: {val_df.shape}")
            
            # 测试集 - 制表符分隔
            test_df = pd.read_csv(
                os.path.join(self.data_dir, "test1.csv"), 
                sep='\t', 
                header=None,
                names=['id', 'stance', 'intent', 'fairness', 'harmfulness']
            )
            print("✓ 测试集加载成功")
            print(f"  形状: {test_df.shape}")
            
            # 检查数据类型
            print("\n数据类型检查:")
            for name, df in [('训练集', train_df), ('验证集', val_df), ('测试集', test_df)]:
                print(f"  {name}:")
                for col in df.columns:
                    dtype = df[col].dtype
                    null_count = df[col].isnull().sum()
                    unique_count = df[col].nunique()
                    print(f"    {col}: {dtype}, 缺失值: {null_count}, 唯一值: {unique_count}")
            
            self.results['dataframes'] = {
                'train': train_df,
                'val': val_df,
                'test': test_df
            }
            
            return True
            
        except Exception as e:
            print(f"✗ 数据加载失败: {e}")
            return False
    
    def check_label_distribution(self):
        """检查标签分布"""
        print("\n" + "=" * 80)
        print("5. 标签分布检查")
        print("=" * 80)
        
        if 'dataframes' not in self.results:
            print("数据未加载，跳过标签分布检查")
            return
        
        dataframes = self.results['dataframes']
        
        for name, df in dataframes.items():
            print(f"\n{name}标签分布:")
            print("-" * 40)
            
            # 检查每个标签列的分布
            label_columns = ['stance', 'intent', 'fairness', 'harmfulness']
            for col in label_columns:
                if col in df.columns:
                    value_counts = df[col].value_counts()
                    print(f"  {col}:")
                    for value, count in value_counts.items():
                        percentage = count / len(df) * 100
                        print(f"    {value}: {count} ({percentage:.1f}%)")
    
    def check_text_integration(self):
        """检查文本整合"""
        print("\n" + "=" * 80)
        print("6. 文本整合检查")
        print("=" * 80)
        
        if 'dataframes' not in self.results:
            print("数据未加载，跳过文本整合检查")
            return
        
        # 加载JSON数据
        topics_data = {}
        docs_data = {}
        
        topics_path = os.path.join(self.data_dir, "news_topic1.json")
        docs_path = os.path.join(self.data_dir, "news_docs.json")
        
        if os.path.exists(topics_path):
            with open(topics_path, 'r', encoding='utf-8') as f:
                topics_data = json.load(f)
            print(f"加载新闻标题数据: {len(topics_data)} 条")
        
        if os.path.exists(docs_path):
            with open(docs_path, 'r', encoding='utf-8') as f:
                docs_data = json.load(f)
            print(f"加载新闻文档数据: {len(docs_data)} 条")
        
        dataframes = self.results['dataframes']
        
        def get_text_content(row_id):
            """文本内容获取函数"""
            str_id = str(row_id).strip()
            
            # 从topics数据获取标题
            topic_text = topics_data.get(str_id, f"主题_{str_id}")
            
            # 从docs数据获取内容
            doc_content = ""
            if docs_data and str_id in docs_data:
                doc_info = docs_data[str_id]
                if isinstance(doc_info, dict):
                    doc_content = doc_info.get('content', '')
                    # 如果有标题，使用文档的标题
                    doc_title = doc_info.get('title', '')
                    if doc_title:
                        topic_text = doc_title
            
            # 组合文本内容
            if doc_content.strip():
                return f"{topic_text} {doc_content}"
            else:
                return topic_text
        
        # 测试文本整合
        for name, df in dataframes.items():
            print(f"\n{name}文本整合测试:")
            print("-" * 40)
            
            # 测试前5个样本
            test_ids = df['id'].head(5).tolist()
            
            for i, sample_id in enumerate(test_ids):
                text = get_text_content(sample_id)
                str_id = str(sample_id).strip()
                has_topic = str_id in topics_data
                has_doc = str_id in docs_data if docs_data else False
                text_length = len(text)
                
                print(f"  样本 {i+1}:")
                print(f"    ID: '{sample_id}'")
                print(f"    在topics中: {has_topic}")
                print(f"    在docs中: {has_doc}")
                print(f"    文本长度: {text_length}")
                print(f"    文本预览: {text[:100]}{'...' if len(text) > 100 else ''}")
                
                if text_length < 10:
                    print(f"    ⚠ 警告: 文本过短")
            
            # 统计所有样本的文本长度
            all_texts = [get_text_content(row_id) for row_id in df['id'].head(20)]  # 检查前20个样本
            text_lengths = [len(text) for text in all_texts]
            
            print(f"  文本长度统计 (前20个样本):")
            print(f"    平均长度: {np.mean(text_lengths):.1f}")
            print(f"    最小长度: {np.min(text_lengths)}")
            print(f"    最大长度: {np.max(text_lengths)}")
            print(f"    零长度文本: {sum(1 for length in text_lengths if length == 0)}")
    
    def check_id_matching(self):
        """检查ID匹配情况"""
        print("\n" + "=" * 80)
        print("7. ID匹配检查")
        print("=" * 80)
        
        if 'dataframes' not in self.results:
            print("数据未加载，跳过ID匹配检查")
            return
        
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
        
        dataframes = self.results['dataframes']
        
        for name, df in dataframes.items():
            print(f"\n{name}ID匹配统计:")
            print("-" * 40)
            
            # 统计匹配情况
            ids = df['id'].astype(str).str.strip()
            total_ids = len(ids)
            
            matched_topics = sum(1 for id_val in ids if id_val in topics_data)
            matched_docs = sum(1 for id_val in ids if id_val in docs_data)
            
            print(f"  总ID数: {total_ids}")
            print(f"  匹配topics: {matched_topics} ({matched_topics/total_ids*100:.1f}%)")
            print(f"  匹配docs: {matched_docs} ({matched_docs/total_ids*100:.1f}%)")
            
            if matched_topics == 0:
                print("  ⚠ 警告: 没有ID匹配到topics数据")
            if matched_docs == 0:
                print("  ⚠ 警告: 没有ID匹配到docs数据")
    
    def generate_summary(self):
        """生成检查总结"""
        print("\n" + "=" * 80)
        print("检查总结")
        print("=" * 80)
        
        issues = []
        recommendations = []
        
        # 基于检查结果生成总结
        if 'dataframes' in self.results:
            dataframes = self.results['dataframes']
            
            # 检查数据完整性
            for name, df in dataframes.items():
                if len(df) == 0:
                    issues.append(f"{name}为空")
                
                # 检查缺失值
                for col in df.columns:
                    null_count = df[col].isnull().sum()
                    if null_count > 0:
                        issues.append(f"{name}的{col}列有{null_count}个缺失值")
            
            # 检查标签分布是否均衡
            for name, df in dataframes.items():
                if 'stance' in df.columns:
                    stance_counts = df['stance'].value_counts()
                    if len(stance_counts) < 3:
                        issues.append(f"{name}的stance标签不完整")
        
        # 输出问题和建议
        if issues:
            print("发现的问题:")
            for issue in issues:
                print(f"  ⚠ {issue}")
        else:
            print("✓ 未发现重大问题")
        
        print("\n建议:")
        print("  1. 确保所有数据文件存在且格式正确")
        print("  2. 检查CSV文件分隔符是否一致")
        print("  3. 验证ID与JSON数据的匹配")
        print("  4. 处理缺失值和异常数据")
        print("  5. 确认标签分布均衡")
    
    def run_all_checks(self):
        """运行所有检查"""
        print("开始全面数据检查...")
        print("数据目录:", os.path.abspath(self.data_dir))
        print()
        
        self.check_file_existence()
        self.check_csv_format()
        self.check_json_structure()
        
        if self.check_data_loading():
            self.check_label_distribution()
            self.check_text_integration()
            self.check_id_matching()
        
        self.generate_summary()
        
        print("\n" + "=" * 80)
        print("检查完成!")
        print("=" * 80)

def main():
    """主函数"""
    data_dir = "data/"
    
    if not os.path.exists(data_dir):
        print(f"错误: 数据目录 '{data_dir}' 不存在")
        print("请创建数据目录并放入以下文件:")
        print("  - train.csv, val.csv, test1.csv")
        print("  - news_topic1.json, news_docs.json")
        return
    
    checker = ComprehensiveDataChecker(data_dir)
    checker.run_all_checks()

if __name__ == "__main__":
    main()