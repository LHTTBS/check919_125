
import mindspore
import platform
import sys
import os

print("="*60)
print("系统环境检测报告")
print("="*60)
print(f"操作系统: {platform.system()} {platform.machine()}")
print(f"Python版本: {platform.python_version()}")
print(f"Python路径: {sys.executable}")
print(f"MindSpore版本: {mindspore.__version__}")

# 设置CPU上下文
mindspore.set_context(mode=mindspore.GRAPH_MODE, device_target="CPU")
print(f"MindSpore运行设备: {mindspore.get_context('device_target')}")
print("="*60)

# 测试1：基础张量运算
try:
    x = mindspore.Tensor([1, 2, 3], dtype=mindspore.float32)
    y = mindspore.Tensor([4, 5, 6], dtype=mindspore.float32)
    z = x + y
    print(f"✓ [测试1] 基础张量运算成功: {z.asnumpy()}")
except Exception as e:
    print(f"✗ [测试1] 张量运算失败: {e}")

# 测试2：MindNLP导入
try:
    from mindnlp.transformers import BertTokenizer
    print("✓ [测试2] MindNLP导入成功")
except Exception as e:
    print(f"✗ [测试2] MindNLP导入失败: {e}")

# 测试3：BertTokenizer加载（需要模型文件）
print("\n[测试3] 检测BERT模型文件...")
model_path = "models/chinese-roberta-wwm-ext"
if os.path.exists(model_path):
    try:
        tokenizer = BertTokenizer.from_pretrained(model_path)
        test_text = "测试MindSpore环境"
        tokens = tokenizer(test_text, return_tensors="ms", max_length=32, padding="max_length", truncation=True)
        print(f"✓ [测试3] 分词器加载成功，输入形状: {tokens['input_ids'].shape}")
    except Exception as e:
        print(f"✗ [测试3] 分词器加载失败: {e}")
        print("  提示：模型文件可能不完整或格式错误")
else:
    print(f"✗ [测试3] 未找到模型文件夹: {os.path.abspath(model_path)}")
    print("  提示：需要下载BERT模型到该路径")

# 测试4：数据文件检测
print("\n[测试4] 检测数据文件...")
data_files = ["data/train.csv", "data/news_topic1.json", "data/id_post_pair.json"]
all_exist = True
for file in data_files:
    if os.path.exists(file):
        print(f"✓ 找到数据文件: {file}")
    else:
        print(f"✗ 缺少数据文件: {file}")
        all_exist = False

if not all_exist:
    print("  提示：需要将所有数据文件放入data/目录")

# 测试5：MindNLP版本检查
try:
    import mindnlp
    print(f"\n✓ [测试5] MindNLP版本: {mindnlp.__version__}")
except Exception as e:
    print(f"\n✗ [测试5] MindNLP版本检测失败: {e}")

print("\n" + "="*60)
if os.path.exists(model_path) and all_exist:
    print("状态: 环境准备完成，可以运行主程序")
else:
    print("状态: 还有文件缺失，请按提示补充")
print("="*60)