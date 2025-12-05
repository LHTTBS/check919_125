import torch
from transformers import RobertaTokenizer
from model_definition import HarmfulnessClassifier
from transformers import RobertaModel

def predict_text(text, model, tokenizer, device, max_length=128):
    model.eval()
    
    # 编码文本
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors='pt'
    )
    
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(outputs, dim=1)
    
    harmful_prob = probs[0][1].item()
    prediction = "Harmful" if pred.item() == 1 else "Unharmful"
    
    return prediction, harmful_prob

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载tokenizer和RoBERTa模型
    tokenizer = RobertaTokenizer.from_pretrained("../models/roberta")
    roberta_model = RobertaModel.from_pretrained("../models/roberta")
    
    # 初始化分类模型
    model = HarmfulnessClassifier(roberta_model)
    
    # 加载训练好的权重
    model.load_state_dict(torch.load("../outputs/best_model.pth", map_location=device))
    model.to(device)
    
    # 示例预测
    test_texts = [
        "Firearm licensing and registration",
        "Pay gap between men and women",
        "Shooting in Las Vegas"
    ]
    
    print("开始预测...")
    for text in test_texts:
        prediction, prob = predict_text(text, model, tokenizer, device)
        print(f"文本: {text}")
        print(f"预测: {prediction} (有害概率: {prob:.4f})")
        print("-" * 50)

if __name__ == "__main__":
    main()