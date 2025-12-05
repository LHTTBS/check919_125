import torch
import time
from transformers import AdamW, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import os

from model_definition import HarmfulnessClassifier
from data_loader import create_data_loaders
from data_preprocessing import load_and_preprocess_data
from transformers import RobertaModel

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, learning_rate=2e-5, num_epochs=5):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        
        # 优化器和学习率调度器
        self.optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = len(train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=0, num_training_steps=total_steps
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(input_ids, attention_mask)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        
        return avg_loss, accuracy, f1
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        cm = confusion_matrix(all_labels, all_preds)
        
        return avg_loss, accuracy, f1, cm
    
    def train(self):
        print("开始训练...")
        best_val_acc = 0
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            train_loss, train_acc, train_f1 = self.train_epoch()
            val_loss, val_acc, val_f1, val_cm = self.validate()
            
            epoch_time = time.time() - start_time
            
            print(f"Epoch {epoch+1}/{self.num_epochs} | Time: {epoch_time:.2f}s")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
            print(f"Confusion Matrix:\n{val_cm}")
            print("-" * 50)
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), "../outputs/best_model.pth")
                print("保存最佳模型")

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    train_df, test_df, val_df, topics, domains_info = load_and_preprocess_data()
    
    # 创建数据加载器
    train_loader, val_loader, test_loader, tokenizer = create_data_loaders(train_df, val_df, test_df, topics)
    
    # 加载RoBERTa模型
    roberta_model = RobertaModel.from_pretrained("../models/roberta")
    
    # 初始化分类模型
    model = HarmfulnessClassifier(roberta_model)
    
    # 训练模型
    trainer = Trainer(model, train_loader, val_loader, device, num_epochs=5)
    trainer.train()
    
    print("训练完成，模型已保存到 ../outputs/best_model.pth")

if __name__ == "__main__":
    main()