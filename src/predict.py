import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_processor import DataProcessor
from model import ElectricityPredictor
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

def main():
    # 创建输出目录
    os.makedirs('output/predictions', exist_ok=True)
    
    # 初始化数据处理器
    data_processor = DataProcessor('data/electricity_data.csv')
    
    # 加载数据
    print("正在加载数据...")
    data = data_processor.load_data()
    
    # 获取所有供电公司
    companies = data.iloc[:, 2].unique()
    
    # 存储所有模型的R2分数
    all_scores = []
    
    for company in companies:
        print(f"\n处理 {company} 的数据...")
        
        # 准备时间序列数据
        ts_data = data_processor.prepare_time_series_data(target_company=company)
        
        # 准备特征
        X, y = data_processor.prepare_features(ts_data)
        
        # 使用时间序列交叉验证
        tscv = TimeSeriesSplit(n_splits=5)
        
        # 存储每个模型的预测结果
        predictions = {}
        best_model = None
        best_r2 = -np.inf
        
        for model_type in ['rf', 'gbdt']:
            print(f"\n使用 {model_type} 模型进行预测...")
            model_scores = []
            
            for train_idx, test_idx in tscv.split(X):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                # 训练模型
                predictor = ElectricityPredictor(model_type=model_type)
                predictor.fit(X_train, y_train)
                
                # 预测
                y_pred = predictor.predict(X_test)
                
                # 计算R2分数
                metrics = predictor.evaluate(y_test, y_pred)
                model_scores.append(metrics['R2'])
                
                # 如果是最后一个分割，保存预测结果
                if test_idx[-1] == len(X) - 1:
                    predictions[model_type] = y_pred
                    
                    # 更新最佳模型
                    if metrics['R2'] > best_r2:
                        best_r2 = metrics['R2']
                        best_model = model_type
            
            # 输出平均分数
            avg_r2 = np.mean(model_scores)
            print(f"{model_type} 模型平均 R2 分数: {avg_r2:.4f}")
            all_scores.append({
                'company': company,
                'model': model_type,
                'r2_score': avg_r2
            })
        
        # 使用最佳模型进行最终预测
        print(f"\n使用最佳模型 {best_model} (R2: {best_r2:.4f}) 生成最终预测...")
        
        # 绘制预测结果
        plt.figure(figsize=(15, 8))
        dates = ts_data['date'].iloc[-len(predictions[best_model]):]
        
        plt.plot(dates, y.iloc[-len(predictions[best_model]):], 
                label='实际值', linewidth=2)
        
        for model_type, preds in predictions.items():
            plt.plot(dates, preds, 
                    label=f'{model_type}预测', 
                    linestyle='--', alpha=0.8)
        
        plt.title(f'{company} 电力消耗预测\n最佳模型: {best_model} (R2: {best_r2:.4f})')
        plt.xlabel('日期')
        plt.ylabel('电力消耗 (kWh)')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 保存图表
        plt.savefig(f'output/predictions/{company}_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 保存预测结果
        results_df = pd.DataFrame({
            'date': dates,
            'actual': y.iloc[-len(predictions[best_model]):],
            **{f'{model}_prediction': preds for model, preds in predictions.items()}
        })
        results_df.to_csv(f'output/predictions/{company}_results.csv', index=False)
    
    # 输出所有模型的平均表现
    scores_df = pd.DataFrame(all_scores)
    print("\n所有模型的平均表现:")
    print(scores_df.groupby('model')['r2_score'].mean())
    
    # 保存评估结果
    scores_df.to_csv('output/predictions/model_scores.csv', index=False)

if __name__ == '__main__':
    main() 