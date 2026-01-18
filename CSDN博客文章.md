# 基于机器学习的电力消耗预测系统实战

> 本文详细介绍如何使用 Python 和机器学习算法构建一个完整的电力消耗预测系统，包括数据预处理、特征工程、模型训练和结果可视化。

## 一、项目背景

随着电力行业的快速发展和智能电网的建设，电力消耗预测已经成为电力系统运行管理的重要组成部分。准确的电力消耗预测可以帮助供电公司：

- 📊 **优化资源配置**：合理规划电力供应和调度
- 💰 **降低运营成本**：减少电力浪费和库存成本
- 🎯 **提高服务质量**：提前应对用电高峰，确保供电稳定
- 📈 **支持决策分析**：为战略规划和政策制定提供数据支撑

本项目使用机器学习方法，基于历史用电数据构建预测模型，实现对未来电力消耗的准确预测。

## 二、技术架构

### 2.1 技术选型

本项目采用以下技术栈：

- **Python 3.x** - 主要编程语言
- **pandas** - 数据处理和分析
- **numpy** - 数值计算基础库
- **scikit-learn** - 机器学习算法库
- **matplotlib & seaborn** - 数据可视化
- **Prophet** - Facebook 时间序列预测框架

### 2.2 模型选择

经过对比分析，本项目选择了三种主流的时间序列预测模型：

1. **随机森林（Random Forest）**
   - 优点：抗过拟合能力强，对异常值不敏感
   - 适用场景：非线性关系复杂，特征维度高

2. **梯度提升树（GBDT）**
   - 优点：预测精度高，可以处理复杂的非线性关系
   - 适用场景：需要高精度预测的场景

3. **Prophet**
   - 优点：专门为时间序列设计，自动处理季节性
   - 适用场景：有明显季节性和趋势的时间序列

## 三、数据预处理

### 3.1 数据加载

首先，我们需要加载电力消耗数据。数据格式为 CSV 文件，包含以下字段：

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.data = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """加载并初步处理数据"""
        # 读取CSV文件
        self.data = pd.read_csv(self.data_path)
        
        # 将日期列转换为datetime类型
        self.data['date'] = pd.to_datetime(self.data.iloc[:, 1], format='%Y-%m')
        
        # 提取时间特征
        self.data['year'] = self.data['date'].dt.year
        self.data['month'] = self.data['date'].dt.month
        self.data['quarter'] = self.data['date'].dt.quarter
        self.data['year_month'] = self.data['date'].dt.strftime('%Y%m')
        
        return self.data
```

### 3.2 数据清洗

数据清洗的关键步骤包括：

- **日期格式转换**：将字符串格式的日期转换为 datetime 类型
- **数值类型转换**：确保用电量、用户数等列为数值类型
- **缺失值处理**：删除或填充缺失数据
- **异常值检测**：识别和处理异常数据点

### 3.3 特征工程

特征工程是提高模型预测精度的关键。本项目创建了以下几类特征：

#### 3.3.1 滞后特征（Lag Features）

滞后特征反映历史值对当前值的影响：

```python
# 创建滞后特征
for i in range(1, 7):
    df[f'consumption_lag{i}'] = df['electricity_consumption'].shift(i)
    df[f'user_count_lag{i}'] = df['user_count'].shift(i)
```

#### 3.3.2 移动平均特征（Moving Average）

移动平均可以平滑数据，减少噪声影响：

```python
# 创建移动平均特征
windows = [3, 6, 12]  # 3月、6月、12月移动平均
for window in windows:
    df[f'consumption_ma{window}'] = df['electricity_consumption'].rolling(window=window).mean()
```

#### 3.3.3 差分特征（Difference Features）

差分特征反映数据的变化趋势：

```python
# 创建差分特征
df['consumption_diff1'] = df['electricity_consumption'].diff()
df['consumption_diff2'] = df['electricity_consumption'].diff(2)
```

#### 3.3.4 季节性特征（Seasonal Features）

使用三角函数编码季节性模式：

```python
# 创建季节性特征
df['month_sin'] = np.sin(2 * np.pi * df['month']/12)
df['month_cos'] = np.cos(2 * np.pi * df['month']/12)
df['quarter_sin'] = np.sin(2 * np.pi * df['quarter']/4)
df['quarter_cos'] = np.cos(2 * np.pi * df['quarter']/4)
```

#### 3.3.5 趋势特征（Trend Features）

趋势特征捕捉长期变化方向：

```python
# 创建趋势特征
df['trend'] = range(len(df))
df['trend_squared'] = df['trend'] ** 2
```

## 四、模型构建

### 4.1 模型定义

我们创建了一个统一的模型接口，支持多种算法：

```python
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from prophet import Prophet

class ElectricityPredictor:
    def __init__(self, model_type='rf'):
        self.model_type = model_type
        if model_type == 'rf':
            self.model = RandomForestRegressor(
                n_estimators=500,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gbdt':
            self.model = GradientBoostingRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=8,
                min_samples_split=5,
                min_samples_leaf=2,
                subsample=0.8,
                random_state=42
            )
```

### 4.2 超参数优化

使用网格搜索自动优化模型参数：

```python
from sklearn.model_selection import GridSearchCV

def optimize_params(self, X, y):
    """使用网格搜索优化模型参数"""
    if self.model_type == 'rf':
        param_grid = {
            'n_estimators': [300, 500, 700],
            'max_depth': [15, 20, 25],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
    
    grid_search = GridSearchCV(
        estimator=self.model,
        param_grid=param_grid,
        cv=5,
        n_jobs=-1,
        scoring='r2'
    )
    
    grid_search.fit(X, y)
    self.model = grid_search.best_estimator_
    return grid_search.best_params_
```

### 4.3 时间序列交叉验证

时间序列数据具有时序性，不能使用随机交叉验证。我们使用 `TimeSeriesSplit` 进行时间序列交叉验证：

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)

for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    # 训练和评估模型
    predictor.fit(X_train, y_train)
    y_pred = predictor.predict(X_test)
    metrics = predictor.evaluate(y_test, y_pred)
```

## 五、模型评估

### 5.1 评估指标

我们使用多个指标全面评估模型性能：

- **R² Score（决定系数）**：衡量模型对数据变异的解释能力，值越接近 1 越好
- **RMSE（均方根误差）**：预测误差的总体大小，值越小越好
- **MAE（平均绝对误差）**：预测误差的平均值，值越小越好

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate(self, y_true, y_pred):
    """评估模型性能"""
    metrics = {
        'MSE': mean_squared_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred)
    }
    return metrics
```

### 5.2 模型选择

通过比较不同模型的交叉验证平均分数，选择最佳模型：

```python
best_model = None
best_r2 = -np.inf

for model_type in ['rf', 'gbdt']:
    # 计算交叉验证平均R2分数
    avg_r2 = np.mean(model_scores)
    if avg_r2 > best_r2:
        best_r2 = avg_r2
        best_model = model_type
```

## 六、结果可视化

### 6.1 预测图表

使用 matplotlib 绘制预测结果对比图：

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(15, 8))
plt.plot(dates, y_actual, label='实际值', linewidth=2)
plt.plot(dates, y_pred_rf, label='RF预测', linestyle='--', alpha=0.8)
plt.plot(dates, y_pred_gbdt, label='GBDT预测', linestyle='--', alpha=0.8)

plt.title(f'{company} 电力消耗预测\n最佳模型: {best_model} (R2: {best_r2:.4f})')
plt.xlabel('日期')
plt.ylabel('电力消耗 (kWh)')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(f'output/predictions/{company}_predictions.png', dpi=300, bbox_inches='tight')
plt.close()
```

### 6.2 结果保存

将预测结果保存为 CSV 文件，方便后续分析：

```python
results_df = pd.DataFrame({
    'date': dates,
    'actual': y_actual,
    'rf_prediction': y_pred_rf,
    'gbdt_prediction': y_pred_gbdt
})
results_df.to_csv(f'output/predictions/{company}_results.csv', index=False)
```

## 七、完整运行流程

### 7.1 安装依赖

```bash
pip install -r requirements.txt
```

依赖包包括：
- pandas==2.0.3
- numpy==1.24.3
- scikit-learn==1.3.0
- matplotlib==3.7.2
- seaborn==0.12.2
- prophet==1.1.4
- statsmodels==0.14.0

### 7.2 运行预测

```bash
cd src
python predict.py
```

### 7.3 查看结果

运行完成后，在 `output/predictions/` 目录下可以找到：
- 预测可视化图表（PNG 格式）
- 预测结果数据（CSV 格式）
- 模型评估分数（CSV 格式）

## 八、项目亮点

1. **完整的特征工程**：创建了滞后、移动平均、差分、季节性和趋势等多类特征
2. **多模型对比**：支持随机森林、梯度提升树和 Prophet 三种模型
3. **自动参数优化**：使用网格搜索自动寻找最佳超参数
4. **时间序列交叉验证**：使用 TimeSeriesSplit 确保模型评估的准确性
5. **可视化分析**：生成直观的预测对比图表
6. **模块化设计**：代码结构清晰，易于维护和扩展

## 九、优化建议

### 9.1 数据层面

- 增加更多历史数据，提高模型训练效果
- 收集更多外部特征（如天气、节假日、经济指标等）
- 处理数据不平衡问题（如不同行业数据量差异大）

### 9.2 模型层面

- 尝试深度学习模型（LSTM、GRU、Transformer）
- 使用集成学习方法（模型融合）
- 针对不同行业建立专门模型

### 9.3 工程层面

- 添加模型版本管理和模型部署功能
- 实现实时预测 API 接口
- 添加模型监控和自动重训练机制

## 十、总结

本项目展示了如何使用机器学习技术构建一个完整的电力消耗预测系统。通过合理的数据预处理、丰富的特征工程和多种模型的对比，我们能够获得较好的预测效果。

关键要点：
- ✅ **数据质量至关重要**：好的数据是模型成功的基础
- ✅ **特征工程很重要**：合适的特征能显著提升模型性能
- ✅ **模型选择需谨慎**：不同场景适合不同模型
- ✅ **评估要全面**：使用多个指标全面评估模型性能

希望本文对正在学习时间序列预测和机器学习的同学有所帮助！如有问题或建议，欢迎在评论区交流讨论。

---

## 参考资料

- [scikit-learn 官方文档](https://scikit-learn.org/stable/)
- [Prophet 官方文档](https://facebook.github.io/prophet/)
- [时间序列预测最佳实践](https://www.kaggle.com/code/robikscube/time-series-forecasting-with-prophet)

## 项目源码

完整的项目代码已上传至 GitHub，欢迎 Star 和 Fork！

---

**作者**：您的名字  
**日期**：2024年  
**标签**：#机器学习 #时间序列预测 #Python #电力预测 #数据科学
