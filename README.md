# 电力消耗预测系统

> 基于机器学习的电力消耗预测系统，使用随机森林和梯度提升树算法对历史用电数据进行时间序列预测分析

## 📋 项目简介

本项目是一个基于机器学习的电力消耗预测系统，旨在通过历史用电数据预测未来电力消耗情况。系统支持多供电公司、多行业类别的电力数据预测，采用时间序列交叉验证方法，确保模型的准确性和稳定性。

### 主要功能

- ✅ **数据预处理**：自动加载、清洗和标准化电力数据
- ✅ **特征工程**：创建滞后特征、移动平均、差分和季节性特征
- ✅ **多模型支持**：支持随机森林（RF）、梯度提升树（GBDT）和 Prophet 模型
- ✅ **模型优化**：自动网格搜索优化模型超参数
- ✅ **时间序列交叉验证**：使用 TimeSeriesSplit 确保模型评估的准确性
- ✅ **可视化分析**：生成预测结果图表和详细的数据报告

## 🛠️ 技术栈

- **Python 3.x**
- **pandas** - 数据处理和分析
- **numpy** - 数值计算
- **scikit-learn** - 机器学习算法和工具
- **matplotlib** - 数据可视化
- **seaborn** - 统计可视化
- **prophet** - Facebook 时间序列预测模型
- **statsmodels** - 统计模型

## 📁 项目结构

```
Dian_Li/
├── README.md                  # 项目说明文档
├── requirements.txt           # 项目依赖
├── data/                      # 数据目录
│   └── electricity_data.csv   # 电力消耗历史数据
├── src/                       # 源代码目录
│   ├── data_processor.py     # 数据处理器模块
│   ├── model.py              # 模型定义模块
│   └── predict.py            # 主预测脚本
└── output/                    # 输出目录
    └── predictions/           # 预测结果
        ├── *_predictions.png  # 预测可视化图表
        ├── *_results.csv      # 预测结果数据
        └── model_scores.csv   # 模型评估分数
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.7+
- pip 包管理器

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 数据准备

将电力数据文件放置在 `data/` 目录下，文件格式应为 CSV，包含以下字段：
- `id`: 记录唯一标识
- `month`: 月份（格式：YYYY-MM）
- `company`: 供电公司名称
- `ele_catalog`: 行业类别
- `ele_quantity`: 用电量（kWh）
- `run_capacity`: 运行容量
- `cust_num`: 客户数量

### 4. 运行预测

```bash
cd src
python predict.py
```

或者从项目根目录运行：

```bash
python src/predict.py
```

### 5. 查看结果

预测结果将保存在 `output/predictions/` 目录下：
- **预测图表**：`{公司名称}_predictions.png`
- **预测数据**：`{公司名称}_results.csv`
- **模型评分**：`model_scores.csv`

## 📊 核心模块说明

### DataProcessor (数据处理器)

负责数据加载、清洗和特征工程：

- `load_data()`: 加载 CSV 数据文件
- `prepare_time_series_data()`: 准备时间序列数据
- `prepare_features()`: 特征工程，创建：
  - 滞后特征（lag features）
  - 移动平均特征（moving average）
  - 差分特征（difference）
  - 季节性特征（seasonality）
  - 趋势特征（trend）

### ElectricityPredictor (预测模型)

支持三种预测模型：

1. **Random Forest (RF)**
   - 500 棵决策树
   - 最大深度 20
   - 自动参数优化

2. **Gradient Boosting (GBDT)**
   - 500 个估计器
   - 学习率 0.05
   - 支持早停机制

3. **Prophet**
   - Facebook 时间序列预测模型
   - 支持年季节性模式
   - 可处理节假日效应

### 预测流程

1. **数据加载**：读取 CSV 数据文件
2. **数据预处理**：清洗数据，提取时间特征
3. **特征工程**：创建预测特征
4. **模型训练**：使用时间序列交叉验证训练模型
5. **模型评估**：计算 R²、RMSE、MAE 等指标
6. **预测生成**：使用最佳模型进行预测
7. **结果可视化**：生成预测图表和 CSV 报告

## 📈 模型评估指标

系统使用以下指标评估模型性能：

- **R² Score**：决定系数，衡量模型拟合优度
- **RMSE**：均方根误差，预测误差的总体大小
- **MAE**：平均绝对误差，预测误差的平均值
- **MSE**：均方误差，大误差的惩罚权重更高

## ⚙️ 配置说明

### 模型参数调整

可以在 `src/model.py` 中调整模型参数：

```python
# Random Forest 参数
n_estimators=500      # 树的数量
max_depth=20          # 最大深度
min_samples_split=5   # 最小分割样本数

# GBDT 参数
learning_rate=0.05    # 学习率
n_estimators=500      # 估计器数量
max_depth=8           # 最大深度
```

### 特征工程参数

在 `src/data_processor.py` 中可以调整：

```python
# 滞后特征数量
lag_periods = 6       # 创建 1-6 期滞后特征

# 移动平均窗口
windows = [3, 6, 12]  # 3月、6月、12月移动平均
```

## 📝 输出说明

### 预测图表

- **实际值曲线**：蓝色实线，表示历史实际用电量
- **预测值曲线**：虚线，表示模型预测结果
- **标题**：显示公司名称、最佳模型和 R² 分数

### 结果 CSV

包含以下列：
- `date`: 日期
- `actual`: 实际用电量
- `rf_prediction`: 随机森林预测值
- `gbdt_prediction`: GBDT 预测值

## 🔍 常见问题

### Q: 如何添加新的预测模型？

A: 在 `src/model.py` 的 `ElectricityPredictor` 类中添加新的模型类型，并在 `predict.py` 中调用。

### Q: 如何处理其他格式的数据？

A: 修改 `DataProcessor` 类中的 `load_data()` 方法，适配新的数据格式。

### Q: 如何调整预测周期？

A: 修改 `predict.py` 中生成未来日期的代码，或调整训练/测试集划分比例。

## 📄 许可证

本项目仅供学习和研究使用。

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

如有问题或建议，请提交 Issue。

---

**注意**：本项目需要足够的历史数据才能获得良好的预测效果，建议至少使用 12 个月以上的历史数据。
