import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from prophet import Prophet
import pandas as pd
from sklearn.model_selection import GridSearchCV

class ElectricityPredictor:
    def __init__(self, model_type='rf'):
        """
        初始化预测器
        :param model_type: 模型类型 ('rf', 'gbdt' 或 'prophet')
        """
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
        elif model_type == 'prophet':
            self.model = Prophet(
                yearly_seasonality=20,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode='multiplicative',
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10.0
            )
        else:
            raise ValueError("不支持的模型类型")
    
    def optimize_params(self, X, y):
        """
        使用网格搜索优化模型参数
        """
        if self.model_type == 'rf':
            param_grid = {
                'n_estimators': [300, 500, 700],
                'max_depth': [15, 20, 25],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif self.model_type == 'gbdt':
            param_grid = {
                'n_estimators': [300, 500, 700],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [6, 8, 10],
                'subsample': [0.7, 0.8, 0.9]
            }
        else:
            return
            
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
            
    def fit(self, X, y=None):
        """
        训练模型
        :param X: 特征矩阵（对于Prophet模型，应该是包含ds和y列的DataFrame）
        :param y: 目标变量（对于RandomForest模型）
        """
        if self.model_type in ['rf', 'gbdt']:
            # 首先进行参数优化
            best_params = self.optimize_params(X, y)
            print(f"最佳参数: {best_params}")
            self.model.fit(X, y)
        else:  # prophet
            self.model.fit(X)
            
    def predict(self, X):
        """
        进行预测
        :param X: 输入特征或未来日期DataFrame
        :return: 预测结果
        """
        if self.model_type in ['rf', 'gbdt']:
            return self.model.predict(X)
        else:  # prophet
            forecast = self.model.predict(X)
            return forecast['yhat']
            
    def evaluate(self, y_true, y_pred):
        """
        评估模型性能
        :param y_true: 真实值
        :param y_pred: 预测值
        :return: 评估指标字典
        """
        metrics = {
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)
        }
        return metrics
        
    def prepare_prophet_data(self, df):
        """
        准备Prophet模型所需的数据格式
        :param df: 输入数据框
        :return: Prophet格式的数据框
        """
        prophet_df = pd.DataFrame()
        prophet_df['ds'] = df['date']
        prophet_df['y'] = df['electricity_consumption']
        return prophet_df 