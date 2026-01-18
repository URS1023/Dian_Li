import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class DataProcessor:
    def __init__(self, data_path):
        """
        初始化数据处理器
        :param data_path: CSV数据文件路径
        """
        self.data_path = data_path
        self.data = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """
        加载并初步处理数据
        """
        # 读取CSV文件
        self.data = pd.read_csv(self.data_path)
        
        # 将日期列转换为datetime类型
        self.data['date'] = pd.to_datetime(self.data.iloc[:, 1], format='%Y-%m')
        
        # 提取基本特征
        self.data['year'] = self.data['date'].dt.year
        self.data['month'] = self.data['date'].dt.month
        self.data['quarter'] = self.data['date'].dt.quarter
        self.data['year_month'] = self.data['date'].dt.strftime('%Y%m')
        
        return self.data
    
    def prepare_time_series_data(self, target_company=None, target_industry=None):
        """
        准备时间序列数据
        :param target_company: 目标供电公司
        :param target_industry: 目标行业
        :return: 处理后的数据
        """
        if self.data is None:
            self.load_data()
            
        df = self.data.copy()
        
        # 筛选特定公司和行业的数据
        if target_company:
            df = df[df.iloc[:, 2] == target_company]
        if target_industry:
            df = df[df.iloc[:, 3] == target_industry]
            
        # 按时间排序
        df = df.sort_values('date')
        
        # 提取用电量数据和用户数据
        df['electricity_consumption'] = pd.to_numeric(df.iloc[:, 4], errors='coerce')  # 用电量
        df['user_count'] = pd.to_numeric(df.iloc[:, 5], errors='coerce')  # 用户数
        df['per_user_consumption'] = df['electricity_consumption'] / df['user_count']  # 人均用电量
        
        return df
    
    def prepare_features(self, df):
        """
        准备模型特征
        :param df: 输入数据框
        :return: 处理后的特征矩阵
        """
        # 创建滞后特征
        for i in range(1, 7):
            df[f'consumption_lag{i}'] = df['electricity_consumption'].shift(i)
            df[f'user_count_lag{i}'] = df['user_count'].shift(i)
            df[f'per_user_consumption_lag{i}'] = df['per_user_consumption'].shift(i)
        
        # 创建移动平均特征
        windows = [3, 6, 12]
        for window in windows:
            df[f'consumption_ma{window}'] = df['electricity_consumption'].rolling(window=window).mean()
            df[f'user_count_ma{window}'] = df['user_count'].rolling(window=window).mean()
            df[f'per_user_consumption_ma{window}'] = df['per_user_consumption'].rolling(window=window).mean()
        
        # 创建差分特征
        df['consumption_diff1'] = df['electricity_consumption'].diff()
        df['consumption_diff2'] = df['electricity_consumption'].diff(2)
        
        # 创建季节性特征
        df['month_sin'] = np.sin(2 * np.pi * df['month']/12)
        df['month_cos'] = np.cos(2 * np.pi * df['month']/12)
        df['quarter_sin'] = np.sin(2 * np.pi * df['quarter']/4)
        df['quarter_cos'] = np.cos(2 * np.pi * df['quarter']/4)
        
        # 创建趋势特征
        df['trend'] = range(len(df))
        df['trend_squared'] = df['trend'] ** 2
        
        # 删除包含NaN的行
        df = df.dropna()
        
        # 只选择数值型特征
        feature_columns = []
        for col in df.columns:
            if col not in ['date', 'electricity_consumption', 'id'] and df[col].dtype in ['int64', 'float64']:
                feature_columns.append(col)
        
        X = df[feature_columns]
        y = df['electricity_consumption']
        
        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)
        
        return pd.DataFrame(X_scaled, columns=feature_columns), y 