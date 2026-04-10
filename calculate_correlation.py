import pandas as pd
from scipy.stats import spearmanr

# 读取CSV文件
df = pd.read_csv('./results/keystoness_results.csv')

# 计算结构预测与真实值之间的斯皮尔曼相关系数
str_corr, _ = spearmanr(df['str_pred'], df['str_true'])

# 计算功能预测与真实值之间的斯皮尔曼相关系数
func_corr, _ = spearmanr(df['func_pred'], df['func_true'])

# 输出结果
print(f'结构预测与真实值的斯皮尔曼相关系数: {str_corr}')
print(f'功能预测与真实值的斯皮尔曼相关系数: {func_corr}')