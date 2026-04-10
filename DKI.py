
### DKI: Data-driven Keystone species Identification
### 基于深度学习的微生物关键物种识别框架
### 核心模型：cNODE2 (Continuous-time Neural ODE)

# ============================================
# 第一部分：导入依赖包和参数设置
# ============================================
import torch
import numpy as np
import sys, copy, math, time, pdb
import os.path
import random
import pdb
import csv
import argparse
import itertools
from itertools import permutations, product
from sklearn.model_selection import train_test_split
import torch.optim as optim
from torchdiffeq import odeint  # 神经微分方程求解器
import itertools

# 命令行参数解析：用于指定数据集名称
parser = argparse.ArgumentParser(description='cnode')
parser.add_argument('--data-name', default='', help='data name (可选，如果数据直接在 data/目录下则留空)')
args = parser.parse_args()

dataset = args.data_name  # 例如：'gLV_C_v2_0.3'，如果为空则直接使用 data/目录

# ============================================
# 第二部分：辅助函数定义
# ============================================

def get_batch(ztrn,ptrn,mb_size):
    """
    【数据加载器】从训练集中随机抽取一个小批次（mini-batch）
    
    比喻：就像老师每次从题库中随机抽 20 道题给学生练习
    
    参数:
        ztrn: 输入特征矩阵（物种存在/缺失模式）
        ptrn: 目标输出矩阵（物种丰度分布）
        mb_size: 批次大小（默认 20）
    
    返回:
        batch_p: 输入的物种存在/缺失模式 (形状：mb_size × N)
        batch_q: 期望的物种丰度分布 (形状：mb_size × N)
        batch_t: 时间序列 (形状：batch_time)
    """
    s = torch.from_numpy(np.random.choice(np.arange(ptrn.size(dim=0), dtype=np.int64), mb_size, replace=False)).to(device)

    batch_p = ztrn[s,:]  # 随机选择 mb_size 个样本的输入特征
    batch_q = ptrn[s,:]  # 对应的目标输出
    batch_t = t[:batch_time]  # 截取前 batch_time 个时间点
    # 调试：打印设备信息
    print(f"batch_p device: {batch_p.device}, batch_q device: {batch_q.device}")
    return batch_p.to(device), batch_q.to(device),batch_t.to(device)


def loss_bc(p_i,q_i):
    """
    【损失函数】Bray-Curtis 相异性指数（BC 距离）
    
    作用：衡量预测值与真实值之间的差异
    公式：BC = Σ|p-q| / Σ|p+q|
    
    比喻：就像评判学生做的菜和标准菜谱的相似度
    - 分子：差异的绝对值（做得不一样的地方）
    - 分母：总量的绝对值（归一化因子）
    - 值越小越好（0 表示完全相同）
    """
    return torch.sum(torch.abs(p_i-q_i))/torch.sum(torch.abs(p_i+q_i))

def process_data(P):
    """
    【数据预处理】将原始丰度数据转换为模型可用的格式
    
    输入：P - 原始物种丰度矩阵 (N×M)
    输出：P - 归一化的丰度矩阵，Z - 二值化的存在/缺失矩阵
    
    处理步骤：
    1. 生成 Z 矩阵：将丰度转为 0/1（有物种=1，无物种=0）
    2. 归一化 P：每列（每个样本）的丰度和为 1
    3. 归一化 Z：每列的和为 1（使存在/缺失模式也有相对比例）
    4. 转为 float32 类型
    5. 转置并转为 PyTorch 张量
    
    比喻：就像把食材从"市场采购状态"处理成"厨房可用状态"
    - 洗净、切好、分类摆放
    """
    Z = P.copy()
    Z[Z>0] = 1  # 二值化：有物种的地方标记为 1
    P = P/P.sum(axis=0)[np.newaxis,:]  # 归一化：每个样本的总丰度为 1
    Z = Z/Z.sum(axis=0)[np.newaxis,:]  # 归一化：存在物种的比例和为 1
    
    P = P.astype(np.float32)
    Z = Z.astype(np.float32)

    P = torch.from_numpy(P.T)  # 转置：从 N×M 变为 M×N（样本×物种）
    Z = torch.from_numpy(Z.T)
    return P,Z


# ============================================
# 第三部分：神经网络模型定义（ODE-Net）
# ============================================

class ODEFunc(torch.nn.Module):
    """
    【核心模型】常微分方程神经网络（Neural ODE）
    
    结构：两层全连接网络
    - fcc1: 第一层线性变换 (N → N)
    - fcc2: 第二层线性变换 (N → N)
    
    前向传播逻辑：
    1. 输入 y 通过两层神经网络
    2. 计算物种间的相互作用矩阵
    3. 输出物种丰度的变化率 dy/dt
    
    比喻：就像一个"生态系统模拟器"
    - 输入当前物种组成
    - 预测物种间如何相互影响（竞争、共生等）
    - 输出群落会如何演化
    """
    def __init__(self):
        super(ODEFunc, self).__init__()
        self.fcc1 = torch.nn.Linear(N, N)  # 第一层：学习物种特征
        self.fcc2 = torch.nn.Linear(N, N)  # 第二层：学习物种间相互作用

    def forward(self, t, y):
        """
        计算物种丰度的变化率

        参数:
            t: 时间（虽然未使用，但 ODE 求解器需要）
            y: 当前时刻的物种丰度向量 (形状：N)

        返回:
            dy/dt: 物种丰度的变化率
        """
        out = self.fcc1(y)  # 第一层变换
        out = self.fcc2(out)  # 第二层变换

        # 计算全局相互作用项 f
        # 这一步模拟了物种间的复杂相互作用网络
        # 修复：确保所有张量在同一设备上
        ones_tensor = torch.ones(y.size(dim=1), 1, device=y.device)
        f = torch.matmul(torch.matmul(ones_tensor, y), torch.transpose(out, 0, 1))

        # 返回变化率：y * (out - f)
        # 这确保丰度始终为正，且受整体群落调控
        return torch.mul(y, out - torch.transpose(f, 0, 1))


# ============================================
# 第四部分：模型训练函数
# ============================================

def train_reptile(max_epochs,mb,LR,ztrn,ptrn,ztst,ptst,zval,pval,zall,pall):
    """
    【训练主循环】训练 cNODE2 模型
    
    参数说明:
        max_epochs: 最大训练轮数（1000）
        mb: 批次大小（20）
        LR: 学习率（0.01）
        ztrn/ptrn: 训练集的输入/输出
        ztst/ptst: 测试集的输入/输出
        zval/pval: 验证集的输入/输出
        zall/pall: 全部数据的输入/输出
    
    返回:
        loss_train[-5:-1]: 最后 5 轮的平均训练损失
        qtst: 测试集的预测结果
        qtrn: 训练集的预测结果
    
    训练过程比喻：
    就像一个学生（模型）通过做题（训练样本）来提高成绩
    1. 每次做 20 道题（mini-batch）
    2. 对答案计算错误率（loss）
    3. 分析错题调整解题思路（反向传播更新参数）
    4. 用新题目检验学习效果（验证集）
    5. 保存表现最好的模型版本
    """
    loss_train = []  # 记录训练损失
    loss_val = []    # 记录验证损失
    qtst = np.zeros((ztst.size(dim=0),N))  # 存储测试集预测结果
    qtrn = np.zeros((zall.size(dim=0),N))  # 存储训练集预测结果
    ltst_pred = np.zeros((ztst.size(dim=0),1))  # （未使用）测试集预测标签
    ltst_ground = np.zeros((ztst.size(dim=0),1))  # （未使用）测试集真实标签
    
    func = ODEFunc().to(device)  # 初始化神经网络模型
    optimizer = torch.optim.Adam(func.parameters(), lr=LR)  # Adam 优化器

    Loss_opt = 1  # 记录最优验证损失
    for e in range(max_epochs):
        optimizer.zero_grad()  # 清空上一轮的梯度
        batch_p, batch_q, batch_t = get_batch(ztrn,ptrn,mb)  # 获取当前批次数据
        
        # ========== 步骤 1：计算训练集损失 ==========
        # 对批次中的每个样本进行预测并计算总误差
        for i in range(mb):
            # 使用 ODE 求解器预测从初始状态到最终状态的演化
            # 输入：batch_p[i]（物种存在/缺失模式）
            # 输出：p_pred（预测的物种丰度分布）
            p_pred = odeint(func,batch_p[i].unsqueeze(dim=0),batch_t).to(device)
            p_pred = torch.reshape(p_pred[-1,:,:],(1,N))  # 取最终时间点的预测
            if i==0:
                loss = loss_bc(p_pred.unsqueeze(dim=0),batch_q[i].unsqueeze(dim=0))
            else:
                loss = loss + loss_bc(p_pred.unsqueeze(dim=0),batch_q[i].unsqueeze(dim=0))

        loss_train.append(loss.item() / mb)  # 记录平均损失

        # 每 10 轮输出一次进度
        if e % 10 == 0:
            print(f'Epoch {e:4d}/1000, Loss: {loss.item() / mb:.6f}', flush=True)

        # ========== 步骤 2：计算验证集损失 ==========

        # ========== 步骤 2：计算验证集损失 ==========
        # 在验证集上评估模型性能，防止过拟合
        for i in range(zval.size(dim=0)):
            p_pred = odeint(func,zval[i].unsqueeze(dim=0),batch_t).to(device)
            p_pred = torch.reshape(p_pred[-1,:,:],(1,N))
            if i==0:
                l_val = loss_bc(p_pred.unsqueeze(dim=0),pval[i].unsqueeze(dim=0))
            else:
                l_val = l_val + loss_bc(p_pred.unsqueeze(dim=0),pval[i].unsqueeze(dim=0))
        loss_val.append(l_val.item()/zval.size(dim=0))
        
        # 如果当前模型更好，保存为最佳模型
        if l_val.item()/zval.size(dim=0)<=Loss_opt:
            Loss_opt = loss_val[-1]
            best_model = copy.deepcopy(func)  # 保存模型副本
        #print('epoch = ',e, 'loss = ', l_val.item()/mb)

        # ========== 步骤 3：反向传播，更新参数 ==========
        # 根据训练损失调整网络权重，让模型变得更好
        func.zero_grad()  # 清空梯度
        loss.backward()   # 反向传播计算梯度
        optimizer.step()  # 更新参数

        # ========== 步骤 4：训练结束后的预测 ==========
        if e == max_epochs-1:  # 最后一轮训练
            func = copy.deepcopy(best_model)  # 恢复最佳模型
            
            # 情况 A：测试集是二维矩阵（多个样本）
            if len(ztst.size())==2:
                # 对测试集中的每个样本进行预测
                for i in range(ztst.size(dim=0)):
                    pred_test = odeint(func, ztst[i].unsqueeze(dim=0), batch_t).to(device)
                    pred_test = pred_test[-1,:,:]  # 取最终时间点
                    pred_test = torch.reshape(pred_test,(1,N))
                    qtst[i, :] = pred_test.cpu().detach().numpy()  # 先移到 CPU
                
                # 对训练集中的每个样本进行预测
                for i in range(zall.size(dim=0)):
                    pred_test = odeint(func, zall[i].unsqueeze(dim=0), batch_t).to(device)
                    pred_test = pred_test[-1,:,:]
                    pred_test = torch.reshape(pred_test,(1,N))
                    qtrn[i, :] = pred_test.cpu().detach().numpy()
            
            # 情况 B：测试集是一维向量（单个样本）
            if len(ztst.size())==1:
                for i in range(ztst.size(dim=0)):
                    pred_test = odeint(func, ztst.unsqueeze(dim=0), batch_t).to(device)
                    pred_test = pred_test[-1,:,:]
                    pred_test = torch.reshape(pred_test,(1,N))
                    qtst = pred_test.cpu().detach().numpy()
                for i in range(zall.size(dim=0)):
                    pred_test = odeint(func, zall[i].unsqueeze(dim=0), batch_t).to(device)
                    pred_test = pred_test[-1,:,:]
                    pred_test = torch.reshape(pred_test,(1,N))
                    qtrn[i,:] = pred_test.cpu().detach().numpy()

    return loss_train[-5:-1],qtst,qtrn  # 返回最后 5 轮的平均损失和预测结果


# ============================================
# 第五部分：超参数设置
# ============================================
max_epochs = 1000     # 训练轮数：模型将完整学习数据集 1000 次
# device = 'cpu'        # 使用 CPU 进行计算（如有 GPU 可改为'cuda'）
device = 'cuda' if torch.cuda.is_available() else 'cpu'

batch_time = 100      # 时间步长：ODE 求解器模拟 100 个时间单位
t = torch.arange(0.0, batch_time, 0.01, device=device)  # 时间序列：从 0 到 100，间隔 0.01


# ============================================
# 第六部分：加载训练数据集
# ============================================
# 🔑 第一个数据输入点：Ptrain.csv
# 输入时机：程序启动后立即加载
# 作用：提供微生物群落的真实观测数据，用于学习物种组装规律

# 获取当前脚本的绝对路径，构建可靠的数据路径
import os
script_dir = os.path.dirname(os.path.abspath(__file__))  # 脚本所在目录

# 根据是否指定数据集名称来构建路径
if dataset == '' or dataset is None:
    filepath_train = os.path.join(script_dir, 'data', 'Ptrain.csv')  # 数据直接在 data/目录下
    filepath_test = os.path.join(script_dir, 'data', 'Ptest.csv')
    print(f'正在加载数据：{filepath_train}')
else:
    filepath_train = os.path.join(script_dir, 'data', str(dataset), 'Ptrain.csv')
    filepath_test = os.path.join(script_dir, 'data', str(dataset), 'Ptest.csv')
    print(f'正在加载训练数据：{filepath_train}')

P = np.loadtxt(filepath_train,delimiter=',')  # 加载 N×M 的丰度矩阵

# 数据分割：80% 训练，20% 验证
number_of_cols = P.shape[1]  # 总样本数 M
random_indices = np.random.choice(number_of_cols, size=int(0.2*number_of_cols), replace=False)
P_val = P[:,random_indices]  # 验证集（20%）
P_train =  P[:,np.setdiff1d(range(0,number_of_cols),random_indices)]  # 训练集（80%）

# 数据预处理：转换为模型可用的格式
ptrn,ztrn = process_data(P_train)  # 训练集处理
pval,zval = process_data(P_val)    # 验证集处理
pall,zall = process_data(P)        # 全量数据处理
# 移动到 GPU（如果可用）
ptrn = ptrn.to(device)
ztrn = ztrn.to(device)
pval = pval.to(device)
zval = zval.to(device)
pall = pall.to(device)
zall = zall.to(device)

M, N = ptrn.shape  # M=样本数，N=物种数

print(f'训练集大小：{M} 个样本，{N} 个物种')


# ============================================
# 第七部分：加载测试数据集
# ============================================
# 🔑 第二个数据输入点：Ptest.csv 或 Ztest.csv
# 输入时机：训练数据加载并分割完成后
# 作用：提供"考试题目"，用于评估模型的泛化能力

# filepath_test 已经在上面定义
print(f'正在加载测试数据：{filepath_test}')
P = np.loadtxt(filepath_test,delimiter=',')  # 加载测试数据
ptst,ztst = process_data(P)  # 预处理测试数据
# 移动到 GPU（如果可用）
ztst = ztst.to(device)
ptst = ptst.to(device)

print(f'测试集大小：{ztst.size(dim=0)} 个样本')


# ============================================
# 第八部分：启动模型训练
# ============================================
# 🔑 第三个数据输入点：训练过程中通过 get_batch 函数分批输入
# 输入时机：每次训练迭代时（第 79 行调用）
# 作用：每次随机抽取 20 个样本进行训练，避免内存溢出并提高泛化能力

LR = 0.01  # 学习率：控制参数更新幅度
mb = 20    # 批次大小：每次训练 20 个样本

print('\n========================================')
print(f'开始训练 cNODE2 模型...')
print(f'数据集：{dataset}')
print(f'训练参数：epochs={max_epochs}, batch_size={mb}, learning_rate={LR}')
print('========================================\n')

# 执行训练：这是整个程序的核心
loss_train,qtst,qtrn = train_reptile(max_epochs,mb,LR,ztrn,ptrn,ztst,ptst,zval,pval,zall,pall)

print('训练完成！')
print(f'最终训练损失：{np.mean(loss_train):.6f}')


# ============================================
# 第九部分：保存预测结果
# ============================================
# 输出：qtst.csv 和 qtrn.csv
# 这些结果将被 Keystoneness_computing.R 使用

print(f'\n正在保存预测结果...')
# 使用绝对路径
results_dir = os.path.join(script_dir, 'results')
os.makedirs(results_dir, exist_ok=True)  # 确保目录存在

qtst_path = os.path.join(results_dir, 'qtst.csv')
qtrn_path = os.path.join(results_dir, 'qtrn.csv')

np.savetxt(qtst_path, qtst, delimiter=',')
np.savetxt(qtrn_path, qtrn, delimiter=',')

print(f'✓ 测试集预测已保存至：{qtst_path}')
print(f'✓ 训练集预测已保存至：{qtrn_path}')
print(f'\n下一步：运行 R 脚本 Keystoneness_computing.R 计算 keystoness')

