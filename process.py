# conda install pandas numpy scikit-learn

import pandas as pd
import numpy as np
import os
import json
import glob

# ================= 配置区域 =================
# 输入文件夹：TrajAir 原始 txt 数据路径
DATA_ROOT = './data/trajair/7days4/processed_data/' # 修改处
TRAIN_DIR = os.path.join(DATA_ROOT, 'train') # 修改处
TEST_DIR = os.path.join(DATA_ROOT, 'test') # 修改处
OUTPUT_DIR = DATA_ROOT # 修改处


DOWNSAMPLE_RATE = 5  
INPUT_LEN = 12 
PRED_LEN = 24 
STRIDE = 1 

# TrajAir 列索引: 0:Frame, 1:Aircraft_ID, 2:x(km), 3:y(km), 4:z(km), 5:windx, 6:windy
FEATURE_COLS_IDX = [2, 3, 4] # 修改处
# =======================================

def load_and_window(directory):
    """读取目录下所有 txt 文件，并按 Aircraft_ID 进行滑动窗口切片"""
    all_x, all_y = [], []
    all_x_vel, all_y_vel = [], [] 

    file_list = glob.glob(os.path.join(directory, "*.txt")) 

    for file_path in file_list:
        # TrajAir 使用空格分隔
        data = pd.read_csv(file_path, sep=' ', header=None) 
        
        # 按 Aircraft_ID (Index 1) 分组，防止序列跨越不同飞机
        grouped = data.groupby(1) 
        for _, group in grouped:
            # 提取 x, y, z 坐标
            trajectory = group.iloc[:, FEATURE_COLS_IDX].values 
            
            # 检查序列长度是否满足窗口要求
            required_raw_len = (INPUT_LEN + PRED_LEN) * DOWNSAMPLE_RATE
            if len(trajectory) < required_raw_len:
                continue
                
            # 执行滑动窗口切片
            for i in range(0, len(trajectory) - required_raw_len + 1, STRIDE):
                window_raw = trajectory[i : i + required_raw_len] 
                window = window_raw[::DOWNSAMPLE_RATE]
                
                velocity = window[1:] - window[:-1] 
                
                velocity = np.concatenate((velocity[0:1], velocity), axis=0) 

                all_x.append(window[:INPUT_LEN])
                all_y.append(window[INPUT_LEN:])
                all_x_vel.append(velocity[:INPUT_LEN]) 
                all_y_vel.append(velocity[INPUT_LEN:]) 

    
    return (np.array(all_x, dtype=np.float32), np.array(all_y, dtype=np.float32), 
            np.array(all_x_vel, dtype=np.float32), np.array(all_y_vel, dtype=np.float32)) 

def process_trajair():
    print(f"1. 正在从 {TRAIN_DIR} 加载并切片训练集...")
    train_x, train_y, train_x_vel, train_y_vel = load_and_window(TRAIN_DIR) 
    
    print(f"2. 正在从 {TEST_DIR} 加载并切片测试集...")
    test_x, test_y, test_x_vel, test_y_vel = load_and_window(TEST_DIR) 

    # === 3. 计算标准化参数 ===
    print("3. 正在计算训练集标准化参数 (Z-Score)...") 
    
    # 3.1 位置标准化参数
    flat_train_x = train_x.reshape(-1, 3) 
    mean_xyz = np.mean(flat_train_x, axis=0) 
    std_xyz = np.std(flat_train_x, axis=0) 
    std_xyz[std_xyz == 0] = 1.0 

    # 3.2 速度标准化参数
    flat_train_x_vel = train_x_vel.reshape(-1, 3) 
    mean_vel = np.mean(flat_train_x_vel, axis=0) 
    std_vel = np.std(flat_train_x_vel, axis=0) 
    std_vel[std_vel == 0] = 1.0 

    # 保存标准化参数
    scaler_params = {
        'mean_xyz': mean_xyz.tolist(), 
        'std_xyz': std_xyz.tolist(),   
        'mean_vel': mean_vel.tolist(), 
        'std_vel': std_vel.tolist(),   
        'columns': ['x', 'y', 'z']
    }
    with open(os.path.join(OUTPUT_DIR, 'scaler_params.json'), 'w') as f:
        json.dump(scaler_params, f, indent=4)

    # === 4. 应用标准化 ===
    print("4. 正在应用标准化并保存数据...")
    # 位置标准化
    train_x = (train_x - mean_xyz) / std_xyz 
    train_y = (train_y - mean_xyz) / std_xyz 
    test_x = (test_x - mean_xyz) / std_xyz   
    test_y = (test_y - mean_xyz) / std_xyz   

    # 速度标准化
    train_x_vel = (train_x_vel - mean_vel) / std_vel 
    train_y_vel = (train_y_vel - mean_vel) / std_vel 
    test_x_vel = (test_x_vel - mean_vel) / std_vel   
    test_y_vel = (test_y_vel - mean_vel) / std_vel   

    # === 5. 保存结果 ===
    np.save(os.path.join(OUTPUT_DIR, 'train_x.npy'), train_x) 
    np.save(os.path.join(OUTPUT_DIR, 'train_y.npy'), train_y) 
    np.save(os.path.join(OUTPUT_DIR, 'train_x_vel.npy'), train_x_vel) 
    np.save(os.path.join(OUTPUT_DIR, 'train_y_vel.npy'), train_y_vel) 
    
    np.save(os.path.join(OUTPUT_DIR, 'test_x.npy'), test_x)   
    np.save(os.path.join(OUTPUT_DIR, 'test_y.npy'), test_y)   
    np.save(os.path.join(OUTPUT_DIR, 'test_x_vel.npy'), test_x_vel) 
    np.save(os.path.join(OUTPUT_DIR, 'test_y_vel.npy'), test_y_vel) 

    print(f"\n🎉 处理完成！")
    print(f"训练集位置样本数: {len(train_x)}, 速度样本数: {len(train_x_vel)}")
    print(f"测试集位置样本数: {len(test_x)}, 速度样本数: {len(test_x_vel)}")
    print(f"数据保存至: {OUTPUT_DIR}")

if __name__ == '__main__':
    process_trajair()