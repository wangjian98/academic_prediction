#!/usr/bin/env python
"""
运行入口：四模型对比实验
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.unified_experiment import run_experiments

if __name__ == "__main__":
    results = run_experiments()
    print("\n实验完成！")
