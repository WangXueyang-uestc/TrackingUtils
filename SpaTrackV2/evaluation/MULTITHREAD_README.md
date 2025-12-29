# 多线程/多进程评估器改进

## 概述

基于原有的`evaluate_sequence_3d`方法，添加了多线程和多进程支持，以加速模型评估过程。新版本完全兼容现有的评估流程，并参考了`eval_3d.py`脚本的模型加载方式。

## 新增功能

### 1. 多线程版本 (`evaluate_sequence_3d_multithread`) - 支持多GPU

**适用场景：**
- 多GPU环境（自动GPU分配）
- CPU密集型任务
- 内存充足的情况

**新特性：**
- ✨ **自动多GPU分配**: 线程会自动分配到不同的GPU上
- ✨ **智能设备管理**: 自动检测GPU数量并优化线程分配
- ✨ **负载均衡**: 数据会平均分配到各个GPU线程
- ✨ **完全兼容**: 支持单GPU和多GPU环境

**使用方法：**
```python
evaluator = Evaluator(exp_dir)

# 自动检测GPU数量并推荐线程数
num_gpus = torch.cuda.device_count()
recommended_threads = min(num_gpus * 2, 8)  # 每GPU 2个线程

metrics = evaluator.evaluate_sequence_3d_multithread(
    model=predictor,  # EvaluationPredictor实例
    test_dataloader=test_dataloader,
    dataset_name=dataset_name,
    num_threads=recommended_threads,  # 推荐线程数
    is_sparse=True,
    lift_3d=False,
    verbose=True,
)
```

### 2. 多进程版本 (`evaluate_sequence_3d_multiprocess`) - 持久化结果

**适用场景：**
- 多GPU环境
- 需要完全隔离的进程
- 大规模数据集
- 需要保存中间结果的场景

**新特性：**
- ✨ **持久化结果**: 中间结果永久保存在以checkpoint命名的目录中
- ✨ **详细元数据**: 保存每个进程的详细信息和统计数据
- ✨ **完整可追溯**: 可以查看每个进程的处理结果
- ✨ **断点续传**: 可以基于保存的中间结果进行后续分析

**结果目录结构：**
```
exp_dir/
└── multiprocess_results_<checkpoint_name>/
    ├── config.json                    # 运行配置
    ├── merge_info.json               # 合并信息
    ├── final_merged_results.json     # 最终结果
    ├── process_0_results.pkl         # 进程0原始结果
    ├── process_0_metadata.json       # 进程0元数据
    ├── process_1_results.pkl         # 进程1原始结果
    ├── process_1_metadata.json       # 进程1元数据
    └── ...
```

**使用方法：**
```python
evaluator = Evaluator(exp_dir)
metrics = evaluator.evaluate_sequence_3d_multiprocess(
    model=predictor,
    test_dataloader=test_dataloader,
    dataset_name=dataset_name,
    num_processes=min(4, torch.cuda.device_count()),
    checkpoint_path="/path/to/checkpoint.pth",  # 必需：用于命名结果目录
    cfg_dir="config/magic_infer_moge.yaml",
    grid_size=0,
    local_grid_size=8,
    single_point=False,
    n_iters=6,
    is_sparse=True,
    lift_3d=False,
    verbose=True,
)

# 结果保存在: exp_dir/multiprocess_results_<checkpoint_name>/
```

## 核心改进

### 多线程改进

1. **自动GPU检测和分配**
   - 自动检测可用GPU数量
   - 线程ID自动映射到GPU设备
   - 支持单GPU到多GPU的无缝切换

2. **智能线程配置**
   - 推荐线程数 = GPU数量 × 2
   - 最大线程数限制为8（可调整）
   - 自动负载均衡

3. **设备数据管理**
   - 自动将数据移动到对应GPU
   - 避免跨设备数据传输
   - 内存使用优化

### 多进程改进

1. **持久化存储系统**
   - 基于checkpoint名称创建专用目录
   - 保存运行配置和元数据
   - 支持结果追溯和重复分析

2. **详细的结果管理**
   - 每个进程的独立结果文件
   - 包含序列数量、处理状态等元数据
   - 合并过程的完整记录

3. **错误恢复和调试**
   - 单个进程失败不影响其他进程
   - 详细的错误日志和处理记录
   - 支持部分结果的分析

## 性能优化建议

### 多线程配置

```python
# 根据GPU数量自动配置
num_gpus = torch.cuda.device_count()

if num_gpus == 1:
    num_threads = 2  # 单GPU使用2个线程
elif num_gpus <= 4:
    num_threads = num_gpus * 2  # 每GPU 2个线程
else:
    num_threads = 8  # 最大8个线程

# 使用配置
metrics = evaluator.evaluate_sequence_3d_multithread(
    model=predictor,
    test_dataloader=test_dataloader,
    dataset_name=dataset_name,
    num_threads=num_threads,
    verbose=True,
)
```

### 多进程配置

```python
# 基于GPU数量配置进程
num_processes = min(torch.cuda.device_count(), 4)

# 确保checkpoint路径正确
checkpoint_path = "/path/to/SpaTrack3_pretrain_offline.pth"
# 结果将保存在: exp_dir/multiprocess_results_SpaTrack3_pretrain_offline/

metrics = evaluator.evaluate_sequence_3d_multiprocess(
    model=predictor,
    test_dataloader=test_dataloader,
    dataset_name=dataset_name,
    num_processes=num_processes,
    checkpoint_path=checkpoint_path,
    cfg_dir=cfg_dir,
    verbose=True,
)
```

## 实际使用示例

### 完整的评估脚本

参见 `example_multithread_eval.py`，包含：
- 自动GPU检测和线程配置
- 持久化结果目录管理
- 性能对比测试
- 详细的结果分析

### 快速测试

```python
# 1. 设置
evaluator = Evaluator("./results")
test_dataloader = setup_your_dataloader()
predictor = load_model_and_predictor(checkpoint_path, cfg_dir)

# 2. 多线程评估（自动多GPU分配）
num_gpus = torch.cuda.device_count()
recommended_threads = min(num_gpus * 2, 8)

metrics = evaluator.evaluate_sequence_3d_multithread(
    model=predictor,
    test_dataloader=test_dataloader,
    dataset_name="tapvid3d",
    num_threads=recommended_threads,
    verbose=True,
)

# 3. 多进程评估（持久化结果）
if torch.cuda.device_count() > 1:
    metrics = evaluator.evaluate_sequence_3d_multiprocess(
        model=predictor,
        test_dataloader=test_dataloader,
        dataset_name="tapvid3d",
        num_processes=torch.cuda.device_count(),
        checkpoint_path="/path/to/checkpoint.pth",
        cfg_dir="config/magic_infer_moge.yaml",
        verbose=True,
    )
    
    # 查看保存的结果
    checkpoint_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
    results_dir = f"./results/multiprocess_results_{checkpoint_name}"
    print(f"详细结果保存在: {results_dir}")
```

## 兼容性

- ✅ 保持与原有API的完全兼容
- ✅ 原有的`evaluate_sequence_3d`方法不受影响
- ✅ 支持所有现有的数据集和模型
- ✅ 兼容wandb日志记录
- ✅ 支持所有评估参数
- ✅ 向后兼容单GPU环境

## 故障排除

### 常见问题

1. **多线程GPU分配问题**: 
   - 检查CUDA是否可用: `torch.cuda.is_available()`
   - 确认GPU数量: `torch.cuda.device_count()`
   - 检查GPU内存是否充足

2. **多进程结果目录问题**:
   - 确保exp_dir路径存在且可写
   - 检查checkpoint_path路径是否正确
   - 验证磁盘空间是否充足

3. **性能没有提升**:
   - 检查数据加载是否成为瓶颈
   - 调整线程/进程数量
   - 监控GPU利用率

### 调试建议

1. **逐步测试**:
   ```python
   # 先测试单线程
   # 再测试2个线程
   # 最后测试推荐线程数
   ```

2. **监控资源使用**:
   ```bash
   nvidia-smi  # 监控GPU使用
   htop        # 监控CPU和内存
   ```

3. **查看详细日志**:
   - 多线程版本: 检查每个线程的GPU分配信息
   - 多进程版本: 查看results_dir中的metadata文件

## 未来改进

1. 动态GPU负载均衡
2. 更智能的线程数自动调整
3. 支持分布式多机评估
4. 实时性能监控和优化建议
5. 自动故障恢复和重试机制 