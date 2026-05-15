# 对比实验说明

本文档记录 `comparison/` 目录下各组对比实验、消融实验和收敛曲线绘制命令。

统一输出目录：

```text
checkpoints/comparison/<experiment_name>/
results/comparison/<experiment_name>/csv/
results/comparison/<experiment_name>/figures/
```

说明：

- 图表和汇总表里的 `Proposed` 指本文完整模型。
- 早期几组对比实验中的 `Proposed` 指向模块消融实验里的 `mamba_frets` 候选。
- 所有带 `--prefer-feasible-params` 的对比命令都会从 `*_feasible_loss_params.csv` 读取参数，并按 CSV 文件行号解释索引；`index=2` 是第一条参数。
- `Proposed` 参数来源固定为：

```text
results/comparison/proposed_module_ablation/csv/mamba_frets_optimized_loss_params.csv
CSV 文件第 24 行，包含表头计数
```

也就是说，第 1 行是表头，第 24 行是实际第 23 条参数记录。

## 1. 时频基线对比实验

脚本：

```text
comparison/run_timefrequency_baselines.py
```

模型：

```text
FreTS
TimeXer
GRU
TCN
Transformer
CNN
Proposed
```

参数搜索：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_timefrequency_baselines.py --models FreTS TimeXer GRU TCN Transformer CNN --run-mode optimize --nsga-pop-size 10 --nsga-generations 6 --search-epochs 50 --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

使用已选参数和 checkpoint 进行对比：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_timefrequency_baselines.py --models FreTS TimeXer GRU TCN Transformer CNN Mamba_Frets_KAN_ARM_in_res_gated --run-mode train --loss-param-source optimized --prefer-feasible-params --optimized-param-indices FreTS=2 TimeXer=5 GRU=8 TCN=2 Transformer=6 CNN=2 --use-optimized-checkpoints --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

主要输出：

```text
results/comparison/timefrequency_baselines/csv/timefrequency_baseline_comparison_summary.csv
results/comparison/timefrequency_baselines/figures/timefrequency_baseline_metric_comparison.png
```

## 2. FreTS 替换对比实验

实验目的：在 Proposed 框架中替换 FreTS 分支，比较 CEEMDAN、EEMD、DWT 等频域处理方式。

脚本：

```text
comparison/run_proposed_frets_ablation.py
```

模型：

```text
ProposedFreTS_ceemdan
ProposedFreTS_eemd
ProposedFreTS_dwt
Proposed
```

参数搜索：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_frets_ablation.py --models ceemdan eemd dwt --run-mode optimize --nsga-pop-size 10 --nsga-generations 6 --search-epochs 50 --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

使用已选参数和 checkpoint 进行对比：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_frets_ablation.py --models ceemdan eemd dwt --run-mode train --loss-param-source optimized --prefer-feasible-params --optimized-param-indices ceemdan=12 eemd=15 dwt=11 --use-optimized-checkpoints --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

主要输出：

```text
results/comparison/proposed_frets_ablation/csv/proposed_frets_ablation_comparison_summary.csv
results/comparison/proposed_frets_ablation/figures/proposed_frets_ablation_metric_comparison.png
```

## 3. ARM 替换对比实验

实验目的：在 Proposed 框架中替换 ARM 模块，比较 SE、自注意力和通道空间注意力。

脚本：

```text
comparison/run_proposed_arm_ablation.py
```

模型：

```text
ProposedARM_se
ProposedARM_self_attention
ProposedARM_channel_spatial
Proposed
```

参数搜索：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_arm_ablation.py --models se self_attention channel_spatial --run-mode optimize --nsga-pop-size 10 --nsga-generations 6 --search-epochs 50 --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

使用已选参数和 checkpoint 进行对比：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_arm_ablation.py --models se self_attention channel_spatial --run-mode train --loss-param-source optimized --prefer-feasible-params --optimized-param-indices se=6 self_attention=10 channel_spatial=3 --use-optimized-checkpoints --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

不包含 Proposed 的单独对比：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_arm_ablation.py --models se self_attention channel_spatial --run-mode train --loss-param-source optimized --optimized-param-indices se=5 self_attention=9 channel_spatial=2 --use-optimized-checkpoints --no-include-proposed
```

主要输出：

```text
results/comparison/proposed_arm_ablation/csv/proposed_arm_ablation_comparison_summary.csv
results/comparison/proposed_arm_ablation/figures/proposed_arm_ablation_metric_comparison.png
```

## 4. 损失函数对比实验

实验目的：固定 Proposed 架构，比较不同区间预测损失函数。

脚本：

```text
comparison/run_proposed_loss_ablation.py
```

损失函数：

```text
CWC
Li
Li+physics
Proposed
```

参数搜索：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_loss_ablation.py --losses cwc li_pin2 li_pin2_physics --run-mode optimize --nsga-pop-size 10 --nsga-generations 6 --search-epochs 50 --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

使用已选参数和 checkpoint 进行对比：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_loss_ablation.py --losses cwc li_pin2 li_pin2_physics --run-mode compare --prefer-feasible-params --optimized-param-indices cwc=21 li_pin2=18 li_pin2_physics=17 --use-optimized-checkpoints --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

主要输出：

```text
results/comparison/proposed_loss_ablation/csv/proposed_loss_ablation_comparison_summary.csv
results/comparison/proposed_loss_ablation/figures/proposed_loss_ablation_metric_comparison.png
```

## 5. 模块消融实验

实验目的：验证 Mamba、FreTS、ARM 以及完整 Proposed 的模块贡献。

脚本：

```text
comparison/run_proposed_module_ablation.py
```

模型：

```text
Mamba
Mamba+FreTS
Mamba+ARM_Concat
Mamba+ARM_means
Proposed
```

显示名称映射：

```text
mamba_arm_means candidate -> mamba
mamba candidate -> mamba+frets
mamba_arm_concat candidate -> mamba_arm_concat
trained Proposed checkpoint -> mamba_arm_means
mamba_frets candidate -> proposed
```

参数搜索：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_module_ablation.py --models mamba mamba_frets mamba_arm_concat mamba_arm_means --run-mode optimize --nsga-pop-size 10 --nsga-generations 6 --search-epochs 50 --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

使用已选参数和 checkpoint 进行对比：

```powershell
cd J:\Mamba_Frets_KAN_workspace
D:\conda_envs\mamba310\python.exe comparison\run_proposed_module_ablation.py --models mamba mamba_frets mamba_arm_concat mamba_arm_means --run-mode compare --prefer-feasible-params --optimized-param-indices mamba=8 mamba_frets=24 mamba_arm_concat=2 mamba_arm_means=3 --use-optimized-checkpoints --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2
```

主要输出：

```text
results/comparison/proposed_module_ablation/csv/proposed_module_ablation_comparison_summary.csv
results/comparison/proposed_module_ablation/figures/proposed_module_ablation_metric_comparison.png
```

## 6. 收敛曲线对比图

脚本：

```text
comparison/run_convergence_comparisons.py
```

用途：仅用于重新训练并绘制训练集 loss 收敛曲线。该脚本不会保存模型权重，也不会覆盖原有 checkpoint。最后的模块消融实验不需要收敛曲线，因此不包含在这里。

参数索引规则：

- 带 `--prefer-feasible-params` 时，从对应的 `*_feasible_loss_params.csv` 读取参数。
- 不带 `--prefer-feasible-params` 时，从对应的 `*_optimized_loss_params.csv` 读取参数。
- 所有 `--*-param-indices` 都和原对比实验命令保持一致。
- 带 `--prefer-feasible-params` 时，索引对应 feasible 参数 CSV 中的文件行号；`index=2` 表示第一条参数，因为 CSV 第 1 行是表头。
- `Proposed` 固定读取 `mamba_frets_optimized_loss_params.csv` 的 CSV 文件第 24 行，包含表头计数。
- 一次运行多组实验时，`Proposed` 只在第一组对比实验中训练一次，后续各组直接复用第一组得到的训练集收敛曲线。

一键绘制四组对比实验的训练集收敛曲线：

```powershell
Set-Location J:\Mamba_Frets_KAN_workspace; D:\conda_envs\mamba310\python.exe comparison\run_convergence_comparisons.py --experiments all --epochs 100 --window-size 12 --batch-size 1024 --val-size 0.0 --test-size 0.2 --prefer-feasible-params --timefrequency-param-indices FreTS=2 TimeXer=5 GRU=8 TCN=2 Transformer=6 CNN=2 --frets-param-indices ceemdan=12 eemd=15 dwt=11 --arm-param-indices se=6 self_attention=10 channel_spatial=3 --loss-param-indices cwc=21 li_pin2=18 li_pin2_physics=17
```

输出：

```text
results/comparison/timefrequency_baselines/figures/timefrequency_baseline_train_convergence_curves.png
results/comparison/proposed_frets_ablation/figures/proposed_frets_comparison_train_convergence_curves.png
results/comparison/proposed_arm_ablation/figures/proposed_arm_comparison_train_convergence_curves.png
results/comparison/proposed_loss_ablation/figures/proposed_loss_comparison_train_convergence_curves.png
```
