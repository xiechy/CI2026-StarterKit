# CI2026 在 HPC 上的最短跑法

默认路径：

- 仓库：`/home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit`
- 数据：`/home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit/data/train_data`

## 1) 初始化环境（只需一次）

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
bash hpc/run_ci26.sh setup_env
```

## 2) 下载并解压数据（只需一次）

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
bash hpc/run_ci26.sh download_data
```

## 3) 训练基线模型

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
EXP_NAME=baseline_mlp_hpc DEVICE=cuda EXPERIMENT=baseline_mlp \
  bash hpc/run_ci26.sh train
```

## 4) 生成验证集四个 forecast 文件并本地打分

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
EXP_NAME=baseline_mlp_hpc DEVICE=cuda EXPERIMENT=baseline_mlp \
  bash hpc/run_ci26.sh forecast_val

EXP_NAME=baseline_mlp_hpc TEAM_NAME=my_team \
  bash hpc/run_ci26.sh evaluate_val
```

## 5) 提交到榜单

> 需要使用白名单邮箱。

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
EMAIL=you@example.com EXP_NAME=baseline_mlp_hpc DEVICE=cuda \
  EXPERIMENT=baseline_mlp bash hpc/run_ci26.sh submit
```

## 一条命令跑完 train+val+evaluate

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
EXP_NAME=baseline_mlp_hpc DEVICE=cuda EXPERIMENT=baseline_mlp \
  bash hpc/run_ci26.sh full_val
```

## Slurm 用法

编辑并确认参数后提交：

```bash
cd /home/hoongte/chaoyang/others/hackthon/CI2026-StarterKit
sbatch hpc/slurm_ci26_baseline.sbatch
```

重点看日志：

- `/home/hoongte/chaoyang/others/hackthon/logs/ci26_<jobid>.out`
- `/home/hoongte/chaoyang/others/hackthon/logs/ci26_<jobid>.err`
