# DICFL AutoDL 远程服务器实验指令

本文件是 [EXPERIMENTS.md](EXPERIMENTS.md) 的 AutoDL/Linux 版命令手册。所有命令均按 Bash 语法书写，可在 AutoDL 终端中直接复制执行。默认项目路径为 `/root/autodl-tmp/Dynamic-Incentive-FedGreen/DIFG`；如果实际上传路径不同，先修改第一段中的 `PROJECT_DIR`。服务器端只运行训练与原始结果保存，所有批量实验命令均加入 `--skip_analysis`；结果下载到本地后再运行分析、统计与绘图脚本。

## 0. 进入项目目录

```bash
export PROJECT_DIR=/root/autodl-tmp/Dynamic-Incentive-FedGreen/DIFG
cd "$PROJECT_DIR"
pwd
```

如果使用 conda 环境，先激活对应环境。环境名不确定时可先执行 `conda env list` 查看。

```bash
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate base 2>/dev/null || true
```

## 1. 环境检查

```bash
python --version
python - <<'PY'
import torch, numpy, pandas, matplotlib
try:
    from torch.utils.tensorboard import SummaryWriter
    tb = "torch.utils.tensorboard"
except Exception:
    try:
        from tensorboardX import SummaryWriter
        tb = "tensorboardX"
    except Exception as exc:
        tb = f"missing: {exc}"
print("torch=", torch.__version__)
print("cuda=", torch.cuda.is_available())
print("cuda_device=", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("tensorboard=", tb)
PY
python -m pytest tests -q -p no:cacheprovider --basetemp /tmp/dicfl_pytest
```

正式实验要求 `cuda=True`。如果 `torch.cuda.is_available()` 返回 `False`，不要把该机器上的结果并入正式 CUDA 结果表。

每次运行会在训练前自动确定测试协议：存在独立测试客户端时使用 `independent_test_clients`；否则仅在所有训练客户端都包含非空本地留出测试集时使用 `train_client_holdout`。若两种测试来源均不可用，运行会直接失败。下载结果后应核对 `data_artifacts/dataset_manifest.json`、`global_rounds.csv` 和 `summary.csv` 中的 `evaluation_protocol`，不同协议的结果不得直接合并。

## 2. 数据任务检查

```bash
for dataset in emnist cifar10 cifar100 femnist; do
    path="./data/${dataset}/all_data/train"
    if [ -d "$path" ]; then
        count=$(find "$path" -mindepth 1 -maxdepth 1 -type d | wc -l)
    else
        count=0
    fi
    printf "%s\t%s train tasks\n" "$dataset" "$count"
done
```

FEMNIST 若尚未生成，在服务器上执行：

```bash
cd "$PROJECT_DIR/data/femnist"
bash preprocess.sh
python generate_data.py --s_frac 1.0 --tr_frac 0.8 --train_tasks_frac 1.0 --seed 12345
cd "$PROJECT_DIR"
```

## 3. S0 最小流程检查

先打印 DICFL 单方法命令矩阵，不启动训练：

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets emnist \
    --seeds 1234 \
    --mechanisms "Fair-Incentive-FedGreen" \
    --n_rounds 2 \
    --device cpu \
    --sampling_rate 0.2 \
    --max_clients 20 \
    --round_budget 100 \
    --total_budget 200 \
    --experiment_name s0_smoke_dryrun \
    --dry_run \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100
```

确认命令正确后，运行真实两轮流程检查：

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets emnist \
    --seeds 1234 \
    --mechanisms "Fair-Incentive-FedGreen" \
    --n_rounds 2 \
    --device cpu \
    --sampling_rate 0.2 \
    --max_clients 20 \
    --round_budget 100 \
    --total_budget 200 \
    --experiment_name s0_smoke_emnist \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100
```

再检查正式五方法矩阵是否能完整生成：

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets emnist \
    --seeds 1234 \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 2 \
    --device cpu \
    --sampling_rate 0.2 \
    --max_clients 20 \
    --round_budget 100 \
    --total_budget 200 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --experiment_name s0_five_method_matrix_dryrun \
    --dry_run \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100
```

五方法真实两轮流程检查：

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets emnist \
    --seeds 1234 \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 2 \
    --device cpu \
    --sampling_rate 0.2 \
    --max_clients 20 \
    --round_budget 100 \
    --total_budget 200 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --experiment_name s0_five_method_matrix_smoke \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100
```

## 4. S1 收敛与任务难度预实验

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets "emnist,cifar10" \
    --seeds 777 \
    --mechanisms "FedAvg-Random,FedGreen" \
    --n_rounds 100 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --max_clients 200 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --experiment_name s1_convergence_seed777 \
    --skip_analysis
```

## 5. 主实验门禁

```bash
cd "$PROJECT_DIR"
python - <<'PY'
from incentive import INCENTIVE_MECHANISMS
required = {"FedAvg-Random", "Oort", "FedGreen", "CAFE", "Fair-Incentive-FedGreen"}
missing = sorted(required - INCENTIVE_MECHANISMS)
print("baseline gate: ready" if not missing else "baseline gate: missing " + ",".join(missing))
raise SystemExit(1 if missing else 0)
PY

python -m pytest tests/test_external_baselines.py -q -p no:cacheprovider --basetemp /tmp/dicfl_external_baselines
```

## 6. S2 核心数据集主实验

该命令产生 `2 datasets x 5 seeds x 5 methods = 50` 个运行。论文中显示为 `DICFL` 的方法，在代码中对应 `Fair-Incentive-FedGreen`。

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets "emnist,cifar10" \
    --seeds "1234,2024,3407,45231,9876" \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 100 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.5 \
    --round_budget 100 \
    --total_budget 10000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas \
    --platform_value_max 100 \
    --saturation_xi 10 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.01 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_preferred_duration -1 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --oort_duration_ema 0.5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --max_clients 200 \
    --results_root experiment_results \
    --experiment_name s2_main_core_v1 \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100 \
    --model_size 8 \
    --upload_rate 41 \
    --download_rate 10
```

扩展数据集主实验：

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets "cifar100,femnist" \
    --seeds "1234,2024,3407,45231,9876" \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 100 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.5 \
    --round_budget 100 \
    --total_budget 10000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas \
    --platform_value_max 100 \
    --saturation_xi 10 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.01 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_preferred_duration -1 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --oort_duration_ema 0.5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --max_clients 200 \
    --results_root experiment_results \
    --experiment_name s2_main_extended_v1 \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100 \
    --model_size 8 \
    --upload_rate 41 \
    --download_rate 10
```

## 7. S3 客户端响应、支付与个体理性测试

```bash
cd "$PROJECT_DIR"
python -m pytest tests/test_incentive_mechanism.py -q -p no:cacheprovider --basetemp /tmp/dicfl_incentive_tests
python -m pytest tests/test_dynamic_client_selection.py::test_fjord_aggregator_candidate_to_fptas_selection_path -q -p no:cacheprovider --basetemp /tmp/dicfl_selection_path
```

## 8. S4 选择规则对照

```bash
cd "$PROJECT_DIR"
for rule in fptas rank probability; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --selection_rule "$rule" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s4_selection_${rule}" \
        --skip_analysis \
        -- \
        --average_budget 100
done
```

FPTAS 单元验证：

```bash
cd "$PROJECT_DIR"
python -m pytest tests/test_dynamic_client_selection.py::test_cardinality_knapsack_fptas_respects_constraints_and_bound -q -p no:cacheprovider --basetemp /tmp/dicfl_fptas_bound
python -m pytest tests/test_dynamic_client_selection.py::test_adaptive_epsilon_imposes_uniform_additive_error_target -q -p no:cacheprovider --basetemp /tmp/dicfl_adaptive_epsilon
```

## 9. S5 公平机制二乘二分解

```bash
cd "$PROJECT_DIR"
cases=(
  "none 0 0"
  "payment_only 0.5 0"
  "queue_only 0 0.05"
  "full 0.5 0.05"
)

for item in "${cases[@]}"; do
    read -r name gamma rate <<< "$item"
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --incentive_gamma "$gamma" \
        --min_participation_rate "$rate" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s5_fairness_${name}" \
        --skip_analysis \
        -- \
        --average_budget 100
done
```

## 10. S6 组件消融

```bash
cd "$PROJECT_DIR"
for ablation in none no_carbon_penalty no_data_reward no_individual_rationality no_fairness fixed_model_size fixed_carbon; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s6_ablation_${ablation}" \
        --skip_analysis \
        -- \
        --ablation "$ablation" \
        --average_budget 100
done
```

其中 `no_fairness` 在论文中报告为 `DICFL w/o fairness`。

## 11. S7 参数灵敏度

### 11.1 碳惩罚系数 beta

```bash
cd "$PROJECT_DIR"
for beta in 0.0 0.1 0.3 0.5 0.8; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --incentive_beta "$beta" \
        --platform_carbon_weight 1.0 \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_beta_${beta}" \
        --skip_analysis
done
```

### 11.2 数据奖励系数 alpha

```bash
cd "$PROJECT_DIR"
for alpha in 0.1 0.5 1.0 2.0; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --incentive_alpha "$alpha" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_alpha_${alpha}" \
        --skip_analysis
done
```

### 11.3 公平强度与最低参与率

```bash
cd "$PROJECT_DIR"
for gamma in 0.0 0.25 0.5 1.0; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --incentive_gamma "$gamma" \
        --min_participation_rate 0.05 \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_phi_${gamma}" \
        --skip_analysis
done

for rate in 0.0 0.02 0.05 0.1; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --incentive_gamma 0.5 \
        --min_participation_rate "$rate" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_rmin_${rate}" \
        --skip_analysis
done
```

### 11.4 预算

```bash
cd "$PROJECT_DIR"
for budget in 50 100 150; do
    total=$((budget * 100))
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --round_budget "$budget" \
        --total_budget "$total" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_budget_${budget}" \
        --skip_analysis \
        -- \
        --average_budget "$budget"
done
```

### 11.5 FPTAS 精度

```bash
cd "$PROJECT_DIR"
for epsilon in 0.05 0.1 0.2; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --fptas_epsilon "$epsilon" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_fixed_fptas_${epsilon}" \
        --skip_analysis \
        -- \
        --fixed_fptas_epsilon
done
```

### 11.6 动态碳环境

```bash
cd "$PROJECT_DIR"
for mode in fixed periodic uniform; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234,2024,3407,45231,9876" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 100 \
        --device cuda \
        --carbon_mode "$mode" \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_carbon_${mode}" \
        --skip_analysis
done
```

## 12. 结果包定位与下载

列出最近实验包：

```bash
cd "$PROJECT_DIR"
find ./experiment_results -mindepth 1 -maxdepth 1 -type d -printf "%T@ %Tc %p\n" | sort -nr | head -10
```

服务器端不运行分析脚本。确认目标实验包名称后，将原始结果包压缩，下载到本地再进行分析与绘图：

```bash
cd "$PROJECT_DIR"
package_name="REPLACE_WITH_PACKAGE_NAME"
tar -czf "${package_name}.tar.gz" -C ./experiment_results "$package_name"
ls -lh "${package_name}.tar.gz"
```

下载后，在本地 `DIFG` 目录中解压到 `experiment_results/`，再运行：

```bash
python ./analyze_incentive_results.py \
    --results_root ./experiment_results/REPLACE_WITH_PACKAGE_NAME \
    --output_dir ./experiment_results/REPLACE_WITH_PACKAGE_NAME/_analysis \
    --require_complete
```

## 13. 后台运行建议

AutoDL 断开网页终端后，前台进程可能中断。正式长实验建议使用 `tmux` 或 `nohup`。例如主实验可写入日志后台运行：

```bash
cd "$PROJECT_DIR"
mkdir -p server_logs
nohup python ./run_incentive_benchmark_suite.py \
    --datasets "emnist,cifar10" \
    --seeds "1234,2024,3407,45231,9876" \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 100 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.5 \
    --round_budget 100 \
    --total_budget 10000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas \
    --platform_value_max 100 \
    --saturation_xi 10 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.01 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_preferred_duration -1 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --oort_duration_ema 0.5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --max_clients 200 \
    --results_root experiment_results \
    --experiment_name s2_main_core_v1 \
    --skip_analysis \
    -- \
    --local_steps 1 \
    --p_min 0.2 \
    --p_max 1.0 \
    --payment_base 0 \
    --average_budget 100 \
    --model_size 8 \
    --upload_rate 41 \
    --download_rate 10 \
    > server_logs/s2_main_core_v1.log 2>&1 &
echo $! > server_logs/s2_main_core_v1.pid
tail -f server_logs/s2_main_core_v1.log
```
