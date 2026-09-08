# DICFL AutoDL 远程服务器实验指令

> 当前执行协议：正式训练仅seed 1234，固定80个调度轮次（包含空轮）。S2核心为2数据集×1种子×5方法，共10次运行。每轮预算100、总预算8000、平均预算100；收益参数500/100、碳尺度0.005、纯FPTAS与exact_prune保持一致。2轮冒烟和25轮预检查仅为可选诊断，不由主脚本自动启动。历史100轮结果不改写为80轮结果，需运行新协议后再更新论文数值。数据生成命令中的12345是既有划分种子，保留以避免改变数据分区；训练随机种子只有1234。当前不进行跨种子显著性推断，不要求另跑100轮稳健性实验。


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
    --selection_rule fptas \
    --utility_guard exact_prune \
    --min_round_platform_utility 0 \
    --platform_value_max 500 \
    --saturation_xi 100 \
    --platform_carbon_weight 1.0 \
    --carbon_utility_scale 0.005 \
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
    --selection_rule fptas \
    --utility_guard exact_prune \
    --min_round_platform_utility 0 \
    --platform_value_max 500 \
    --saturation_xi 100 \
    --platform_carbon_weight 1.0 \
    --carbon_utility_scale 0.005 \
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
    --selection_rule fptas \
    --utility_guard exact_prune \
    --min_round_platform_utility 0 \
    --platform_value_max 500 \
    --saturation_xi 100 \
    --platform_carbon_weight 1.0 \
    --carbon_utility_scale 0.005 \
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
    --selection_rule fptas \
    --utility_guard exact_prune \
    --min_round_platform_utility 0 \
    --platform_value_max 500 \
    --saturation_xi 100 \
    --platform_carbon_weight 1.0 \
    --carbon_utility_scale 0.005 \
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
    --seeds 1234 \
    --mechanisms "FedAvg-Random,FedGreen" \
    --n_rounds 80 \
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
    --experiment_name s1_convergence_seed1234 \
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

### 6.1 五方法同版本正式主实验（模式 2.5，Utility-Safe FPTAS）

S2 主实验必须运行仓库脚本 `scripts/autodl_s2_main_core.sh`。它在同一代码提交、数据划分和训练协议下比较 `FedAvg-Random`、`Oort`、`FedGreen`、`CAFE` 与 `Fair-Incentive-FedGreen`（论文图表记为 DICFL），正式矩阵为 `2 datasets x 1 seed x 5 methods = 10` 个运行。不得用仅含 DICFL 的结果包替换其中一个方法，也不得把旧模式 2.1/2.2/2.3/2.4 的四个基线与模式 2.5 DICFL 拼接成主表。

先将包含 `--offload_client_models` 的最新代码提交并同步到 AutoDL。远程端确认当前分支后执行：

```bash
cd "$PROJECT_DIR"
git pull --ff-only
git rev-parse --short HEAD
git status --short
```

确认远程提交包含本节所述卸载参数与 Utility-Safe FPTAS，且 `git status --short` 没有意外修改。当前 `scripts/autodl_s2_main_core.sh` 已移除脚本内置门禁，执行后会直接启动正式主实验。若需要保留审计链条，应在运行主实验前手动执行全量测试，并使用 seed 1234 单独运行 EMNIST 25 轮 DICFL 预实验，再调用 `scripts/validate_dicfl_theory_aligned_gate.py`。门禁要求纯 FPTAS、`utility_guard=exact_prune`、无 Stable 补齐、所有被选客户端通过安全准入、精确预测效用与实现效用一致、逐轮平台效用非负，并核验 IR、支付/预算、容量和碳守恒。允许有审计原因的效用空轮；空轮的训练贡献、碳排、支付和平台效用必须均为零。

前台运行时，可直接执行：

```bash
cd "$PROJECT_DIR"
chmod +x scripts/autodl_s2_main_core.sh
bash scripts/autodl_s2_main_core.sh
```

正式长任务推荐使用以下后台运行指令：

```bash
cd "$PROJECT_DIR"
mkdir -p server_logs
chmod +x scripts/autodl_s2_main_core.sh
nohup bash scripts/autodl_s2_main_core.sh > server_logs/s2_main_core_utility_safe_v4_seed1234_r80.log 2>&1 &
echo $! > server_logs/s2_main_core_utility_safe_v4_seed1234_r80.pid
tail -f server_logs/s2_main_core_utility_safe_v4_seed1234_r80.log
```

正式结果包的实验名为 `s2_main_core_utility_safe_v4_seed1234_r80`。脚本使用 `--skip_analysis`，服务器只保存原始结果；训练完成后将整个时间戳结果包下载到本地，再执行严格分析。`autodl_s2_main_core_dicfl_utility_safe_v4.sh` 只产生 DICFL 的 2 个运行，不能用于 S2 五方法主表；旧 `autodl_s2_main_core_dicfl_theory_aligned_v3.sh` 与 `autodl_s2_main_core_dicfl_stable_v2.sh` 仅用于历史复现或诊断，禁止用于当前主实验。

主实验脚本启用 `--offload_client_models`：客户端模型常驻 CPU，每次仅将当前训练的客户端迁移到 GPU，训练后立即回迁，并由 GPU 全局模型直接完成原有留出集评估。该选项只改变模型存储和设备迁移，不改变客户端总数、采样率、AlexNet、输入尺寸、batch size、学习率、动态宽度、选择机制或碳核算公式。每个运行的 `run_config.json` 会记录此选项；日志还会打印客户端模型的预计 CPU 占用。

### 6.2 正式阶段参数展开

以下命令显式展开 `autodl_s2_main_core.sh` 的正式运行参数及其零值默认项；当前脚本已移除内置全量测试和 25 轮门禁：

```bash
cd "$PROJECT_DIR"
python ./run_incentive_benchmark_suite.py \
    --datasets "emnist,cifar10" \
    --seeds "1234" \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 80 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --lr_schedule_clock global_round \
    --log_freq 1 \
    --device cuda \
    --offload_client_models \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.0 \
    --fixed_participation_cost 0 \
    --privacy_opportunity_cost 0 \
    --round_budget 100 \
    --total_budget 8000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas \
    --min_selected_clients 0 \
    --min_model_coverage 0 \
    --utility_guard exact_prune \
    --min_round_platform_utility 0 \
    --platform_value_max 500 \
    --saturation_xi 100 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.005 \
    --oort_exploration_rate 0.2 \
    --oort_system_penalty 2.0 \
    --oort_preferred_duration -1 \
    --oort_pacer_step 0.1 \
    --oort_pacer_window 5 \
    --oort_duration_ema 0.5 \
    --cafe_utility_weight 1.0 \
    --cafe_carbon_budget_ratio 0.7 \
    --cafe_initial_queue 0.1 \
    --max_clients 100 \
    --results_root experiment_results \
    --experiment_name s2_main_core_utility_safe_v4_seed1234_r80 \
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
    --seeds "1234" \
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" \
    --n_rounds 80 \
    --n_learners 1 \
    --bz 64 \
    --lr 0.05 \
    --lr_scheduler multi_step \
    --lr_schedule_clock global_round \
    --log_freq 1 \
    --device cuda \
    --optimizer sgd \
    --sampling_rate 0.1 \
    --incentive_alpha 1.0 \
    --incentive_beta 0.5 \
    --incentive_gamma 0.0 \
    --fixed_participation_cost 0 \
    --privacy_opportunity_cost 0 \
    --round_budget 100 \
    --total_budget 8000 \
    --carbon_mode periodic \
    --cost_mode uniform \
    --availability_mode uniform \
    --selection_rule fptas \
    --min_selected_clients 0 \
    --min_model_coverage 0 \
    --utility_guard exact_prune \
    --min_round_platform_utility 0 \
    --platform_value_max 500 \
    --saturation_xi 100 \
    --platform_carbon_weight 1.0 \
    --lyapunov_nu 1.0 \
    --min_participation_rate 0.05 \
    --fptas_epsilon 0.1 \
    --fptas_additive_tolerance 10 \
    --carbon_utility_scale 0.005 \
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
    --experiment_name s2_main_extended_utility_safe_v4_seed1234_r80 \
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
python -m pytest tests/test_dynamic_client_selection.py -q -p no:cacheprovider --basetemp /tmp/dicfl_selection_path
```

## 8. S4 选择规则对照

```bash
cd "$PROJECT_DIR"
for rule in fptas rank probability; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --selection_rule "$rule" \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s4_selection_${rule}" \
        --skip_analysis \
        -- \
        --average_budget 100
done
```

`rank` 和 `probability` 是低复杂度对照，不继承 FPTAS 近似保证。为保证后续实验口径一致，命令仍显式传入平台效用门参数；若当前实现只对 FPTAS 系列执行精确门控，则 `rank` 与 `probability` 只能作为非主机制诊断对照，不能作为 Utility-Safe DICFL 的理论证据。

FPTAS 与平台效用门单元验证：

```bash
cd "$PROJECT_DIR"
python -m pytest tests/test_dynamic_client_selection.py::test_cardinality_knapsack_fptas_respects_constraints_and_bound -q -p no:cacheprovider --basetemp /tmp/dicfl_fptas_bound
python -m pytest tests/test_dynamic_client_selection.py::test_adaptive_epsilon_imposes_uniform_additive_error_target -q -p no:cacheprovider --basetemp /tmp/dicfl_adaptive_epsilon
```

## 9. S5 资格条件参与公平

当前机制不包含公平支付项，`incentive_gamma` 仅为兼容参数并固定为零。下列实验只改变最低资格条件参与率：

```bash
cd "$PROJECT_DIR"
cases=(
  "none 0"
  "r002 0.02"
  "r005 0.05"
  "r010 0.10"
)

for item in "${cases[@]}"; do
    read -r name rate <<< "$item"
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --incentive_gamma 0.0 \
        --min_participation_rate "$rate" \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s5_fairness_${name}" \
        --skip_analysis \
        -- \
        --average_budget 100
done
```

分析时以 `eligibility_conditioned_rate` 为主要公平指标，并同步核验 `eligible`、`eligible_clients` 与 `eligibility_count`。`availability_conditioned_rate` 只保留为旧口径诊断，不能把 IR、支付/预算不可行或未通过效用安全准入的轮次记为机制拒绝。

## 10. S6 组件消融

```bash
cd "$PROJECT_DIR"
for ablation in none no_carbon_penalty no_data_reward no_individual_rationality no_fairness fixed_model_size fixed_carbon; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s6_ablation_${ablation}" \
        --skip_analysis \
        -- \
        --ablation "$ablation" \
        --average_budget 100
done
```

其中 `no_fairness` 在论文中报告为 `DICFL w/o fairness`，其含义仅为移除资格条件参与队列，支付函数保持不变。

## 11. S7 参数灵敏度

### 11.1 碳惩罚系数 beta

```bash
cd "$PROJECT_DIR"
for beta in 0.0 0.1 0.3 0.5 0.8; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --incentive_beta "$beta" \
        --platform_carbon_weight 1.0 \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --carbon_utility_scale 0.005 \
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
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --incentive_alpha "$alpha" \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
        --cost_mode uniform \
        --availability_mode uniform \
        --experiment_name "s7_alpha_${alpha}" \
        --skip_analysis
done
```

### 11.3 最低资格条件参与率

`incentive_gamma` 固定为零，仅考察 `r_min`：

```bash
cd "$PROJECT_DIR"
for rate in 0.0 0.02 0.05 0.1; do
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --incentive_gamma 0.0 \
        --min_participation_rate "$rate" \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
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
    total=$((budget * 80))
    python ./run_incentive_benchmark_suite.py \
        --datasets "emnist,cifar10" \
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --round_budget "$budget" \
        --total_budget "$total" \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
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
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --fptas_epsilon "$epsilon" \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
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
        --seeds "1234" \
        --mechanisms "Fair-Incentive-FedGreen" \
        --n_rounds 80 \
        --device cuda \
        --carbon_mode "$mode" \
        --selection_rule fptas \
        --utility_guard exact_prune \
        --min_round_platform_utility 0 \
        --platform_value_max 500 \
        --saturation_xi 100 \
        --platform_carbon_weight 1.0 \
        --carbon_utility_scale 0.005 \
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
nohup bash scripts/autodl_s2_main_core.sh > server_logs/s2_main_core_utility_safe_v4_seed1234_r80.log 2>&1 &
echo $! > server_logs/s2_main_core_utility_safe_v4_seed1234_r80.pid
tail -f server_logs/s2_main_core_utility_safe_v4_seed1234_r80.log
```


## 2026-09-07 理论与本地结算审计更新

本次保留固定支付和 Utility-Safe 主机制，当前期限为80轮、seed 1234，总预算8000；不增加外层定价搜索。理论保证与字段映射见 [THEORY_CODE_ALIGNMENT.md](THEORY_CODE_ALIGNMENT.md)。下载后先依据每个运行的 `artifact_manifest.csv` 核对文件大小和 SHA-256；部分客户端 CSV 不得被用于全周期支付补齐。

从 DIFG 目录运行 `python scripts/analyze_s2_theory_aligned_single_seed.py --package <完整结果包路径> --output_dir <新分析目录> --seed 1234 --payment_source client` 执行严格审计。客户端文件暂时不完整时，可显式使用 `--payment_source round`，但必须保留完整且通过清单校验的轮级日志、配置和汇总；该模式仅给出事后结算，不执行客户端资格审计。应从服务器恢复原始客户端明细后再形成完整参与公平或IR证据，不修改原始清单来使损坏文件通过检查。


## 最新原稿符号核验

符号与公式以[用户原稿微调版](<../写作/哈尔滨商业大学 郝峻翊 面向边缘设备网络碳减排目标的联邦学习激励机制研究 (2).docx>)为准，映射见[THEORY_CODE_ALIGNMENT.md](THEORY_CODE_ALIGNMENT.md)。上传时包含incentive.py、aggregator.py、run_experiment.py、experiment_artifacts.py和utility_accounting.py的本轮修改及相应测试。

命令仍传incentive_beta=0.5、platform_carbon_weight=1、carbon_utility_scale=0.005；不要把论文物理碳单位下的β=0.0025、μ=0.005再次直接传入这两个CLI参数，否则会重复换算。新run_config.json应记录paper_alignment，客户端CSV应包含theta_i、a_i、F_i、H_i。现有g_i是theta_i的兼容别名。fptas_additive_tolerance=10不是论文c_app=10。

按上述严格客户端分析命令，除原有支付完整性审计外，还会核验原稿符号恒等式和主机制的响应；轮级模式不能执行这一附加候选审计。正式训练仍为seed 1234、80轮，未增加训练任务。
