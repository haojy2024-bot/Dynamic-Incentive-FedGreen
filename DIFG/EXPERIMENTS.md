# DICFL 实验手册

> 当前执行协议：正式训练仅seed 1234，固定80个调度轮次（包含空轮）。S2核心为2数据集×1种子×5方法，共10次运行。每轮预算100、总预算8000、平均预算100；收益参数500/100、碳尺度0.005、纯FPTAS与exact_prune保持一致。2轮冒烟和25轮预检查仅为可选诊断，不由主脚本自动启动。历史100轮结果不改写为80轮结果，需运行新协议后再更新论文数值。数据生成命令中的12345是既有划分种子，保留以避免改变数据分区；训练随机种子只有1234。当前不进行跨种子显著性推断，不要求另跑100轮稳健性实验。


本手册用于将论文当前版本中的系统模型、动态绿色支付、客户端最优训练强度响应、动态客户端选择以及长期预算与参与公平机制，转化为可复现、可检验的实验流程。理论与符号以用户原稿微调后的 [最新版论文](<../写作/哈尔滨商业大学 郝峻翊 面向边缘设备网络碳减排目标的联邦学习激励机制研究 (2).docx>) 为准；所有正式实验均从 `DIFG` 目录启动：

若实验在 AutoDL 或其他 Linux 远程服务器上运行，直接使用 [EXPERIMENTS_AUTODL.md](EXPERIMENTS_AUTODL.md) 中的 Bash 命令；本手册中的 PowerShell 命令仅作为 Windows 本地参考。

```powershell
Set-Location C:\Users\Hao\Documents\Codex\Dynamic-Incentive-FedGreen\DIFG
```

本手册区分三类证据：理论结构验证、每轮选择算法验证和端到端联邦学习验证。三类证据不能相互替代。尤其是，FPTAS 的近似保证只针对给定轮次、给定候选响应和同一可行域内的线性化 K-item 背包子问题，不代表第二章定义的多轮动态问题的离线全局最优性。

## 1. 从论文机制反推实验问题

论文的决策闭环为：平台预先确定支付参数，客户端形成被选条件下的最优训练强度响应，平台构造个体理性且预算可行的候选集，依据漂移加惩罚价值求解每轮客户端集合，随后更新累计贡献、累计支付和虚拟队列。实验必须逐环节回答以下问题。

| 研究问题 | 对应论文结构 | 核心比较 | 必须报告的证据 |
| --- | --- | --- | --- |
| RQ1：DICFL 是否改善模型性能与物理碳排放之间的权衡 | 第二章平台目标与第三章选择机制 | 四个外部基线与一个本文方法 | 固定轮数精度、总物理碳排放、精度目标达成率、达到目标所需碳排放、Pareto 图 |
| RQ2：支付规则是否形成可解释的客户端响应与个体理性闭环 | 第三章条件响应与安全资格集合 | 完整机制与去数据奖励、去碳惩罚、去个体理性版本 | 候选训练强度、候选支付、候选效用、IR 通过率、选择率和分组结果 |
| RQ3：主选择算法的最优性来源是否得到经验支持 | 第三章固定候选集近似选择 | 精确线性背包、FPTAS、收益密度排序、概率选择 | 线性目标最优差距、精确非线性单轮目标差距、可行率、运行时间、单轮求解器近似界误差界核验 |
| RQ4：预算和资格条件参与队列是否产生预期的长期行为 | 第三章资格条件参与调节 | 固定精度与自适应精度、不同预算节奏、不同最低参与率 | 预算队列、客户端参与队列、资格条件选择率缺口、时间平均支付、队列终值与训练长度之比 |
| RQ5：公平选择约束的收益与代价是什么 | 资格条件参与队列 | 无参与公平与不同最低资格条件参与率 | 参与 Gini、最低资格条件选择率、组别覆盖、总碳、总支付、精度和平台效用 |
| RQ6：结论是否对机制参数和异构环境稳健 | 第四章实验局限与后续验证 | 参数灵敏度与异构性压力测试 | 单种子配对差异与失效边界；跨种子区间暂缓 |

实验不得把“DICFL 在某个指标上必须优于所有基线”写成验收条件。正式验收首先检查运行完整性、约束可行性和统计协议是否满足，然后如实报告性能方向和不确定性。

## 2. 理论主张与实验边界

1. 客户端响应实验检验给定支付参数和被选条件下的最优响应结构，不检验客户端是否真实报告私有类型，也不证明策略相容性。
2. FPTAS 实验检验固定候选集线性化背包子问题的近似求解质量，不据此声称多轮联邦训练获得全局近似最优解。
3. 长期队列实验只有在状态有界、严格可行策略存在且单轮求解误差具有统一上界时，才能作为长期队列性质的经验一致性证据。有限轮次中的低队列值不是渐近证明。
4. 代码中的 `carbon_mode=periodic`、碳强度组、成本组和可用率均为可复现模拟配置。除非替换为有来源的时空碳强度数据，不得写成真实地区电网测量。
5. `carbon_utility_scale` 只负责把物理碳记录映射到平台效用尺度。论文的减排结论必须以未缩放的 `total_carbon`、`computation_carbon` 和 `communication_carbon` 为依据。

## 3. 正式实验的共同协议

根据当前算力约束，所有正式训练实验固定使用seed 1234和80个调度轮次，包含空轮。同一数据集的所有方法使用相同期限和训练参数。80轮是预先确定的资源约束，不等于已证明收敛；未达到精度目标时如实报告，不自动延长训练。

| 类别 | 正式设置 |
| --- | --- |
| 核心数据集 | `emnist,cifar10` |
| 扩展数据集 | `cifar100,femnist` |
| 正式随机种子 | `1234` |
| 诊断种子 | `1234`；与正式运行不独立，不并入正式统计 |
| 调度轮数 | 固定 `80`，包含效用空轮 |
| 本地训练 | `local_steps=1`，`bz=64` |
| 优化器 | `sgd`，初始学习率 `0.05`，`multi_step` 调度，`lr_schedule_clock=global_round` |
| 客户端采样率 | `0.1` |
| 训练强度区间 | `p_min=0.2`，`p_max=1.0` |
| 支付参数 | `t_0=0`，`alpha=1.0`，`beta=0.5`；主协议 `F_i=H_i=0` |
| 平台参数 | `V_max=500`，`xi=100`，`mu=1.0`，`nu=1.0`，`carbon_utility_scale=0.005` |
| 预算 | 单轮硬预算 `100`，总预算 `8000`，平均预算节奏 `b=100` |
| 公平目标 | IR 与支付/预算可行的资格条件下最低选择率 `0.05` |
| 主选择算法 | 自适应 FPTAS，`fptas_epsilon=0.1`为ε_a的配置上限，`fptas_additive_tolerance=10`仅用于收紧运行精度，不直接等于论文c_app；启用 `utility_guard=exact_prune` 与 `min_round_platform_utility=0` |
| 动态环境 | `carbon_mode=periodic`，成本和可用性异构 |
| 最大客户端数 | `200`，实际数量由数据任务数进一步限制 |

当前支付严格采用未截断形式 `T0 + alpha*d_i*p_i - beta*C_i(p_i)`；客户端效用再扣除可选固定参与成本 `F_i` 和隐私/机会成本 `H_i`。`--incentive_gamma` 仅为旧命令兼容参数，当前实现忽略该值，正式实验固定为 `0.0`，不得再解释为公平支付系数。论文中的数据异构参数必须记为 \(\alpha_{\mathrm{Dir}}\)，避免与支付函数的数据贡献系数 \(\alpha\) 混淆。

支付参数必须满足论文和代码共同要求 `0 <= beta < mu`。因此，当 `mu=1.0` 时，论文第5章原拟使用的 `beta=1.0` 和 `beta=2.0` 不可作为合法设置。正式灵敏度实验采用 `beta/mu` 的相对刻度，并保持 `mu=1.0`。

## 4. 环境、测试与数据门禁

### 4.1 环境检查

```powershell
python --version
python -c "import torch, numpy, pandas, matplotlib; from torch.utils.tensorboard import SummaryWriter; print('torch=', torch.__version__); print('cuda=', torch.cuda.is_available())"
python -m pytest tests -q -p no:cacheprovider
```

正式 CUDA 实验要求 `cuda=True`。如果只进行流程检查，可使用 CPU，但 CPU 与 CUDA 运行不得混入同一正式结果表。

### 4.2 数据任务检查

```powershell
$datasets = @("emnist", "cifar10", "cifar100", "femnist")
foreach ($dataset in $datasets) {
    $path = Join-Path ".\data\$dataset\all_data\train" ""
    $count = (Get-ChildItem -LiteralPath $path -Directory -ErrorAction SilentlyContinue | Measure-Object).Count
    Write-Output "$dataset`t$count train tasks"
}
```

任何数据集的任务数为零时，不得启动包含该数据集的批量实验。FEMNIST 若尚未生成，在 Git Bash 或 WSL 中执行：

```bash
cd /c/Users/Hao/Documents/Codex/Dynamic-Incentive-FedGreen/DIFG/data/femnist
bash preprocess.sh
python generate_data.py --s_frac 1.0 --tr_frac 0.8 --train_tasks_frac 1.0 --seed 12345
```

每个正式运行会把数据集指纹、客户端划分摘要和动态配置种子写入 `data_artifacts/`。只有数据指纹一致的运行才能进入同一比较表。

### 4.3 数据与设备异构性的设计要求

论文需要区分数据异构、碳强度、私人成本、可用性和通信条件的独立作用。当前代码的 `grouped` 配置按客户端索引同步分配碳组、成本组、可用率和通信速率，因此属于“相关异构压力场景”，不能单独支持某一因素的因果解释。

正式论文应包含两个场景：

1. 独立因素主场景：碳组、成本组、可用率组和通信组应使用相互独立且近似均衡的随机分配，并由同一随机种子复现。
2. 相关不利压力场景：保留当前 `grouped` 配置，用于检验多种不利条件同时出现时的稳健性。

当前可运行命令可通过 `cost_mode=uniform` 和 `availability_mode=uniform` 降低部分共线性，但通信组仍与碳组按索引关联。在完成独立因素分配接口前，该命令可用于算法联调和完整流程比较，不应被表述为碳强度的纯因果效应。

非独立同分布灵敏度采用 \(\alpha_{\mathrm{Dir}}\in\{0.1,0.5,1.0\}\)。每个取值必须生成独立、只读的数据版本并保存划分指纹，不能在同一 `all_data` 目录中反复覆盖后混合分析。当前训练入口尚未提供按运行选择数据版本的参数，因此该实验属于正式投稿前的实现门禁。

## 5. S0：最小流程检查

先打印完整命令矩阵，不启动训练：

```powershell
python .\run_incentive_benchmark_suite.py `
    --datasets emnist `
    --seeds 1234 `
    --mechanisms "Fair-Incentive-FedGreen" `
    --n_rounds 2 `
    --device cpu `
    --sampling_rate 0.2 `
    --max_clients 20 `
    --round_budget 100 `
    --total_budget 200 `
    --selection_rule fptas `
    --utility_guard exact_prune `
    --min_round_platform_utility 0 `
    --platform_value_max 500 `
    --saturation_xi 100 `
    --platform_carbon_weight 1.0 `
    --carbon_utility_scale 0.005 `
    --experiment_name s0_smoke_dryrun `
    --dry_run `
    --skip_analysis `
    -- `
    --local_steps 1 `
    --p_min 0.2 `
    --p_max 1.0 `
    --payment_base 0 `
    --average_budget 100
```

确认命令正确后删除 `--dry_run --skip_analysis`，将实验名改为 `s0_smoke_emnist` 并运行。该阶段只检查以下事项：

1. 单个 DICFL 任务完成，`manifest.json` 的状态为 `completed`。
2. 每个运行目录均包含三张规范 CSV、配置、环境、状态和哈希清单。
3. 严格分析生成 `completeness_report.csv`，且没有缺失或重复任务。
4. `global_rounds.csv` 和 `client_rounds.csv` 的轮数、客户端数和选择记录可相互核对。
5. `data_artifacts/dataset_manifest.json`、`global_rounds.csv` 和 `summary.csv` 中的 `evaluation_protocol` 一致。若存在独立测试客户端，协议为 `independent_test_clients`；否则仅当所有训练客户端都包含非空本地留出测试集时，协议为 `train_client_holdout`。两种测试来源均不可用时，程序必须在训练前失败。

S0 结果不得进入论文表格或图形。

Oort 和 CAFE 完成同口径接入后，应再对正式五方法矩阵进行一次批量入口检查：

```powershell
python .\run_incentive_benchmark_suite.py `
    --datasets emnist `
    --seeds 1234 `
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" `
    --n_rounds 2 `
    --device cpu `
    --sampling_rate 0.2 `
    --max_clients 20 `
    --round_budget 100 `
    --total_budget 200 `
    --selection_rule fptas `
    --utility_guard exact_prune `
    --min_round_platform_utility 0 `
    --platform_value_max 500 `
    --saturation_xi 100 `
    --platform_carbon_weight 1.0 `
    --carbon_utility_scale 0.005 `
    --oort_exploration_rate 0.2 `
    --oort_system_penalty 2.0 `
    --oort_pacer_step 0.1 `
    --oort_pacer_window 5 `
    --cafe_utility_weight 1.0 `
    --cafe_carbon_budget_ratio 0.7 `
    --cafe_initial_queue 0.1 `
    --experiment_name s0_five_method_matrix_dryrun `
    --dry_run `
    --skip_analysis `
    -- `
    --local_steps 1 `
    --p_min 0.2 `
    --p_max 1.0 `
    --payment_base 0 `
    --average_budget 100
```

该命令只检查任务矩阵是否完整生成。随后删除 `--dry_run --skip_analysis`，将实验名改为 `s0_five_method_matrix_smoke`，完成五种方法各两轮的真实流程检查。五个任务全部完成并通过结果模式核对后，方可启动S2。

## 6. S1：收敛与任务难度预实验

预实验只使用不含支付机制的参考方法，以避免按照拟议方法的结果调参。收敛参数冻结阶段使用当前已经同口径实现的 `FedAvg-Random` 和 `FedGreen`，种子固定为 `1234`：

```powershell
python .\run_incentive_benchmark_suite.py `
    --datasets "emnist,cifar10" `
    --seeds 1234 `
    --mechanisms "FedAvg-Random,FedGreen" `
    --n_rounds 80 `
    --n_learners 1 `
    --bz 64 `
    --lr 0.05 `
    --lr_scheduler multi_step `
    --device cuda `
    --optimizer sgd `
    --sampling_rate 0.1 `
    --max_clients 200 `
    --carbon_mode periodic `
    --cost_mode uniform `
    --availability_mode uniform `
    --experiment_name s1_convergence_seed1234
```

使用准确率与逐轮损失描述80轮末的训练状态；不把单种子曲线平台期解释为充分收敛。诊断与正式包分开保存，不将同种子重复作为独立样本。

目标准确率也应在该阶段预先确定。每个数据集单独确定一个可达到且具有区分度的阈值，并在正式运行前记录。批量入口的 `--target_accuracy` 对整个包只接受一个数值，因此不同数据集的目标不同，必须拆分为按数据集运行的实验包。

## 7. S2：端到端主对比

论文对齐版 DICFL 使用纯 `fptas` 求解当轮漂移加惩罚线性子问题，不再以最低客户端数或最低模型覆盖率强制补齐集合。因此正式主实验固定 `min_selected_clients=0`、`min_model_coverage=0`。模式 2.5 进一步启用 `utility_guard=exact_prune`：公平队列仅在保守平台净价值为正的资格客户端之间排序，FPTAS 集合还要通过精确平台效用检查；若剪枝后仍无盈利非空集合，本轮选择空集。旧 `fptas_stable` 只保留用于复现历史诊断，不进入论文主方法、主表或理论最优性证据。

效用安全机制允许空轮，并将其解释为动态跳过而非永久停止：空轮不更新模型，训练贡献、碳排、支付和平台效用均为零，但下一轮仍更新碳强度与在线状态。25 轮预实验不再强制“无空轮”，而是要求所有空轮具有 `utility_guard_skip_reason`，并验证累计平台效用单调不减。不得通过 Stable 强制补齐掩盖目标函数不选择客户端的问题。

### 7.1 正式比较方法

主结果表只保留四个外部基线，并与一个本文方法 DICFL 进行比较。代码中 `Fair-Incentive-FedGreen` 为 DICFL 的当前实验实现名，论文图表统一显示为 `DICFL`；`Incentive-FedGreen` 不再作为并列本文方法进入主结果表，而作为去除公平机制的消融版本报告。

| 类型 | 机制 | 实验作用 |
| --- | --- | --- |
| 外部基线 | `FedAvg-Random` | 随机客户端选择和固定完整模型训练，给出基础参考 |
| 外部基线 | `Oort` | 代表数据效用与系统能力导向的客户端选择 |
| 外部基线 | `FedGreen` | 代表碳感知训练强度或模型规模适配，不包含支付机制 |
| 外部基线 | `CAFE` | 代表碳预算约束下的动态组合选择 |
| 本文方法 | `DICFL`（代码名：`Fair-Incentive-FedGreen`） | 动态绿色支付、客户端训练强度响应、个体理性、预算约束、FPTAS 选择与资格条件参与队列 |

`FjORD`、`LowCarbon-First`、`DataValue-First` 和 `CarbonAware-Selection` 不进入正式主结果表。其中，`FjORD` 可用于检验动态模型规模的独立作用，其余三种方法可作为机制诊断或消融参考。它们的结果不得被表述为四个外部基线的一部分。

Oort 和 CAFE 作为选择策略接入当前统一实验管线，而不是复制原论文报告值。五种正式比较方法共享数据划分、候选客户端可用状态、每轮容量、训练轮数、本地优化器、模型骨干、物理碳核算边界和结果模式。Oort 不使用支付和公平队列，依据历史训练损失、预计执行时长、时效不确定性与探索比例选择客户端；CAFE 不使用客户端支付，采用客户端标签分布签名近似原方法的探测梯度代表性，并在容量约束下贪心求解代表性效用与碳赤字队列之间的权衡。因此，二者分别在结果元数据中标记为 `oort_adapted_common_client_environment` 和 `cafe_adapted_cardinality_greedy`。论文表格应写为“Oort (adapted)”和“CAFE (adapted)”，不得声称完整复现原系统。`Fair-Incentive-FedGreen` 在结果汇总阶段应重命名为 `DICFL`，但原始 CSV 中保留代码机制名以保证可复现追溯。

正式主实验开始前，先运行以下轻量基线检查；只有输出 `baseline gate: ready` 且退出码为零时，才可执行第7.2节命令：

```powershell
python -c "from incentive import INCENTIVE_MECHANISMS; required={'FedAvg-Random','Oort','FedGreen','CAFE','Fair-Incentive-FedGreen'}; missing=sorted(required-INCENTIVE_MECHANISMS); print('baseline gate: ready' if not missing else 'baseline gate: missing ' + ','.join(missing)); raise SystemExit(1 if missing else 0)"
```

Oort 和 CAFE 还必须分别完成单元测试，验证其选择结果只包含在线客户端、不超过每轮容量，且其物理碳记录与本文方法使用同一计算和通信边界。支付字段对无支付基线统一记为零，`payment_applicable=0`用于区分“无支付”与“支付恰好为零”。CAFE的`cafe_effective_carbon_budget`记录未缩放物理碳预算，`cafe_effective_carbon_cost_budget`记录进入队列目标的缩放成本预算，二者不得混用。

### 7.2 核心数据集主实验

通过第7.1节门禁后，以下命令产生 `2 datasets x 1 seed x 5 methods = 10` 个运行，其中四个为外部基线，一个为本文方法 DICFL：

当前执行入口分为两类：`scripts/autodl_s2_main_core_dicfl_utility_safe_v4.sh` 复用主脚本参数，直接生成仅 DICFL 的 2 个80轮模式 2.5运行，不自动附加预实验；该包不能与旧四基线拼成同版本主表。`scripts/autodl_s2_main_core.sh` 是五方法同版本主实验入口，当前版本已移除脚本内置门禁，执行后直接启动正式主实验。两者均采用 Utility-Safe FPTAS；前者适合先验证 DICFL，后者用于投稿主比较。若需要门禁，应在运行主实验前手动执行测试和 `scripts/validate_dicfl_theory_aligned_gate.py`。

AutoDL/Linux 上的 S2 五方法主实验最简运行指令为：

```bash
bash scripts/autodl_s2_main_core.sh
```

长时间正式运行时，建议使用 `EXPERIMENTS_AUTODL.md` 中的 `nohup` 或 `tmux` 后台方式，避免网页终端断开导致任务中断。

```powershell
python .\run_incentive_benchmark_suite.py `
    --datasets "emnist,cifar10" `
    --seeds "1234" `
    --mechanisms "FedAvg-Random,Oort,FedGreen,CAFE,Fair-Incentive-FedGreen" `
    --n_rounds 80 `
    --n_learners 1 `
    --bz 64 `
    --lr 0.05 `
    --lr_scheduler multi_step `
    --lr_schedule_clock global_round `
    --log_freq 1 `
    --device cuda `
    --offload_client_models `
    --optimizer sgd `
    --sampling_rate 0.1 `
    --incentive_alpha 1.0 `
    --incentive_beta 0.5 `
    --incentive_gamma 0.0 `
    --fixed_participation_cost 0 `
    --privacy_opportunity_cost 0 `
    --round_budget 100 `
    --total_budget 8000 `
    --carbon_mode periodic `
    --cost_mode uniform `
    --availability_mode uniform `
    --selection_rule fptas `
    --min_selected_clients 0 `
    --min_model_coverage 0 `
    --utility_guard exact_prune `
    --min_round_platform_utility 0 `
    --platform_value_max 500 `
    --saturation_xi 100 `
    --platform_carbon_weight 1.0 `
    --lyapunov_nu 1.0 `
    --min_participation_rate 0.05 `
    --fptas_epsilon 0.1 `
    --fptas_additive_tolerance 10 `
    --carbon_utility_scale 0.005 `
    --oort_exploration_rate 0.2 `
    --oort_system_penalty 2.0 `
    --oort_preferred_duration -1 `
    --oort_pacer_step 0.1 `
    --oort_pacer_window 5 `
    --oort_duration_ema 0.5 `
    --cafe_utility_weight 1.0 `
    --cafe_carbon_budget_ratio 0.7 `
    --cafe_initial_queue 0.1 `
    --max_clients 100 `
    --results_root experiment_results `
    --experiment_name s2_main_core_utility_safe_v4_seed1234_r80 `
    --skip_analysis `
    -- `
    --local_steps 1 `
    --p_min 0.2 `
    --p_max 1.0 `
    --payment_base 0 `
    --average_budget 100 `
    --model_size 8 `
    --upload_rate 41 `
    --download_rate 10
```

### 7.3 扩展数据集

在核心数据集协议冻结后，将 `--datasets` 改为 `"cifar100,femnist"`，将实验名改为 `s2_main_extended_utility_safe_v4_seed1234_r80`。扩展实验继续使用 seed 1234、四个外部基线和一个本文方法，共 10 个运行。扩展实验属于可选计算任务，当前同样固定80轮；若训练不足，应报告局限，不自动增加轮数。

## 8. S3：客户端响应、支付与个体理性

该部分验证条件最优响应及其与安全资格集合的闭环，不以最终测试精度作为唯一证据。

### 8.1 结构性单元验证

```powershell
python -m pytest tests\test_incentive_mechanism.py -q -p no:cacheprovider
python -m pytest tests\test_dynamic_client_selection.py -q -p no:cacheprovider
```

结构性检验应覆盖以下关系：在其他变量固定且未触及截断边界时，\(p_i^*\) 随 \(d_i\) 增加，随动态碳成本系数和私人成本增加而下降；候选碳排放随 \([p_i^*]^2\) 缩放；满足 IR 的候选客户端才进入主问题，`no_individual_rationality` 仅作为不可行行为反事实。平台效用门必须同步验证：`utility_safe_eligible` 为真才可进入 FPTAS 安全集合，公平队列不能绕过安全准入；当前求解集合沿删除路径无法通过精确效用门时选择空集；无安全候选也直接导致空集，但不据此断言所有子集均不盈利，且空轮贡献、碳排、支付与平台效用均为零。

### 8.2 端到端候选记录

正式分析使用 `client_rounds.csv` 中所有 `available=1` 且 `p_i` 非空的候选记录，而不只使用最终被选客户端。至少报告：

1. \(d_i\)、动态碳系数、私人成本与 \(p_i\) 的受控网格或偏依赖图。
2. 处于 `p_min`、内部解和 `p_max` 三个区域的候选比例。
3. 候选支付、候选效用和 IR 通过率，按低、中、高碳组分层。
4. 被选与未被选候选在数据价值、碳成本、支付和漂移价值上的分布。

当前分析脚本生成的 `property_correlations.csv` 基于被选客户端，可能受到选择条件影响，只能作为描述性结果，不能单独证明条件最优响应的结构单调性。

## 9. S4：单轮求解器近似界与每轮选择最优性实验

这是支撑“具有近似保证的动态客户端选择”这一论文表述的必要实验，不能由端到端精度对比替代。

### 9.1 精确比较设计

从真实运行的候选状态中抽取小规模轮次，令候选客户端数 \(N_t\in\{10,15,20,30\}\)，每种规模至少抽取 100 个状态，并比较：

1. 固定候选集线性化背包子问题的精确整数规划或精确动态规划解。
2. 固定精度 FPTAS，\(\bar\epsilon_a\in\{0.05,0.1,0.2\}\)。
3. 自适应精度 FPTAS。
4. 收益密度排序 `rank`。
5. 概率选择 `probability`。

对候选规模允许穷举的状态，再计算平台增量收益对应的精确非线性单轮目标最优解。每个状态记录：

\[
\operatorname{Gap}_{\mathrm{lin}}
=\frac{\mathrm{OPT}_{\mathrm{lin}}-\mathrm{ALG}_{\mathrm{lin}}}
{\max(|\mathrm{OPT}_{\mathrm{lin}}|,10^{-12})},
\]

\[
\operatorname{Gap}_{\mathrm{exact}}
=\frac{\mathrm{OPT}_{\mathrm{exact}}-\Psi_t(\mathcal A_t^{\mathrm{alg}})}
{\max(|\mathrm{OPT}_{\mathrm{exact}}|,10^{-12})}.
\]

同时逐状态检查单轮求解器近似界给出的加性误差界，并报告预算可行率、基数可行率、运行时间中位数、95%分位数和峰值内存。若精确求解在较大规模超时，应如实报告超时比例，不得将超时状态从精度统计中静默删除。

### 9.2 当前可运行的最小验证

```powershell
python -m pytest tests\test_dynamic_client_selection.py::test_cardinality_knapsack_fptas_respects_constraints_and_bound -q -p no:cacheprovider
python -m pytest tests\test_dynamic_client_selection.py::test_adaptive_epsilon_imposes_uniform_additive_error_target -q -p no:cacheprovider
```

当前仓库尚无从真实候选状态调用精确整数规划并输出运行时间与两类最优差距的独立脚本。在该脚本补齐前，只能报告理论推导和小型单元测试，不能声称已经对真实轮次验证了经验最优差距。

### 9.3 端到端选择规则对比

```powershell
$rules = @("fptas", "rank", "probability")
foreach ($rule in $rules) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --selection_rule $rule `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s4_selection_${rule}" `
        -- `
        --average_budget 100
}
```

`rank` 和 `probability` 是低复杂度对照，不继承 FPTAS 近似保证。为保证后续实验口径一致，命令仍显式传入平台效用门参数；若当前实现只对 FPTAS 系列执行精确门控，则 `rank` 与 `probability` 只能作为非主机制诊断对照，不能作为 Utility-Safe DICFL 的理论证据。端到端结果只说明不同选择规则对训练结果的影响，不能替代前述逐状态最优差距实验。

## 10. S5：预算、公平与长期队列性质的长期行为

### 10.1 资格条件参与公平

当前机制只通过参与虚拟队列实施公平选择，不再通过支付项补偿历史低参与客户端。实验以最低资格条件参与率为单一处理因素：

| 条件 | `incentive_gamma` | `min_participation_rate` | 含义 |
| --- | ---: | ---: | --- |
| 无参与公平 | 0 | 0 | 不启用参与队列修正 |
| 低公平目标 | 0 | 0.02 | 资格条件最低选择率为 0.02 |
| 主公平目标 | 0 | 0.05 | 资格条件最低选择率为 0.05 |
| 高公平目标 | 0 | 0.10 | 资格条件最低选择率为 0.10 |

```powershell
$cases = @(
    @{Name="none"; Rate=0.0},
    @{Name="r002"; Rate=0.02},
    @{Name="r005"; Rate=0.05},
    @{Name="r010"; Rate=0.10}
)
foreach ($case in $cases) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --incentive_gamma 0.0 `
        --min_participation_rate $case.Rate `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s5_fairness_$($case.Name)" `
        -- `
        --average_budget 100
}
```

公平性的主要分母必须是客户端当轮已经在线、满足 IR、支付与预算可行且通过效用安全准入的资格轮次。离线、IR 不可行、支付/预算不可行或未通过效用安全准入的轮次不得被记为机制拒绝；`availability_conditioned_rate` 仅作为旧口径诊断。至少报告参与 Gini、最低资格条件选择率、资格客户端数、各碳组平均选择率、从未被选客户端比例、总支付、总碳和最终精度。

### 10.2 长期队列实验

本轮算力方案仅运行80轮，长期队列验证暂缓。以下长时域讨论仅说明理论上仍缺少的证据，不属于本次执行清单，也不会由当前脚本启动。80轮队列轨迹只作描述性诊断。

对 \(\nu\in\{0.1,1,10\}\)、\(r^{\min}\in\{0.02,0.05,0.1\}\) 和平均预算节奏 \(b\in\{50,75,100\}\) 进行分组实验。每组报告：

1. \(Z(L)/L\) 与每个 \(Y_i(L)/L\) 随训练长度的变化。
2. 时间平均支付相对 \(b\) 的偏差。
3. 每个客户端的资格条件选择率相对 \(r_i^{\min}\) 的缺口。
4. 预算队列和参与队列的时间平均值、最大值和末值。
5. 精度、碳排放和公平性随 \(\nu\) 的权衡。

对于长度为 \(L\) 的长期轨迹，必须同步设置 `total_budget >= L * average_budget`，并保证 `round_budget >= average_budget`。例如，`L=10000` 且 `b=75` 时，总预算至少设为 `750000`。若仍沿用 80 轮主实验的总预算 `8000`，后期预算耗尽将破坏长期队列性质所分析的固定预算节奏条件。

在运行前必须验证经验可行性条件。至少检查 \(\sum_i r_i^{\min}\bar q_i\leq M\)，其中 \(\bar q_i\) 是客户端成为资格候选的经验频率；并确认 IR 与支付/预算过滤后仍存在带严格余量的可行参与策略。若该条件不成立，队列增长是设置不可行的信号，不能归因于算法失败，也不能用于支持长期队列性质。

当前仓库记录了全部队列字段，但尚无独立的长时域机制模拟器和严格可行域诊断脚本。完成这两项实现后，才可把长期轨迹作为长期队列性质的经验佐证。

## 11. S6：组件消融

完整消融以 DICFL（代码名：`Fair-Incentive-FedGreen`）为参照，核心数据集上共计 `2 datasets x 1 seed x 7 variants = 14` 个运行。`no_fairness` 对应论文表述中的 `DICFL w/o fairness`，用于替代原先作为主方法并列出现的 `Incentive-FedGreen`。

```powershell
$ablations = @(
    "none",
    "no_carbon_penalty",
    "no_data_reward",
    "no_individual_rationality",
    "no_fairness",
    "fixed_model_size",
    "fixed_carbon"
)
foreach ($ablation in $ablations) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --cost_mode uniform `
        --availability_mode uniform `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --experiment_name "s6_ablation_${ablation}" `
        -- `
        --ablation $ablation `
        --average_budget 100
}
```

各消融的解释边界如下：

| 消融 | 主要回答的问题 | 不应作出的解释 |
| --- | --- | --- |
| `no_carbon_penalty` | 直接碳激励通道是否必要 | 不能等同于完全无碳核算 |
| `no_data_reward` | 数据价值通道是否防止纯低碳偏置 | 不能说明数据价值估计本身准确 |
| `no_individual_rationality` | 强制负效用参与对结果有何影响 | 该版本不是经济可行机制 |
| `no_fairness`（论文名：`DICFL w/o fairness`） | 移除资格条件参与队列的作用 | 支付函数保持不变，不能解释为去除支付激励 |
| `fixed_model_size` | 动态训练强度或模型规模适配是否必要 | 仍可能保留动态客户端选择 |
| `fixed_carbon` | 轮次级碳变化信息是否必要 | 客户端之间的基础碳组差异仍可能存在 |

## 12. S7：参数灵敏度与稳健性

灵敏度实验每次只改变一个目标参数，其他参数和随机种子保持不变。先在 `emnist,cifar10` 上运行，只有影响核心结论的参数再扩展至另外两个数据集。

### 12.1 碳惩罚系数

保持 `mu=1.0`，采用 `beta in {0,0.1,0.3,0.5,0.8}`：

```powershell
$betas = @(0.0, 0.1, 0.3, 0.5, 0.8)
foreach ($beta in $betas) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --incentive_beta $beta `
        --platform_carbon_weight 1.0 `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s7_beta_$beta"
}
```

主要观察总物理碳、精度、候选训练强度、IR 通过率、支付和平台效用。不能只画 `carbon_per_accuracy`，否则可能把低精度方法错误描述为高碳效率。

### 12.2 数据奖励系数

采用 `alpha in {0.1,0.5,1.0,2.0}`，机制固定为 DICFL（代码名：`Fair-Incentive-FedGreen`）。报告精度、数据价值覆盖、训练强度、支付和碳排放。注意该 `alpha` 是支付系数，不是数据划分参数。

```powershell
$alphas = @(0.1, 0.5, 1.0, 2.0)
foreach ($alpha in $alphas) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --incentive_alpha $alpha `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s7_alpha_$alpha"
}
```

### 12.3 最低资格条件参与率

固定 `incentive_gamma=0`，考察 `r_min in {0,0.02,0.05,0.1}`。报告资格条件公平收益相对于碳排放、支付、精度和平台效用变化的配对差异。

```powershell
$rates = @(0.0, 0.02, 0.05, 0.1)
foreach ($rate in $rates) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --incentive_gamma 0.0 `
        --min_participation_rate $rate `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s7_rmin_$rate"
}
```

### 12.4 预算

采用单轮预算 `50,100,150`，总预算同步设为 `round_budget x n_rounds`，平均预算节奏同步设为同一单轮值。不得只改变硬预算而保留不一致的长期预算节奏。

```powershell
$budgets = @(50, 100, 150)
foreach ($budget in $budgets) {
    $total = $budget * 80
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --round_budget $budget `
        --total_budget $total `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s7_budget_$budget" `
        -- `
        --average_budget $budget
}
```

### 12.5 FPTAS 精度

固定精度实验采用 `epsilon in {0.05,0.1,0.2}` 并添加 `--fixed_fptas_epsilon`。自适应精度实验移除该开关，固定 `fptas_additive_tolerance=10`。两者必须分表报告，避免把有限时域复杂度实验与长期队列性质所需的统一加性误差条件混为一谈。

```powershell
$epsilons = @(0.05, 0.1, 0.2)
foreach ($epsilon in $epsilons) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --fptas_epsilon $epsilon `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s7_fixed_fptas_$epsilon" `
        -- `
        --fixed_fptas_epsilon
}
```

### 12.6 动态环境

比较 `carbon_mode=fixed,periodic,uniform`。其中 `fixed` 隔离跨客户端碳组差异，`periodic` 表示带噪周期变化，`uniform` 表示独立随机扰动。再把独立因素主场景与相关不利压力场景分开报告。

```powershell
$modes = @("fixed", "periodic", "uniform")
foreach ($mode in $modes) {
    python .\run_incentive_benchmark_suite.py `
        --datasets "emnist,cifar10" `
        --seeds "1234" `
        --mechanisms "Fair-Incentive-FedGreen" `
        --n_rounds 80 `
        --device cuda `
        --carbon_mode $mode `
        --selection_rule fptas `
        --utility_guard exact_prune `
        --min_round_platform_utility 0 `
        --platform_value_max 500 `
        --saturation_xi 100 `
        --platform_carbon_weight 1.0 `
        --carbon_utility_scale 0.005 `
        --cost_mode uniform `
        --availability_mode uniform `
        --experiment_name "s7_carbon_$mode"
}
```

## 13. 指标定义与论文表格

### 13.1 主指标

固定训练轮数比较时，每个数据集的共同主要指标为：

1. 最终测试准确率 `final_accuracy`。
2. 累计物理碳排放 `total_carbon`。
3. 计算碳与通信碳的分解。
4. 准确率和总碳排放的 Pareto 位置。

固定目标准确率比较时，报告目标达成率、`target_round` 和 `target_carbon`。未达到目标的方法应标记为“未达到”，不得把空值替换为零，也不得只在达到目标的方法之间计算均值。

`carbon_per_accuracy` 仅作为辅助描述指标。它不等于固定精度下的碳效率，也不能替代 `target_carbon`。

`final_accuracy`、逐轮 `accuracy/test_accuracy` 和对应损失必须按结果包记录的 `evaluation_protocol` 解释。`independent_test_clients` 表示在独立测试客户端上评估；`train_client_holdout` 表示在训练客户端各自的本地留出测试集上加权评估。不同评估协议的结果不得直接合并或比较。

Utility-Safe 结果包使用模式版本 2.5，除既有资格状态外，新增保守边际权重、安全净价值、安全资格、门前/门后选择数、精确预测效用、门激活状态与空轮原因。分析器仍兼容既有的 2.1/2.2/2.3/2.4 结果包，但不同模式版本不得合并分析；历史 Stable 2.3 与理论对齐 2.4 包只作为修复和机制诊断证据。2.1 中测试指标为零的历史运行不得据此视为有效精度结果。

### 13.2 激励、福利与公平指标

至少报告总支付、平均客户端效用、平台效用、实验社会福利、预算利用率、IR 通过率、参与 Gini、最低资格条件选择率和从未被选客户端比例。平台效用依赖统一效用尺度，只有 `carbon_utility_scale`、`V_max`、`xi` 和 `mu` 相同的运行才可直接比较。

### 13.3 理论量与输出字段的对应

| 论文量 | 规范输出字段 |
| --- | --- |
| 累计有效训练贡献 \(Q_{FL}(t)\) | `cumulative_contribution` |
| 边际收益权重 | `marginal_weight` |
| 线性化绿色净价值 | `linearized_value` |
| 保守边际收益权重与安全净价值 | `safe_marginal_weight`, `utility_safe_value` |
| 效用安全资格 | `utility_safe_eligible`, `utility_safe_candidates` |
| 精确效用门前/门后结果 | `pre_guard_selected_clients`, `post_guard_selected_clients`, `predicted_exact_utility` |
| 效用门激活与空轮原因 | `utility_guard_activated`, `utility_guard_skip_reason` |
| 资格条件公平短缺 | `fairness_shortfall_clients`, `fairness_shortfall_total`, `fairness_shortfall_reason` |
| 漂移加惩罚价值 \(\Gamma_i(t)\) | `drift_value` |
| 单轮近似精度 | `round_fptas_epsilon` |
| 求解器内部价值缩放步长（不是碳换算系数） | `fptas_kappa` |
| 预算队列 \(Z(t)\) | `budget_queue_before`, `budget_queue_after` |
| 参与队列 \(Y_i(t)\) | `participation_queue_before`, `participation_queue_after` |
| 当轮资格指示与资格客户端数 | `eligible`, `eligible_clients`, `eligibility_count` |
| 资格条件选择率 | `eligibility_conditioned_rate` |
| 可用条件选择率（旧口径诊断） | `availability_conditioned_rate` |
| 候选与实现值 | `candidate_*` 与无前缀实现字段 |

## 14. 统计分析协议

1. 独立重复单位是“数据集、机制、随机种子”对应的一次完整运行。客户端和通信轮次不是独立重复样本。
2. 同一数据集内使用相同随机种子的机制进行配对比较。
3. 当前后续实验固定 seed 1234，因此主文报告单种子结果、机制轨迹与诊断指标，不进行跨种子置信区间或显著性检验。若后续恢复多种子重复，才报告均值、样本标准差、配对均值差和 95% 置信区间，并将效应量和区间估计置于单独的 p 值之前。
4. 当前只报告DICFL与各基线的同种子描述性差异；仅在未来恢复独立多种子重复时，才采用配对推断和多重比较校正。
5. 曲线阴影必须来自随机种子之间的不确定性，不能用通信轮次内波动代替。
6. 主文优先呈现核心数据集和预先指定的主要指标；扩展数据集、完整灵敏度和逐组诊断放入补充材料。
7. 不根据结果方向删除随机种子。运行失败只能依据预先定义的工程原因重跑，并保留失败包和新包的对应记录。

当前正式分析只报告seed 1234的描述性结果，不需要以轮次或客户端代替独立种子构造置信区间。若将来恢复多种子设计，配对置信区间、置换检验和多重比较校正需另行实现。

## 15. 结果包、严格分析与验收

批量运行默认创建不可覆盖的时间戳实验包。每个正式问题使用一个清晰的 `--experiment_name`，不要把主实验、消融和灵敏度写入同一包。

运行结束后定位实验包：

```powershell
Get-ChildItem .\experiment_results -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 10 Name,LastWriteTime
```

批量入口默认自动执行严格分析。需要手动重做分析时：

```powershell
$package = "C:\absolute\path\to\experiment_package"
python .\analyze_incentive_results.py `
    --results_root $package `
    --output_dir (Join-Path $package "_analysis") `
    --require_complete
```

正式实验的硬验收条件为：

1. `manifest.json` 中所有预期任务均为 `completed`，且 `index.csv` 中每个任务恰好对应一个运行。
2. `artifact_manifest.csv` 的必需文件存在且哈希一致。
3. 每轮实际支付不超过有效单轮预算，最终累计支付不超过总预算。
4. 每轮选择客户端数不超过容量，所有被选客户端均在线。
5. 除 `no_individual_rationality` 反事实外，所有被选客户端均满足 IR。
6. 所有物理碳字段非负，计算碳与通信碳之和和总碳记录一致。
7. 同一比较表内的数据指纹、训练参数和异构场景一致，只有目标机制因素不同。
8. 固定精度和自适应精度结果具有明确标签，不混合聚合。

`--require_complete` 当前检查实验包结构、任务状态、模式版本与必需文件完整性。`scripts/validate_dicfl_theory_aligned_gate.py` 已对单个 20–30 轮 DICFL 预实验检查模式 2.5、纯 FPTAS、Utility-Safe 准入、精确效用门、空轮零成本语义、无 Stable 补齐、IR、支付/轮预算、容量与碳守恒；它不接受多运行正式包。正式包的跨运行预算、IR、碳守恒和命题误差界仍需在统计验收脚本中显式检查。

## 16. 失败、重跑与归档规则

1. 实验包为只写一次的原始证据，不手工修改原始 CSV、状态文件或清单。
2. 批量任务中途失败时，保留原包和错误状态。修复后以新的实验名运行失败任务，并在分析记录中说明替代关系。
3. 不把旧输出模式和当前输出模式混合聚合。
4. 论文图表必须能追溯到 `analysis_sources.csv` 中列出的规范 CSV。
5. 发布前归档代码提交号、完整命令、环境、数据指纹、原始包、分析脚本和最终图表数据。

## 17. 正式投稿前的实现门禁

| 优先级 | 当前缺口 | 对论文结论的影响 |
| --- | --- | --- |
| P0 | 独立、均衡的碳组、成本组、可用率组和通信组分配接口 | 不补齐则难以分离碳强度的独立作用 |
| P0 | 真实候选状态上的精确线性与精确非线性选择基准 | 不补齐则单轮求解器近似界只有理论和玩具单元测试支持 |
| P0 | 长时域机制模拟器与严格可行域诊断 | 不补齐则长期队列性质缺少直接经验一致性证据 |
| 暂缓 | 跨种子推断统计 | 当前只保留seed 1234，不输出跨种子置信区间或显著性检验 |
| P0 | Oort 与 CAFE 适配实现的多轮烟雾测试、参数预注册与结果字段验收 | 未完成时不得启动已冻结的四外部基线主表 |
| P1 | 可选择的只读 Dirichlet 数据版本和数据根目录参数 | 不补齐则无法执行论文计划中的数据异构灵敏度 |
| P1 | 候选级偏依赖与截断区间分析 | 不补齐时条件最优响应的端到端解释主要依赖结构测试 |
| P2 | 有来源的真实时空碳强度轨迹 | 不补齐时只能声称模拟碳感知实验，不声称真实电网部署效果 |

上表列出未来增强证据的任务；当前资源方案优先执行S2的10次80轮运行，不自动启动长时域或扩展实验。

## 18. 最终运行检查表

- [ ] 论文公式、代码参数名和手册术语已经统一。
- [ ] `beta < mu`，预算节奏 `b` 与硬预算设置一致。
- [ ] 数据任务非空，数据指纹和划分版本已经冻结。
- [ ] Oort 与 CAFE 已通过基线门禁、单元测试和五方法矩阵流程检查。
- [ ] 独立因素场景与相关压力场景已经分开。
- [ ] 所有正式运行均为seed 1234和80轮；同种子预检查不计为独立重复。
- [ ] 主实验、消融、灵敏度和算法最优性实验分别建包。
- [ ] FPTAS 的经验最优差距、固定精度与自适应精度均有独立记录。
- [ ] 不同最低资格条件参与率完成配对比较，且资格分母定义通过验收。
- [ ] 严格完整性检查和约束验收全部通过。
- [ ] 统计表保留数据集和方法的配对结构；当前单种子不报告跨种子标准差、置信区间或显著性。
- [ ] 每张论文图均可追溯到规范 CSV 和 `analysis_sources.csv`。


## 17. 2026-09-07 理论与效用核算对齐

当前原稿以式(13)—式(16)描述支付及条件响应，以式(17)—式(22)及局部补充描述安全准入、选择与近似边界；不沿用已弃用重写稿的命题编号。完整符号映射与量纲见 [THEORY_CODE_ALIGNMENT.md](THEORY_CODE_ALIGNMENT.md)。当前执行协议为 seed 1234、80轮，总预算8000。

客户端 CSV 缺失、截断或散列不符时，不允许以零支付补齐后期轮次。以下命令从 DIFG 目录执行。默认严格模式要求原始清单校验与完整客户端审计全部通过：

```powershell
python scripts/analyze_s2_theory_aligned_single_seed.py --package ../experiment_results_5/20260829-093417_s2_main_core_utility_safe_v4 --output_dir ../_analysis_s2_strict --seed 1234 --payment_source client
```

仅当完整轮级日志、配置与汇总通过原始清单核验时，可显式选择轮级恒等式重建原始未截断支付：

```powershell
python scripts/analyze_s2_theory_aligned_single_seed.py --package ../experiment_results_5/20260829-093417_s2_main_core_utility_safe_v4 --output_dir ../_analysis_s2_round_verified --seed 1234 --payment_source round
```

轮级模式不读取损坏客户端文件，并标记 `client_audit_performed=false`；它只修复事后结算效用，不能恢复候选级、IR或后期资格条件公平审计。统一事后结算保持原轨迹，不代表基线在统一支付下重新响应。不同碳尺度、收益参数或支付函数的运行不得作为同一效用比较。正式发表前仍需恢复客户端明细、固定代码快照并补齐独立种子和行为规则对照。
