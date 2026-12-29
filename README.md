# NBA 赛前胜负预测

项目使用球队历史比赛序列预测主队获胜概率。每个样本只使用预测时点前已知的信息。

## Windows 开发环境

使用 Python 3.12，在项目根目录打开 PowerShell。首次在新电脑上配置时，先用 Python 3.12 创建虚拟环境，再安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

已有虚拟环境时直接运行以下命令。缓存路径只对当前终端生效。

```powershell
$env:MPLCONFIGDIR = "$PWD\.venv\mplcache"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe src/utils/check_gpu.py
.\.venv\Scripts\python.exe -m jupyterlab
```

GPU 自检使用随机种子 42 和模拟数据，检查前向计算、反向传播和 AdamW 权重更新。输出的损失值仅用于检查环境。

## 数据目录

将原始数据解压到以下目录，保留原始 CSV。数据和虚拟环境不纳入 Git。

- [Team Game Logs](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nba_stats_team_game_logs) 放入 `data/raw/Team_Game_Logs/`。使用 1997 至 2027 共 31 份年度 CSV，按赛季结束年份命名。2027 为未完赛季。
- [NBA Games](https://huggingface.co/datasets/davdsdfd/nba-games/tree/main) 放入 `data/raw/NBA_Games/`，含比赛、球员逐场统计、球员、排名和球队五张表。

清洗结果保存在 `data/processed/`，分析笔记保存在 `notebooks/`，图表、日志和指标保存在 `results/`。

## 候选特征

在仓库根目录依次执行以下命令。第一步重建赛季索引，第二步按比赛时间生成特征。读取 CSV 时将 game_id 指定为字符串。

```powershell
.\.venv\Scripts\python.exe src/preprocessing/quality.py
.\.venv\Scripts\python.exe src/preprocessing/features.py
```

- data/processed/team_features.csv 每队每场一行。仅取同队同赛季且严格早于预测日的历史行。主场为 1，客场为 -1，无法区分为 0。target_ok 为假仍可用于历史。日期用于构建时间间隔。
- pregame.csv 仅含目标比赛的主队视角赛前候选信息，labels.csv 按 game_id 对应主胜标签。编号、日期、分组和筛选标记不直接输入分类器。
- configs/features.json 中 selected_history 和 selected_current 是后续序列构建的默认候选清单，修改选择不需要重算总表。历史不足时用 Padding 和 Mask。未进行标准化。

Elo 从 2010–11 常规赛初统一设为 1500，每场先记录再更新，K=20，不加主场分，跨季保留上赛季末偏离 1500 的 75%。验证及测试按比赛日期滚动使用此前已完赛结果，模型不参与更新。赛程计数只含本赛季此前 7 或 14 个自然日的常规赛。首场无休息天数，保留缺失并用 opener 标识，后续预处理需保留该标识。

双方估计回合数取 FGA + 0.44 × FTA − OREB + TOV 的两队均值。攻防效率、抢断、盖帽按百回合折算，节奏按 48 分钟折算。四要素采用有效命中率、失误率、进攻篮板率及罚球出手数与投篮出手数之比。助攻比例为 AST/FGM。比例保留小数。
