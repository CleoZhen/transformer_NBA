# Exp2 XGBoost 基线

在项目根目录运行 .\.venv\Scripts\python.exe src/training/exp02.py。依次依赖 quality.py、features.py 和 Exp1 的 predictions.csv。环境版本见 requirements.txt。脚本覆盖最近一次结果和模型，runs.jsonl 追加记录，版本数组顺序为 XGBoost、pandas、NumPy、scikit-learn。

训练采用 2010–11 至 2022–23 共 15428 场，验证采用 2023–24 的 1230 场。只读取训练及验证前缀，按编号、主客队和结果核对 Exp1。队内按赛季重置，先滞后一场，再求近 20 场各指标的等权算术平均。短历史使用已有场次，首战历史均值与未知休息天数由树的缺失值分支处理。历史随实际比赛结果滚动更新。双方各 16 项均值加 5 项当场赛前信息共 37 列，列名见 runs.jsonl。未做标准化。

CPU hist，随机种子 42，最大深度 4，学习率 0.05，上限 300 轮。以验证集 Log Loss 最低选轮，连续 30 轮无改善停止。首次运行第 93 轮最优，第 123 轮停止。模型文件保留全部树，使用 XGBClassifier.load_model 与 predict_proba 自动采用最佳轮次，已重载复核。rounds.csv 轮次从 1 开始。

主胜为正类，概率达到 0.5 判主胜。主队胜 668 场中命中 512，客队胜 562 场中命中 274。相较 Elo 主胜多命中 103，客胜少命中 93。开发阶段共命中 786 场，准确率 63.90%，F1 0.6975，ROC-AUC 0.7172，Log Loss 0.6166。验证集参与选轮，不能据此推断测试表现。后续模型需保留相同比赛样本。
