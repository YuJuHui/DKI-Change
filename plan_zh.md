## 计划：新增 DKI 四个模块的详细实施步骤

TL;DR - 增加一个后处理分析脚本，构建校正扰动响应矩阵，计算跨样本候选竞争种评分，评估功能重叠，并可选添加网络旁证分析。保持 `DKI.py` 的核心模型流程不变，沿用现有的 R 后处理风格。

**实施步骤**

1. 在仓库根目录创建一个新脚本。
   - 文件：`postprocessing_analysis.R`
   - 目的：将 `DKI.py` 预测之后的下游分析集中管理。
   - 这样可以保持现有模型管道不变，避免向 `DKI.py` 添加过多后处理逻辑。

2. 将 `postprocessing_analysis.R` 组织为清晰的模块。
   - 数据输入与校验。
   - 模块 1：响应矩阵构建。
   - 模块 2：候选竞争种评分。
   - 模块 3：功能重叠分析。
   - 模块 4：网络旁证分析。
   - 结果输出与总结报告。

3. 实现数据加载与对齐。
   - 读取 `data/Species_id.csv`、`data/Sample_id.csv`、`data/Ptrain.csv`、`data/GCN.csv`。
   - 读取 `results/qtst.csv` 和 `results/qtrn.csv`，它们由 `DKI.py` 生成。
   - 校验矩阵维度、样本顺序和物种顺序一致性。
   - 使用 `Ptrain` 的列索引确认每个删除实验对应的原始样本有效。
   - 如有必要，添加显式检查，确保 `Ptrain`、`qtrn`、`qtst` 之间的行列数匹配。

4. 实现模块 1：校正扰动响应矩阵。
   - 对 `qtst` 的每一行 `k`：
     - 识别删除物种 `i <- Species_id[k]` 和原始样本 `s <- Sample_id[k]`。
     - 提取 `q_i = qtrn[s, ]` 作为删除前的预测组成。
     - 将 `q_i[i] = 0`，再归一化使其和为 1，得到对照组成 `q_control`。
     - 取 `q_after = qtst[k, ]` 作为删除后的预测组成。
     - 计算对所有物种 `j` 的响应值 `response = q_after - q_control`。
   - 保存结果为两种格式：
     - `results/response_matrix.csv`：每行对应一个实验，每列对应一个物种的宽表。
     - `results/response_matrix_long.csv`：长表格式，包含列 `experiment`、`original_sample`、`removed_species`、`target_species`、`response`。
   - 注释中强调：这是相对于对照组成的校正比较，不是简单的删除前后相对丰度对比。

5. 实现模块 2：跨样本候选竞争种评分。
   - 定义样本纳入逻辑：
     - 仅当原始样本中 `i` 和 `j` 同时存在时，物种对 `(i, j)` 才纳入分析。
     - 可根据 `Ptrain[, sample_s] > 0` 或 `qtrn[s, ] > 0` 来判断存在性。
   - 对于每个有序物种对 `(i, j)` 且 `i != j`：
     - 聚合所有符合条件实验的 `response` 值。
     - 计算统计量：
       - `n_cooccur` = 共同出现实验数量。
       - `n_positive` = 响应值 > 0 的次数。
       - `prop_positive` = `n_positive / n_cooccur`。
       - `median_positive_response` = 正响应值的中位数。
       - `median_response_all` = 所有响应值的中位数。
     - 设计综合评分，例如：
       - `score = prop_positive * median_positive_response * log10(n_cooccur + 1)`。
   - 实现 bootstrap 稳定性估计：
     - 对每个配对进行 `B = 200` 或 `500` 次有放回重抽样。
     - 计算每次 bootstrap 的综合评分。
     - 得到 `score_CI_lower`、`score_CI_upper` 和 `score_CV`。
   - 保存结果：
     - `results/candidate_competitors.csv`，包含所有摘要指标和 bootstrap 区间。
     - 可选 `results/candidate_competitors_top.csv`，按阈值筛选出高信度候选对，例如 `prop_positive >= 0.6`、`n_cooccur >= 5`。
   - 注释说明：这是统计候选结果，而非直接竞争的因果证明。

6. 实现模块 3：功能重叠分析。
   - 读取 `data/GCN.csv` 作为物种-功能特征矩阵。
   - 对每个物种向量进行适当规范化（例如行和归一化或单位向量归一化）。
   - 计算候选物种对的余弦相似度。
   - 构建随机背景物种对分布（例如随机配对或所有非候选对）。
   - 使用秩和检验或置换检验比较候选对与背景对的相似度差异。
   - 保存结果：
     - `results/function_overlap_pairs.csv`，包含 `removed_species`、`target_species`、`function_similarity` 及候选指标。
     - `results/function_overlap_summary.csv`，包含候选对平均相似度、背景平均相似度、p 值和效应方向。
   - 注释说明：功能相似度是支持性证据，不等同于实际竞争机制的直接证明。

7. 实现模块 4：网络旁证分析。
   - 可以单独创建脚本或作为可选部分，例如 `network_side_evidence.R`。
   - 优先采用 R 语言 `SpiecEasi` 包（如果可用）。
   - 输入原始丰度矩阵 `Ptrain.csv`，使用 `spiec.easi()` 推断关联网络。
   - 提取负向关联边，识别与候选竞争种对重合的物种对。
   - 保存结果：
     - `results/network_support.csv`，包含 `removed_species`、`target_species`、`association_strength`、`association_sign`、`is_negative_edge`。
     - 在 `results/candidate_competitors.csv` 中添加 `network_support` 或 `negative_edge` 标记。
   - 如果 `SpiecEasi` 不可用，则将此模块标记为可选，并说明需要额外依赖。

8. 更新文档。
   - 在 `README.md` 中新增一节，说明四个模块的流程、输入/输出文件和结果解读。
   - 可选地在 `README_zh.md` 中补充中文说明。
   - 记录执行顺序：
     1. 运行 `DKI.py` 生成 `results/qtst.csv` 和 `results/qtrn.csv`。
     2. 运行 `postprocessing_analysis.R`。
     3. 查看 `results/response_matrix.csv`、`results/candidate_competitors.csv`、`results/function_overlap_pairs.csv`、`results/network_support.csv`。
   - 明确说明：所有结果均为统计候选或辅助证据，不是直接的因果验证。

9. 验证。
   - 运行新脚本并确认所有预期结果文件生成。
   - 验证模块 1：手动检查某个删除实验，确保 `response = qtst - renormalized(qtrn with removed species zeroed)`。
   - 验证模块 2：检查 `n_cooccur` 和 `prop_positive` 是否与底层长表响应数据一致。
   - 验证模块 3：确认余弦相似度结果落在 [-1, 1] 范围内，并且总结给出合理的 p 值。
   - 验证模块 4：如果推断网络成功，确认 `results/network_support.csv` 包含对候选对的负向边标记。

**相关文件**
- `DKI.py` — 现有模型预测管道。
- `postprocessing_analysis.R` — 新的下游分析脚本。
- `network_side_evidence.R` — 可选网络旁证脚本。
- `README.md` / `README_zh.md` — 文档更新。
- `data/GCN.csv`、`data/Species_id.csv`、`data/Sample_id.csv` — 输入元数据。
- `results/qtst.csv`、`results/qtrn.csv` — DKI 预测输出。

**注意**
- 该计划保持所有新分析在 `DKI.py` 之外。
- 响应矩阵必须使用对照组成校正，而不是简单的前后相对丰度比较。
- 候选竞争种评分应基于跨样本统计，并加入 bootstrap 稳定性评估。
- 功能和网络分析仅作为支持性证据。