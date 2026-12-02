# `experiment/evidence-gap-refinement`

从正式 Exp 2 提交 `5e02f637` 分出，用 PRIME、AMAZON 已有轨迹诊断 EGDE 的失败，并用小样本逐项检验修复。原 ARK 检索工具、图、索引、模型和 Exp 2 结果不改动。

## 与 baseline 的关系

- `experiment/evidence-gap-driven`：原版 EGDE，以证据缺口选择驱动图工具调用。
- 本分支：在 EGDE 上提供独立的 `grounding`、`representation`、`state`、`stop_gate`、`lite` 开关；每次模型与工具调用前执行真实预算检查，逐轮记录缺口、行动、图观察和退出原因。
- `ark_guarded.py`：把通用的参数合法性、确定性重复调用检查和同一预算限制也用于原 ARK；这些工程修复不计作 EGDE 专有研究收益。

`refinement_core.py` 保存全图关系端点 schema、探索记录及在线 Token 预算逻辑。Schema 只约束可执行性，不替模型选择 anchor、关系或语义方向。完整诊断、消融配置和结果见 `D:\Research\GraphWit方案讨论\实验\Exp2R_EGDE\README.md` 与实验报告；远程新运行均在 `experiments/Exp2R_EGDE/runs/`，不覆盖原轨迹。
