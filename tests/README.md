# 开发回归测试

测试不是使用者训练前的强制步骤，不执行依赖安装或正式训练。

## 当前五阶段流程

旧安装/向导专项测试已移出交付目录。现在可以在项目根目录、已有 Python 环境中直接发现正式测试：

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

测试使用临时数据验证配置、预处理、空雷达、路径、独立入口、权重元数据和指标规则。Torch/CUDA 调用大部分使用替身；没有 Torch 时，一个空雷达张量测试会跳过。通过不代表目标 GPU 编译、完整前向、反向或实际精度已验收。

MMCV 1.6.0 测试只读取随项目提供的源码并检查文档语法，不编译、不安装、不下载。根 requirements.txt 仅作说明，不再指向旧 headless 包。

## 独立参考数据

- fixtures/detection_metrics_before_cleanup.json：冻结的历史指标方法和常量，用于 AST、随机样本及 CSV 对照；不再读取旧 eval_s3.py。
- fixtures/model_configs_before_step8.json：重构前配置和公共方法参考，不是实际训练配置。

正式预处理、训练、评估都不读取这些 fixtures。

历史转发、安装、向导和 headless 定制包的测试随对应旧文件归档到交付目录外。它们不是当前流程的验收项；需要复现历史流程时应恢复到独立开发副本，不拷回当前环境覆盖运行。
