# GitHub 网页上传说明

目标仓库：`hantuyu/joint-location-scale-pbc`，分支 `main`。

1. **不要把 ZIP 作为单个仓库文件上传**。先把本交付压缩包完整解压。
2. 打开解压后的文件夹，选中**里面**的所有文件和文件夹（`README.md`、`code/`、`results/` 等），而不是拖动整个同名的外层文件夹。
3. 仓库主页 Code 页面，点击文件列表上方 `+`，选择 `Upload files`。
4. 将选中的文件及文件夹拖入上传区。等全部显示后，使用 `Commit changes` 提交到 `main`。
5. 仓库已有一个初始 `README.md` 和 `.gitignore`；此次版本应当替换它们，使 README 介绍实际的 v42 代码与 N=500、R=50 结果。如果 GitHub 提示同名文件冲突，请改用网页编辑按钮先修改这些文件，或者使用 Git 客户端统一覆盖；不要把新版放进子文件夹。
6. 上传后检查仓库根目录是否直接显示 `code/`、`results/`、`docs/`、`LICENSES.md`、`README.md`、`requirements.txt`，而不是只有一个 ZIP。
7. **当前仓库是 Public。上传前，请先确认有权开源并已经获得合作者同意；如有疑问先设置为 Private。**
8. 这份交付保留了两种许可证的适用范围，不要在 GitHub 中选择全局 MIT License 来覆盖全部材料。

已知限制：只有模拟与峰值/计时的复现代码和结果；缺少实际 PBC 分析的最终拟合完整配置和输出，因此 README 已明确限制范围，不能写成整个论文已经完全可复现。
