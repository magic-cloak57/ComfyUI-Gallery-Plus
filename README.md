# 画镜 Plus · ComfyUI Gallery Plus

画镜 Plus 在 ComfyUI 左侧栏提供本地图库，可以浏览生成图片、查看正负提示词、模型和 LoRA，并在新的工作流标签页打开图片内嵌的节点图。

## 安装

在 ComfyUI 根目录执行下面的命令，然后重启 ComfyUI，打开左侧栏的 **画镜 Plus**。

```sh
git clone https://github.com/magic-cloak57/ComfyUI-Gallery-Plus.git custom_nodes/ComfyUI-Gallery-Plus
```

首次打开时，图库默认扫描 ComfyUI 的输出目录。可在图库的 **设置** 中添加其他本地图片目录。已有 ArtMirror 安装时，请只保留一个版本处于启用状态。

## 功能

- 读取 ComfyUI 工作流和提示词，支持 JPG/WebP 的 EXIF 元数据及同名 TXT 提示词文件。
- 显示生成使用的主模型、Lora Manager 中启用的 LoRA 及其权重。模型和 CLIP 权重不同时分别显示。
- 按图片文件修改时间倒序排列，通过文件监听更新图库。
- 在新的 ComfyUI 工作流标签页预览节点和连线，也可使用独立网页预览。
- 在平铺或沉浸视图打开「批量操作」，可单击多选、框选或全选已加载的图片。支持复制到本机已有文件夹、压缩和确认后移入回收站。

批量复制会保留原图及同名 TXT 提示词文件。遇到同名文件时自动编号。

独立网页模式可在仓库目录运行 `uv run --no-dev uvicorn launchers.web.main:app --host 127.0.0.1 --port 8000`，再打开 `http://127.0.0.1:8000/`。

基于 ShenZiLi 的 [画镜 ArtMirror](https://github.com/ShenZiLi/comfyui-gallery) 改进。原项目标注采用 MIT 许可，随附的 Alpine.js 许可见 [frontend/vendor/ALPINE-LICENSE.md](frontend/vendor/ALPINE-LICENSE.md)。
