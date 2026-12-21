Powder Bed Studio 粉末床生成器

Windows：先完整解压，再双击 PowderBedStudio.exe。浏览器会打开本机页面；生成文件默认保存在程序旁边的 powder_output 文件夹。无需安装 Fluent 即可生成粉末床数据。

源码：安装 Python 3 和 NumPy（python -m pip install numpy），在解压目录运行 python scripts/powder_studio.py。命令行参数可用 python scripts/make_powder_bed.py --help 查看。需要预览时使用生成的 HTML 报告；Fluent UDF 可使用生成的 .h 粉末坐标数据，须另行检查网格尺寸并重新编译。

本包只包含生成器，不包含或修改之前的六个 Fluent Case。若按模拟.docx 的粉末条件建床，需要在界面中明确设置 D10/D50/D90 = 54.29/88.45/138.90 μm、筛分范围 53–150 μm 和层厚 80 μm，并检查实际输出，不要沿用默认值。
