# -*- coding: utf-8 -*-
"""生成《基于 PyTorch 的花卉图像识别与 Web 推理系统——项目设计报告》HTML。

所有指标均取自 report/metrics/ 下的真实评估输出，图取自 report/figures/。
输出：report/花卉识别项目设计报告.html
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "花卉识别项目设计报告.html"

# ---------------------------------------------------------------- 样式常量
BODY = ("font-family:var(--ff-body);font-size:var(--fs-body);line-height:var(--lh-body);"
        "color:var(--color-text);text-align:justify;text-indent:2em;margin:0 0 var(--sp-paragraph) 0")
BODY_LAST = ("font-family:var(--ff-body);font-size:var(--fs-body);line-height:var(--lh-body);"
             "color:var(--color-text);text-align:justify;text-indent:2em;margin:0")
H1S = ("font-family:var(--ff-heading);font-size:var(--fs-h1);line-height:var(--lh-heading);"
       "color:var(--color-primary);font-weight:var(--fw-bold);text-align:left;text-indent:0;"
       "margin:var(--sp-section) 0 var(--sp-block) 0;padding-bottom:0.25em;"
       "border-bottom:var(--w-rule) solid var(--color-border)")
H2S = ("font-family:var(--ff-heading);font-size:var(--fs-h2);line-height:var(--lh-heading);"
       "color:var(--color-heading);font-weight:var(--fw-bold);text-align:left;text-indent:0;"
       "margin:var(--sp-block) 0 0.4em 0")
H3S = ("font-family:var(--ff-heading);font-size:var(--fs-h3);line-height:var(--lh-heading);"
       "color:var(--color-secondary);font-weight:var(--fw-semi);text-align:left;text-indent:0;"
       "margin:var(--sp-block) 0 0.35em 0")
THS = ("padding:var(--sp-card);background:var(--color-primary);border:var(--w-rule) solid var(--color-border);"
       "font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-on-primary);"
       "font-weight:var(--fw-bold);text-align:left;text-indent:0")
TDS = ("padding:var(--sp-card);border:var(--w-rule) solid var(--color-border);"
       "font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);"
       "text-align:left;text-indent:0")
CAP = ("font-family:var(--ff-body);font-size:var(--fs-note);line-height:1.6;color:var(--color-muted);"
       "text-align:center;text-indent:0;margin:0.3em 0 0 0")

# ---------------------------------------------------------------- 辅助函数
def p(text: str, last: bool = False) -> str:
    return f'<p style="{BODY_LAST if last else BODY}">{text}</p>'


def h1(num: int, title: str) -> str:
    return f'<h1 id="section-{num}" style="{H1S}">{num}　{title}</h1>'


def h2(num: int, sub: int, title: str) -> str:
    return f'<h2 id="section-{num}-{sub}" style="{H2S}">{num}.{sub}　{title}</h2>'


def h3(title: str) -> str:
    return f'<h3 style="{H3S}">{title}</h3>'


def table(headers: list[str], rows: list[list[str]], widths: list[str] | None = None) -> str:
    out = ['<table style="width:100%;border-collapse:collapse;margin:0 0 var(--sp-block) 0"><thead><tr>']
    for i, htxt in enumerate(headers):
        w = f'width:{widths[i]};' if widths and i < len(widths) else ""
        out.append(f'<th style="{w}{THS}">{htxt}</th>')
    out.append("</tr></thead><tbody>")
    for r, row in enumerate(rows):
        out.append("<tr>")
        for cell in row:
            bg = "background:var(--color-surface);" if r % 2 else ""
            out.append(f'<td style="{bg}{TDS}">{cell}</td>')
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def figure(src: str, caption: str, width: str = "96%") -> str:
    return (f'<figure style="margin:0.2em 0 var(--sp-block) 0;text-align:center">'
            f'<img src="{FIG.as_posix()}/{src}" alt="{caption}" style="width:{width};max-width:100%">'
            f'<figcaption style="{CAP}">{caption}</figcaption></figure>')


def code(lines: str, caption: str = "") -> str:
    body = lines.strip("\n").replace("<", "&lt;").replace(">", "&gt;")
    cap = (f'<p style="{CAP};text-align:left;margin:0.35em 0 0 0">{caption}</p>' if caption else "")
    return (f'<div style="margin:0 0 var(--sp-block) 0;background:var(--color-surface);'
            f'border-left:var(--w-accent) solid var(--color-secondary);padding:0.55em 0.8em">'
            f'<pre style="font-family:var(--ff-mono);font-size:var(--fs-code);line-height:1.5;'
            f'color:var(--color-text);text-align:left;text-indent:0;margin:0;white-space:pre-wrap">{body}</pre>'
            f'</div>{cap}')


def bullets(items: list[str]) -> str:
    lis = "".join(
        f'<li style="font-family:var(--ff-body);font-size:var(--fs-body);line-height:var(--lh-body);'
        f'color:var(--color-text);text-align:justify;text-indent:0;margin:0 0 0.3em 0">{it}</li>'
        for it in items)
    return (f'<ul style="margin:0 0 var(--sp-block) 0;padding-left:1.6em;list-style-type:disc">{lis}</ul>')


def note(text: str) -> str:
    return (f'<div style="margin:0 0 var(--sp-block) 0;padding:0.6em 0.9em;background:var(--color-surface);'
            f'border-left:var(--w-accent) solid var(--color-accent)">'
            f'<p style="font-family:var(--ff-body);font-size:var(--fs-note);line-height:1.7;'
            f'color:var(--color-text);text-align:justify;text-indent:0;margin:0">{text}</p></div>')


# ---------------------------------------------------------------- 章节数据
CHAPTERS = [
    (1, "项目概述", ["项目背景", "建设目标", "用户场景"]),
    (2, "需求分析与系统设计", ["功能需求", "非功能要求"]),
    (3, "真实数据集证明", ["数据来源与授权", "规模核算与划分", "数据样例与清洗记录"]),
    (4, "数据预处理与实验设计", ["预处理流程", "实验矩阵", "超参数与选模"]),
    (5, "模型设计", ["模型结构", "参数量与分类头", "模型文件清单"]),
    (6, "TensorBoard 日志", ["日志目录与实验对应", "启动与查看"]),
    (7, "训练结果与误差分析", ["Loss 与准确率曲线", "测试结果", "混淆矩阵与错误案例"]),
    (8, "前端页面与接口设计", ["页面功能", "接口设计", "摄像头实时识别"]),
    (9, "系统测试", ["功能与异常测试", "端到端测试", "性能实测"]),
    (10, "部署与运行", ["目录结构", "启动方式", "容器化说明"]),
    (11, "局限与改进", ["局限", "改进方向"]),
    (12, "结论", []),
    (13, "参考资料", []),
    (14, "提交材料清单", []),
    (15, "AI 工具使用说明", []),
]


def build() -> str:
    head = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="docx-page-size" content="A4">
<title>基于 PyTorch 的花卉图像识别与 Web 推理系统——项目设计报告</title>
<style>
:root {
  --ff-heading: "微软雅黑", "Microsoft YaHei", sans-serif;
  --ff-body: "微软雅黑", "Microsoft YaHei", sans-serif;
  --ff-mono: "Consolas", "Source Code Pro", monospace;
  --fs-cover-label: 11pt;
  --fs-cover-title: 24pt;
  --fs-cover-sub: 14pt;
  --fs-h1: 18pt;
  --fs-h2: 14pt;
  --fs-h3: 12pt;
  --fs-body: 12pt;
  --fs-table: 10pt;
  --fs-code: 9pt;
  --fs-toc: 10pt;
  --fs-note: 10pt;
  --lh-body: 1.65;
  --lh-heading: 1.35;
  --lh-toc: 1.75;
  --fw-bold: 700;
  --fw-semi: 600;
  --fw-normal: 400;
  --color-primary: #1565C0;
  --color-secondary: #0288D1;
  --color-accent: #00897B;
  --color-text: #212121;
  --color-muted: #5F6B7A;
  --color-heading: #102A56;
  --color-border: #C9D3DF;
  --color-bg: #FFFFFF;
  --color-surface: #EEF3F9;
  --color-cover-band: #F2F6FB;
  --color-on-primary: #FFFFFF;
  --sp-paragraph: 0.62em;
  --sp-section: 1.9em;
  --sp-block: 0.9em;
  --sp-card: 0.85em 1.0em;
  --sp-cover-top: 3.2em;
  --sp-cover-gap: 0.7em;
  --sp-cover-meta: 5.5em;
  --page-content-width: 16cm;
  --w-rule: 1px;
  --w-accent: 3px;
}
body {
  max-width: var(--page-content-width);
  margin-left: auto;
  margin-right: auto;
  background: var(--color-bg);
  color: var(--color-text);
  font-family: var(--ff-body);
  font-size: var(--fs-body);
}
@page { margin: 2.4cm 2.5cm 2.2cm 2.5cm; @bottom-center { content: counter(page); } }
@page cover { margin: 2.4cm 2.5cm 2.2cm 2.5cm; @bottom-center { content: none; } }
section[role="cover"] { page: cover; }
.toc-list, .toc-list ol, .toc-list ul { list-style: none; margin: 0; padding: 0; }
h1, h2, h3 { string-set: none; }
figure { page-break-inside: avoid; }
table { page-break-inside: auto; }
tr { page-break-inside: avoid; }
</style>
</head>
<body>

<section role="cover">
  <p style="font-family:var(--ff-heading);font-size:var(--fs-cover-label);line-height:1.5;color:var(--color-accent);font-weight:var(--fw-bold);letter-spacing:0.08em;text-align:center;text-indent:0;margin:var(--sp-cover-top) 0 var(--sp-cover-gap) 0">深度学习案例 · 课程项目设计报告</p>
  <p style="font-family:var(--ff-heading);font-size:var(--fs-cover-title);line-height:var(--lh-heading);color:var(--color-heading);font-weight:var(--fw-bold);text-align:center;text-indent:0;margin:0 0 var(--sp-cover-gap) 0">基于 PyTorch 的花卉图像识别<br>与 Web 推理系统</p>
  <p style="font-family:var(--ff-heading);font-size:var(--fs-cover-sub);line-height:var(--lh-heading);color:var(--color-primary);font-weight:var(--fw-semi);text-align:center;text-indent:0;margin:0 0 var(--sp-cover-gap) 0">项目设计报告</p>
  <p style="font-family:var(--ff-body);font-size:var(--fs-note);line-height:1.7;color:var(--color-muted);text-align:center;text-indent:0;margin:0 0 var(--sp-cover-meta) 0">五类花卉图像分类 · ResNet18 迁移学习 · 三组对照实验<br>TensorBoard 过程可视化 · FastAPI 推理服务 · 摄像头实时识别</p>
  <table style="width:100%;border-collapse:collapse;border:var(--w-rule) solid var(--color-border);margin:0 0 var(--sp-block) 0"><tbody>
    <tr>
      <td style="width:26%;padding:var(--sp-card);background:var(--color-surface);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-heading);font-weight:var(--fw-semi);text-align:left;text-indent:0">课程名称</td>
      <td style="padding:var(--sp-card);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);text-align:left;text-indent:0">深度学习案例</td>
    </tr>
    <tr>
      <td style="padding:var(--sp-card);background:var(--color-surface);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-heading);font-weight:var(--fw-semi);text-align:left;text-indent:0">专业班级</td>
      <td style="padding:var(--sp-card);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);text-align:left;text-indent:0">＿＿＿＿＿＿＿＿＿＿＿＿</td>
    </tr>
    <tr>
      <td style="padding:var(--sp-card);background:var(--color-surface);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-heading);font-weight:var(--fw-semi);text-align:left;text-indent:0">学生姓名</td>
      <td style="padding:var(--sp-card);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);text-align:left;text-indent:0">＿＿＿＿＿＿＿＿＿＿＿＿</td>
    </tr>
    <tr>
      <td style="padding:var(--sp-card);background:var(--color-surface);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-heading);font-weight:var(--fw-semi);text-align:left;text-indent:0">学　　号</td>
      <td style="padding:var(--sp-card);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);text-align:left;text-indent:0">＿＿＿＿＿＿＿＿＿＿＿＿</td>
    </tr>
    <tr>
      <td style="padding:var(--sp-card);background:var(--color-surface);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-heading);font-weight:var(--fw-semi);text-align:left;text-indent:0">指导教师</td>
      <td style="padding:var(--sp-card);border-bottom:var(--w-rule) solid var(--color-border);font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);text-align:left;text-indent:0">＿＿＿＿＿＿＿＿＿＿＿＿</td>
    </tr>
    <tr>
      <td style="padding:var(--sp-card);background:var(--color-surface);font-family:var(--ff-heading);font-size:var(--fs-table);color:var(--color-heading);font-weight:var(--fw-semi);text-align:left;text-indent:0">报告版本</td>
      <td style="padding:var(--sp-card);font-family:var(--ff-body);font-size:var(--fs-table);color:var(--color-text);text-align:left;text-indent:0">V1.0　2026 年 12 月</td>
    </tr>
  </tbody></table>
  <p style="font-family:var(--ff-body);font-size:var(--fs-note);line-height:1.8;color:var(--color-muted);text-align:left;text-indent:0;background:var(--color-cover-band);padding:var(--sp-card);border:var(--w-rule) solid var(--color-border);margin:0">本报告为项目完成后的实测记录。文中全部准确率、F1、混淆矩阵与推理耗时均来自本机真实运行的评估脚本输出，随机种子固定为 42，可通过附录 A 的命令逐条复现；不含任何估计值或引用他处的数字。</p>
</section>

"""

    # ---- 目录
    toc = ['<section role="cover">',
           '<p style="font-family:var(--ff-heading);font-size:var(--fs-h2);line-height:var(--lh-heading);'
           'color:var(--color-heading);font-weight:var(--fw-bold);text-align:left;text-indent:0;'
           'margin:0 0 var(--sp-block) 0;padding-bottom:0.3em;'
           'border-bottom:var(--w-accent) solid var(--color-primary)">目录</p>',
           '<nav class="doc-toc" aria-label="文档目录">',
           '<ol class="toc-list" style="font-family:var(--ff-body);font-size:var(--fs-toc);'
           'line-height:var(--lh-toc);color:var(--color-text);text-align:left;text-indent:0">']
    for num, title, subs in CHAPTERS:
        if subs:
            toc.append(f'  <li style="margin:0.25em 0"><a href="#section-{num}" '
                       f'style="color:var(--color-text);text-decoration:none;font-weight:var(--fw-semi)">'
                       f'{num}　{title}</a><ol>')
            for i, sub in enumerate(subs, start=1):
                toc.append(f'      <li><a href="#section-{num}-{i}" style="color:var(--color-muted);'
                           f'text-decoration:none">{num}.{i}　{sub}</a></li>')
            toc.append("    </ol></li>")
        else:
            toc.append(f'  <li style="margin:0.25em 0"><a href="#section-{num}" '
                       f'style="color:var(--color-text);text-decoration:none;font-weight:var(--fw-semi)">'
                       f'{num}　{title}</a></li>')
    toc.append("  <li style=\"margin:0.25em 0\"><a href=\"#appendix\" "
               "style=\"color:var(--color-text);text-decoration:none;font-weight:var(--fw-semi)\">附录</a>"
               "<ol>"
               "<li><a href=\"#appendix-a\" style=\"color:var(--color-muted);text-decoration:none\">A　复现命令</a></li>"
               "<li><a href=\"#appendix-b\" style=\"color:var(--color-muted);text-decoration:none\">B　交付文件清单</a></li>"
               "<li><a href=\"#appendix-c\" style=\"color:var(--color-muted);text-decoration:none\">C　参考资料</a></li>"
               "</ol></li>")
    toc.append("</ol></nav></section>")
    toc_html = "\n".join(toc)

    body = CONTENT
    return (head + toc_html + '\n\n<section role="body" data-page-restart="1">\n'
            + body + "\n</section>\n</body>\n</html>\n")


# ---------------------------------------------------------------- 正文
CONTENT = ""

if __name__ == "__main__":
    from report_part1 import PART1
    from report_part2 import PART2

    globals()["CONTENT"] = PART1 + PART2
    html = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    chars = len(html)
    print(f"已生成: {OUT}  ({chars/1024:.1f} KB)")
