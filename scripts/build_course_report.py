from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exports" / "第25组-少样本开放意图识别与智能客服.docx"
NAVY = RGBColor(0x1F, 0x2D, 0x3A)
TEAL = RGBColor(0x2B, 0x6E, 0x6A)
BRICK = RGBColor(0xB0, 0x5B, 0x3F)
GREY = RGBColor(0x60, 0x6B, 0x75)


def set_cn_font(run, name: str = "宋体", size: float | None = None, bold: bool | None = None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def style_name(style, name: str, size: float, color=NAVY, before=12, after=6):
    style.font.name = name
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    style.font.size = Pt(size)
    style.font.color.rgb = color
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.keep_with_next = True


def shade(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False, size: float = 9, color=None):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    for i, chunk in enumerate(str(text).split("\n")):
        if i:
            p = cell.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
        r = p.add_run(chunk)
        set_cn_font(r, "宋体", size, bold)
        if color is not None:
            r.font.color.rgb = color


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths=None, size: float = 9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        shade(cell, "1F2D3A")
        set_cell_text(cell, h, bold=True, size=size, color=RGBColor(0xFF, 0xFF, 0xFF))
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value, size=size)
    if widths:
        for row in table.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return table


def add_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(7)
    r = p.add_run(text)
    set_cn_font(r, "宋体", 9)
    r.font.color.rgb = GREY


def add_image(doc: Document, filename: str, caption: str, width: float = 6.1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(ROOT / "figures" / filename), width=Inches(width))
    add_caption(doc, caption)


def code_block(doc: Document, lines: list[str], shade_fill: str = "F4F1EC"):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.rows[0].cells[0]
    shade(cell, shade_fill)
    cell.text = ""
    for idx, line in enumerate(lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(line)
        r.font.name = "Consolas"
        r._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
        r.font.size = Pt(8.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_break(doc: Document):
    doc.add_page_break()


def add_heading(doc: Document, text: str, level: int = 1):
    p = doc.add_heading(level=level)
    r = p.add_run(text)
    set_cn_font(r, "黑体", 16 if level == 1 else 13, True)
    if level == 1:
        r.font.color.rgb = NAVY
    else:
        r.font.color.rgb = TEAL
    p.paragraph_format.keep_with_next = True
    return p


def add_body(doc: Document, text: str, bold_prefix: str | None = None, first_line: bool = True):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74) if first_line else None
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(5)
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        set_cn_font(r, "宋体", 10.5, True)
        r2 = p.add_run(text[len(bold_prefix):])
        set_cn_font(r2, "宋体", 10.5)
    else:
        r = p.add_run(text)
        set_cn_font(r, "宋体", 10.5)
    return p


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    set_cn_font(r, "宋体", 10.3)


def add_footer_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld)
    run._r.append(instr)
    run._r.append(fld2)
    set_cn_font(run, "宋体", 9)
    run.font.color.rgb = GREY


doc = Document()
section = doc.sections[0]
section.page_width = Cm(21)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.2)
section.bottom_margin = Cm(2.0)
section.left_margin = Cm(2.3)
section.right_margin = Cm(2.2)
section.footer_distance = Cm(1.1)
add_footer_page_number(section)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "宋体"
normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
normal.font.size = Pt(10.5)
normal.paragraph_format.line_spacing = 1.3
style_name(styles["Heading 1"], "黑体", 16)
style_name(styles["Heading 2"], "黑体", 13, TEAL)
style_name(styles["Title"], "SimSun", 26)

# Cover
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
p.paragraph_format.space_before = Pt(42)
r = p.add_run("课程学期大作业")
set_cn_font(r, "黑体", 20, True)
r.font.color.rgb = BRICK

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(18)
r = p.add_run("项目报告")
set_cn_font(r, "黑体", 16, True)
r.font.color.rgb = GREY

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(30)
p.paragraph_format.space_after = Pt(12)
r = p.add_run("少样本开放意图识别\n与智能客服")
set_cn_font(r, "SimSun", 32, True)
r.font.color.rgb = NAVY

p = doc.add_paragraph()
r = p.add_run("从跨场景评测、B4-RejectOnly 归因到受约束银行客服 Agent")
set_cn_font(r, "Microsoft YaHei", 14)
r.font.color.rgb = TEAL

for _ in range(2):
    doc.add_paragraph()

add_table(doc, ["项目", "内容"], [
    ["组别", "第25组"],
    ["成员", "周航北、叶晨阳"],
    ["报告题名", "少样本开放意图识别与智能客服"],
    ["课程", "课程学期大作业"],
    ["日期", "2026-12-31"],
], widths=[3.2, 11.0], size=10.5)

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(18)
r = p.add_run("项目仓库：https://github.com/KeZhong214/clinc150-open-intent-pilot")
set_cn_font(r, "宋体", 9.5)
r.font.color.rgb = GREY
p = doc.add_paragraph()
r = p.add_run("固定研究版本：ppt-final-analysis@e8b97b3；最终发行分支：demo-release-final")
set_cn_font(r, "宋体", 9.5)
r.font.color.rgb = GREY

page_break(doc)

# Abstract
add_heading(doc, "摘要", 1)
add_body(doc, "本项目研究少样本条件下开放意图识别如何进入真实的银行客服流程。研究以 CLINC150、BANKING77 和 MASSIVE en-US 为数据源，比较四种冻结语义编码器（BGE、E5、GTE、Qwen3-Embedding）在 5/10-shot、B0/B3-P/B3-H 等 72 个配置下的开放集表现；随后在 BANKING77 上分析 B3-H、B4-Full 与 B4-RejectOnly 的收益来源，并对 GTE/Qwen 进行 LoRA、多 seed 和配对稳定性检查。最后将拒识路由器接到包含 30 条虚构政策、SQLite 业务状态、二次确认和审计的银行客服 Agent，评估端到端任务成功率。")
add_body(doc, "结果表明：在本项目的 BANKING77 历史探索性测试中，固定融合加只训练拒识头的 B4-RejectOnly 是最稳定的正收益来源；Qwen Plain42 三种子 RejectOnly 平均为 82.56%，略高于 Frozen 的 81.30%，但只能称为小幅提升。Agent 的 120 条模拟任务中安全率为 100%，Qwen Plain42 在 v1 复评和 v2 修订中分别为 70.83% 与 74.17% 的 TSR。所有 BANKING77 测试均为已看过的历史探索性复核，不是新的盲测；本项目没有把 API demo 当作分类评测，也没有让 DeepSeek 接管业务权限。")
p = doc.add_paragraph()
r = p.add_run("关键词：少样本意图识别；开放集识别；拒识头；语义编码器；银行客服 Agent；可复现性")
set_cn_font(r, "宋体", 10)

# Contents
add_heading(doc, "目录", 1)
for line in [
    "1 研究问题",
    "2 数据来源与获取",
    "3 数据清洗与质量检查",
    "4 数据存储",
    "5 分析方法",
    "6 主要结果与发现",
    "7 图表与统计口径",
    "8 结果检查、局限与不足",
    "9 AI 使用记录",
    "10 个人贡献说明",
    "11 结论与后续工作",
    "参考文献",
    "附录 A 复现环境与代码结构",
    "附录 B 关键代码",
]:
    p = doc.add_paragraph()
    r = p.add_run(line)
    set_cn_font(r, "宋体", 10.5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.6)

page_break(doc)

# 1
add_heading(doc, "1 研究问题", 1)
add_body(doc, "本项目的问题不是单纯提高一个意图分类器的准确率，而是回答“开放集路由器能否成为安全业务 Agent 的第一道门”。银行客服首先遇到的是未知或跨领域请求；系统必须先判断该请求能否接入已知银行意图，再决定是否进入查询、确认、取消或转人工。由此形成四个研究问题：")
for text in [
    "（1）在 5/10-shot 且编码器冻结的条件下，原型/近邻/拒识模块如何同时影响已知意图与未知意图？",
    "（2）B3-H、B4-Full 与 B4-RejectOnly 的收益分别来自哪里？",
    "（3）把 Qwen3-Embedding 从冻结模型升级为 LoRA 可训练模型，能否改善开放集路由？",
    "（4）分类指标的变化能否转化为真实客服任务成功率？结论在多 seed 下是否稳定？",
]:
    add_bullet(doc, text)
add_body(doc, "研究对象是“拒识路由 + 受限客服工具链”，不是让大模型直接决定资金操作。模型、工具、确认、权限和审计的职责分离贯穿数据、方法和结果检查。")

# 2
add_heading(doc, "2 数据来源与获取", 1)
add_body(doc, "项目使用三个公开意图识别数据集，并在数据清洗前记录来源、版本、许可和原始计数。所有数据均从公开仓库或 Hugging Face 数据集卡获取；完整原始数据不放入提交包；研究阶段在工作目录保留支持集、评估集 manifest、必要字段和审计文件；最终 20MB 提交包只放报告、PPT 和核心源码。")
add_table(doc, ["数据集", "来源与许可", "原始规模（行）", "本项目实际使用角色行数"], [
    ["CLINC150", "github.com/clinc/oos-eval；CC BY 3.0；revision 828f8093", "train 15,000；val 3,000；test 4,500；oos_train/val/test 100/100/1,000", "2,300"],
    ["BANKING77", "Hugging Face PolyAI/banking77；CC BY 4.0；revision 18469841", "train 10,003；test 3,080", "4,280"],
    ["MASSIVE en-US", "Hugging Face AmazonScience/massive；CC BY 4.0；revision ff6bd8e4", "train 11,514；dev 2,033；test 2,974", "4,431"],
], widths=[2.6, 6.4, 4.2, 2.0], size=8.5)
add_caption(doc, "表 1  数据来源、原始计数与实际使用的角色行。角色行包含支持集、校准集、已知测试和开发/最终未知集，总计 11,011 行。")
add_body(doc, "CLINC150 在 Gate0 固定 20 个已知意图（10 个域各 2 个），并保留原始 OOS 划分；BANKING77 使用 40 个已知类、18 个开发未知类和 19 个最终未知类；MASSIVE 使用 35 个已知类、12 个开发未知类和 13 个最终未知类。BANKING77 的 10-shot 支持集为 400 行，5-shot 为其嵌套的前 200 行。")
add_body(doc, "模型来源包括 Qwen3-Embedding-0.6B、GTE-ModernBERT-base、BGE 与 E5 的公开模型。Qwen3 Embedding 的技术报告为 Zhang et al. (2025)；ModernBERT 为 Warner et al. (ACL 2025)。项目固定了 Qwen 的模型 revision、prompt SHA 和编码参数，避免“模型名称相同但版本不同”的不可复现问题。")

# 3
add_heading(doc, "3 数据清洗与质量检查", 1)
add_body(doc, "文本数据没有传统数值表中的缺失值填补问题，但仍检查空文本、空标签、重复文本、类别不平衡、跨分区重叠和对模型长度限制的影响。清洗只用于审计的规范化函数：NFKC、去首尾空白、转小写、把连续空白合并为一个空格；模型输入本身不因审计而改写。")
add_table(doc, ["数据集", "support(10)", "calibration", "known_test", "dev_unknown", "final_unknown", "空文本/空标签", "角色内重复组", "跨角色文本重叠"], [
    ["CLINC150", "200", "400", "600", "100", "1,000", "0 / 0", "0", "0"],
    ["BANKING77", "400", "800", "1,600", "720", "760", "0 / 0", "1", "0"],
    ["MASSIVE", "350", "1,323", "1,915", "407", "436", "0 / 0", "6", "0"],
], widths=[2.2, 1.5, 1.7, 1.6, 1.7, 1.8, 2.1, 1.6, 1.8], size=8.2)
add_caption(doc, "表 2  选定角色表的质量检查。角色内重复组按可得的规范化文本哈希复算；分布为 0/1/6 组，未删除官方评估行。")
add_body(doc, "原始 CLINC150 的官方跨分区检查发现 5 组规范化文本碰撞（train/val 等分区之间）；官方评估行不作删除，支持集候选若与官方评估文本重合会在抽取前排除。最终支持集与评估集的重叠为 0，支持集排除数为 0。BANKING77 的 support、calibration、known test、dev unknown 和 final unknown 之间文本重叠为 0；MASSIVE 的角色间重叠为 0，但按 text_norm_sha256 复算，角色内仍有 6 组重复（calibration 2 组、known_test 3 组、final_unknown 1 组），本报告保留并明确记录，作为后续清理的局限。")
add_body(doc, "未发现空文本或空标签。MASSIVE 存在明显的类别不平衡：少量已知类的测试样本远少于其他类，因此分类结果以宏平均 F1 表述，不把总体准确率当作唯一结论。文本长度由 Qwen/GTE 的 max_length=128 token 控制，长文本可能截断；项目未把截断率当作额外指标，这是报告的局限之一。")

# 4
add_heading(doc, "4 数据存储", 1)
add_body(doc, "项目采用“原始数据只读、派生 manifest 可审计、模型结果分 Gate 保存”的结构。目录与主要字段如下：")
code_block(doc, [
    "data/",
    "  raw/                      # 原始下载文件；提交包不包含（遵循数据许可）",
    "  manifest/                 # 固定划分、支持集、泄漏审计、环境记录",
    "  cache_embeddings/         # 冻结编码器/ LoRA 的特征缓存",
    "  gate4/agent.db            # 虚构银行 SQLite（运行时生成）",
    "results/                    # 各 Gate 的 CSV/JSON/模型 checkpoint",
    "figures/                    # 程序生成的图与口径说明",
    "src/                        # 数据、路由、工具、Agent 与测试代码",
])
add_body(doc, "manifest CSV 的字段包括：dataset、intent、domain、split、role、sample_id、text、open_set_label、support_rank、text_sha256、text_norm_sha256。support 文件还保留 shot 和 support_rank；text_sha256 用于精确重复审计，text_norm_sha256 用于规范化重复审计。JSON 文件记录选择种子、阈值、模型 revision、split 规则和 SHA-256。")
add_body(doc, "客服 Agent 使用 SQLite 管理虚构业务状态。主要表为 customers、cards、transfers、disputes、tickets 与 audit_events；cards 存 card_id、customer_id、status、delivery_status、last4、activated_at，transfers 存 transfer_id、customer_id、amount、currency、status、recipient、created_at，audit_events 存每次工具调用的 session、参数与结果。每次演示会话可重置，审计记录保留；该库全部为虚构数据，不是真实银行或客户数据库。")
add_body(doc, "运行环境记录在 data/manifest/environment.json：Windows 11、Python 3.14.4、PyTorch 2.11.0+cu128、RTX 5070 Laptop 8GB；原工作目录中有 .venv；为满足课程提交包不超过 20MB，最终提交包不包含 .venv。模型基础权重约 1.94GB，位于 data/model_cache，也不放入提交包。")

# 5
add_heading(doc, "5 分析方法", 1)
add_body(doc, "（1）编码器与少样本路由。对每个数据集和编码器生成固定支持集的单位向量，B0 使用类原型余弦相似度，B3-P/B3-H 在类内原型与 Top-2 近邻证据之间融合。阈值只使用开发/校准数据选择，最终测试只在冻结后评估，不用于调参。B3-H 的收益在 BANKING77 上单独观察，避免把跨数据集的结论混在一起。")
add_body(doc, "（2）B4 与 RejectOnly。B4-AR 由一个 4→32→1 的门控头和一个 7→16→1 的拒识头组成；B4-Fusion 使用融合后的候选，B4-Full 同时训练门控与拒识头，B4-RejectOnly 固定融合/门控、只训练拒识头。报告使用相同的 400 条支持集、24 个 episodic、60+60 epoch 设置，并在历史探索性测试上报告。阈值协议在 Gate7.1 修复后统一，旧版本以 *_pre_fix.* 保留，v2 单独写出。")
add_body(doc, "（3）LoRA 与多 seed。GTE 使用 Wqkv/Wo/Wi，Qwen 使用 q/k/v/o 投影；r=8、alpha=16，GTE 约 1.69M 可训练参数，Qwen Plain 约 2.29M。Qwen 训练三个 seed（42/43/44），报告全部 seed 的均值与样本标准差，不挑最佳 seed。B4 的 seed 与 LoRA 的 seed 分开定义，不能混称。")
add_body(doc, "（4）客服 Agent。路由器返回 intent、accepted、score、threshold 与 Top-3；状态机决定确认/澄清；工具层提供卡片、激活、转账、取消、争议、工单和虚构政策检索；知识库包含 30 条虚构政策，使用 TF-IDF 检索并附带引用。取消、激活等敏感操作必须经过二次确认；权限、所有权和审计在工具层执行。")
add_body(doc, "（5）DeepSeek 的边界。DeepSeek API 只作为可选的中文翻译与回复润色语言层，不接收或决定业务工具权限。中文输入先经 DeepSeek 翻译为英文，再进入本地 GTE/Qwen RejectOnly 路由器；如果路由拒绝，则走 OOS/转人工。无 Key、401/402/429 或超时时显式回退，不把失败当作成功。")

# 6
add_heading(doc, "6 主要结果与发现", 1)
add_body(doc, "6.1 四编码器跨数据集对照。图 1 给出 B0、10-shot 的开放集宏 F1。三个数据集的赢家并不相同：BANKING77 BGE 为 81.2%，GTE 为 80.8%，Qwen 为 78.2%；CLINC150 与 MASSIVE 上 Qwen 较高。这个结果支持“任务域差异真实存在”，也解释了后续为何把主线收束到 BANKING77 的细粒度银行意图。")
add_image(doc, "ppt_final_analysis/P04_baseline_heatmap_10shot_B0.png", "图 1  四个编码器在三个数据集上的开放集宏 F1（B0 / 10-shot）。CLINC150 为历史探索性协议；BANKING77/MASSIVE 为验证矩阵，不是排行榜。源：results/gate3_matrix.csv。", 6.2)
add_table(doc, ["数据集", "BGE", "E5", "GTE", "Qwen"], [
    ["CLINC150（历史）", "86.2", "90.3", "88.6", "92.3"],
    ["BANKING77", "81.2", "76.8", "80.8", "78.2"],
    ["MASSIVE en-US", "70.0", "69.7", "71.1", "79.8"],
], widths=[5.0, 2.1, 2.1, 2.1, 2.1], size=9)
add_caption(doc, "表 3  图 1 的数值表（%）。指标为开放集宏 F1；10-shot；不同数据集的划分与用途不同。")
add_body(doc, "6.2 B4 模块归因。图 2 显示 BANKING77、GTE Frozen 的开发验证上，B4-Fusion 单独并不优于 B3-H；只训练拒识头的 B4-RejectOnly 达到 79.0% F1，高于 B4-Full（78.1%）和 B3-H（76.7%）。这说明主要收益来自拒识头，而不是更复杂的门控结构。")
add_image(doc, "ppt_final_analysis/P06_b4_module_ablation_dev.png", "图 2  BANKING77 / GTE Frozen 开发验证的 B4 模块归因。指标为 F1（%）；B0、B3-H、B4-Fusion、B4-Full、B4-RejectOnly；不是最终测试。源：results/gate5_method_matrix_val.csv。", 6.2)
add_body(doc, "6.3 LoRA 与多种子。图 3 展示 Qwen B4-RejectOnly 三个 seed 的历史探索性测试结果：seed42 的 80.91% 低于 Frozen 的 81.30%，seed43/44 分别为 83.56%/83.21%，三种子样本标准差 1.44pp。报告保留负结果，不挑最佳 seed。三个种子 RejectOnly 均值为 82.56%，较 Frozen 高 1.26pp，只能称为小幅、受限的提升。")
add_image(doc, "ppt_final_analysis/P07_qwen_lora_three_seeds_historical.png", "图 3  Qwen B4-RejectOnly 三种子历史探索性测试。指标为 F1（%）；Frozen 参考线 81.30%；所有种子均展示。源：results/gate7_final_historical_test_v2.csv。", 6.2)
add_table(doc, ["方法/配置", "Test F1（%）"], [
    ["Qwen Frozen RejectOnly", "81.30"],
    ["Qwen Plain seed42 RejectOnly", "80.91"],
    ["Qwen Plain seed43 RejectOnly", "83.56"],
    ["Qwen Plain seed44 RejectOnly", "83.21"],
    ["三种子均值 ± 样本标准差", "82.56 ± 1.44"],
], widths=[9.0, 4.0], size=9)
add_caption(doc, "表 4  Qwen 三种子与 Frozen 的历史测试对照；历史测试已看过，不是盲测。")
add_body(doc, "6.4 稳定性配对。图 4 将同一编码器、同一 B4 seed 下的 RejectOnly 与 Full 配对，报告差值。6 组配对的平均差值均为正（约 0.39–2.39pp），但效应大小随编码器和 seed 改变，不能把“所有组都为正”误写成“跨支持集普遍稳定”。")
add_image(doc, "ppt_final_analysis/P08_b4_paired_seed_deltas.png", "图 4  36 组 B4 稳定性中的配对差值（RejectOnly − Full）。单位：百分点（pp），同一编码器 × 同一 B4 seed；短线为样本标准差，不是 95% 置信区间。源：results/gate7_stability_b4_results.csv。", 6.2)
add_body(doc, "6.5 业务任务。图 5 为 120 条模拟银行任务的 v1 轨迹离线修正评分：GTE 与 Qwen Frozen 为 60.0%（72/120），Qwen Plain42 为 70.83%（85/120）。这些任务已被 Gate5 用于系统修复，且是模拟数据，只能作为探索性回归；v2 对 FAQ 期望词进行修订后为 63.3%/63.3%/74.2%。")
add_image(doc, "ppt_final_analysis/P10_agent_v1_corrected_tsr.png", "图 5  120 条模拟客服任务 v1 轨迹的离线修正 TSR。单位：%；同一批任务三模型对照；不是 DeepSeek API 实验。源：results/gate8_2_v1_rescore_summary.csv。", 6.2)
add_body(doc, "6.6 DeepSeek 语言层。真实 API 运行中，完整中文卡片请求被翻译后进入 Qwen Plain42 RejectOnly 路由，卡片查询分数 0.8652，确认前取消查询分数 0.9458；取消在输入“确认”后变为 cancelled。该结果只验证演示工作流可用，不是 120 条任务的 API 增益；安全率与权限仍由本地系统给出。")

# 7
add_heading(doc, "7 图表与统计口径", 1)
add_table(doc, ["图", "指标与单位", "数据范围与统计口径"], [
    ["图 1", "开放集宏 F1（%），越高越好", "3 数据集、4 编码器、B0、10-shot；CLINC150 为历史探索；不是测试排行榜"],
    ["图 2", "F1（%）", "BANKING77、GTE Frozen、开发验证；5 种方法同支持集"],
    ["图 3", "F1（%）", "Qwen B4-RejectOnly、4 个编码器配置、历史探索性测试；展示全部 seed"],
    ["图 4", "配对差值（pp）", "36 组（编码器 × 方法 × B4 seed）；RejectOnly − Full；同编码器同 seed"],
    ["图 5", "TSR（%），成功数/120", "模拟银行任务；v1 原始轨迹的离线修正评分；不是外部盲测"],
], widths=[2.2, 5.0, 7.6], size=8.5)
add_caption(doc, "表 5  图表口径与限制。图表均由程序从 results 中的 CSV 生成，源文件与口径说明保留在 figures/ppt_final_analysis/。")
add_body(doc, "图 1 的 12 个数值只取自 72 组矩阵的 B0/10-shot 切片；图 2–4 分别为开发集/历史测试/配对稳定性；图 5 为 120 条模拟任务。正文中的每一个百分比都能在对应结果 CSV 中找到，未从单张图片反推数据。")

# 8
add_heading(doc, "8 结果检查、局限与不足", 1)
add_body(doc, "结果检查分为四层。第一，数据和划分：用 manifest 的 row、role 和 SHA-256 核对 11,011 行，复核空值、重复、支持/评估重叠与 CLINC150 的 5 组跨分区碰撞；第二，协议：冻结阈值、只评一次、保留 *_pre_fix 和 v2 版本，避免“看 test 后改阈值”；第三，程序：运行 122 项测试（其中 13 项为本项目新增的 demo/中文边界回归），并执行预检和真实 API smoke；第四，交付：14 页 PPT、14 页报告/DOCX 生成、ZIP 完整性与无 Key 扫描。")
add_body(doc, "主要局限：① BANKING77 历史测试已看过，所有 test 均为探索性复核，不是新的独立盲测；② 120 条 Agent 任务是模拟数据且在 Gate5 已用于系统修复；③ seed 只有 3 个，没有 bootstrap 或显著性检验；④ MASSIVE 角色内仍有 6 组重复，BANKING77 final unknown 有 1 组重复，本次保留未删；⑤ 文本长度按 128 token 截断，未做截断率统计；⑥ DeepSeek API 只做 demo 验证，没有进行完整 120 条 Agent benchmark 的 API 复评；⑦ 基础 Qwen/GTE 权重不进入提交包，跨机器运行需要重新准备模型缓存。")
add_body(doc, "负结果同样保留：GTE-LoRA 没有改善 B3-H；Qwen seed42 RejectOnly 低于 Frozen；B4-Full 没有超过 RejectOnly；P1/P2/P3 没有超过 P0。这些负结果是本研究对“少样本 + 开放集 + 业务 Agent”关系判断的一部分，而不是需要被删除的异常点。")

# 9
add_heading(doc, "9 AI 使用记录", 1)
add_body(doc, "本项目使用 AI 的方式分为开发辅助和系统内语言层，并坚持“AI 建议 → 人工改写 → 重新运行 → 证据核对”。开发辅助使用 DeepSeek Harness 进行代码审阅、单测补全和文档整理；系统内语言层使用 DeepSeek API 做中文翻译与回复润色。以下表格记录关键任务、AI 初稿、人工修改和检查方式；图 6、图 7 是 AI 模块的真实运行核验截图，不是伪造的“API 成功证明”。", first_line=True)
add_table(doc, ["阶段", "关键指令（按实际任务整理）", "AI 初稿/建议", "人工修改", "核验与对应文件"], [
    ["评测复现", "按冻结协议检查数据、阈值和结果；不得改写 test；保存修复前后对照", "给出固定 split 与 72 配置的检查清单，建议把 test 调参作为捷径", "拒绝在 test 上调参；保留 *_pre_fix；阈值只从开发集选择", "gate7_*；gate7_1_fix_report.md"],
    ["中文边界", "为汉字紧贴 CARD/TXN 的中文请求和确认流程补回归；未确认不能动账", "建议把中文确认词直接加入全局 YES_WORDS", "改为只在待确认状态接受；不改全局词表", "test_demo_release.py；src/gate8/agent.py"],
    ["API 验证", "验证 DeepSeek 只做翻译/润色；失败不能绕过路由、工具和权限；不伪造成功", "初版只用 24 tokens，reasoning 耗尽后返回空文本", "按真实 smoke 调整为 256/320/420；保留失败日志与回退路径", "full_demo_api_smoke.log；full_demo_api_success.png"],
    ["材料与安全", "按课程指南检查材料；删除 API Key 与访问令牌；控制提交包 ≤20MB；按‘组别-报告题’命名", "初版提交包含 .venv、模型缓存和历史结果，达到 272MB，且包含本机 Key", "删除 Key/token；移除 .venv、模型权重、缓存和历史结果；只留报告、PPT 与核心源码", "group_package_build.log；README_SUBMISSION.md"],
], widths=[1.7, 4.0, 2.9, 3.7, 3.8], size=8.0)
add_caption(doc, "表 6  AI 使用与人工改写记录。表中指令为实际任务的摘要；AI 输出没有替代实验数据和结果复核。")
add_body(doc, "AI 建议的检查不是“看起来合理”，而是可执行证据：122 项测试、预检脚本、真实 API smoke、卡片/取消运行截图、ZIP testzip 和真实 Key 扫描。为了让检查结果可追溯，项目保留了 logs/、results/、figures/ppt_final_analysis/ 中的运行记录及图注；正文中的数值不来自 AI 的口头总结。")
add_image(doc, "full_demo_api_success.png", "图 6  AI 语言层真实运行：DeepSeek 增强模式下的中文卡片查询。意图/OOS、工具和确认仍由本地系统控制；截图不含 API Key。", 6.0)
add_image(doc, "full_demo_api_cancel.png", "图 7  AI 语言层真实运行：取消转账需二次确认，输入“确认”后才变为 cancelled。截图不含 API Key。", 6.0)
add_body(doc, "开发辅助对话中包含本机路径和调试信息，未原样放入正文；上表保留了关键指令、修改和核验记录，图 6/7 保留 AI 模块实际运行截图。这一处理避免把 API Key 或本机配置随报告提交。")

# 10
add_heading(doc, "10 个人贡献说明", 1)
add_body(doc, "本组两人，总体贡献按 1:1 记账；汇报由叶晨阳完成。以下分工按项目记录整理，两人均能解释数据、方法、结果和限制。")
add_table(doc, ["成员", "贡献比例", "主要工作", "汇报/答辩"], [
    ["周航北", "50%", "数据划分与协议、Gate3–Gate7 编码器/B4/LoRA/多种子实验、RejectOnly 归因、代码与测试、结果和提交包检查", "补充问答"],
    ["叶晨阳", "50%", "前期文献与相关工作、客服 Agent 场景与工具链、中文界面/演示脚本、报告与 PPT 整理、图表校对", "现场汇报"],
], widths=[2.0, 1.8, 9.5, 2.0], size=9)
add_caption(doc, "表 7  个人贡献与汇报分工。总分 100%；两人均可解释处理过程与检查方法。")
add_body(doc, "共同完成的检查包括：冻结结果与图表数值一致性、API 失败/无 Key 回退、122 项测试、提交包不包含 API Key、PPT 页数和报告引用检查。")

# 11
add_heading(doc, "11 结论与后续工作", 1)
add_body(doc, "本项目的核心结论有四条。第一，跨数据集的编码器表现没有绝对赢家，BANKING77 的细粒度银行意图才是与客服主线的结合点；第二，B4-RejectOnly 的收益在开发集、历史 test 和多种子配对中方向一致，但不能夸大为跨支持集保证；第三，Qwen LoRA 的三种子均值仅小幅高于 Frozen，且 seed42 是负结果；第四，分类 F1 与 Agent TSR 不单调，安全执行的价值不能只用分类准确率衡量。")
add_body(doc, "后续工作应优先做新的独立 unknown-class 协议和盲测、真实批次的负例质量修复、更多 seed 与 bootstrap、dispute/澄清覆盖，以及在独立任务集上重新评估 DeepSeek 语言层；在获得新 blind test 之前，不再用当前历史 test 调参。")
add_body(doc, "本项目已经将可复现实验、受约束 Agent 和安全演示流程接入一个可提交的发行包，但也明确保留负结果、数据重复和方法限制；这比把结果包装成“全面领先”更接近课程训练的目标。")

# References
add_heading(doc, "参考文献", 1)
refs = [
    "[1] Larson S., Mahendran A., Peper J. J., et al. An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. EMNLP-IJCNLP 2019. https://github.com/clinc/oos-eval",
    "[2] Casanueva I., Temcinas T., Gerz D., et al. Efficient Intent Detection with Dual Sentence Encoders. NLP4ConvAI 2020. https://huggingface.co/datasets/PolyAI/banking77",
    "[3] FitzGerald J., Hench C., Peris C., et al. MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages. ACL 2022. https://huggingface.co/datasets/AmazonScience/massive",
    "[4] Zhang Y., et al. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. Technical Report, 2025. https://arxiv.org/abs/2506.05176",
    "[5] Warner B., et al. Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference. ACL 2025. https://aclanthology.org/2025.acl-long.127/",
    "[6] Chen P., Wang C. On Collaborating Small and Large Models For Few-shot Intent Detection. EMNLP 2025 Findings. https://aclanthology.org/2025.findings-emnlp.749/",
    "[7] Sali B., Toraman C. Navigating the Unknown: Intent Classification and Out-of-Distribution Detection Using Large Language Models. EMNLP 2025 Findings. https://aclanthology.org/2025.findings-emnlp.791/",
    "[8] Sun S., Sang S. Cost-Efficient Intent Classification via Semantic-Candidate Adaptation and Selective Capability Routing. EMNLP 2026 Industry. https://aclanthology.org/2026.emnlp-industry.257/",
    "[9] DeepSeek. DeepSeek API Documentation. https://api-docs.deepseek.com/ （仅作为可选中文语言层；不用于分类评测）",
]
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(ref)
    set_cn_font(r, "宋体", 9)

# Appendix A
add_heading(doc, "附录 A 复现环境与代码结构", 1)
add_body(doc, "复核环境：Windows 11、Python 3.14.4、PyTorch 2.11.0+cu128、NVIDIA GeForce RTX 5070 Laptop GPU；原工作目录有 .venv，但最终提交包不包含它（为满足 20MB 限制）。由于基础 Qwen/GTE 权重约 1.94GB，不进入提交包；运行完整模型需要本机 data/model_cache。")
code_block(doc, [
    "src/",
    "  prepare_data.py          # 官方数据读取、split、支持集与泄漏审计",
    "  gate3/                   # 4 编码器 × 3 数据集 × 2 shot × 3 方法矩阵",
    "  gate4/                   # B4 路由器与 SQLite 虚构银行工具",
    "  gate5/agent_v2.py        # 原型/近邻/拒识/状态机/确认",
    "  gate6/, gate7/           # LoRA、B4 多种子、阈值修复",
    "  gate8/, gate8_2/         # 完整客服 Agent、中文适配、DeepSeek 语言层",
    "tests/test_demo_release.py # 中文 ID、确认、越权、OOS、无 Key、超时",
    "reports/                   # 冻结报告与最终研究总结",
    "figures/ppt_final_analysis/ # 图表、源 CSV 与口径说明",
    "app_gate8.py               # 课堂展示工作台",
])
add_body(doc, "复现顺序：先核对 data/manifest 中的 split 与 SHA-256，再读取 results 中的冻结结果；运行 python -m unittest discover -s tests 检查 122 项回归；运行 preflight_demo.py 检查模型、缓存、KB 和路由；如要运行 API 模式，再从 configs/demo_api.env.example 复制并填入自己的 Key。")
add_body(doc, "提交包不包含 data/raw、session DB、临时日志和 API Key；核心源码在 src/、tests/ 中；完整图表源文件仍在工作目录 results/、figures/ 中。")

# Appendix B
add_heading(doc, "附录 B 关键代码", 1)
add_body(doc, "以下只摘录与报告结论最相关、也最容易被误改的三段代码；完整模块见 src/。")
add_body(doc, "（1）中文紧贴编号的 Unicode 边界：", first_line=False)
code_block(doc, [
    "# src/gate5/agent_v2.py",
    'CARD_RE = re.compile(r"(?<![A-Za-z0-9])CARD-\\d{4,}(?![A-Za-z0-9])", re.IGNORECASE)',
    'TXN_RE = re.compile(r"(?<![A-Za-z0-9])TXN-\\d{4,}(?![A-Za-z0-9])", re.IGNORECASE)',
    "# 不使用 \\b：在 “我的卡CARD-1002还没到” 中，\\b 会把汉字视为词内字符。",
])
add_body(doc, "（2）只有存在待确认动作时才接受中文控制词：", first_line=False)
code_block(doc, [
    "# src/gate8/agent.py（节选）",
    "if self.state.awaiting_confirmation:",
    "    command = self._confirmation_command(text)",
    "    if command:",
    "        turn = super().handle(command)",
    "    # 未确认不调用 cancel/activate 等资金工具",
    "",
    "def _confirmation_command(cls, text):",
    '    c = cls._normalize_control(text)',
    '    if c in {"确认", "确定", "是的", "Confirm.", "confirm"}:',
    '        return "yes"',
    '    if c in {"取消", "不用了", "否", "no"}:',
    '        return "no"',
])
add_body(doc, "（3）新增 demo 回归测试（节选）：", first_line=False)
code_block(doc, [
    "# tests/test_demo_release.py（覆盖范围）",
    "test_card_query_is_read_only",
    "test_cancel_requires_confirmation",
    "test_chinese_confirmation_changes_pending_to_cancelled",
    "test_repeated_cancel_is_idempotent",
    "test_ownership_and_oos_do_not_call_funds_tools",
    "test_no_key_mode_is_blocked",
    "test_timeout_is_reported",
    "test_registry_and_threshold_pairing",
])
add_body(doc, "完整代码、测试和运行脚本见提交包中的 src/、tests/、app_gate8.py、preflight_demo.py 与 start_full_demo.ps1。")

doc.save(OUT)
print(OUT)


