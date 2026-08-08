"""Revise the DICFL manuscript theory into a utility-first constrained-fairness loop."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from lxml import etree


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
MML_NS = "http://www.w3.org/1998/Math/MathML"


def full_text(paragraph) -> str:
    return "".join(
        node.text or ""
        for node in paragraph._p.iter()
        if etree.QName(node).localname in {"t", "instrText"}
    )


def replace_paragraph_text(paragraph, text: str) -> None:
    sample_rpr = None
    for run in paragraph._p.findall(qn("w:r")):
        rpr = run.find(qn("w:rPr"))
        if rpr is not None:
            sample_rpr = copy.deepcopy(rpr)
            break
    ppr = paragraph._p.find(qn("w:pPr"))
    for child in list(paragraph._p):
        if child is not ppr:
            paragraph._p.remove(child)
    run = OxmlElement("w:r")
    if sample_rpr is not None:
        run.append(sample_rpr)
    text_node = OxmlElement("w:t")
    text_node.set(qn("xml:space"), "preserve")
    text_node.text = text
    run.append(text_node)
    paragraph._p.append(run)


def mathml_to_omml(mathml: str, xslt_path: Path):
    transform = etree.XSLT(etree.parse(str(xslt_path)))
    root = etree.fromstring(mathml.encode("utf-8"))
    result = transform(root)
    return parse_xml(etree.tostring(result.getroot()))


def replace_equation(paragraph, mathml: str, number: str, xslt_path: Path) -> None:
    ppr = paragraph._p.find(qn("w:pPr"))
    for child in list(paragraph._p):
        if child is not ppr:
            paragraph._p.remove(child)

    tab_left = OxmlElement("w:r")
    tab_left.append(OxmlElement("w:tab"))
    paragraph._p.append(tab_left)
    paragraph._p.append(mathml_to_omml(mathml, xslt_path))
    tab_right = OxmlElement("w:r")
    tab_right.append(OxmlElement("w:tab"))
    paragraph._p.append(tab_right)
    num_run = OxmlElement("w:r")
    num_text = OxmlElement("w:t")
    num_text.text = f"({number})"
    num_run.append(num_text)
    paragraph._p.append(num_run)


def replace_paragraph_segments(paragraph, segments, xslt_path: Path) -> None:
    sample_rpr = None
    for run in paragraph._p.findall(qn("w:r")):
        rpr = run.find(qn("w:rPr"))
        if rpr is not None:
            sample_rpr = copy.deepcopy(rpr)
            break
    ppr = paragraph._p.find(qn("w:pPr"))
    for child in list(paragraph._p):
        if child is not ppr:
            paragraph._p.remove(child)
    for kind, value in segments:
        if kind == "text":
            run = OxmlElement("w:r")
            if sample_rpr is not None:
                run.append(copy.deepcopy(sample_rpr))
            text_node = OxmlElement("w:t")
            text_node.set(qn("xml:space"), "preserve")
            text_node.text = value
            run.append(text_node)
            paragraph._p.append(run)
        elif kind == "math":
            paragraph._p.append(mathml_to_omml(value, xslt_path))
        else:
            raise ValueError(f"Unknown segment type: {kind}")


def assert_anchor(paragraphs, index: int, expected: str) -> None:
    actual = full_text(paragraphs[index])
    if expected not in actual:
        raise RuntimeError(
            f"Paragraph {index} anchor mismatch: expected {expected!r}, got {actual[:160]!r}"
        )


def mml(content: str) -> str:
    return f'<math xmlns="{MML_NS}" display="block"><mrow>{content}</mrow></math>'


def imml(content: str) -> str:
    return f'<math xmlns="{MML_NS}" display="inline"><mrow>{content}</mrow></math>'


def sub(base: str, index: str) -> str:
    return f"<msub><mi>{base}</mi><mi>{index}</mi></msub>"


def call(content: str, arg: str = "t") -> str:
    return f"{content}<mfenced><mi>{arg}</mi></mfenced>"


T0_M = "<msub><mi>T</mi><mn>0</mn></msub>"
QI_M = call(sub("q", "i"))
CI_M = call(sub("C", "i"))
TI_M = call(sub("T", "i"))
UI_M = call(sub("U", "i"))
DI_M = call(sub("d", "i"))
THETAI_M = call(sub("θ", "i"))
PI_M = call(sub("p", "i"))
AI_M = sub("A", "i")
CI_COEF_M = sub("c", "i")
XI_M = call(sub("x", "i"))
EI_M = call(sub("e", "i"))
YI_M = call(sub("Y", "i"))
RMIN_M = "<msubsup><mi>r</mi><mi>i</mi><mrow><mi>m</mi><mi>i</mi><mi>n</mi></mrow></msubsup>"
PMIN_M = "<msub><mi>p</mi><mrow><mi>m</mi><mi>i</mi><mi>n</mi></mrow></msub>"
PMAX_M = "<msub><mi>p</mi><mrow><mi>m</mi><mi>a</mi><mi>x</mi></mrow></msub>"
PSTAR_M = "<msubsup><mi>p</mi><mi>i</mi><mo>*</mo></msubsup><mfenced><mi>t</mi></mfenced>"
VART_M = "<mi>ϑ</mi><mo>=</mo><mfenced><mrow>" + T0_M + "<mo>,</mo><mi>α</mi><mo>,</mo><mi>β</mi></mrow></mfenced>"


EQ15 = mml(
    "<munder><mi mathvariant='normal'>max</mi><mrow><mi mathvariant='bold'>x</mi><mo>,</mo><mi mathvariant='bold'>p</mi></mrow></munder>"
    "<msub><mi>U</mi><mi>P</mi></msub><mo>=</mo>"
    "<mi>B</mi><mfenced><msub><mi>Q</mi><mrow><mi>F</mi><mi>L</mi></mrow></msub><mfenced><mi>T</mi></mfenced></mfenced>"
    "<mo>-</mo><mi>μ</mi>"
    "<munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>T</mi></munderover>"
    "<munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
    "<msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>C</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced>"
    "<mo>-</mo>"
    "<munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>T</mi></munderover>"
    "<munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>"
    "<msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>T</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced>"
)


EQ16 = f"""<math xmlns="{MML_NS}" display="block"><mtable columnalign="left">
<mtr><mtd><mrow><mn>0</mn><mo>≤</mo><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>≤</mo><msub><mi>e</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>,</mo><mspace width="0.5em"/><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>∈</mo><mfenced open="{{" close="}}"><mrow><mn>0</mn><mo>,</mo><mn>1</mn></mrow></mfenced><mo>;</mo></mrow></mtd></mtr>
<mtr><mtd><mrow><msub><mi>p</mi><mrow><mi>m</mi><mi>i</mi><mi>n</mi></mrow></msub><mo>≤</mo><msub><mi>p</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>≤</mo><msub><mi>p</mi><mrow><mi>m</mi><mi>a</mi><mi>x</mi></mrow></msub><mo>;</mo></mrow></mtd></mtr>
<mtr><mtd><mrow><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>U</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>≥</mo><mn>0</mn><mo>;</mo></mrow></mtd></mtr>
<mtr><mtd><mrow><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>≤</mo><mi>M</mi><mo>,</mo><mspace width="0.5em"/><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>T</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>≤</mo><msub><mi>B</mi><mi>t</mi></msub><mo>;</mo></mrow></mtd></mtr>
<mtr><mtd><mrow><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>T</mi></munderover><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>T</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>≤</mo><msub><mi>B</mi><mrow><mi>t</mi><mi>o</mi><mi>t</mi><mi>a</mi><mi>l</mi></mrow></msub><mo>;</mo></mrow></mtd></mtr>
<mtr><mtd><mrow><munder><mi mathvariant="normal">liminf</mi><mrow><mi>L</mi><mo>→</mo><mi>∞</mi></mrow></munder><mfrac><mrow><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>L</mi></munderover><mi mathvariant="normal">E</mi><mfenced><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced></mfenced></mrow><mrow><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>L</mi></munderover><mi mathvariant="normal">E</mi><mfenced><msub><mi>e</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced></mfenced></mrow></mfrac><mo>≥</mo><msubsup><mi>r</mi><mi>i</mi><mrow><mi>m</mi><mi>i</mi><mi>n</mi></mrow></msubsup><mo>,</mo><mspace width="0.5em"/><mi>∀</mi><mi>i</mi><mo>.</mo></mrow></mtd></mtr>
</mtable></math>"""


EQ17 = mml(
    "<msub><mi>T</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>=</mo><msub><mi>T</mi><mn>0</mn></msub>"
    "<mo>+</mo><mi>α</mi><msub><mi>q</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced>"
    "<mo>-</mo><mi>β</mi><msub><mi>C</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><mo>.</mo>"
)


EQ18 = mml(
    "<msub><mi>U</mi><mi>i</mi></msub><mfenced><mrow><mi>t</mi><mo>;</mo><msub><mi>p</mi><mi>i</mi></msub></mrow></mfenced><mo>=</mo><msub><mi>T</mi><mn>0</mn></msub>"
    "<mo>+</mo><mi>α</mi><msub><mi>d</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>p</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced>"
    "<mo>-</mo><mfenced open='[' close=']'><mrow><mi>β</mi><msub><mi>θ</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>A</mi><mi>i</mi></msub><mo>+</mo><msub><mi>c</mi><mi>i</mi></msub></mrow></mfenced>"
    "<msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mfenced><mi>t</mi></mfenced><mo>.</mo>"
)


EQ19 = mml(
    "<msubsup><mi>p</mi><mi>i</mi><mo>*</mo></msubsup><mfenced><mi>t</mi></mfenced><mo>=</mo>"
    "<msub><mi>Π</mi><mrow><mfenced open='[' close=']'><mrow><msub><mi>p</mi><mrow><mi>m</mi><mi>i</mi><mi>n</mi></mrow></msub><mo>,</mo><msub><mi>p</mi><mrow><mi>m</mi><mi>a</mi><mi>x</mi></mrow></msub></mrow></mfenced></mrow></msub>"
    "<mfenced><mfrac><mrow><mi>α</mi><msub><mi>d</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced></mrow><mrow><mn>2</mn><mfenced open='[' close=']'><mrow><mi>β</mi><msub><mi>θ</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced><msub><mi>A</mi><mi>i</mi></msub><mo>+</mo><msub><mi>c</mi><mi>i</mi></msub></mrow></mfenced></mrow></mfrac></mfenced><mo>.</mo>"
)


EQ26 = mml(
    "<mi>Δ</mi><msub><mi>R</mi><mi>i</mi></msub><mfenced><mrow><mi>t</mi><mo>|</mo><msub><mi>A</mi><mi>t</mi></msub></mrow></mfenced><mo>=</mo>"
    "<mi>Δ</mi><msub><mi>B</mi><mi>i</mi></msub><mfenced><mrow><mi>t</mi><mo>|</mo><msub><mi>A</mi><mi>t</mi></msub></mrow></mfenced>"
    "<mo>-</mo><mi>α</mi><msub><mi>q</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced>"
    "<mo>-</mo><mfenced open='(' close=')'><mrow><mi>μ</mi><mo>-</mo><mi>β</mi></mrow></mfenced><msub><mi>C</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced>"
    "<mo>-</mo><msub><mi>T</mi><mn>0</mn></msub><mo>.</mo>"
)


EQ44 = mml(
    "<munder><mi mathvariant='normal'>limsup</mi><mrow><mi>L</mi><mo>→</mo><mi>∞</mi></mrow></munder>"
    "<mfrac><mn>1</mn><mi>L</mi></mfrac>"
    "<munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>L</mi></munderover>"
    "<mi mathvariant='normal'>E</mi><mfenced open='[' close=']'><mrow>"
    "<munder><mo>∑</mo><mrow><mi>i</mi><mo>∈</mo><msub><mi>A</mi><mi>t</mi></msub></mrow></munder>"
    "<msub><mi>T</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced></mrow></mfenced>"
    "<mo>≤</mo><mi>b</mi><mo>.</mo>"
)


EQ45 = mml(
    "<munder><mi mathvariant='normal'>liminf</mi><mrow><mi>L</mi><mo>→</mo><mi>∞</mi></mrow></munder>"
    "<mfrac><mrow><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>L</mi></munderover>"
    "<mi mathvariant='normal'>E</mi><mfenced open='[' close=']'><mrow><msub><mi>x</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced></mrow></mfenced></mrow>"
    "<mrow><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>L</mi></munderover>"
    "<mi mathvariant='normal'>E</mi><mfenced open='[' close=']'><mrow><msub><mi>e</mi><mi>i</mi></msub><mfenced><mi>t</mi></mfenced></mrow></mfenced></mrow></mfrac>"
    "<mo>≥</mo>" + RMIN_M + "<mo>,</mo><mspace width='0.5em'/><mi>∀</mi><mi>i</mi><mo>:</mo>"
    "<msub><mover><mi>e</mi><mo>¯</mo></mover><mi>i</mi></msub><mo>&gt;</mo><mn>0</mn><mo>.</mo>"
)


REPLACEMENTS = {
    4: "摘要：边缘设备网络中的联邦学习能够在不集中原始数据的条件下实现多客户端协同建模，但多轮本地计算与模型通信仍会在动态能源结构下产生显著碳排放。现有绿色联邦学习研究主要从能效优化、碳感知客户端选择、资源调度和模型规模适配角度降低训练碳排放，较少同时刻画自利客户端的参与响应、平台支付成本与长期参与约束。针对这一问题，本文提出动态激励与碳感知联邦学习机制（Dynamic Incentive and Carbon-aware Federated Learning，DICFL），将动态碳强度、数据价值、设备能耗、私人成本、训练负载比例和平台预算纳入统一框架。平台首先发布由贡献奖励与碳成本惩罚构成的支付规则，客户端据此形成唯一的效用最大化训练强度响应；随后，平台以模型边际收益、碳成本和支付成本构造绿色净价值，并在个体理性、客户端容量、单轮预算、总预算及可用性感知最低参与率约束下选择客户端。长期参与公平不再通过额外支付补偿实现，而是作为约束由参与亏欠队列进入漂移加惩罚决策，从而避免公平补偿抬高支付却降低平台选择价值的反向作用。本文进一步给出客户端响应唯一性、单轮FPTAS近似界以及长期预算与参与约束保证，形成从支付发布、客户端响应、平台选择到队列更新的理论闭环。",
    13: "为解决上述问题，本文提出动态激励与碳感知联邦学习机制（Dynamic Incentive and Carbon-aware Federated Learning，DICFL）。在每一轮训练中，平台根据数据价值、动态碳强度和设备私人成本发布参数化支付规则；客户端在被选条件下通过效用最大化形成训练强度响应；平台再依据模型边际收益、碳成本与支付成本构造绿色净价值，并在个体理性、客户端容量、单轮预算、总预算和长期参与约束下完成选择。本文将支付激励与参与公平明确解耦：支付函数负责诱导训练强度并保证个体理性，公平性则通过可用性感知最低选择率和参与亏欠队列进入平台选择，避免以额外补偿支付重复干预选择结果。",
    14: "本文的主要贡献概括如下。第一，构建动态碳强度驱动的边缘联邦训练模型，将客户端选择、训练负载比例、设备能耗、动态碳强度和数据价值共同纳入轮次级决策。第二，设计面向自利客户端的碳感知支付函数，并在给定支付参数下推导具有唯一性的训练强度最优响应，明确个体理性成立的条件。第三，建立平台净效用最大化模型，将长期参与公平表述为可用性感知约束，并通过预算队列和参与亏欠队列构造统一的漂移加惩罚选择价值；在此基础上，给出带基数与预算约束的FPTAS、单轮近似界和长期约束保证。第四，构建面向模型性能、碳排放、平台效用、支付成本和参与公平的实验验证框架，以检验各理论环节及其适用边界。",
    23: "本文设计了面向客户端理性参与的动态碳感知支付函数。支付由基础补贴、数据贡献奖励和动态碳成本惩罚构成，用于改变客户端训练强度的收益结构并满足个体理性。历史参与状态不再进入支付，以避免公平补偿增加平台支付成本后反而降低客户端选择价值；长期参与公平由独立的可用性感知约束和参与亏欠队列实现。",
    24: "本文推导了给定支付规则下的客户端训练强度响应函数，并证明在正成本曲率条件下客户端效用严格凹，因而最优响应唯一。该响应表明训练强度与数据价值正相关，与动态碳强度、设备能耗和私人成本负相关，从而为DICFL的低碳调节提供可解释的微观基础。",
    25: "本文构造了与平台净效用一致的线性化绿色净价值，并将预算压力与参与亏欠作为影子价格加入同一漂移加惩罚目标。在满足个体理性、预算和客户端容量约束的候选集合上，平台通过带基数约束的FPTAS完成单轮客户端选择，避免将事后稳定补齐误认为原目标下的近似最优解。",
    26: "本文构建了面向碳效率、平台效用、支付成本、模型性能和长期参与公平的实验验证框架。实验分别检验支付诱导、训练强度响应、FPTAS最优性差距、预算队列和参与亏欠队列的作用，并通过多基线、多随机种子、消融和敏感性分析评估DICFL的有效性与证据边界。",
    41: "第t轮中，客户端i的单轮碳排放定义如下。该式来自“碳排放=能耗×电网碳强度”的核算恒等式：A_i p_i^2(t)是设备在给定训练强度下的计算与通信等效能耗代理，θ_i(t)将该能耗转换为二氧化碳当量，x_i(t)保证只有实际入选并执行训练的客户端才产生本轮训练碳排放。二次负载项用于描述计算和通信开销随有效模型宽度或训练负载增加而凸增；实验中应通过设备功率与传输日志校准A_i，而不将其解释为与硬件无关的物理定律。",
    73: "平台的首要目标是在整个训练周期内最大化平台净效用，即在终端模型收益、训练碳成本和支付支出之间进行权衡。长期参与公平不作为额外奖励叠加到支付函数中，而作为可用性感知最低选择率约束进入可行域。由此，平台目标与公平要求分别承担“优化目标”和“长期约束”的角色，避免同一公平因素同时改变客户端支付和平台选择价值。平台动态优化问题表述为：",
    75: "其中，B(Q_FL(T))表示训练结束时由累计有效贡献带来的终端模型收益，μ>0为碳成本在平台效用尺度上的权重，C_i(t)和T_i(t)分别为候选客户端在被选条件下产生的碳排放与平台支付。支付在平台净效用中是实际支出，因此必须扣除。若另外报告社会福利，则应将平台效用与客户端效用相加，支付作为主体间转移会相互抵消；本文不以社会福利替代式（15）的平台净效用，也不在同一目标中重复扣除客户端私人成本。",
    77: "式（16）依次限定客户端可用性与二元选择、训练强度边界、个体理性、单轮客户端容量、单轮支付预算、全过程硬总预算以及可用条件下的长期最低选择率。最低选择率必须位于预算、容量、可用性和个体理性共同决定的可行域内部。由于该问题同时包含离散选择、连续训练强度、时变碳强度和跨轮约束，直接求解多轮离线全局最优具有较高复杂度。第4章因此将问题分解为“给定支付规则的客户端最优响应”和“带长期影子价格的单轮平台选择”，并通过虚拟队列把长期约束重新接入每轮决策。",
    80: "基于第3章的平台净效用模型，DICFL形成由平台和客户端共同参与的两阶段在线机制。平台先发布参数化支付规则；客户端在被选条件下形成唯一的效用最大化训练强度响应；平台再基于响应结果计算绿色净价值，并在个体理性、预算、容量和长期参与约束下选择客户端。训练完成后，平台聚合模型并更新累计贡献、累计支付及虚拟队列，进入下一轮。该结构使支付诱导、客户端响应、平台选择和长期约束处于同一决策闭环。DICFL满足以下设计要求：",
    81: "动态低碳性。支付和平台选择价值均应响应轮次级碳强度，降低高碳训练的强度或选择优先级。",
    82: "模型有效性。平台不能只追求低碳，而应通过边际模型收益保留对高价值数据和关键数据分布的选择激励。",
    83: "个体理性与响应可解释性。候选客户端只有在最优响应下获得非负效用时才可进入选择集合；给定支付参数时，训练强度响应应具有存在性、唯一性和明确的比较静态性质。",
    84: "预算可行性。平台每轮支付不得超过有效单轮预算，整个有限训练周期的累计支付不得超过硬总预算。",
    85: "长期参与公平。对于持续可用且满足个体理性的客户端，机制应在系统可行范围内保证最低选择率；该要求作为长期约束进入平台选择，而不通过额外公平支付实现。",
    86: "4.2 动态碳感知支付函数与个体理性",
    87: "支付函数的作用是改变客户端训练强度的收益结构并补偿其参与成本，而不是直接承担长期公平分配。令q_i(t)=d_i(t)p_i(t)表示客户端i在第t轮的有效训练贡献，C_i(t)=θ_i(t)A_i p_i^2(t)表示其对应碳排放，平台向被选客户端支付：",
    89: "其中，T_0≥0为固定参与补贴，α≥0为有效训练贡献的单位奖励，β≥0为支付中的碳成本惩罚系数。式（17）不包含历史被选次数或参与亏欠项，因此在数据价值、训练强度和碳排放相同的条件下，客户端不会仅因历史参与较少而获得额外支付。长期参与公平由式（16）的最低选择率约束以及后续参与亏欠队列实现。",
    90: "贡献奖励使高数据价值客户端承担更高训练强度时能够获得相应补偿；碳成本惩罚则提高高碳训练的相对代价。由于公平不再进入支付函数，平台不会出现“为低参与客户端增加补偿，却又因支付上升而降低其净选择价值”的反向作用。支付函数只负责客户端侧的响应与个体理性，平台是否选择该客户端仍由模型边际收益、碳成本、支付成本和长期约束共同决定。",
    91: "4.3 客户端唯一最优训练强度响应",
    92: "在第t轮，平台公布支付参数ϑ=(T_0,α,β)。客户端观察本地数据价值d_i(t)、动态碳强度θ_i(t)、设备能耗系数A_i和私人成本系数c_i，并在被选条件下从[p_min,p_max]中选择训练强度。平台不假设客户端会无条件接受任意训练任务，而是利用支付规则改变其收益结构；客户端的响应最优性仅针对给定参数和可观测状态，不等同于私有类型真实报告意义下的激励相容或Stackelberg均衡。",
    93: "将式（17）代入客户端效用定义（14），得到：",
    95: "引理1（训练强度响应的存在性与唯一性）。若βθ_i(t)A_i+c_i>0，则式（18）关于p_i(t)严格凹，在紧致区间[p_min,p_max]上存在唯一最优解：",
    97: "证明：式（18）对p_i(t)的一阶导数为αd_i(t)-2[βθ_i(t)A_i+c_i]p_i(t)，二阶导数为-2[βθ_i(t)A_i+c_i]<0。因此，无约束驻点唯一；将该驻点投影到闭区间[p_min,p_max]即可得到式（19）。若最优响应下U_i(t;p_i^*)<0，则客户端不满足个体理性，平台将其排除在候选集合之外。证毕。",
    98: "式（19）给出清晰的比较静态关系：最优训练强度随数据价值和贡献奖励系数增大而提高，随碳强度、设备能耗、私人成本和碳惩罚系数增大而降低；当无约束驻点越过模型宽度边界时，投影算子使响应分别停留在p_min或p_max。由此，DICFL将模型规模适配解释为自利客户端在平台支付规则下的内生响应，而不是平台事后任意指定的负载。",
    101: "设支付机制参数向量为ϑ=(T_0,α,β)。本文将ϑ视为平台在训练开始前依据任务预算和验证集选择确定的外生机制参数，不把它作为每轮背包问题中的决策变量。给定ϑ后，客户端按照式（19）形成被选条件下的唯一训练强度响应，平台再求解客户端集合。因此，本节证明的是给定参数化支付规则下的平台在线选择性质，不主张ϑ本身构成平台多轮效用的全局最优解或博弈均衡。",
    118: "在给定ϑ后，支付函数写为T_i(t)=T_0+αq_i(t)-βC_i(t)，其中T_0为固定参与补贴，α≥0为贡献奖励系数，β≥0为支付中的碳惩罚系数。将该支付函数代入式（25），得到：",
    152: "式（37）的第一项对应平台线性化绿色净收益，第二项是长期预算压力的影子价格，第三项是客户端参与亏欠的影子价格。本文不再在支付函数中设置历史参与补偿，因此长期公平只通过Y_i(t)进入平台选择：当某个可用客户端的历史选择率低于r_i^min时，其队列增大并提高后续选择价值；当约束逐步得到满足时，该加成自动减弱。这样既避免公平因素被重复计算，也使公平代价可以通过平台净效用变化和参与队列状态被明确观测。",
    198: "前述模型形成了“平台发布支付—客户端形成唯一最优响应—平台构造绿色净价值—FPTAS选择—预算与参与队列更新”的闭环。理论结论分别对应三个不同层次：引理1刻画给定支付规则下的客户端响应；命题1给出同一轮、同一候选状态和同一可行域内的选择近似界；命题2在严格可行性和有界性条件下保证长期预算与参与约束。三类结论互不替代，也不被扩展为多轮离线全局最优性。由此得到以下可检验性质：",
    199: "DICFL具有动态碳响应性。在其他条件不变时，碳强度上升会通过式（19）降低客户端最优训练强度，并通过式（30）提高平台承担的碳成本；因此高碳客户端既可能获得较窄子模型，也可能在绿色净价值不足时不被选择。该性质应分别通过训练强度—碳强度关系和选择概率—碳强度关系进行验证。",
    200: "DICFL具有数据贡献敏感性。数据价值提高会增加客户端的最优训练强度和候选贡献，但更高贡献同时会增加支付及碳排放。平台最终依据边际模型收益扣除碳成本和支付成本后的净价值进行选择，因而高数据价值并不自动等同于必然入选，而是在统一效用尺度下获得更高的潜在选择优势。",
    201: "DICFL具有可解释的碳惩罚调节作用。β影响客户端响应和支付结构，μ则表示平台对真实碳排放的效用权重。条件0≤β<μ保证在其他状态固定时，碳排放上升不会提高平台边际净收益。β与μ承担不同角色，实验中应分别敏感性分析，不应将二者合并为一个缺乏经济含义的权重。",
    202: "DICFL具有约束化的长期参与公平。最低选择率r_i^min定义公平要求，参与队列Y_i(t)刻画约束欠账，二者共同决定低参与客户端在平台选择中的影子价格。公平性不再依赖额外支付或无条件补齐，因此任何低净价值客户端只有在参与约束确实产生压力且仍满足个体理性、预算和容量约束时才会提高选择优先级。该机制允许通过无公平约束、不同r_i^min及不同ν设置估计公平价格，而不能声称公平在零效用代价下实现。",
    206: "实验部分围绕理论闭环分别检验五个问题。第一，DICFL能否在相近模型性能下改善平台净效用和碳效率。第二，支付规则是否诱导出式（19）预测的训练强度响应，并保持个体理性。第三，FPTAS相对于同轮精确整数规划的目标差距是否符合预设近似精度。第四，预算队列能否在预算压力实际活跃的配置下调节跨轮支付。第五，参与公平约束能否降低长期排除，以及相应的平台效用、碳排放、支付或收敛代价有多大。",
    211: "敏感性实验应系统考察α、β、μ、预算、采样率、数据异构程度、碳强度异构程度、权衡参数ν和最低选择率r_i^min。消融实验应至少包含去除碳惩罚、去除数据奖励、去除个体理性过滤、去除参与公平队列、固定模型规模以及精确整数规划对照。每组实验至少运行五个随机种子，并报告均值、标准差、效应量和置信区间。",
    216: "命题一：在碳强度异构明显的边缘设备网络中，DICFL通过训练强度响应和绿色净价值选择，有望在相近模型性能下减少总碳排放与单位精度碳排放。该命题需要与随机选择、仅模型规模适配和无激励碳感知选择在相同代码版本和随机种子下进行配对检验。",
    218: "命题三：动态碳感知支付函数能够改变客户端训练强度的收益结构，并使满足个体理性的低碳高价值客户端更具参与吸引力。该命题应通过训练强度响应、个体理性通过率、支付支出和平台净效用联合验证，而不能仅依据最终准确率判断。",
    219: "命题四：式（19）的训练强度响应具有可检验的单调性，即p_i^*随d_i提高而不减，随θ_i、A_i和c_i提高而不增。该性质应通过受控参数实验和实际训练日志共同验证，并报告投影到p_min或p_max造成的边界效应。",
    220: "命题五：可用性感知最低参与约束能够缓解长期排除，但通常需要付出平台净效用、支付、碳排放或收敛速度中的至少一种代价。实验应报告参与Gini、最低可用条件选择率、参与队列、平台净效用及公平价格，以判断公平改善是否来自约束机制而非无条件客户端补齐。",
    224: "本文围绕面向边缘设备网络碳减排目标的联邦学习激励问题提出DICFL。该框架以动态碳强度和异构子模型训练为基础，将自利客户端的训练强度响应、平台支付成本、个体理性、预算约束和长期参与约束纳入统一机制。平台通过碳感知支付诱导客户端形成内生训练强度，再以模型边际收益扣除碳成本与支付成本后的绿色净价值进行选择；参与公平则由最低选择率和参与亏欠队列独立实现。",
    225: "理论上，本文证明了给定支付参数时客户端训练强度响应的存在性与唯一性，建立了线性化FPTAS相对于同轮精确增广目标的近似界，并在严格可行性和有界性条件下给出了长期预算与可用性感知参与约束保证。上述结论分别对应客户端响应、单轮平台选择和多轮约束三个层次，共同形成闭环，但不被解释为私有类型真实性、Stackelberg均衡或多轮离线全局最优性。",
    226: "经验验证应与上述理论层次一一对应：通过受控状态检验训练强度比较静态，通过小规模精确整数规划测量FPTAS最优性差距，通过多数据集、多随机种子和活跃预算配置检验平台效用、碳排放、预算队列及公平价格。只有当这些证据在统一代码版本下成立时，才能据此评价DICFL相对于现有碳感知联邦学习和激励方法的增量价值。",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--xslt",
        type=Path,
        default=Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"),
    )
    args = parser.parse_args()

    document = Document(args.input)
    paragraphs = document.paragraphs
    if len(paragraphs) < 221:
        raise RuntimeError(f"Unexpected paragraph count: {len(paragraphs)}")

    anchors = {
        4: "摘要：",
        13: "为解决上述问题",
        14: "本文的主要贡献",
        65: "3.4 平台动态优化目标",
        73: "平台的目标",
        78: "4 Dynamic Incentive",
        86: "4.2 面向公平参与",
        91: "4.3 平台引导下",
        99: "4.4 具有近似保证",
        143: "4.4.2 长期预算与参与公平队列",
        197: "4.5 机制理论性质",
        203: "5 实验设计",
    }
    for index, expected in anchors.items():
        assert_anchor(paragraphs, index, expected)

    for index, text in REPLACEMENTS.items():
        replace_paragraph_text(paragraphs[index], text)

    replace_equation(paragraphs[74], EQ15, "15", args.xslt)
    replace_equation(paragraphs[76], EQ16, "16", args.xslt)
    replace_equation(paragraphs[88], EQ17, "17", args.xslt)
    replace_equation(paragraphs[94], EQ18, "18", args.xslt)
    replace_equation(paragraphs[96], EQ19, "19", args.xslt)
    replace_equation(paragraphs[119], EQ26, "26", args.xslt)
    replace_equation(paragraphs[177], EQ44, "44", args.xslt)
    replace_equation(paragraphs[179], EQ45, "45", args.xslt)

    q_definition = imml(QI_M + "<mo>=</mo>" + DI_M + PI_M)
    carbon_definition = imml(
        CI_M + "<mo>=</mo>" + THETAI_M + AI_M
        + "<msubsup><mi>p</mi><mi>i</mi><mn>2</mn></msubsup><mfenced><mi>t</mi></mfenced>"
    )
    payment_inline = imml(
        TI_M + "<mo>=</mo>" + T0_M + "<mo>+</mo><mi>α</mi>" + QI_M
        + "<mo>-</mo><mi>β</mi>" + CI_M
    )
    response_interval = imml(
        "<mfenced open='[' close=']'><mrow>" + PMIN_M + "<mo>,</mo>" + PMAX_M + "</mrow></mfenced>"
    )
    curvature = imml(
        "<mi>β</mi>" + THETAI_M + AI_M + "<mo>+</mo>" + CI_COEF_M + "<mo>&gt;</mo><mn>0</mn>"
    )
    first_derivative = imml(
        "<mi>α</mi>" + DI_M + "<mo>-</mo><mn>2</mn><mfenced open='[' close=']'><mrow><mi>β</mi>"
        + THETAI_M + AI_M + "<mo>+</mo>" + CI_COEF_M + "</mrow></mfenced>" + PI_M
    )
    second_derivative = imml(
        "<mo>-</mo><mn>2</mn><mfenced open='[' close=']'><mrow><mi>β</mi>" + THETAI_M
        + AI_M + "<mo>+</mo>" + CI_COEF_M + "</mrow></mfenced><mo>&lt;</mo><mn>0</mn>"
    )
    platform_benefit = imml(
        "<mi>B</mi><mfenced><msub><mi>Q</mi><mrow><mi>F</mi><mi>L</mi></mrow></msub><mfenced><mi>T</mi></mfenced></mfenced>"
    )
    beta_condition = imml("<mn>0</mn><mo>≤</mo><mi>β</mi><mo>&lt;</mo><mi>μ</mi>")

    inline_segments = {
        75: [
            ("text", "其中，"), ("math", platform_benefit),
            ("text", "表示训练结束时由累计有效贡献带来的终端模型收益，"),
            ("math", imml("<mi>μ</mi><mo>&gt;</mo><mn>0</mn>")),
            ("text", "为碳成本在平台效用尺度上的权重，"), ("math", imml(CI_M)),
            ("text", "和"), ("math", imml(TI_M)),
            ("text", "分别为候选客户端在被选条件下产生的碳排放与平台支付。支付在平台净效用中是实际支出，因此必须扣除。若另外报告社会福利，则应将平台效用与客户端效用相加，支付作为主体间转移会相互抵消；本文不以社会福利替代式（15）的平台净效用，也不在同一目标中重复扣除客户端私人成本。"),
        ],
        85: [
            ("text", "长期参与公平。对于持续可用且满足个体理性的客户端，机制应在系统可行范围内保证最低选择率"),
            ("math", imml(RMIN_M)),
            ("text", "；该要求作为长期约束进入平台选择，而不通过额外公平支付实现。"),
        ],
        87: [
            ("text", "支付函数的作用是改变客户端训练强度的收益结构并补偿其参与成本，而不是直接承担长期公平分配。令"),
            ("math", q_definition), ("text", "表示客户端i在第t轮的有效训练贡献，"),
            ("math", carbon_definition), ("text", "表示其对应碳排放，平台向被选客户端支付："),
        ],
        89: [
            ("text", "其中，"), ("math", imml(T0_M + "<mo>≥</mo><mn>0</mn>")),
            ("text", "为固定参与补贴，"), ("math", imml("<mi>α</mi><mo>≥</mo><mn>0</mn>")),
            ("text", "为有效训练贡献的单位奖励，"), ("math", imml("<mi>β</mi><mo>≥</mo><mn>0</mn>")),
            ("text", "为支付中的碳成本惩罚系数。式（17）不包含历史被选次数或参与亏欠项，因此在数据价值、训练强度和碳排放相同的条件下，客户端不会仅因历史参与较少而获得额外支付。长期参与公平由式（16）的最低选择率约束以及后续参与亏欠队列实现。"),
        ],
        92: [
            ("text", "在第t轮，平台公布支付参数"), ("math", imml(VART_M)),
            ("text", "。客户端观察本地数据价值"), ("math", imml(DI_M)),
            ("text", "、动态碳强度"), ("math", imml(THETAI_M)),
            ("text", "、设备能耗系数"), ("math", imml(AI_M)),
            ("text", "和私人成本系数"), ("math", imml(CI_COEF_M)),
            ("text", "，并在被选条件下从"), ("math", response_interval),
            ("text", "中选择训练强度。平台不假设客户端会无条件接受任意训练任务，而是利用支付规则改变其收益结构；客户端的响应最优性仅针对给定参数和可观测状态，不等同于私有类型真实报告意义下的激励相容或Stackelberg均衡。"),
        ],
        95: [
            ("text", "引理1（训练强度响应的存在性与唯一性）。若"), ("math", curvature),
            ("text", "，则式（18）关于"), ("math", imml(PI_M)),
            ("text", "严格凹，在紧致区间"), ("math", response_interval),
            ("text", "上存在唯一最优解："),
        ],
        97: [
            ("text", "证明：式（18）对"), ("math", imml(PI_M)),
            ("text", "的一阶导数为"), ("math", first_derivative),
            ("text", "，二阶导数为"), ("math", second_derivative),
            ("text", "。因此，无约束驻点唯一；将该驻点投影到闭区间"), ("math", response_interval),
            ("text", "即可得到式（19）。若最优响应下"),
            ("math", imml("<msub><mi>U</mi><mi>i</mi></msub><mfenced><mrow><mi>t</mi><mo>;</mo>" + PSTAR_M + "</mrow></mfenced><mo>&lt;</mo><mn>0</mn>")),
            ("text", "，则客户端不满足个体理性，平台将其排除在候选集合之外。证毕。"),
        ],
        101: [
            ("text", "设支付机制参数向量为"), ("math", imml(VART_M)),
            ("text", "。本文将其视为平台在训练开始前依据任务预算和验证集选择确定的外生机制参数，不把它作为每轮背包问题中的决策变量。给定该参数后，客户端按照式（19）形成被选条件下的唯一训练强度响应，平台再求解客户端集合。因此，本节证明的是给定参数化支付规则下的平台在线选择性质，不主张支付参数本身构成平台多轮效用的全局最优解或博弈均衡。"),
        ],
        118: [
            ("text", "在给定支付参数后，支付函数写为"), ("math", payment_inline),
            ("text", "，其中"), ("math", imml(T0_M)), ("text", "为固定参与补贴，"),
            ("math", imml("<mi>α</mi><mo>≥</mo><mn>0</mn>")), ("text", "为贡献奖励系数，"),
            ("math", imml("<mi>β</mi><mo>≥</mo><mn>0</mn>")),
            ("text", "为支付中的碳惩罚系数。将该支付函数代入式（25），得到："),
        ],
        152: [
            ("text", "式（37）的第一项对应平台线性化绿色净收益，第二项是长期预算压力的影子价格，第三项是客户端参与亏欠的影子价格。本文不再在支付函数中设置历史参与补偿，因此长期公平只通过"),
            ("math", imml(YI_M)), ("text", "进入平台选择：当某个可用客户端的历史选择率低于"),
            ("math", imml(RMIN_M)), ("text", "时，其队列增大并提高后续选择价值；当约束逐步得到满足时，该加成自动减弱。这样既避免公平因素被重复计算，也使公平代价可以通过平台净效用变化和参与队列状态被明确观测。"),
        ],
        201: [
            ("text", "DICFL具有可解释的碳惩罚调节作用。"), ("math", imml("<mi>β</mi>")),
            ("text", "影响客户端响应和支付结构，"), ("math", imml("<mi>μ</mi>")),
            ("text", "则表示平台对真实碳排放的效用权重。条件"), ("math", beta_condition),
            ("text", "保证在其他状态固定时，碳排放上升不会提高平台边际净收益。两者承担不同角色，实验中应分别进行敏感性分析，不应合并为一个缺乏经济含义的权重。"),
        ],
        202: [
            ("text", "DICFL具有约束化的长期参与公平。最低选择率"), ("math", imml(RMIN_M)),
            ("text", "定义公平要求，参与队列"), ("math", imml(YI_M)),
            ("text", "刻画约束欠账，二者共同决定低参与客户端在平台选择中的影子价格。公平性不再依赖额外支付或无条件补齐，因此任何低净价值客户端只有在参与约束确实产生压力且仍满足个体理性、预算和容量约束时才会提高选择优先级。该机制允许通过无公平约束、不同最低选择率及不同"),
            ("math", imml("<mi>ν</mi>")), ("text", "设置估计公平价格，而不能声称公平在零效用代价下实现。"),
        ],
        219: [
            ("text", "命题四：式（19）的训练强度响应具有可检验的单调性，即"),
            ("math", imml(PSTAR_M)), ("text", "随"), ("math", imml(DI_M)),
            ("text", "提高而不减，随"), ("math", imml(THETAI_M)), ("text", "、"),
            ("math", imml(AI_M)), ("text", "和"), ("math", imml(CI_COEF_M)),
            ("text", "提高而不增。该性质应通过受控参数实验和实际训练日志共同验证，并报告投影到"),
            ("math", imml(PMIN_M)), ("text", "或"), ("math", imml(PMAX_M)),
            ("text", "造成的边界效应。"),
        ],
    }
    for index, segments in inline_segments.items():
        replace_paragraph_segments(paragraphs[index], segments, args.xslt)

    document.core_properties.comments = (
        "Theory revised to separate utility-maximizing payment from constrained long-term fairness."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document.save(args.output)


if __name__ == "__main__":
    main()
