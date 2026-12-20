# DeepFact Researcher 🔍
> **Multi-Agent Deep Research & Automated Fact-Verification Engine with Mathematical Consensus Scoring and Citation Directed Acyclic Graphs (DAGs).**  
> **多智能体深度研报与事实核验引擎：基于数学共识评分与引文拓扑图谱（DAG）破除 AI 事实幻觉**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-15%20passed-success.svg)](tests/)
[![Architecture](https://img.shields.io/badge/architecture-4--agent%20consensus-orange.svg)](#architecture)
[![Zero-Config Demo](https://img.shields.io/badge/demo-60s%20rule%20(%3C1s)-brightgreen.svg)](#60-second-quickstart)

[中文介绍](#-中文概览) | [English Documentation](#-english-documentation) | [在线实战案例演示 (Examples)](examples/interactive_report_demo.html)

---

## 🇨🇳 中文概览

### 1. 项目背景与解决的痛点
在传统的 AI 搜索与研报生成方案中，单智能体往往直接将搜索引擎前几条结果拼接后喂给大模型进行归纳。这种做法存在致命缺陷：
- **公关通稿造假（虚假共识）**：某厂商虚标性能的数据被数十家媒体洗稿转载，传统 AI 因“到处都在传”而误将其采纳为公认事实；
- **事实幻觉与信源冲突**：当权威评测与商业软文数字打架时，大模型缺乏客观的数学仲裁机制，容易主观臆断；
- **引用不可验证**：生成的研报引文扁平、缺失证据溯源链路，无法满足金融投研、商业尽调与学术研究的严谨合规要求。

**DeepFact Researcher** 通过解耦的 **4-Agent 协同流水线** 与 **严谨的数学求真算法** 彻底破局：
1. **课题原子化解构**：将宏观调研课题拆解为可客观证伪的单点原子事实；
2. **通稿去重与权威赋权**：引入文本指纹去重破除网络转载造势的假象，建立信源权威度分级梯队（官方权威 $w=1.0$ 至自媒体软文 $w=0.3$）；
3. **交叉对齐与数学打假**：构建 $N \times M$ 证据交叉对齐矩阵，引入带拉普拉斯平滑与非线性矛盾惩罚的贝叶斯加权真实度算法（$T_k$），遇冲突自动亮出 `[DISPUTED]` 红牌；
4. **穿透式图谱溯源**：端到端输出带严格引用的专业研报，并导出三层**引用有向无环图（Citation DAG）**，实现从最终结论到原始证据的一键回溯。

---

### 2. 多智能体求真流水线架构

```mermaid
graph TD
    UserQuery(["调研课题 / User Query"]):::input --> Planner["1. PlannerAgent (提纲规划)<br/>• 实体识别与子问题拆解<br/>• 规划可证伪的原子主张"]
    
    Planner -->|ResearchPlan| Searcher["2. SearcherAgent (多源检索)<br/>• 多渠道信源召回<br/>• 权威度分级赋权 (wi)<br/>• 文本指纹去重防刷票"]
    
    Searcher -->|SourceDocuments| FactChecker["3. FactCheckerAgent (事实核验)<br/>• 提取事实命题 (CLM_i)<br/>• 构建 N × M 交叉对齐矩阵<br/>• 贝叶斯真实度评分 (Tk)"]
    
    FactChecker -->|CrossVerificationResult| Synthesizer["4. SynthesizerAgent (研报合成)<br/>• 生成带严格行内引用的研报<br/>• 拓扑 Citation DAG 构建"]
    
    Synthesizer --> Dossier[("严谨深度研报 (Markdown)<br/>附争议标记与置信度")]:::output
    Synthesizer --> DAGJson[("citation_graph.json<br/>图模型数据")]:::output
    Synthesizer --> DAGMmd[("citation_graph.mmd<br/>Mermaid 拓扑图")]:::output

    classDef input fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef output fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
```

---

### 3. 极速上手体验（< 1 分钟）

本项目无需任何外部 API Key 或重度依赖，**纯本地环境 < 1 秒极速运行**。

```bash
# 1. 安装依赖 (仅需 pydantic / rich / pytest)
pip install -r requirements.txt

# 2. 运行默认前沿大模型基准测试求真案例 (0.8s 完成)
python run_demo.py

# 3. 运行固态电池快充虚假宣传求真案例
python run_demo.py --scenario battery

# 4. 导出机器可读 JSON 数据
python run_demo.py --json

# 5. 运行全部 15 项自动化单元测试 (<0.2s 通过)
pytest tests/ -v
```

> 💡 **离线可视化演示**：可以直接用浏览器打开 [`examples/interactive_report_demo.html`](examples/interactive_report_demo.html) 查看生成的可视化求真研报与拓扑图谱！

---

## 🌐 English Documentation

## 1. Problem Statement & Value Proposition

Single-agent LLM systems routinely generate hallucinations, fail to resolve contradictions between conflicting sources, and provide flat citations that cannot be programmatically verified. In critical enterprise domains—such as scientific research, financial due diligence, and AI benchmark auditing—unverified claims can lead to catastrophic decisions.

**DeepFact Researcher** solves this through a **decoupled 4-agent consensus pipeline** that:
1. **Decomposes** unstructured research queries into atomic sub-questions.
2. **Retrieves** multi-perspective evidence with domain credibility weighting.
3. **Constructs an $N \times M$ Cross-Verification Matrix** evaluating empirical alignment (`SUPPORT`, `CONTRADICT`, `NEUTRAL`).
4. **Applies a Mathematical Truth Scoring Engine** with Laplace smoothing, source diversity corroboration, and contradiction penalties.
5. **Synthesizes a Rigorous Research Dossier** accompanied by an interactive 3-tier **Citation DAG** (exported in JSON and Mermaid formats).

---

## 2. Multi-Agent Architecture

The architecture operates through four specialized, decoupled agents passing immutable Pydantic schemas:

### The 4 Agents:
- **PlannerAgent (`planner.py`)**: Decomposes high-level questions into focused sub-questions and query strings.
- **SearcherAgent (`searcher.py`)**: Ingests multi-source documents with domain authority weights ($w_i \in [0.0, 1.0]$).
- **FactCheckerAgent (`fact_checker.py`)**: Extracts atomic factual propositions and populates the $N \times M$ verification matrix.
- **SynthesizerAgent (`synthesizer.py`)**: Assembles evidence into a referenced dossier and exports topological DAGs.

---

## 3. Mathematical Truth Scoring Engine ($T_k$)

To prevent naive vote-counting where low-credibility PR posts outvote peer-reviewed audits, DeepFact implements a **Weighted Evidence Consensus Formulation**:

For each atomic claim $k$:
- **Supporting Mass ($M^+_k$)**:
  $$M^+_k = \sum_{i \in S^+_k} w_i \cdot \rho_{ik}$$
- **Contradicting Mass ($M^-_k$)**:
  $$M^-_k = \sum_{j \in S^-_k} w_j \cdot \rho_{jk}$$
  *(where $w$ is source credibility $\in [0.0, 1.0]$ and $\rho$ is passage relevance $\in [0.0, 1.0]$)*

- **Base Confidence Ratio ($R_k$)** with Laplace smoothing ($\epsilon = 0.05$):
  $$R_k = \frac{M^+_k + \epsilon}{M^+_k + M^-_k + 2\epsilon}$$

- **Source Diversity Multiplier ($D_k$)**:
  $$D_k = \min\left(1.0, 0.5 + 0.25 \cdot |S^+_k|\right)$$
  *(Enforces that single-source claims cannot exceed 0.75 without corroboration)*

- **Final Truth Confidence Score ($T_k$)**:
  $$T_k = \begin{cases} 
  R_k \cdot D_k \cdot \left(1.0 - \frac{M^-_k}{M^+_k + M^-_k}\right), & \text{if } M^-_k > 0 \\
  \min\left(1.0, R_k \cdot D_k\right), & \text{if } M^-_k = 0 
  \end{cases}$$

### Categorical Classification Gates:
- **`[VERIFIED]`**: $T_k \ge 0.75$ **AND** $|S^+_k| \ge 2$ **AND** ($M^-_k = 0$ or $M^+_k / M^-_k \ge 4.0$).
- **`[DISPUTED]`**: $M^-_k > 0$ **AND** $M^+_k > 0$ (unresolved factual conflict).
- **`[UNVERIFIED]`**: $T_k < 0.50$ **OR** $|S^+_k| < 2$ (insufficient independent corroboration).

---

## 4. Sample Outputs

### 1. N × M Cross-Verification Alignment Matrix
```
               Phase 1: N × M Cross-Verification Alignment Matrix               
╭────┬────────────────────────────────────┬────────┬────────┬────────┬─────────╮
│ ID │ Statement Summary                  │ SRC-01 │ SRC-03 │ SRC-04 │ SRC-02  │
│    │                                    │ (w=0.95│ (w=0.92│ (w=0.78│ (w=0.55 │
├────┼────────────────────────────────────┼────────┼────────┼────────┼─────────┤
│ C1 │ Nexus-100B achieves 85.2% accuracy │  SUP   │  SUP   │  SUP   │   SUP   │
│ C2 │ Nexus-100B employs 100B params     │  SUP   │  SUP   │   --   │   --    │
│ C3 │ Pre-training compute cost < $500k  │  CON   │  CON   │  CON   │   SUP   │
│ C4 │ Training data zero contamination   │  CON   │  CON   │  CON   │   SUP   │
╰────┴────────────────────────────────────┴────────┴────────┴────────┴─────────╯
```

### 2. Mathematical Consensus Scorecard
```
           Phase 2: Mathematical Consensus & Truth Confidence Ranking           
┏━━━━━┯━━━━━━━━━┯━━━━━━━━━━━━━━━━━┯━━━━━━━━━━━━━━━━━━━━┯━━━━━━━━━━━━━━━━━━━━━━━┓
┃ ID  │ Status  │ Confidence (Tk) │ Evidence Mass      │ Corroboration         ┃
┠─────┼─────────┼─────────────────┼────────────────────┼───────────────────────┨
┃ C1  │ VERIFIED│   98.4% (0.984) │ M+=2.99 | M-=0.00  │ SUP: 4 sources        ┃
┃ C2  │ VERIFIED│   97.3% (0.973) │ M+=1.72 | M-=0.00  │ SUP: SRC-01,SRC-03    ┃
┃ C3  │ DISPUTED│    2.3% (0.023) │ M+=0.52 | M-=2.55  │ SUP: 1 vs CON: 3      ┃
┃ C4  │ DISPUTED│    2.3% (0.023) │ M+=0.51 | M-=2.48  │ SUP: 1 vs CON: 3      ┃
┗━━━━━┷━━━━━━━━━┷━━━━━━━━━━━━━━━━━┷━━━━━━━━━━━━━━━━━━━━┷━━━━━━━━━━━━━━━━━━━━━━━┛
```

### 3. Generated Citation DAG Topology (`citation_graph.mmd`)
```mermaid
graph LR
    subgraph Sources ["1. Evidence Sources"]
        SRC-01["SRC-01: ArXiv:2405.1120<br/>(Cred: 0.95)"]
        SRC-03["SRC-03: Stanford HELM<br/>(Cred: 0.92)"]
        SRC-04["SRC-04: Cluster Economics<br/>(Cred: 0.78)"]
        SRC-02["SRC-02: Vendor PR<br/>(Cred: 0.55)"]
    end
    subgraph Claims ["2. Extracted Claims & Verification"]
        CLM-01["CLM-01: 85.2% MMLU accuracy<br/>[0.98 - VERIFIED]"]:::verified
        CLM-04["CLM-04: 100B Dense Architecture<br/>[0.97 - VERIFIED]"]:::verified
        CLM-02["CLM-02: Compute Cost < $500k<br/>[0.02 - DISPUTED]"]:::disputed
        CLM-03["CLM-03: Zero Data Contamination<br/>[0.02 - DISPUTED]"]:::disputed
    end
    subgraph Report ["3. Synthesized Research Report"]
        SEC-01["Section 1: Benchmark Performance"]
        SEC-02["Section 2: Model Architecture"]
        SEC-03["Section 3: Compute Economics"]
        SEC-04["Section 4: Data Integrity"]
    end

    SRC-01 -->|Support (0.91)| CLM-01
    SRC-03 -->|Support (0.88)| CLM-01
    SRC-02 -->|Support (0.50)| CLM-01
    SRC-01 -.->|Contradict (0.93)| CLM-02
    SRC-03 -.->|Contradict (0.90)| CLM-02
    SRC-02 -->|Support (0.52)| CLM-02

    CLM-01 ==> SEC-01
    CLM-02 ==> SEC-03

    classDef verified fill:#d4edda,stroke:#28a745,stroke-width:2px,color:#155724;
    classDef disputed fill:#fff3cd,stroke:#ffc107,stroke-width:2px,color:#856404;
```

---

## 5. Running Tests

```bash
# Run the 15-test suite
pytest tests/ -v
```

All 15 tests pass deterministically in under 0.20 seconds.

---

## 6. License

This project is licensed under the [MIT License](LICENSE) - see the LICENSE file for details.

### Supplied evidence versus scripted scenarios

Omitting custom_sources runs a scripted illustration. Passing a list (even
an empty one) or using --sources selects evidence mode. Supply a curated
corpus for one research question. The query labels the report and does
not filter out dissent. Use unique source IDs outside CLM- and SEC-.

Evidence mode compares normalized sentences in order. Use explicit model,
metric, protocol and units, e.g. "Nova-X scored 85.2% on MMLU." Decimal
quantities, selected unit conversions and simple negations are supported.
Different frames abstain. Ranges, complex negation, ambiguous scope,
cross-language paraphrases and comparisons across prompts require human
review. No external retrieval, entailment model or accuracy guarantee is
implied. VERIFIED means weighted agreement within the supplied corpus.

Matching publisher domains, URL hosts, references (ignoring query/fragment)
or whitespace/case-normalized full text link sources transitively. Only the
strongest positive-weight vote per group per direction contributes. All
cells remain available for inspection. This heuristic may merge independent
studies on a shared host or miss rewritten syndication. Check provenance
before publishing. Matrix size grows with distinct claims times documents.
