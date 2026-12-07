# 检索评估

只评估检索层：该找到的证据有没有被找到、排第几。不调用大模型。

```powershell
# 只检查标注（公开号、段落号、权利要求号是否真的存在）
python -m evaluation.retrieval_eval --eval-set evaluation/sample/eval_set.json --validate-only

# 对比固定长度切分和结构化切分
python -m evaluation.retrieval_eval --eval-set evaluation/sample/eval_set.json

# 对照实验：查询不加 BGE 指令前缀
python -m evaluation.retrieval_eval --eval-set <路径> --no-query-instruction
```

结果写入 `evaluation/results/`，文件里的 `conditions` 记录了测试条件（git 提交、模型、语料规模、题目数量……）。**引用任何数字时，都要连同这些条件一起说。**

`evaluation/sample/` 是**虚构的合成样例**，只用来检查流程能不能跑通，它的数字不能作为任何效果结论。

## 评估集格式

```json
{
  "description": "数据来源、整理日期、整理人",
  "corpus": [
    {"publication_number": "CN112345678A", "path": "corpus/CN112345678A.txt", "doc_type": "patent"}
  ],
  "items": [
    {
      "id": "B-001",
      "scenario": "B",
      "query": "审查意见里被认定公开的技术特征原文",
      "filter_publication_number": "CN109999999A",
      "evidence": [{"publication_number": "CN109999999A", "paragraphs": [35, 36]}],
      "note": "出处：申请号 2021xxxxxxxx.x 第一次审查意见通知书，权利要求 1 特征 2"
    }
  ]
}
```

- `path` 相对于评估集文件所在的目录；支持 txt / pdf / docx。
- `evidence` 可以有多条，每条可以写 `paragraphs`（说明书段落号）和 / 或 `claims`（权利要求号）。

## 标注规则

**B 场景（审查意见 → 对比文件定位）**
- `query`：审查意见里被认定已公开的**那个技术特征**，照抄原文，不要改写。
- `filter_publication_number`：审查员引用的那篇对比文件。这模拟「我已经知道是对比文件 1，要在里面找到对应段落」。
- `evidence`：审查员写明的段落号。**你要用专业判断复核一遍**：审查员引用的段落不一定都真的公开了该特征；如果你认为还有其它段落也公开了，加进去，并在 `note` 里说明。

**A 场景（单篇专利问答）**
- `query`：用户会怎么问就怎么写，不要照抄原文（照抄会让检索变得过于容易）。
- `evidence`：答案所在的**全部**段落或权利要求。漏标会让召回率偏低，多标会让召回率偏高。

**数据底线**：只用公开渠道的数据，每份数据都要能说清来源。不使用实习期间接触的任何客户案卷。
