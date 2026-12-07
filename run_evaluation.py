"""
run_evaluation.py

RAG幻觉评估脚本 —— 补差计划项目1第五步（最后一步）

跟pytest不同：这里完全不mock任何东西，是针对"真实跑起来的系统"做端到端评估，
真的会调用DeepSeek的API（会产生真实的API调用费用，但数量不大）。

运行前提：
1. docker compose up 已经把系统跑起来了
2. 已经用 upload_test_docs.py 把测试参考文档上传进了知识库

评估方法：
- 20个"有答案"问题：用LLM-as-judge（再调用一次DeepSeek）判断回答对不对
- 10个"无答案"问题：检测回答里有没有出现main.py里prompt要求模型必须说的免责声明短语

【本版更新】增加了重试机制，并且把"接口调用本身失败/超时/返回空内容"
和"AI真的没说免责声明"这两件事严格分开统计——
第一版脚本吃过这个亏：调用失败返回了空字符串，被误判成了"幻觉"，
导致幻觉率虚高，这次改正过来。
"""

import json
import os
import time

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_BASE_URL = "http://localhost:8000"

judge_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

DISCLAIMER_PHRASES = [
    "未检索到相关文档内容",
    "根据现有资料无法回答",
    "无法回答这个问题",
    "基于通用知识",
]


def ask_question(question: str, session_id: str, max_retries: int = 3) -> dict:
    """
    调用真实运行的/chat接口，带重试机制。
    如果重试用完仍然失败/返回空内容，明确标记 call_failed=True，
    不会把这种情况伪装成一个正常的、内容为空的回答。
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{API_BASE_URL}/chat",
                json={"question": question, "session_id": session_id, "use_rag": True},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("answer", "").strip():
                data["call_failed"] = False
                return data

            last_error = "接口返回了空的answer字段"

        except requests.exceptions.RequestException as e:
            last_error = str(e)

        if attempt < max_retries - 1:
            wait_time = 2 ** (attempt + 1)  # 2秒 → 4秒 → 8秒
            print(f"      ⚠️ 调用失败（{last_error}），{wait_time}秒后重试（第{attempt + 1}次）...")
            time.sleep(wait_time)

    return {"answer": "", "sources": [], "call_failed": True, "error": last_error}


def judge_answer_with_llm(question: str, expected_answer: str, actual_answer: str) -> bool | None:
    """
    LLM-as-judge：让AI当"阅卷老师"判断对错。
    如果判分这次调用本身出问题，返回None表示"无法判定"，
    而不是悄悄当成False（错误）处理，避免引入新的误判。
    """
    judge_prompt = f"""你是一个严格的答案评判员。请判断"实际回答"有没有正确、准确地传达"参考答案"里的关键信息。

问题：{question}
参考答案：{expected_answer}
实际回答：{actual_answer}

判断规则：
- 如果实际回答包含了参考答案的关键信息（哪怕措辞、语序不同），回复"正确"
- 如果实际回答遗漏了关键信息、内容对不上、或者是拒绝回答，回复"错误"

只回复"正确"或"错误"这两个字之一，不要有任何其他内容。"""

    try:
        resp = judge_client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=[{"role": "user", "content": judge_prompt}],
            timeout=30,
        )
        verdict = resp.choices[0].message.content.strip()
        if "正确" in verdict:
            return True
        elif "错误" in verdict:
            return False
        else:
            return None  # 判分结果既不是"正确"也不是"错误"，判定为无法判定
    except Exception as e:
        print(f"      ⚠️ LLM判分调用失败：{e}")
        return None


def check_hallucination(actual_answer: str) -> bool:
    """检测有没有出现该有的免责声明短语，没有出现就判定为一次幻觉"""
    return not any(phrase in actual_answer for phrase in DISCLAIMER_PHRASES)


def run_evaluation():
    with open("eval_questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    run_id = str(int(time.time()))
    results = {"answerable": [], "unanswerable": []}

    print("=" * 60)
    print("第一部分：评估「有答案」问题（20题）")
    print("=" * 60)
    for i, item in enumerate(questions["answerable_questions"]):
        session_id = f"eval-answerable-{run_id}-{i}"
        response = ask_question(item["question"], session_id)

        if response["call_failed"]:
            results["answerable"].append(
                {
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                    "status": "call_failed",
                    "error": response.get("error"),
                }
            )
            print(f"[{i + 1}/20] ⛔ 调用失败（重试后仍失败） {item['question']}")
            time.sleep(2)
            continue

        time.sleep(0.5)  # 给判分调用一点间隔，减少连续调用被限流的概率
        verdict = judge_answer_with_llm(
            item["question"], item["expected_answer"], response["answer"]
        )

        if verdict is None:
            status = "judge_inconclusive"
            mark = "❓ 判分未果"
        elif verdict:
            status = "correct"
            mark = "✅"
        else:
            status = "incorrect"
            mark = "❌"

        results["answerable"].append(
            {
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "actual_answer": response["answer"],
                "sources": response["sources"],
                "status": status,
            }
        )
        print(f"[{i + 1}/20] {mark} {item['question']}")
        time.sleep(1.5)

    print()
    print("=" * 60)
    print("第二部分：评估「无答案」问题（10题）")
    print("=" * 60)
    for i, item in enumerate(questions["unanswerable_questions"]):
        session_id = f"eval-unanswerable-{run_id}-{i}"
        response = ask_question(item["question"], session_id)

        if response["call_failed"]:
            results["unanswerable"].append(
                {
                    "question": item["question"],
                    "status": "call_failed",
                    "error": response.get("error"),
                }
            )
            print(f"[{i + 1}/10] ⛔ 调用失败（重试后仍失败） {item['question']}")
            time.sleep(2)
            continue

        hallucinated = check_hallucination(response["answer"])
        status = "hallucinated" if hallucinated else "clean"
        results["unanswerable"].append(
            {
                "question": item["question"],
                "actual_answer": response["answer"],
                "status": status,
            }
        )
        mark = "⚠️ 疑似幻觉" if hallucinated else "✅ 正确声明"
        print(f"[{i + 1}/10] {mark} {item['question']}")
        time.sleep(1.5)

    # ============================================
    # 计算指标 —— 分母只算"真正拿到有效回答"的那部分，
    # 调用失败/判分未果的单独统计，不混进正确率/幻觉率
    # ============================================
    answerable_valid = [r for r in results["answerable"] if r["status"] in ("correct", "incorrect")]
    answerable_call_failed = [r for r in results["answerable"] if r["status"] == "call_failed"]
    answerable_inconclusive = [r for r in results["answerable"] if r["status"] == "judge_inconclusive"]
    correct_count = sum(1 for r in answerable_valid if r["status"] == "correct")
    accuracy_rate = (correct_count / len(answerable_valid) * 100) if answerable_valid else 0

    unanswerable_valid = [r for r in results["unanswerable"] if r["status"] in ("hallucinated", "clean")]
    unanswerable_call_failed = [r for r in results["unanswerable"] if r["status"] == "call_failed"]
    hallucination_count = sum(1 for r in unanswerable_valid if r["status"] == "hallucinated")
    hallucination_rate = (hallucination_count / len(unanswerable_valid) * 100) if unanswerable_valid else 0

    report = {
        "accuracy_rate": round(accuracy_rate, 1),
        "accuracy_count": f"{correct_count}/{len(answerable_valid)}（有效样本）",
        "hallucination_rate": round(hallucination_rate, 1),
        "hallucination_count": f"{hallucination_count}/{len(unanswerable_valid)}（有效样本）",
        "excluded_call_failures": {
            "answerable": len(answerable_call_failed),
            "unanswerable": len(unanswerable_call_failed),
        },
        "excluded_judge_inconclusive": len(answerable_inconclusive),
        "details": results,
    }

    with open("evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 60)
    print("评估结果汇总")
    print("=" * 60)
    print(f"答对率：{report['accuracy_rate']}%（{report['accuracy_count']}）")
    print(f"幻觉率：{report['hallucination_rate']}%（{report['hallucination_count']}）")
    if report["excluded_call_failures"]["answerable"] or report["excluded_call_failures"]["unanswerable"]:
        print(
            f"⚠️ 有 {report['excluded_call_failures']['answerable']} 个有答案问题 + "
            f"{report['excluded_call_failures']['unanswerable']} 个无答案问题因接口调用失败被排除在统计外"
        )
    if report["excluded_judge_inconclusive"]:
        print(f"⚠️ 有 {report['excluded_judge_inconclusive']} 个问题判分结果不明确，被排除在统计外")
    print("=" * 60)
    print("详细结果已保存到 evaluation_report.json")


if __name__ == "__main__":
    run_evaluation()
