
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline pipeline: Query (8861) + Topic (8860) + Policy (8862) SFT.

Place in the local project root alongside utils/ and prompts/.
Use --query-backend original to reproduce the original Query/Trigger path.
Policy always calls the new Policy SFT API, never the 32B router.
Copy the exact trained policy_system.prompt to prompts/ or pass --policy-prompt.
"""

from __future__ import annotations

import argparse
import copy
import json
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Place this file directly in the LOCAL main-pipeline project root.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.scu_rag import batch_zefeng_rag
from utils.qwen_api_multi import parallel_inference


# Data, outputs, and prompt paths are relative to the local project root.
DEFAULT_DATA = ROOT / "data/10/带caseID对话.json"
DEFAULT_OUTPUT = ROOT / "results/10/all_sft.json"
DEFAULT_ORIGINAL_QUERY_OUTPUT = ROOT / "results/10/original_query_topic_sft_policy_sft.json"

# EXACT same shortened prompts as prepare_topic_sft.py (no generator.prompt needed).
TOPIC_SYSTEM_PROMPT = """你是企业内部 IT 客服知识系统的 Topic Structure Builder。根据输入构建完整、可用于案例推荐和信息澄清的层级判别树。
规则：
1. Query 和 dialogue_history 是用户状态的事实来源；cases 是案例适用条件与差异的知识来源。不得假定用户没有提供的条件。
2. 根节点包含 dimension、known、branches；known 仅记录 Query 或对话已经确认的条件。每个分支包含 condition、case_ids，可选 note、next；next 包含 dimension、branches。
3. 每个 dimension 只对应一个明确的判别属性，同级条件必须可比较；仅在有真实判别价值时继续通过 next 细化。
4. 根层分支的 case_ids 并集必须覆盖所有输入案例，不得创造案例；同一个案例有适用依据时可出现在不同分支。
5. 子分支的 case_ids 必须属于其父分支；父分支可保留无需进一步细分的通用案例。
6. 在信息充分时组织支持案例推荐的合理适用路径；信息不足时组织尚需确认的关键判别维度。不得强造或排除条件。
7. 仅输出合法 JSON 对象，字段为 dialog_id、turn_id、topic_structure_tree。不要 Markdown、解释或额外内容。"""
TOPIC_INSTRUCTION = '根据以下输入生成完整的 Topic Structure Tree，只输出 JSON。'

# Mapped remote vLLM service, accessed from this local machine.
DEFAULT_TOPIC_URL = "http://127.0.0.1:8860/v1"
DEFAULT_TOPIC_MODEL = "topic-generator"
DEFAULT_QUERY_URL = "http://127.0.0.1:8861/v1"
DEFAULT_QUERY_MODEL = "query-predictor"
# Use the same original Tree-aware Query prompt as the data-generation pipeline.
DEFAULT_QUERY_PROMPT = "prompts/query_test.prompt"
DEFAULT_POLICY_URL = "http://127.0.0.1:8862/v1"
DEFAULT_POLICY_MODEL = "policy-predictor"
DEFAULT_POLICY_PROMPT = "prompts/policy_system.prompt"


# ============================================================
# Query SFT API client (embedded so the main file is standalone)
# ============================================================
VALID_MODES = {"none", "reuse", "refine", "rewrite"}


def parse_json_object(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    value = re.sub(r"<think>.*?</think>", "", value, flags=re.S).strip()
    candidates = [value]
    candidates += re.findall(r"```(?:json)?\s*(.*?)```", value, flags=re.I | re.S)
    start, end = value.find("{"), value.rfind("}")
    if start >= 0 and end > start:
        candidates.append(value[start : end + 1])
    for item in candidates:
        try:
            parsed = json.loads(item.strip())
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    return {}


def validate_query(obj):
    if not isinstance(obj, dict):
        raise ValueError("Query output is not a JSON object")
    mode = obj.get("query_mode")
    query = obj.get("query_text")
    reason = obj.get("reason")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid query_mode: {mode!r}")
    if not isinstance(query, str) or not isinstance(reason, str):
        raise ValueError("query_text and reason must be strings")
    if (mode == "none") != (not query.strip()):
        raise ValueError("query_mode=none must have empty query_text; active modes must be nonempty")
    return {"query_mode": mode, "query_text": query, "reason": reason}


class QueryClient:
    def __init__(self, *, base_url="http://127.0.0.1:8861/v1",
                 model="query-predictor", api_key="EMPTY", timeout=120,
                 max_tokens=1024, retries=2, temperature=0.0, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base_url.rstrip("/"), api_key=api_key,
                            timeout=timeout, max_retries=0)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.retries = retries
        self.temperature = temperature

    def infer_one(self, messages):
        if not isinstance(messages, list) or len(messages) != 2 or [m.get("role") for m in messages] != ["system", "user"]:
            raise ValueError("Expected exactly [system: Query prompt, user: JSON input]")
        if not isinstance(messages[0].get("content"), str) or not isinstance(messages[1].get("content"), str):
            raise ValueError("Query messages must have string content")
        started = time.perf_counter()
        error = None
        for attempt in range(self.retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                choice = response.choices[0]
                if choice.finish_reason == "length":
                    raise ValueError(f"Query output truncated at max_tokens={self.max_tokens}")
                parsed = validate_query(parse_json_object(choice.message.content))
                usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
                return {
                    "parsed_response": parsed,
                    "meta": {
                        "model": self.model,
                        "seconds": round(time.perf_counter() - started, 3),
                        "usage": usage,
                        "attempts": attempt + 1,
                    },
                }
            except Exception as exc:
                error = exc
                if attempt < self.retries:
                    time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"Query SFT inference failed after {self.retries + 1} attempts: {error}") from error

    def infer_many(self, messages, *, workers=8):
        if not messages:
            return []
        if workers < 1:
            raise ValueError("workers must be >=1")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.infer_one, messages))


# ============================================================
# Utils
# ============================================================
def parse_json(text):
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return {}

    text = text.strip()
    if not text:
        return {}

    try:
        return json.loads(text)
    except Exception:
        pass

    if "```json" in text:
        try:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
            return json.loads(text)
        except Exception:
            return {}

    if "```" in text:
        try:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()
            return json.loads(text)
        except Exception:
            return {}

    return {}


def parse_llm_output(output):
    if output is None:
        return {}

    if isinstance(output, dict):
        if "response" in output:
            response = output["response"]
            if isinstance(response, dict):
                return response
            return parse_json(response)
        return output

    if isinstance(output, str):  
        return parse_json(output)

    return {}


def prompt_read(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_existing_results(path):
    path = Path(path)
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def merge_and_save_results(path, old_results, new_results):
    merged = dict(old_results)
    merged.update(new_results)
    write_json(path, merged)
    return merged


def build_messages(system_prompt, data):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)}
    ]


def get_case_id(case):
    if not isinstance(case, dict):
        return ""
        
    return str(
        case.get("case_id")
        or case.get("id")
        or case.get("caseId")
        or ""
    ).strip()


def case_map_from_cases(cases):
    return {
        get_case_id(case): case
        for case in cases or []
        if get_case_id(case)
    }


def normalize_case_ids(value):
    if value is None:
        return []

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, (list, tuple, set)):
        return []

    return list(dict.fromkeys(
        str(x).strip()
        for x in value
        if str(x).strip()
    ))


def validate_rag_query(query, x, memory, t_id):
    query = query.get("query_text", "") if isinstance(query ,dict) else query
    query = "" if query is None else str(query).strip()

    if query:
        return query

    print("\n============EMPTY RAG QUERY ============")
    print("turn:", t_id)
    print("dialog_id:", x["dialog_id"])
    print("user:", x["user"])
    print("query_raw:", x.get("query_raw"))
    print("query_state:", x.get("query"))
    print("current_issue:", repr(memory["issue_state"]["current_issue"]))
    print("query_history:", memory["issue_state"]["query_history"])
    print("trigger:", x.get("trigger"))
    print("dialogue_history:", x.get("dialogue_history"))
    print("\n======================================\n")

    raise ValueError(
        f"RAG query is empty: dialog_id={x['dialog_id']}, turn={t_id}"
    )


# ============================================================
# Memory
# ============================================================

def init_memory():
    return {
        "issue_state": {
            "current_issue": "",
            "query_history": []
        },
        "dialog_state": {
            "compressed_history": []
        },
        "evidence_state": {
            "active_cases": [],
            "topic_structure": {}
        },
        "interaction_state": {
            "stage": "Start",
            "last_action": "",
            "last_information": {},
            "action_history": []
        }
    }


def update_issue_memory(memory, query_state):
    mode = str(query_state.get("query_mode", "none")).strip()
    query = str(query_state.get("query_text", "")).strip()

    if mode in {"rewrite", "refine"} and query:
        memory["issue_state"]["current_issue"] = query
        memory["issue_state"]["query_history"].append(query)

    elif mode == "reuse" and query:
        # 理论上 reuse 应与 current_issue 一致。
        # 这里同步一次，避免异常输出导致状态不一致。
        memory["issue_state"]["current_issue"] = query

    return memory


def update_evidence_memory(memory, trigger_state, evidence, topic_structure=None):
    if trigger_state.get("evidence_mode") == "retrieve_new_evidence":
        memory["evidence_state"]["active_cases"] = evidence or []
        memory["evidence_state"]["topic_structure"] = topic_structure or {}

    return memory


def update_interaction_memory(memory, policy_state):
    label = str(policy_state.get("label", "")).strip()
    information = policy_state.get("information")

    if information is None:
        information = {}
    elif not isinstance(information, dict):
        information = {}

    interaction = memory["interaction_state"]

    interaction["last_action"] = label
    interaction["last_information"] = copy.deepcopy(information)
    interaction["action_history"].append({
        "label": label,
        "information": copy.deepcopy(information)
    })

    if label in {"AskMissingSlot", "AskClarification"}:
        interaction["stage"] = "Clarification"
    elif label in {"ExplainedResponse", "CaseRecommendation"}:
        interaction["stage"] = "Resolution"
    elif label == "Handoff":
        interaction["stage"] = "End"

    return memory


def update_dialogue_memory(memory, user, assistant):
    history = memory["dialog_state"]["compressed_history"]

    history.append({
        "user": user,
        "assistant": assistant
    })

    memory["dialog_state"]["compressed_history"] = history[-5:]
    return memory


# ============================================================
# Input Builders
# ============================================================

def build_query_input(memory, user):
    # Align exactly with Query SFT training: same keys, same order, same JSON
    # serialization in build_messages(). Tree is from PREVIOUS completed turn.
    return {
        "issue_state": memory["issue_state"],
        "dialogue_state": memory["dialog_state"],
        "current": {"u": user},
        "topic_structure": copy.deepcopy(memory["evidence_state"]["topic_structure"]),
    }


def build_trigger_input(memory):
    return {
        "current_issue": memory["issue_state"]["current_issue"],
        "evidence_state": {
            "active_cases": memory["evidence_state"]["active_cases"]
        }
    }

def build_policy_input(memory, user):
    # Same key order and JSON serialization as prepare_policy_sft.py.
    # Important: NO golden_response / golden_reply in SFT inference input.
    return {
        "issue_state": memory["issue_state"],
        "evidence_state": memory["evidence_state"],
        "interaction_state": memory["interaction_state"],
        "dialogue_state": memory["dialog_state"],
        "current": {"u": user},
    }


def build_response_input(memory, user, policy_state):
    label = str(policy_state.get("label", "")).strip()
    information = policy_state.get("information") or {}

    evidence = []

    # Response 只拿 Policy 指定的 Case。
    if label in {"CaseRecommendation", "ExplainedResponse"}:
        selected_case_ids = normalize_case_ids(information.get("case_id"))

        for case in memory["evidence_state"]["active_cases"]:
            if get_case_id(case) in selected_case_ids:
                evidence.append(case)

    return {
        "dialogue_state": memory["dialog_state"],
        "current": {"u": user},
        "policy": {
            "label": label,
            "information": information
        },
        "evidence": evidence
    }


# ============================================================
# Topic Structure — complete-tree SFT, remote vLLM mapped to localhost:8860
# ============================================================

def generate_topic_structures_sft_batch(items, topic_config):
    """Generate full Topic Trees with local-mapped vLLM.

    First attempt uses the training prompt exactly; retries only for API
    context-budget errors or invalid/truncated output. No Golden is sent.
    """
    if not items:
        return []
    import re
    from openai import OpenAI

    client = OpenAI(
        base_url=topic_config["base_url"],
        api_key=topic_config["api_key"],
        timeout=topic_config["timeout"],
        max_retries=0,
    )

    def context_budget_from_error(exc, requested):
        """Read actual tokenizer count from vLLM 400 instead of guessing locally."""
        text = str(exc)
        context = re.search(r"maximum context length is (\d+) tokens", text)
        prompt = re.search(r"\((\d+) in the messages,", text)
        if not (context and prompt):
            return None
        max_context = int(context.group(1))
        prompt_tokens = int(prompt.group(1))
        # Leave 128 tokens of margin for formatting differences.
        allowed = max_context - prompt_tokens - 128
        if allowed < 256:
            raise ValueError(
                f"Topic input is too long: {prompt_tokens} prompt tokens in "
                f"{max_context}-token context. Cannot reserve 256 output tokens."
            ) from exc
        return min(requested, allowed)

    def generate_one(item):
        payload = {
            "dialog_id": item["dialog_id"],
            "turn_id": item["turn_id"],
            "query": item["query"],
            "dialogue_history": item["dialogue_history"],
            "cases": item["cases"],
        }
        user_text = TOPIC_INSTRUCTION + "\n" + json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        )
        max_tokens = topic_config["max_tokens"]
        last_error = None
        for attempt in range(topic_config["retries"] + 1):
            # Match SFT exactly at attempt 0. Only add recovery instructions
            # after a failed generation, keeping normal results comparable.
            if attempt == 0:
                retry_user_text = user_text
            else:
                retry_user_text = (
                    user_text + "\n请避免重复或同义的 condition 分支，不要反复展开相同的 next 结构；"
                    "只保留具有判别意义的条件，覆盖全部输入案例后立即结束 JSON。"
                )
            messages = [
                {"role": "system", "content": TOPIC_SYSTEM_PROMPT},
                {"role": "user", "content": retry_user_text},
            ]
            # Prevent identical temperature=0 retries for model loops.
            temperature = 0 if attempt == 0 else (0.2 if attempt == 1 else 0.4)
            frequency_penalty = 0 if attempt == 0 else (0.2 if attempt == 1 else 0.4)
            response = None
            # Do not count correcting a 400 context-budget error as a
            # generation retry. Exact prompt token count comes from the server.
            while True:
                try:
                    response = client.chat.completions.create(
                        model=topic_config["model"],
                        messages=messages,
                        temperature=temperature,
                        frequency_penalty=frequency_penalty,
                        max_tokens=max_tokens,
                    )
                    break
                except Exception as exc:
                    allowed = context_budget_from_error(exc, max_tokens)
                    if allowed is not None and allowed < max_tokens:
                        print(
                            f"[Topic SFT] dialog={item['dialog_id']} turn={item['turn_id']} "
                            f"context limit: max_tokens {max_tokens} -> {allowed}",
                            flush=True,
                        )
                        max_tokens = allowed
                        continue
                    last_error = exc
                    break
            # The while-loop can exit on error without a response.
            if response is None:
                if attempt < topic_config["retries"]:
                    print(
                        f"[Topic SFT] retry {attempt + 1}/{topic_config['retries']} "
                        f"dialog={item['dialog_id']} turn={item['turn_id']}: {last_error}",
                        flush=True,
                    )
                continue
            try:
                choice = response.choices[0]
                if choice.finish_reason == "length":
                    content = choice.message.content or ""
                    usage = response.usage
                    print(
                        f"[Topic SFT TRUNCATED] dialog={item['dialog_id']} "
                        f"turn={item['turn_id']} "
                        f"prompt_tokens={getattr(usage, 'prompt_tokens', '?')} "
                        f"completion_tokens={getattr(usage, 'completion_tokens', '?')} "
                        f"max_tokens={max_tokens} tail={content[-350:]!r}",
                        flush=True,
                    )
                    raise ValueError("Topic response truncated / likely repeated branches")
                result = parse_json(choice.message.content)
                tree = result.get("topic_structure_tree")
                if not isinstance(tree, dict) or not tree:
                    raise ValueError("Topic response has no valid topic_structure_tree")
                return tree
            except Exception as exc:
                last_error = exc
                if attempt < topic_config["retries"]:
                    print(
                        f"[Topic SFT] retry {attempt + 1}/{topic_config['retries']} "
                        f"dialog={item['dialog_id']} turn={item['turn_id']}: {exc}",
                        flush=True,
                    )

        error_text = (
            f"Topic SFT failed for dialog={item['dialog_id']} "
            f"turn={item['turn_id']}: {last_error}"
        )
        if topic_config.get("on_error", "raise") == "skip":
            print(f"[Topic SFT FAILED - deferred to resume] {error_text}", flush=True)
            return {"__topic_sft_failure__": error_text}
        raise RuntimeError(error_text) from last_error

    with ThreadPoolExecutor(max_workers=topic_config["workers"]) as pool:
        return list(pool.map(generate_one, items))


# ============================================================
# Policy SFT: dedicated merged Qwen3-4B API (8862), no thinking.
# ============================================================

POLICY_LABELS = {"CaseRecommendation", "ExplainedResponse", "AskMissingSlot",
                 "AskClarification", "ProcessAcknowledgement", "Handoff"}


def validate_policy(obj):
    """Transport/schema check, NOT a correctness judge.

    Preserve wrong Case IDs and ASK content for unbiased evaluation. ASK training
    included ACTION_ONLY samples, so do not require a correct/nonempty dimension.
    """
    if not isinstance(obj, dict) or not isinstance(obj.get("label"), str) or obj["label"] not in POLICY_LABELS:
        raise ValueError("Invalid Policy label")
    if "information" not in obj or not isinstance(obj.get("reason"), str):
        raise ValueError("Missing Policy information/reason")
    info = obj["information"]
    if info is None and obj["label"] == "ProcessAcknowledgement":
        return obj
    if not isinstance(info, dict):
        raise ValueError("Policy information must be an object (or null for acknowledgement)")
    return obj


def policy_context_budget(exc, requested):
    """Only reduce output reservation using counts reported by vLLM, never input."""
    text = str(exc)
    context = re.search(r"maximum context length is (\d+) tokens", text, re.I)
    prompt = re.search(r"\((\d+) in the messages,", text, re.I)
    if not prompt:
        prompt = re.search(r"(?:your messages resulted in|input contains|prompt contains)\s+(\d+)\s+tokens", text, re.I)
    if not (context and prompt):
        return None
    allowed = int(context.group(1)) - int(prompt.group(1)) - 32
    if allowed < 64:
        raise ValueError("Policy input exceeds usable model context; input is not truncated: " + text) from exc
    return min(requested, allowed)


class PolicyClient:
    def __init__(self, *, base_url=DEFAULT_POLICY_URL, model=DEFAULT_POLICY_MODEL,
                 api_key="EMPTY", timeout=120, max_tokens=1024, retries=2,
                 temperature=0.0, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base_url.rstrip("/"), api_key=api_key,
                            timeout=timeout, max_retries=0)
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.retries = retries
        self.temperature = temperature

    def infer_one(self, messages):
        if len(messages) != 2 or [m.get("role") for m in messages] != ["system", "user"]:
            raise ValueError("Expected exactly [system, user] Policy messages")
        started = time.perf_counter()
        max_tokens = self.max_tokens
        error = None
        for attempt in range(self.retries + 1):
            while True:
                try:
                    response = self.client.chat.completions.create(
                        model=self.model, messages=messages, temperature=self.temperature,
                        max_tokens=max_tokens,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    break
                except Exception as exc:
                    allowed = policy_context_budget(exc, max_tokens)
                    if allowed is not None and allowed < max_tokens:
                        print(f"[Policy SFT] context limit: max_tokens {max_tokens} -> {allowed}", flush=True)
                        max_tokens = allowed
                        continue
                    error = exc
                    response = None
                    break
            if response is not None:
                try:
                    choice = response.choices[0]
                    if choice.finish_reason == "length":
                        raise ValueError(f"Policy output truncated at max_tokens={max_tokens}")
                    parsed = validate_policy(parse_json_object(choice.message.content))
                    usage = response.usage.model_dump(exclude_none=True) if response.usage else {}
                    return {"parsed_response": parsed, "meta": {
                        "model": self.model, "endpoint": self.base_url,
                        "reasoning_observed": False, "seconds": round(time.perf_counter()-started, 3),
                        "usage": usage, "attempts": attempt+1, "max_tokens": max_tokens,
                    }}
                except Exception as exc:
                    error = exc
            if attempt < self.retries:
                time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"Policy SFT inference failed after {self.retries+1} attempts: {error}") from error

    def infer_many(self, messages, *, workers=4):
        if not messages:
            return []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(self.infer_one, messages))


# ============================================================
# Batch Running
# ============================================================

def run_memory_agent_batch(data, timing_path=None, batch_no=None, topic_config=None, query_config=None, policy_config=None):
    if query_config is None:
        raise ValueError("query_config is required")
    query_prompt = query_config["system_prompt"]
    query_backend = query_config.get("backend", "sft")
    query_client = None
    if query_backend == "sft":
        query_client = QueryClient(
            base_url=query_config["base_url"], model=query_config["model"],
            api_key=query_config["api_key"], timeout=query_config["timeout"],
            max_tokens=query_config["max_tokens"], retries=query_config["retries"],
            temperature=query_config["temperature"],
        )
    if policy_config is None:
        raise ValueError("policy_config is required")
    policy_client = PolicyClient(
        base_url=policy_config["base_url"], model=policy_config["model"],
        api_key=policy_config["api_key"], timeout=policy_config["timeout"],
        max_tokens=policy_config["max_tokens"], retries=policy_config["retries"],
        temperature=policy_config["temperature"],
    )
    trigger_prompt = prompt_read("prompts/trigger.prompt")
    policy_prompt = policy_config["system_prompt"]
    response_prompt = prompt_read("prompts/response.prompt")

    memories = {
        dialog_id: init_memory()
        for dialog_id in data
    }

    dialogue_history = {
        dialog_id: ""
        for dialog_id in data
    }

    results = {
        dialog_id: {"turns": []}
        for dialog_id in data
    }
    failed_topic_dialogues = set()

    max_turn = max(
        len(item["text"])
        for item in data.values()
    )

    for t_id in range(max_turn):
        turn_started = time.perf_counter()
        stage_times = {}
        print(f"\n========== TURN {t_id} ==========")

        current_batch = []

        # ====================================================
        # Current Turn
        # ====================================================

        for dialog_id, item in data.items():
            if dialog_id in failed_topic_dialogues:
                continue
            if t_id >= len(item["text"]):
                continue

            msg = item["text"][t_id]

            if "用户" in msg:
                dialogue_history[dialog_id] += (
                    f"用户: {msg['用户']}\n"
                )

            elif "客服" in msg:
                dialogue_history[dialog_id] += (
                    f"客服: {msg['客服']}\n"
                )

            if "用户" not in msg:
                continue

            golden_response = ""

            if t_id + 1 < len(item["text"]):
                golden_response = (
                    item["text"][t_id + 1]
                    .get("客服", "")
                )

            current_batch.append({
                "dialog_id":
                    dialog_id,
                "user":
                    msg["用户"],
                "golden_response":
                    golden_response,
                "dialogue_history":
                    dialogue_history[dialog_id]
            })

        if not current_batch:
            continue

        # ====================================================
        # 1. Query
        # ====================================================

        stage_started = time.perf_counter()
        print(
            f"[Turn {t_id}] "
            f"Query Batch: {len(current_batch)}"
        )

        query_messages = []
        for x in current_batch:
            query_input = build_query_input(memories[x["dialog_id"]], x["user"])
            if query_backend == "original":
                # Match run_oracle_sft_new_policy_thinking: no Tree in Query.
                query_input.pop("topic_structure")
            else:
                x["query_input"] = copy.deepcopy(query_input)
            query_messages.append(build_messages(query_prompt, query_input))

        if query_backend == "sft":
            query_outputs = query_client.infer_many(query_messages, workers=query_config["workers"])
        else:
            query_outputs = parallel_inference(query_messages)

        for x, out in zip(current_batch, query_outputs):
            if query_backend == "sft":
                query_state = out["parsed_response"]
                x["query_meta"] = out["meta"]
            else:
                query_state = parse_llm_output(out)
            x["query"] = query_state

            memories[x["dialog_id"]] = (
                update_issue_memory(
                    memories[x["dialog_id"]],
                    query_state
                )
            )

        stage_times["Query"] = round(time.perf_counter() - stage_started, 3)
        print(f"[Turn {t_id}] Query cost: {stage_times['Query']:.3f} s")

        # ====================================================
        # 2. Trigger
        # ====================================================

        stage_started = time.perf_counter()
        print(f"[Turn {t_id}] Trigger Batch")

        # Query=none means no new information need: preserve existing evidence/Tree.
        # Still execute Policy and Response; future Query turns keep their memory.
        trigger_batch = []
        for x in current_batch:
            if query_backend == "sft" and x["query"].get("query_mode") == "none":
                x["trigger"] = {
                    "trigger": False,
                    "evidence_mode": "no_evidence_needed",
                    "reason": "query_mode=none: skip Trigger/RAG/Topic",
                }
            else:
                trigger_batch.append(x)

        trigger_messages = [
            build_messages(trigger_prompt, build_trigger_input(memories[x["dialog_id"]]))
            for x in trigger_batch
        ]
        trigger_outputs = parallel_inference(trigger_messages) if trigger_messages else []
        for x, out in zip(trigger_batch, trigger_outputs):
            x["trigger"] = parse_llm_output(out)

        stage_times["Trigger"] = round(time.perf_counter() - stage_started, 3)
        print(f"[Turn {t_id}] Trigger cost: {stage_times['Trigger']:.3f} s")

        # ====================================================
        # 3. RAG
        # ====================================================

        stage_started = time.perf_counter()
        print(f"[Turn {t_id}] RAG Batch")

        rag_dialogs = []
        rag_queries = []
        rag_indices = []

        for idx, x in enumerate(current_batch):
            memory = memories[x["dialog_id"]]

            if (
                x["trigger"].get("evidence_mode")
                == "retrieve_new_evidence"
            ):
                query = validate_rag_query(
                    memory["issue_state"][
                        "current_issue"
                    ],
                    x,
                    memory,
                    t_id
                )

                rag_dialogs.append(
                    x["dialogue_history"]
                )

                rag_queries.append(query)
                rag_indices.append(idx)

            else:
                x["evidence"] = copy.deepcopy(
                    memory["evidence_state"][
                        "active_cases"
                    ]
                )

                x["topic_structure"] = (
                    copy.deepcopy(
                        memory["evidence_state"][
                            "topic_structure"
                        ]
                    )
                )

        if rag_queries:
            print(
                f"[Turn {t_id}] "
                f"RAG requests: {len(rag_queries)}"
            )

            rag_outputs = batch_zefeng_rag(
                rag_dialogs,
                rag_queries
            )

            for idx, evidence in zip(
                rag_indices,
                rag_outputs
            ):
                current_batch[idx]["evidence"] = (
                    evidence
                )

        stage_times["RAG"] = round(time.perf_counter() - stage_started, 3)
        print(f"[Turn {t_id}] RAG cost: {stage_times['RAG']:.3f} s")

        # ====================================================
        # 3.5 Topic Structure
        # ====================================================

        stage_started = time.perf_counter()
        topic_items = []
        topic_indices = []

        for idx in rag_indices:
            x = current_batch[idx]
            memory = memories[x["dialog_id"]]

            topic_items.append({
                "dialog_id": x["dialog_id"],
                "turn_id": int(t_id / 2),
                "query": memory["issue_state"]["current_issue"],
                "dialogue_history": x["dialogue_history"],
                "cases": x["evidence"],
            })

            topic_indices.append(idx)

        if topic_items:
            print(
                f"[Turn {t_id}] "
                f"Topic Structure: "
                f"{len(topic_items)}"
            )

            structures = (
                generate_topic_structures_sft_batch(
                    topic_items, topic_config
                )
            )

            for idx, structure in zip(
                topic_indices,
                structures
            ):
                if "__topic_sft_failure__" in structure:
                    failed_topic_dialogues.add(current_batch[idx]["dialog_id"])
                    current_batch[idx]["topic_sft_error"] = structure["__topic_sft_failure__"]
                    structure = {}
                current_batch[idx][
                    "topic_structure"
                ] = structure

        stage_times["Topic"] = round(time.perf_counter() - stage_started, 3)
        print(f"[Turn {t_id}] Topic cost: {stage_times['Topic']:.3f} s")

        # Do not feed failed SFT trees to Policy/Response. Those dialogues
        # are left out of saved results so --resume can re-run them.
        if failed_topic_dialogues:
            current_batch = [
                x for x in current_batch
                if x["dialog_id"] not in failed_topic_dialogues
            ]
            if not current_batch:
                continue

        # ====================================================
        # Update Evidence Memory
        # ====================================================

        for x in current_batch:
            memories[x["dialog_id"]] = (
                update_evidence_memory(
                    memories[x["dialog_id"]],
                    x["trigger"],
                    x.get("evidence", []),
                    x.get("topic_structure")
                )
            )

        # ====================================================
        # 4. Policy
        # ====================================================

        stage_started = time.perf_counter()
        print(f"[Turn {t_id}] Policy Batch")

        policy_messages = []
        for x in current_batch:
            policy_input = build_policy_input(memories[x["dialog_id"]], x["user"])
            if policy_config.get("save_input", False):
                x["policy_input"] = copy.deepcopy(policy_input)
            policy_messages.append(build_messages(policy_prompt, policy_input))

        # No fallback to the teacher: a failed Policy call stops the current batch.
        policy_outputs = policy_client.infer_many(policy_messages, workers=policy_config["workers"])

        for x, out in zip(current_batch, policy_outputs):
            policy_state = out["parsed_response"]
            x["policy"] = policy_state
            x["policy_meta"] = out["meta"]

            memories[x["dialog_id"]] = (
                update_interaction_memory(
                    memories[x["dialog_id"]],
                    policy_state
                )
            )

        stage_times["Policy"] = round(time.perf_counter() - stage_started, 3)
        print(f"[Turn {t_id}] Policy cost: {stage_times['Policy']:.3f} s")

        # ====================================================
        # 5. Response
        # ====================================================

        stage_started = time.perf_counter()
        print(f"[Turn {t_id}] Response Batch")

        response_messages = [
            build_messages(
                response_prompt,
                build_response_input(
                    memories[x["dialog_id"]],
                    x["user"],
                    x["policy"]
                )
            )
            for x in current_batch
        ]

        response_outputs = parallel_inference(
            response_messages
        )

        for x, out in zip(
            current_batch,
            response_outputs
        ):
            response_state = parse_llm_output(out)

            # x["response_raw"] = out
            x["response"] = str(
                response_state.get(
                    "response",
                    ""
                )
            ).strip()

            # Offline evaluation:
            # 使用 Golden Response 维护历史，
            # 保持后续轮次输入与原测试对话一致。
            memories[x["dialog_id"]] = (
                update_dialogue_memory(
                    memories[x["dialog_id"]],
                    x["user"],
                    x["golden_response"]
                )
            )

            x["topic_structure"] = (
                copy.deepcopy(
                    memories[
                        x["dialog_id"]
                    ]["evidence_state"][
                        "topic_structure"
                    ]
                )
            )

            results[
                x["dialog_id"]
            ]["turns"].append({
                "turn_id": int(t_id / 2),
                **x
            })

        stage_times["Response"] = round(time.perf_counter() - stage_started, 3)
        print(f"[Turn {t_id}] Response cost: {stage_times['Response']:.3f} s")

        total_time = round(time.perf_counter() - turn_started, 3)
        print(f"[Turn {t_id}] TOTAL cost: {total_time:.3f} s", flush=True)

        if timing_path is not None:
            timing_file = Path(timing_path)
            timing_file.parent.mkdir(parents=True, exist_ok=True)
            with timing_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "batch": batch_no,
                    "turn": t_id,
                    "samples": len(current_batch),
                    "stages_seconds": stage_times,
                    "total_seconds": total_time,
                }, ensure_ascii=False) + "\n")

    for dialog_id in data:
        results[
            dialog_id
        ]["final_memory"] = (
            memories[dialog_id]
        )

    # Failed Topic SFT dialogues must NOT be written as completed results.
    # Resume will try these dialogues again, while successful peers are saved.
    for dialog_id in failed_topic_dialogues:
        results.pop(dialog_id, None)
    if failed_topic_dialogues:
        print(f"[Topic SFT] {len(failed_topic_dialogues)} dialogues not saved; "
              f"will retry on next resume: {sorted(failed_topic_dialogues)}", flush=True)
    return results


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_path",
        default=str(DEFAULT_DATA)
    )

    parser.add_argument(
        "--output_path",
        default=str(DEFAULT_OUTPUT),
        help="Defaults to a separate result file for each Query backend"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=300
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=2
    )

    # 默认从 output_path 的现有结果续跑；--no_resume 可选择重新开始。
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.set_defaults(resume=True)

    parser.add_argument("--query_backend", "--query-backend", choices=("sft", "original"), default="sft")
    # New Query LoRA service, independent of the Topic SFT and 32B router.
    parser.add_argument("--query_base_url", "--query-base-url", default=DEFAULT_QUERY_URL)
    parser.add_argument("--query_model", "--query-model", default=DEFAULT_QUERY_MODEL)
    parser.add_argument("--query_prompt", "--query-prompt", default=None)
    parser.add_argument("--query_workers", "--query-workers", type=int, default=8)
    parser.add_argument("--query_max_tokens", "--query-max-tokens", type=int, default=1024)
    parser.add_argument("--query_timeout", "--query-timeout", type=int, default=120)
    parser.add_argument("--query_retries", "--query-retries", type=int, default=2)
    parser.add_argument("--query_temperature", "--query-temperature", type=float, default=0.0)
    parser.add_argument("--query_api_key", "--query-api-key", default="EMPTY")

    # Topic SFT remains the original independent service; unchanged.
    parser.add_argument("--topic_base_url", "--topic-base-url", default=DEFAULT_TOPIC_URL)
    parser.add_argument("--topic_model", "--topic-model", default=DEFAULT_TOPIC_MODEL)
    parser.add_argument("--topic_workers", "--topic-workers", type=int, default=4)
    parser.add_argument("--topic_max_tokens", "--topic-max-tokens", type=int, default=4096)
    parser.add_argument("--topic_timeout", "--topic-timeout", type=int, default=300)
    parser.add_argument("--topic_retries", "--topic-retries", type=int, default=2)
    parser.add_argument("--topic_api_key", "--topic-api-key", default="EMPTY")
    parser.add_argument("--topic_on_error", "--topic-on-error",
                        choices=("raise", "skip"), default="skip",
                        help="Skip failed Topic dialogues and leave them pending for resume")

    parser.add_argument("--policy_base_url", "--policy-base-url", default=DEFAULT_POLICY_URL)
    parser.add_argument("--policy_model", "--policy-model", default=DEFAULT_POLICY_MODEL)
    parser.add_argument("--policy_prompt", "--policy-prompt", default=DEFAULT_POLICY_PROMPT)
    parser.add_argument("--policy_prompt_sha256", "--policy-prompt-sha256", default=None,
                        help="Optional expected hash from the training manifest")
    parser.add_argument("--policy_workers", "--policy-workers", type=int, default=4)
    parser.add_argument("--policy_max_tokens", "--policy-max-tokens", type=int, default=1024)
    parser.add_argument("--policy_timeout", "--policy-timeout", type=int, default=120)
    parser.add_argument("--policy_retries", "--policy-retries", type=int, default=2)
    parser.add_argument("--policy_temperature", "--policy-temperature", type=float, default=0.0)
    parser.add_argument("--policy_api_key", "--policy-api-key", default="EMPTY")
    parser.add_argument("--save_policy_input", "--save-policy-input", action="store_true")

    args = parser.parse_args()
    if args.output_path is None:
        args.output_path = str(DEFAULT_OUTPUT if args.query_backend == "sft" else DEFAULT_ORIGINAL_QUERY_OUTPUT)
    if args.query_prompt is None:
        args.query_prompt = DEFAULT_QUERY_PROMPT if args.query_backend == "sft" else "prompts/query.prompt"
    if min(args.policy_workers, args.policy_max_tokens, args.policy_timeout) <= 0 or args.policy_retries < 0:
        parser.error("policy workers, max_tokens, timeout must be positive; retries must be >= 0")
    policy_system_prompt = prompt_read(args.policy_prompt)
    if not policy_system_prompt:
        parser.error("Policy training prompt must not be empty")
    policy_hash = hashlib.sha256(policy_system_prompt.encode()).hexdigest()
    if args.policy_prompt_sha256 and policy_hash != args.policy_prompt_sha256.lower():
        parser.error("Policy prompt SHA256 mismatch")
    policy_config = {
        "base_url": args.policy_base_url.rstrip("/"), "model": args.policy_model,
        "system_prompt": policy_system_prompt, "workers": args.policy_workers,
        "max_tokens": args.policy_max_tokens, "timeout": args.policy_timeout,
        "retries": args.policy_retries, "temperature": args.policy_temperature,
        "api_key": args.policy_api_key, "save_input": args.save_policy_input,
    }
    print(f"[Policy SFT] URL={policy_config['base_url']} | model={policy_config['model']} | "
          f"workers={policy_config['workers']} | prompt={args.policy_prompt} | SHA256={policy_hash}")

    if args.query_workers <= 0 or args.query_max_tokens <= 0 or args.query_timeout <= 0 or args.query_retries < 0:
        parser.error("query_workers, query_max_tokens, query_timeout > 0 and query_retries >= 0 required")
    query_system_prompt = prompt_read(args.query_prompt)
    query_config = {
        "backend": args.query_backend,
        "base_url": args.query_base_url.rstrip("/"),
        "model": args.query_model, "system_prompt": query_system_prompt,
        "workers": args.query_workers, "max_tokens": args.query_max_tokens,
        "timeout": args.query_timeout, "retries": args.query_retries,
        "temperature": args.query_temperature, "api_key": args.query_api_key,
    }
    if args.query_backend == "sft":
        print(f"[Query SFT] URL={query_config['base_url']} | model={query_config['model']} | "
              f"workers={query_config['workers']} | prompt={args.query_prompt}")
    else:
        print(f"[Query original] 32B router | prompt={args.query_prompt}")

    if args.batch_size <= 0 or args.topic_workers <= 0 or args.topic_max_tokens <= 0:
        parser.error("batch_size, topic_workers and topic_max_tokens must be positive")
    if args.topic_retries < 0:
        parser.error("topic_retries cannot be negative")
    topic_config = {
        "base_url": args.topic_base_url.rstrip("/"),
        "model": args.topic_model,
        "workers": args.topic_workers,
        "max_tokens": args.topic_max_tokens,
        "timeout": args.topic_timeout,
        "retries": args.topic_retries,
        "api_key": args.topic_api_key,
        "on_error": args.topic_on_error,
    }
    print(f"[Topic SFT] {topic_config['base_url']} | model={topic_config['model']} | "
          f"workers={topic_config['workers']}")
    print(f"[Data] {args.data_path} | range={args.start}:{args.start + args.limit if args.limit is not None else 'end'}")

    if not Path(args.data_path).is_file():
        raise FileNotFoundError(
            f"Cannot find October dataset: {args.data_path}. "
            "Set --data_path to your local 带caseID对话.json."
        )
    with open(
        args.data_path,
        "r",
        encoding="utf-8"
    ) as f:
        data = json.load(f)

    if args.limit is not None:
        data = dict(
            list(data.items())[
                args.start:
                args.start + args.limit
            ]
        )

    # 与 PE 版一致：只检查 dialog_id 是否已在输出 JSON 中。
    existing_outputs = load_existing_results(args.output_path) if args.resume else {}
    pending_data = {
        k: v
        for k, v in data.items()
        if k not in existing_outputs
    }

    total = len(data)
    completed = total - len(pending_data)
    pending_total = len(pending_data)
    print(
        f"[Resume] Output: {args.output_path} | "
        f"Mode: {'ON' if args.resume else 'OFF'}"
    )
    print(
        f"[Resume] Existing: {len(existing_outputs)} | "
        f"Completed: {completed}/{total} | Pending: {pending_total}"
    )

    if not pending_data:
        print("No pending dialogues.")
        return

    all_outputs = dict(existing_outputs)

    timing_path = str(Path(args.output_path).with_suffix(".timing.jsonl"))
    Path(timing_path).parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        Path(timing_path).write_text("", encoding="utf-8")
    print(f"Timing log: {timing_path}")

    dialog_items = list(pending_data.items())
    total_batches = (pending_total + args.batch_size - 1) // args.batch_size

    for batch_start in range(0, pending_total, args.batch_size):
        batch_no = batch_start // args.batch_size + 1
        batch_items = dialog_items[
            batch_start:
            batch_start + args.batch_size
        ]

        batch_data = dict(batch_items)

        print(
            f"\nRunning batch {batch_no}/{total_batches}: "
            f"{len(batch_data)} dialogues | "
            f"Completed: {completed + batch_start}/{total}"
        )

        start_time = time.time()

        batch_outputs = run_memory_agent_batch(
            batch_data,
            timing_path=timing_path,
            batch_no=batch_no,
            topic_config=topic_config,
            query_config=query_config,
            policy_config=policy_config,
        )

        end_time = time.time()

        print(f"Batch cost {end_time - start_time:.2f} s.")

        # 与 PE 版一致：一个 batch 完整运行后，直接合并并保存原 JSON。
        all_outputs = merge_and_save_results(
            args.output_path,
            all_outputs,
            batch_outputs
        )

        saved = sum(k in all_outputs for k in data)
        print(
            f"Saved {saved}/{total} dialogues | "
            f"Remaining: {total - saved} | "
            f"Output: {args.output_path}"
        )


if __name__ == "__main__":
    main()
