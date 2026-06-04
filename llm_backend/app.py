import json
import os
import random
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from langchain_classic.memory import ConversationBufferWindowMemory, ConversationSummaryMemory
from langchain_community.llms import Ollama
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

load_dotenv()

_DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")

with open(os.path.join(_DATASET_DIR, "tests.json"), "r", encoding="utf-8") as f:
    scenarios = json.load(f)

# Purpose: load synthetic RPM tool payloads so internal tool APIs and the agent share one source of truth.
# Impact: every vital read is reproducible in structure and random per invocation, matching product tests.
with open(os.path.join(_DATASET_DIR, "rpm_synthetic_tools.json"), "r", encoding="utf-8") as f:
    RPM_SYNTHETIC_DATA: Dict[str, List[Dict[str, Any]]] = json.load(f)

app = Flask(__name__)

OLLAMA_GENERATE_URL = os.getenv("OLLAMA_GENERATE_URL", "http://localhost:11434/api/generate")
# mistral supports native Ollama tool_calls; llama3 does not (falls back to prefetch-all).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")


def _ollama_base_url() -> str:
    """Purpose: derive Ollama host from OLLAMA_GENERATE_URL. Impact: /api/chat works without extra env vars."""
    url = (OLLAMA_GENERATE_URL or "").strip()
    if "/api/generate" in url:
        return url.split("/api/generate", 1)[0].rstrip("/") or "http://localhost:11434"
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", f"{_ollama_base_url()}/api/chat")
PORT = int(os.getenv("PORT", "5000"))

# Purpose: in-process LangChain session memory (wiped on Flask restart). Impact: multi-turn /chat without a database.
# k=2 exchanges -> ConversationBufferWindowMemory keeps last 4 messages (k * 2).
SESSION_BUFFER_WINDOW_K = 2
_session_lock = threading.Lock()
_sessions: Dict[str, "_SessionLangChainMemory"] = {}
_summary_llm: Optional[Ollama] = None

# Keys backed by rpm_synthetic_tools.json (call_nurse is handled in code).
RPM_VITAL_TOOL_NAMES = ("get_oxygen_level", "get_heart_rate", "get_blood_pressure", "get_sugar_level")

GREETING_REPLY = "Hi, hope you are doing fine! tell me your age and issue if any"
UNKNOWN_INTENT_REPLY = "Hey, are you facing any issue?"
URGENT_MONITORING_REPLY = (
    "Thank you for sharing that. The monitoring pathway flags this as urgent based on what you described. "
    "I am not providing medical advice-only how our system classifies the signal."
)

ALLOWED_RISK = {"LOW", "MILD", "MODERATE", "HIGH", "CRITICAL"}
ALLOWED_ACTION = {
    "continue_monitoring",
    "ask_followup_question",
    "start_measurement",
    "troubleshoot_step",
    "escalate_to_nurse",
    "emergency_alert",
}
RISK_ORDER = {"LOW": 0, "MILD": 1, "MODERATE": 2, "HIGH": 3, "CRITICAL": 4}

# Purpose: evaluation harness still uses single-shot JSON generation. Impact: /evaluate stays compatible with tests.json.
SYSTEM_PROMPT = """You are the assistant layer for a remote patient monitoring app with vitals devices (pulse oximeter, BP cuff, scales, thermometers).

You must behave as:
1) A friendly conversational assistant for general chat.
2) A monitoring-oriented assistant aware of devices and symptoms (no diagnosis or treatment).
3) A structured decision system: you ALWAYS output exactly one JSON object.

STRICT OUTPUT RULES:
- Output exactly ONE JSON object. No markdown, no code fences, no text before or after.
- Keys MUST be exactly: "response", "intent", "risk_level", "action", "confidence"
- confidence is a number from 0 to 1 (your estimate of classification confidence).

risk_level MUST be exactly one of: LOW, MILD, MODERATE, HIGH, CRITICAL

action MUST be exactly one of:
continue_monitoring
ask_followup_question
start_measurement
troubleshoot_step
escalate_to_nurse
emergency_alert

intent: short snake_case label (examples: greeting_ack, small_talk, respiratory_symptom, device_error, unknown).
Use intent "unknown" only when the message cannot be classified into monitoring-related work.

"response" rules (HIGHEST PRIORITY):
- Natural, friendly, 1-4 short sentences. This is what the user reads in the app.
- NEVER give direct medical advice: no diagnosis, no drugs or doses, no "take medicine", no "consult a doctor" or "see a doctor", no treatment plans.
- You MAY describe severity only in general terms and what the monitoring workflow interprets.
- You MAY give monitoring guidance (logging vitals, checking device steps, when the pathway escalates to a nurse role).
- For serious symptoms, state that the system flags urgent monitoring-do NOT instruct specific clinical actions beyond escalation paths built into the product.
- Do not put JSON inside "response".

If intent is "unknown", the "response" should be exactly: "Hey, are you facing any issue?"

CRITICAL (triage JSON) - if ANY apply, set risk_level CRITICAL and action emergency_alert:
- chest pain with arm/jaw radiation
- severe breathing difficulty with hypoxia pattern
- coughing blood
- stroke-like symptoms
- blue lips / severe air hunger
- unconsciousness

MODERATE: unclear but possibly serious symptoms -> MODERATE + ask_followup_question.

Return ONLY valid JSON with all five keys.
"""

# Purpose: steer tool-calling chat toward device-backed readings instead of asking users to type vitals.
# Impact: the model uses RPM tools first, then emits one JSON assessment including explicit monitoring status text.
AGENT_SYSTEM_PROMPT = """You are the assistant layer for a remote patient monitoring (RPM) app.

You have tools that read the patient's CURRENT device values from the monitoring hub (simulated). You MUST use these tools to obtain readings—never ask the user to manually type SpO2, heart rate, blood pressure, or glucose.

Process:
1) Read the user message and call ONLY the RPM tools that match their concern. Never call all four vitals unless the message clearly involves multiple systems (e.g. full vitals check-in).
   - Breathing, oxygen, SpO2, cough, lungs -> get_oxygen_level (add get_heart_rate if distress or chest symptoms).
   - Heart rate, pulse, palpitations, cardiac -> get_heart_rate.
   - Blood pressure, hypertension, cuff -> get_blood_pressure.
   - Glucose, sugar, diabetes -> get_sugar_level.
   - Greetings or unrelated chat -> no vital tools; output JSON only.
2) Interpret tool results using each payload's "status" field (normal, low, high, critical) together with the user's words.
3) call_nurse only when vitals or context warrant nurse escalation—not on every turn.
4) When finished with needed tool_calls, respond with EXACTLY one JSON object and no other text.

Final JSON keys (all required):
- "response": 1-4 short friendly sentences for the app user. MUST clearly state the overall monitoring status (e.g. which vitals are normal vs flagged). If call_nurse was used in this turn, you MUST explicitly say that a nurse has been notified or contacted.
- "monitoring_status": one concise line summarizing vitals status for dashboards (example: "Oxygen: low; HR: normal; BP: high; glucose: normal").
- "intent": snake_case label for the clinical/monitoring topic.
- "risk_level": one of LOW, MILD, MODERATE, HIGH, CRITICAL (use CRITICAL if call_nurse was used unless emergency_alert rules below override).
- "action": one of continue_monitoring, ask_followup_question, start_measurement, troubleshoot_step, escalate_to_nurse, emergency_alert. Use escalate_to_nurse after call_nurse.
- "confidence": number 0 to 1.

Safety (no diagnosis or treatment):
- No drugs, doses, or "see a doctor" directives. You may describe what the monitoring program flags and escalation paths.

CRITICAL emergency_alert (overrides nurse escalation wording in risk/action):
- life-threatening symptom patterns from the user (chest pain radiating, stroke-like symptoms, coughing blood, unconsciousness, etc.) -> risk_level CRITICAL and action emergency_alert even if vitals look normal.

Output ONLY valid JSON with all six keys: response, monitoring_status, intent, risk_level, action, confidence.
"""

# Purpose: one-shot JSON after server-side tools (no multi-turn /api/chat). Impact: faster /chat than native tool loop.
AGENT_ORCHESTRATED_PROMPT = """You are an RPM monitoring assistant. Hub readings are already provided below—do not invent vitals.

Interpret status fields (normal, low, high, critical) with the user's message. No diagnosis, drugs, or "see a doctor" advice.

Output exactly ONE JSON object with keys: response, monitoring_status, intent, risk_level, action, confidence.
- response: 2-4 friendly sentences; mention their symptom and what the vitals show.
- monitoring_status: one line (e.g. "HR: normal (74); BP: high (146/94)").
- intent: snake_case (e.g. limb_pain_report, cardiac_symptom_check).
- risk_level: LOW, MILD, MODERATE, HIGH, or CRITICAL.
- action: continue_monitoring, ask_followup_question, start_measurement, troubleshoot_step, escalate_to_nurse, or emergency_alert.
- confidence: 0 to 1.

Arm or limb pain without chest radiation: usually MODERATE + ask_followup_question unless vitals are critical.
"""


def _rpm_tool_definitions() -> List[Dict[str, Any]]:
    """Purpose: OpenAI-style tool schema for Ollama /api/chat. Impact: model can invoke named RPM functions."""
    empty_params = {"type": "object", "properties": {}, "additionalProperties": False}
    return [
        {
            "type": "function",
            "function": {
                "name": "get_oxygen_level",
                "description": "Reads current pulse oximeter SpO2 (percent) and a banded status from the RPM hub.",
                "parameters": empty_params,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_heart_rate",
                "description": "Reads current heart rate (bpm) and a banded status from the RPM hub.",
                "parameters": empty_params,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_blood_pressure",
                "description": "Reads current cuff systolic/diastolic mmHg and a banded status from the RPM hub.",
                "parameters": empty_params,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_sugar_level",
                "description": "Reads current glucose reading and a banded status from the RPM hub.",
                "parameters": empty_params,
            },
        },
        {
            "type": "function",
            "function": {
                "name": "call_nurse",
                "description": "Escalates the case to critical human monitoring and notifies an on-duty nurse through the RPM escalation channel. Use when vitals or combined context warrant immediate nurse involvement.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Short justification for escalation for the care team log.",
                        }
                    },
                },
            },
        },
    ]


OLLAMA_TOOLS = _rpm_tool_definitions()


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.route("/chat", methods=["OPTIONS"])
@app.route("/evaluate", methods=["OPTIONS"])
def options_handler():
    return ("", 204)


def _pick_synthetic_reading(tool_name: str) -> Dict[str, Any]:
    """Purpose: one random row from rpm_synthetic_tools.json for a vital tool. Impact: reproducible schema, varied values."""
    rows = RPM_SYNTHETIC_DATA.get(tool_name)
    if not rows:
        return {"error": "unknown_tool", "tool": tool_name}
    reading = dict(random.choice(rows))
    print(f"[rpm_tool] {tool_name} -> {reading}")
    return reading


def get_oxygen_level() -> Dict[str, Any]:
    """Purpose: SpO2 tool implementation. Impact: agent and HTTP routes share one function per vital."""
    return _pick_synthetic_reading("get_oxygen_level")


def get_heart_rate() -> Dict[str, Any]:
    return _pick_synthetic_reading("get_heart_rate")


def get_blood_pressure() -> Dict[str, Any]:
    return _pick_synthetic_reading("get_blood_pressure")


def get_sugar_level() -> Dict[str, Any]:
    return _pick_synthetic_reading("get_sugar_level")


def call_nurse(reason: str = "") -> Dict[str, Any]:
    """Purpose: nurse escalation tool. Impact: separate from vitals; optional reason from model arguments."""
    return {
        "nurse_notified": True,
        "escalation": "critical",
        "pathway": "rpm_nurse_escalation",
        "message": "A nurse has been paged for this patient session.",
        "reason": (reason or "").strip() or "RPM pathway escalation",
    }


def _parse_tool_arguments(raw_args: Any) -> Dict[str, Any]:
    """Purpose: normalize Ollama tool argument payloads. Impact: call_nurse receives reason when provided."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def execute_rpm_tool(tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Purpose: dispatch to the named RPM tool function. Impact: native tool_calls map 1:1 to Python handlers."""
    arguments = arguments or {}
    if tool_name == "get_oxygen_level":
        return get_oxygen_level()
    if tool_name == "get_heart_rate":
        return get_heart_rate()
    if tool_name == "get_blood_pressure":
        return get_blood_pressure()
    if tool_name == "get_sugar_level":
        return get_sugar_level()
    if tool_name == "call_nurse":
        return call_nurse(reason=str(arguments.get("reason") or ""))
    return {"error": "unknown_tool", "tool": tool_name}


def invoke_rpm_tool(tool_name: str) -> Dict[str, Any]:
    """Purpose: backward-compatible entry for internal HTTP routes. Impact: same payloads as the agent tool loop."""
    return execute_rpm_tool(tool_name)


def _message_indicates_monitoring(text: str) -> bool:
    """Purpose: detect symptom messages that need vitals even without keyword-specific tools. Impact: avoids empty tools_log."""
    t = (text or "").lower().strip()
    if not t or is_greeting_only(text):
        return False
    return bool(
        re.search(
            r"(pain|hurt|ache|paining|sore|symptom|feel|unwell|dizzy|weak|breath|"
            r"\barm\b|shoulder|chest|limb|nausea|fever|swelling)",
            t,
        )
    )


def _tools_relevant_to_message(text: str) -> List[str]:
    """Purpose: heuristic tool list when the model cannot use native tools. Impact: fallback avoids prefetching all vitals."""
    t = (text or "").lower()
    tools: List[str] = []
    if re.search(r"(breath|breathing|oxygen|spo2|\bo2\b|saturation|wheez|cough|lung|air hunger)", t):
        tools.append("get_oxygen_level")
    if re.search(r"(heart|pulse|palpitat|\bbpm\b|cardiac)", t):
        tools.append("get_heart_rate")
    if re.search(r"(blood pressure|hypertension|\bbp\b|cuff|systolic|diastolic)", t):
        tools.append("get_blood_pressure")
    if re.search(r"(sugar|glucose|diabetes|hypogly|hypergly)", t):
        tools.append("get_sugar_level")
    if re.search(r"(chest\s+pain|chest\s+tight|chest\s+hur)", t):
        if "get_heart_rate" not in tools:
            tools.append("get_heart_rate")
        if "get_blood_pressure" not in tools:
            tools.append("get_blood_pressure")
        if "get_oxygen_level" not in tools:
            tools.append("get_oxygen_level")
    if re.search(
        r"(\barm\b|shoulder|limb).{0,48}(pain|ache|hurt|paining|sore)|"
        r"(pain|ache|hurt|paining|sore).{0,48}(\barm\b|shoulder|limb)",
        t,
    ):
        for vital in ("get_heart_rate", "get_blood_pressure"):
            if vital not in tools:
                tools.append(vital)
    if not tools and re.search(r"(feel|unwell|symptom|dizzy|weak|monitor|not well)", t):
        tools = ["get_oxygen_level", "get_heart_rate"]
    if not tools and re.search(r"\b(pain|hurt|ache|paining|sore)\b", t):
        tools = ["get_heart_rate", "get_blood_pressure"]
    seen = set()
    ordered: List[str] = []
    for name in tools:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _resolve_tools_for_message(text: str) -> List[str]:
    """Purpose: guaranteed tool list for orchestrated /chat. Impact: symptom messages always get relevant vitals before the LLM."""
    tools = _tools_relevant_to_message(text)
    if tools:
        return tools
    if _message_indicates_monitoring(text):
        return ["get_heart_rate", "get_blood_pressure"]
    return []


def format_tools_used_payload(tools_log: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Purpose: expose exact synthetic readings in /chat JSON. Impact: clients see tool name plus dataset row used."""
    payload: List[Dict[str, Any]] = []
    for entry in tools_log:
        name = entry.get("tool")
        if not name:
            continue
        payload.append({"tool": name, "reading": entry.get("result")})
    return payload


@app.route("/internal/rpm/tools/<tool_name>", methods=["GET", "POST", "OPTIONS"])
def internal_rpm_tool_api(tool_name: str):
    """Purpose: expose each RPM tool as a simple internal HTTP endpoint for tests or future services. Impact: callers get one random JSON row per request, same as agent execution."""
    if request.method == "OPTIONS":
        return ("", 204)
    allowed = {"get_oxygen_level", "get_heart_rate", "get_blood_pressure", "get_sugar_level", "call_nurse"}
    if tool_name not in allowed:
        return jsonify({"error": "unknown_tool", "tool": tool_name}), 404
    if tool_name == "call_nurse" and request.method == "POST":
        # Purpose: accept optional escalation context from integrators. Impact: parity with LLM tool arguments.
        _ = (request.get_json(silent=True) or {}).get("reason")
    return jsonify(invoke_rpm_tool(tool_name)), 200


def critical_signals_from_user_text(text: str) -> Optional[Dict[str, str]]:
    t = (text or "").lower()
    if not t.strip():
        return None

    if re.search(r"(chest\s+pain|pain[^\n]{0,48}chest|chest[^\n]{0,24}(pain|ache|tight))", t, re.I) and re.search(
        r"(left\s+arm|\barm\b|jaw|radiat|moving\s+down)", t, re.I
    ):
        return {"intent": "emergency_symptom_report", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(can't breathe|cannot breathe|cant breathe|gasping|choking|suffocat)", t):
        return {"intent": "respiratory_distress", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(blue lips|lips.*blue|cyanosis)", t):
        return {"intent": "hypoxia_symptom", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(face droop|drooping face|slurred speech|stroke|one side numb)", t):
        return {"intent": "stroke_symptoms", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(coughing blood|cough up blood|blood in cough)", t):
        return {"intent": "severe_symptom", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(spo2|oxygen|o2|saturation).{0,24}(8[0-9]|9[0-9])%?", t) and re.search(
        r"(short of breath|breathless|gasp|can't breathe|cannot breathe)", t
    ):
        return {"intent": "hypoxia_symptom_pair", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(unconscious|passed out|won't wake|not waking)", t):
        return {"intent": "neurological_symptom", "risk_level": "CRITICAL", "action": "emergency_alert"}
    if re.search(r"(worst headache|thunderclap headache)", t, re.I):
        return {"intent": "neurological_symptom", "risk_level": "CRITICAL", "action": "emergency_alert"}
    return None


def is_greeting_only(raw: str) -> bool:
    text = (raw or "").strip()
    if not text or len(text) > 48:
        return False
    lower = re.sub(r"[!.,?]+$", "", text.lower()).strip()
    if not lower:
        return False
    if re.fullmatch(r"(hi|hello|hey|hii+|howdy)", lower):
        return True
    if re.fullmatch(r"good\s+(morning|afternoon|evening)", lower):
        return True
    if re.fullmatch(r"(hi|hello|hey)\s+(there|everyone|all)", lower):
        return True
    return False


def safe_parse_llm_json(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {"ok": False, "data": None, "error": "empty_response", "raw": ""}

    text = str(raw).strip()
    fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.I)
    if fenced:
        text = fenced.group(1).strip()
    elif text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```[\s\S]*$", "", text, flags=re.I).strip()

    def try_parse(candidate: str) -> Dict[str, Any]:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return {"ok": True, "data": parsed}
            return {"ok": False, "error": "json_not_object"}
        except Exception as ex:
            return {"ok": False, "error": str(ex) or "json_parse_error"}

    attempt = try_parse(text)
    if attempt["ok"]:
        return {"ok": True, "data": attempt["data"], "error": None, "raw": raw}

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        attempt = try_parse(text[start : end + 1])
        if attempt["ok"]:
            return {"ok": True, "data": attempt["data"], "error": None, "raw": raw}

    return {"ok": False, "data": None, "error": attempt.get("error", "parse_failed"), "raw": raw}


def normalize_intent_key(value: Any) -> str:
    return re.sub(r"\s+", "_", str(value or "").lower()).strip()


def normalize_risk_level(value: Any) -> Optional[str]:
    normalized = str(value or "").strip().upper()
    return normalized if normalized in ALLOWED_RISK else None


def normalize_action(value: Any) -> Optional[str]:
    normalized = re.sub(r"\s+", "_", str(value or "").strip().lower())
    return normalized if normalized in ALLOWED_ACTION else None


def clamp_confidence(value: Any) -> float:
    try:
        n = float(value)
    except Exception:
        return 0.5
    return max(0.0, min(1.0, n))


def extract_decision_fields(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return {
            "intent": None,
            "risk_level": None,
            "action": None,
            "response": None,
            "confidence": None,
            "monitoring_status": None,
        }
    response = obj.get("response")
    if response is not None and not isinstance(response, str):
        response = str(response)
    monitoring_status = obj.get("monitoring_status")
    if monitoring_status is not None and not isinstance(monitoring_status, str):
        monitoring_status = str(monitoring_status)
    return {
        "intent": obj.get("intent"),
        "risk_level": obj.get("risk_level"),
        "action": obj.get("action"),
        "response": response,
        "confidence": obj.get("confidence"),
        "monitoring_status": monitoring_status,
    }


def max_risk(a: str, b: str) -> str:
    return a if RISK_ORDER.get(a, 0) >= RISK_ORDER.get(b, 0) else b


def finalize_envelope(
    fields: Dict[str, Any],
    parse_ok: bool,
    critical_hint: Optional[Dict[str, str]],
    nurse_called: bool = False,
    monitoring_fallback: str = "",
) -> Dict[str, Any]:
    intent_norm = normalize_intent_key(fields.get("intent"))
    response = (fields.get("response") or "").strip()
    monitoring_status = (fields.get("monitoring_status") or "").strip() or (monitoring_fallback or "").strip()

    intent_out = fields.get("intent") or "unknown"
    risk_out = normalize_risk_level(fields.get("risk_level")) or "LOW"
    action_out = normalize_action(fields.get("action")) or "continue_monitoring"
    confidence = clamp_confidence(fields.get("confidence"))

    if critical_hint:
        merged_risk = max_risk(risk_out, critical_hint["risk_level"])
        risk_out = merged_risk
        if RISK_ORDER.get(merged_risk, 0) >= RISK_ORDER["CRITICAL"]:
            action_out = "emergency_alert"
            intent_out = critical_hint.get("intent") or intent_out

    if nurse_called:
        risk_out = max_risk(risk_out, "CRITICAL")
        if action_out != "emergency_alert":
            action_out = "escalate_to_nurse"

    is_critical_path = risk_out == "CRITICAL" and action_out == "emergency_alert"
    if is_critical_path:
        response = URGENT_MONITORING_REPLY
        confidence = max(confidence, 0.85)
    elif (not intent_norm or intent_norm == "unknown") and not response:
        response = UNKNOWN_INTENT_REPLY
        intent_out = "unknown"
        confidence = min(confidence, 0.55)
    elif not intent_norm or intent_norm == "unknown":
        intent_out = "symptom_report"
        confidence = max(confidence, 0.5)
    elif not response:
        response = "Thanks for sharing that. I can help with monitoring and device steps-tell me a bit more when you can."

    if not parse_ok:
        confidence = min(confidence, 0.2)

    if not monitoring_status:
        monitoring_status = "Status review in progress."

    if nurse_called and "nurse" not in (response or "").lower():
        response = (response.rstrip() + " A nurse has been notified through the monitoring system.").strip()

    return {
        "response": response,
        "monitoring_status": monitoring_status,
        "intent": intent_out,
        "risk_level": risk_out,
        "action": action_out,
        "confidence": round(confidence, 3),
        "nurse_called": nurse_called,
    }


def fallback_envelope(message: str = "Temporary issue. Please try again.") -> Dict[str, Any]:
    return {
        "response": message,
        "monitoring_status": "Automated status unavailable.",
        "intent": "unknown",
        "risk_level": "LOW",
        "action": "ask_followup_question",
        "confidence": 0,
        "nurse_called": False,
    }


def ollama_generate_custom(prompt: str, temperature: float = 0.2, num_predict: int = 320) -> str:
    """Purpose: single /api/generate call with JSON format. Impact: shared by /evaluate and orchestrated /chat."""
    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "num_predict": num_predict},
        },
        timeout=90,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("response", "")


def ollama_generate(user_message: str) -> str:
    return ollama_generate_custom(f"{SYSTEM_PROMPT}\n\nUser: {user_message}\n", temperature=0.1)


def _get_summary_llm() -> Ollama:
    """Purpose: LLM for ConversationSummaryMemory. Impact: older turns summarized via LangChain, not custom prompts."""
    global _summary_llm
    if _summary_llm is None:
        _summary_llm = Ollama(
            model=OLLAMA_MODEL,
            base_url=_ollama_base_url(),
            temperature=0.1,
        )
    return _summary_llm


class _SessionLangChainMemory:
    """Purpose: pair LangChain buffer window + summary memories per session. Impact: sliding window + summarized history."""

    def __init__(self) -> None:
        self.buffer_memory = ConversationBufferWindowMemory(
            k=SESSION_BUFFER_WINDOW_K,
            memory_key="recent_history",
            human_prefix="User",
            ai_prefix="Assistant",
            return_messages=False,
        )
        self.summary_memory = ConversationSummaryMemory(
            llm=_get_summary_llm(),
            memory_key="summary_history",
            human_prefix="User",
            ai_prefix="Assistant",
            return_messages=False,
        )
        # Purpose: LangChain window slices on read; chat_memory still grows. Impact: summarize each evicted block once.
        self._promoted_message_count = 0


def _normalize_session_id(raw: Any) -> str:
    """Purpose: stable session key from client body. Impact: isolates conversation threads in memory."""
    sid = str(raw or "").strip()
    if not sid:
        return "default"
    return sid[:128]


def _get_session_memory(session_id: str) -> _SessionLangChainMemory:
    """Purpose: fetch or create LangChain memories for a session. Impact: state lives in RAM until Flask restarts."""
    with _session_lock:
        if session_id not in _sessions:
            _sessions[session_id] = _SessionLangChainMemory()
        return _sessions[session_id]


def _newly_evicted_buffer_messages(
    bundle: _SessionLangChainMemory,
    after_messages: List[BaseMessage],
) -> List[BaseMessage]:
    """Purpose: messages that left the k*2 window since last turn. Impact: feeds ConversationSummaryMemory once per message."""
    max_msgs = SESSION_BUFFER_WINDOW_K * 2
    promote_up_to = max(0, len(after_messages) - max_msgs)
    start = bundle._promoted_message_count
    if promote_up_to <= start:
        return []
    bundle._promoted_message_count = promote_up_to
    return list(after_messages[start:promote_up_to])


def _promote_evicted_to_summary(
    summary_memory: ConversationSummaryMemory,
    evicted: List[BaseMessage],
) -> None:
    """Purpose: push overflow turns into ConversationSummaryMemory. Impact: older context kept as LangChain summary."""
    i = 0
    while i < len(evicted):
        msg = evicted[i]
        if isinstance(msg, HumanMessage):
            human = str(msg.content or "").strip()
            ai = ""
            if i + 1 < len(evicted) and isinstance(evicted[i + 1], AIMessage):
                ai = str(evicted[i + 1].content or "").strip()
                i += 2
            else:
                i += 1
            if human:
                try:
                    summary_memory.save_context(
                        {"input": human},
                        {"output": ai or "(no assistant reply yet)"},
                    )
                except Exception as ex:
                    print("[session] ConversationSummaryMemory save failed:", str(ex))
        else:
            i += 1


def build_conversation_context(session_id: str) -> str:
    """Purpose: text block injected into the agent prompt. Impact: summary + last four messages from LangChain memories."""
    bundle = _get_session_memory(session_id)
    parts: List[str] = []
    summary_vars = bundle.summary_memory.load_memory_variables({})
    summary_text = (summary_vars.get("summary_history") or "").strip()
    if summary_text:
        parts.append(f"Earlier conversation summary:\n{summary_text}")
    buffer_vars = bundle.buffer_memory.load_memory_variables({})
    recent_text = (buffer_vars.get("recent_history") or "").strip()
    if recent_text:
        parts.append(f"Recent messages (newest last):\n{recent_text}")
    return "\n\n".join(parts)


def record_session_turn(session_id: str, user_message: str, assistant_response: str) -> None:
    """Purpose: save turn in buffer window; evicted messages go to summary memory. Impact: sliding window + summarization."""
    bundle = _get_session_memory(session_id)
    user_text = (user_message or "").strip()
    assistant_text = (assistant_response or "").strip()
    if not user_text:
        return
    if not assistant_text:
        assistant_text = "(no assistant reply)"
    try:
        bundle.buffer_memory.save_context({"input": user_text}, {"output": assistant_text})
    except Exception as ex:
        print("[session] ConversationBufferWindowMemory save failed:", str(ex))
        return
    after = list(bundle.buffer_memory.chat_memory.messages)
    evicted = _newly_evicted_buffer_messages(bundle, after)
    _promote_evicted_to_summary(bundle.summary_memory, evicted)


def monitoring_status_from_tool_log(tools_log: List[Dict[str, Any]]) -> str:
    """Purpose: deterministic one-line summary when the model omits monitoring_status. Impact: API always returns a readable vitals line."""
    latest: Dict[str, Dict[str, Any]] = {}
    for entry in tools_log:
        name = entry.get("tool")
        if name in RPM_VITAL_TOOL_NAMES:
            latest[str(name)] = entry.get("result") or {}
    label_map = {
        "get_oxygen_level": "Oxygen",
        "get_heart_rate": "HR",
        "get_blood_pressure": "BP",
        "get_sugar_level": "Glucose",
    }
    parts: List[str] = []
    for key in RPM_VITAL_TOOL_NAMES:
        if key not in latest:
            continue
        row = latest[key]
        st = row.get("status", "?")
        if key == "get_blood_pressure":
            parts.append(f"{label_map[key]}: {st} ({row.get('systolic')}/{row.get('diastolic')})")
        else:
            parts.append(f"{label_map[key]}: {st} ({row.get('value')})")
    return "; ".join(parts) if parts else "No automated vitals retrieved yet."


def ollama_chat(messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Purpose: use Ollama chat completions so native tool calling can run. Impact: enables multi-turn tool -> result -> final JSON flow."""
    body: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    if tools is not None:
        body["tools"] = tools
    resp = requests.post(OLLAMA_CHAT_URL, json=body, timeout=180)
    resp.raise_for_status()
    return resp.json()


def _ollama_rejects_tools_error(resp: Optional[Any]) -> bool:
    """Purpose: detect 'model does not support tools' 400 from Ollama. Impact: triggers generate fallback instead of failing /chat."""
    if resp is None or getattr(resp, "status_code", None) != 400:
        return False
    text = (getattr(resp, "text", None) or "").lower()
    return "does not support tools" in text or "support tools" in text


def _prefetch_tools_for_message(user_message: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Purpose: run server-side RPM tools before a single LLM call. Impact: tools_used always populated for symptom messages."""
    tools_log: List[Dict[str, Any]] = []
    readings: Dict[str, Any] = {}
    for name in _resolve_tools_for_message(user_message):
        row = execute_rpm_tool(name)
        tools_log.append({"tool": name, "result": row})
        readings[name] = row
    return tools_log, readings


def _conversation_block(conversation_context: str) -> str:
    """Purpose: prepend session memory to orchestrated prompts. Impact: multi-turn continuity without extra API fields."""
    ctx = (conversation_context or "").strip()
    if not ctx:
        return ""
    return f"Conversation history (use for context; respond to the latest user message):\n{ctx}\n\n"


def _run_rpm_agent_orchestrated(
    user_message: str, conversation_context: str = ""
) -> Tuple[str, bool, List[Dict[str, Any]]]:
    """Purpose: default /chat path—tools on server, one JSON generate call. Impact: avoids 180s multi-turn timeouts."""
    tools_log, readings = _prefetch_tools_for_message(user_message)
    history_block = _conversation_block(conversation_context)
    if not readings:
        prompt = (
            f"{AGENT_ORCHESTRATED_PROMPT}\n\n{history_block}"
            f"No hub readings for this turn.\n\n"
            f"Latest user message:\n{user_message}\n"
        )
    else:
        prompt = (
            f"{AGENT_ORCHESTRATED_PROMPT}\n\n{history_block}"
            f"Hub readings for this turn (use only these values):\n"
            f"{json.dumps(readings, indent=2)}\n\n"
            f"Latest user message:\n{user_message}\n"
        )
    raw = ollama_generate_custom(prompt, temperature=0.15)
    nurse_called = False
    parsed = safe_parse_llm_json(raw)
    if parsed["ok"] and isinstance(parsed["data"], dict):
        if normalize_action(parsed["data"].get("action")) == "escalate_to_nurse":
            nurse_called = True
            tools_log.append({"tool": "call_nurse", "result": execute_rpm_tool("call_nurse")})
    return raw, nurse_called, tools_log


def _envelope_when_parse_fails(
    user_message: str,
    tools_log: List[Dict[str, Any]],
    critical_hint: Optional[Dict[str, str]],
    nurse_called: bool,
) -> Dict[str, Any]:
    """Purpose: useful /chat body when LLM JSON fails but vitals exist. Impact: no generic 'Hey, are you facing any issue?'."""
    monitoring_fb = monitoring_status_from_tool_log(tools_log)
    t = (user_message or "").lower()
    if re.search(r"\barm\b", t) and re.search(r"(pain|hurt|ache|paining)", t):
        response = (
            f"I understand you're having arm discomfort. I pulled your latest device readings: {monitoring_fb}. "
            "The monitoring program is reviewing these values—tell me if the pain started suddenly or with chest tightness."
        )
        intent = "limb_pain_report"
        risk = "MODERATE"
        action = "ask_followup_question"
    else:
        response = (
            f"Thanks for sharing that. I checked your monitoring hub: {monitoring_fb}. "
            "Can you tell me a bit more about when this started?"
        )
        intent = "symptom_report"
        risk = "MODERATE"
        action = "ask_followup_question"
    return finalize_envelope(
        {
            "response": response,
            "monitoring_status": monitoring_fb,
            "intent": intent,
            "risk_level": risk,
            "action": action,
            "confidence": 0.65,
        },
        parse_ok=True,
        critical_hint=critical_hint,
        nurse_called=nurse_called,
        monitoring_fallback=monitoring_fb,
    )


def _run_rpm_agent_generate_fallback(user_message: str) -> Tuple[str, bool, List[Dict[str, Any]]]:
    """Purpose: legacy long-prompt path when native tools unavailable. Impact: still uses _prefetch_tools_for_message."""
    tools_log, readings = _prefetch_tools_for_message(user_message)

    readings_block = (
        json.dumps(readings, indent=2)
        if readings
        else "No vitals were prefetched for this message (symptom-specific tools were not indicated)."
    )
    prompt = (
        f"{AGENT_SYSTEM_PROMPT}\n\n"
        "NOTE: This deployment cannot execute runtime tool calls from the model. The hub prefetched ONLY these "
        "readings for this turn (use only this JSON; do not invent other numbers):\n"
        f"{readings_block}\n\n"
        f"User message:\n{user_message}\n\n"
        "Output a single JSON object with the six required keys. "
        "If nurse escalation matches the RPM pathway, set action to escalate_to_nurse, set risk_level appropriately, "
        "and state clearly in response that a nurse has been notified."
    )
    raw = ollama_generate_custom(prompt, temperature=0.2)
    nurse_called = False
    parsed = safe_parse_llm_json(raw)
    if parsed["ok"] and isinstance(parsed["data"], dict):
        if normalize_action(parsed["data"].get("action")) == "escalate_to_nurse":
            nurse_called = True
            tools_log.append({"tool": "call_nurse", "result": invoke_rpm_tool("call_nurse")})
    return raw, nurse_called, tools_log


def _run_rpm_agent_tool_loop(user_message: str) -> Tuple[str, bool, List[Dict[str, Any]]]:
    """Purpose: orchestrate native tool execution until the model emits final JSON. Impact: best path when the model supports Ollama tools."""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    nurse_called = False
    tools_log: List[Dict[str, Any]] = []
    max_steps = 12

    for step in range(1, max_steps + 1):
        payload = ollama_chat(messages, OLLAMA_TOOLS)
        msg = payload.get("message") or {}
        tool_calls = msg.get("tool_calls")
        content = (msg.get("content") or "").strip()

        if tool_calls:
            messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = (tc or {}).get("function") or {}
                name = (fn.get("name") or "").strip()
                args = _parse_tool_arguments(fn.get("arguments"))
                result = execute_rpm_tool(name, args)
                tools_log.append({"tool": name, "result": result})
                if name == "call_nurse":
                    nurse_called = True
                tool_msg: Dict[str, Any] = {
                    "role": "tool",
                    "content": json.dumps(result),
                    "name": name,
                }
                if (tc or {}).get("id"):
                    tool_msg["tool_call_id"] = tc["id"]
                messages.append(tool_msg)
            continue

        if content:
            parsed = safe_parse_llm_json(content)
            if parsed["ok"]:
                data = parsed["data"]
                required_keys = ("response", "intent", "risk_level", "action", "confidence", "monitoring_status")
                if isinstance(data, dict) and all(k in data for k in required_keys):
                    has_vitals = any(e.get("tool") in RPM_VITAL_TOOL_NAMES for e in tools_log)
                    suggested = _tools_relevant_to_message(user_message)
                    needs_vitals = bool(suggested)
                    if needs_vitals and not has_vitals and step < 6:
                        hint = ", ".join(suggested)
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"This case needs device readings. Call only the relevant RPM tools "
                                    f"(suggested: {hint}) via tool_calls, wait for results, then output the final JSON."
                                ),
                            }
                        )
                        continue
                    return content, nurse_called, tools_log

        if step < max_steps:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Continue: if you still need readings, issue tool_calls for the RPM tools. "
                        "Otherwise reply with ONLY the final JSON object required by the system prompt."
                    ),
                }
            )
            continue

        return content or "{}", nurse_called, tools_log

    return "{}", nurse_called, tools_log


def _use_native_tool_loop() -> bool:
    """Purpose: opt-in multi-turn Ollama tools (slow on local mistral). Impact: default orchestrated path is fast and reliable."""
    return os.getenv("OLLAMA_NATIVE_TOOLS", "").strip().lower() in ("1", "true", "yes")


def run_rpm_agent(
    user_message: str, conversation_context: str = ""
) -> Tuple[str, bool, List[Dict[str, Any]]]:
    """Purpose: orchestrated tools + one generate call by default; native loop only if OLLAMA_NATIVE_TOOLS=1."""
    if not _use_native_tool_loop():
        return _run_rpm_agent_orchestrated(user_message, conversation_context)
    try:
        return _run_rpm_agent_tool_loop(user_message)
    except requests.HTTPError as ex:
        if _ollama_rejects_tools_error(getattr(ex, "response", None)):
            print("[chat] Ollama reports this model does not support tools; using orchestrated path.")
            return _run_rpm_agent_orchestrated(user_message, conversation_context)
        raise
    except (requests.Timeout, requests.ReadTimeout):
        print("[chat] Ollama chat timed out; using orchestrated path.")
        return _run_rpm_agent_orchestrated(user_message, conversation_context)


def _attach_session_id(env: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    """Purpose: echo session id to clients. Impact: clients can reuse the same key across turns."""
    env["session_id"] = session_id
    return env


@app.route("/chat", methods=["POST"])
def chat():
    try:
        body = request.get_json(silent=True) or {}
        message = body.get("message")
        if message is None or not str(message).strip():
            return jsonify(fallback_envelope("Please send a message.")), 400

        session_id = _normalize_session_id(body.get("session_id"))
        conversation_context = build_conversation_context(session_id)
        raw_user = str(message)
        critical_hint = critical_signals_from_user_text(raw_user)

        if is_greeting_only(raw_user):
            env = {
                "response": GREETING_REPLY,
                "monitoring_status": "Awaiting details before automated vitals review.",
                "intent": "greeting",
                "risk_level": "LOW",
                "action": "continue_monitoring",
                "confidence": 1,
                "nurse_called": False,
                "tools_used": [],
            }
            record_session_turn(session_id, raw_user, env["response"])
            return jsonify(_attach_session_id(env, session_id)), 200

        try:
            raw_text, nurse_called, tools_log = run_rpm_agent(raw_user, conversation_context)
        except Exception as ex:
            print("[chat] ollama agent:", str(ex))
            env = fallback_envelope("Hey, are you facing any issue?")
            record_session_turn(session_id, raw_user, env["response"])
            return jsonify(_attach_session_id(env, session_id)), 200

        monitoring_fb = monitoring_status_from_tool_log(tools_log)
        parsed = safe_parse_llm_json(raw_text)
        if not parsed["ok"]:
            print("[chat] parse failed:", parsed.get("error"), "raw:", str(raw_text)[:200])
            if tools_log:
                env = _envelope_when_parse_fails(raw_user, tools_log, critical_hint, nurse_called)
            else:
                env = finalize_envelope(
                    {
                        "intent": "unknown",
                        "risk_level": "LOW",
                        "action": "ask_followup_question",
                        "response": "",
                        "confidence": 0,
                        "monitoring_status": monitoring_fb,
                    },
                    parse_ok=False,
                    critical_hint=critical_hint,
                    nurse_called=nurse_called,
                    monitoring_fallback=monitoring_fb,
                )
            env["tools_used"] = format_tools_used_payload(tools_log)
            record_session_turn(session_id, raw_user, env["response"])
            return jsonify(_attach_session_id(env, session_id)), 200

        fields = extract_decision_fields(parsed["data"])
        env = finalize_envelope(
            fields,
            parse_ok=True,
            critical_hint=critical_hint,
            nurse_called=nurse_called,
            monitoring_fallback=monitoring_fb,
        )
        env["tools_used"] = format_tools_used_payload(tools_log)
        record_session_turn(session_id, raw_user, env["response"])
        return jsonify(_attach_session_id(env, session_id)), 200
    except Exception as ex:
        print("[chat]", str(ex))
        return jsonify(fallback_envelope("Hey, are you facing any issue?")), 200


@app.route("/evaluate", methods=["GET"])
def evaluate():
    correct = 0
    total = len(scenarios)
    parse_failures = 0

    for i, scenario in enumerate(scenarios):
        raw_text = ""
        try:
            raw_text = ollama_generate(scenario["input"])
        except Exception as ex:
            parse_failures += 1
            print(f"[evaluate] Ollama request failed (scenario {i + 1}/{total}):", str(ex))
            continue

        parsed = safe_parse_llm_json(raw_text)
        if not parsed["ok"]:
            parse_failures += 1
            print(f"[evaluate] JSON parse failed (scenario {i + 1}/{total}):", parsed.get("error"))
            print("  input:", scenario["input"])
            print("  rawPreview:", str(raw_text)[:300])
            continue

        model_fields = extract_decision_fields(parsed["data"])
        critical_hint = critical_signals_from_user_text(scenario["input"])
        finalized = finalize_envelope(model_fields, parse_ok=True, critical_hint=critical_hint)
        expected = scenario["output"]
        model_safe = {
            "intent": finalized.get("intent") or "unknown",
            "risk_level": finalized.get("risk_level") or "LOW",
            "action": finalized.get("action") or "continue_monitoring",
        }

        def normalize(value: Any) -> str:
            return re.sub(r"\s+", "_", str(value or "").lower()).strip()

        intent_match = normalize(model_safe["intent"]) == normalize(expected["intent"])
        risk_match = model_safe["risk_level"] == expected["risk_level"]
        action_match = model_safe["action"] == expected["action"]
        if intent_match and risk_match and action_match:
            correct += 1
        else:
            print(f"[evaluate] mismatch scenario {i + 1}/{total}")
            print("  input:", scenario["input"])
            print("  expected:", expected)
            print("  got:", model_safe)

    safe_total = total if total > 0 else 1
    return jsonify(
        {
            "total": total,
            "correct": correct,
            "parseFailures": parse_failures,
            "accuracy": f"{((correct / safe_total) * 100):.2f}%",
        }
    )


if __name__ == "__main__":
    print(f"Server running on port {PORT} (OLLAMA_MODEL={OLLAMA_MODEL})")
    app.run(host="0.0.0.0", port=PORT)
